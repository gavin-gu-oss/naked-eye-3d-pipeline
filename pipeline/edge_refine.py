"""
OutFrame-GG v4.16.0 1080p edge refinement of the subject matte.

The temporal matte (MatAnyone2) is produced on the 720p analysis canvas and guided-upsampled to 1080p. Its edge band
is then re-estimated at full delivery resolution by a trimap-based image matting model (ViTMatte, Apache-2.0,
`hustvl/vitmatte-base-composition-1k`), which resolves fine strands, whiskers, feathers and translucent edges that a
720p video matte cannot represent:

  1. trimap from the upsampled matte: certain foreground / certain background / an unknown band around the edge;
  2. only tiles that contain unknown pixels are sent to the model (feathered overlap blending);
  3. the refined band replaces the upsampled matte inside the unknown region only (interior and background stay
     bit-identical);
  4. temporal stabilization: the per-frame correction (refined - upsampled) is blended with the previous frame's
     correction shifted by the subject's motion, so an image model cannot introduce edge flicker.

`EdgeRefiner(predict_fn=...)` accepts any callable (rgb_uint8_tile, trimap_uint8_tile) -> alpha_float_tile, so the
logic is unit-tested with a stub; `load_vitmatte_predictor()` builds the real one on a GPU.
"""
import numpy as np
import cv2

EDGE_REFINE_MODES = ("auto", "on", "off")
EDGE_UNKNOWN_REF_PX = 10          # REF px of unknown band on each side of the edge
EDGE_TILE = 512
EDGE_TILE_OVERLAP = 64
EDGE_TEMPORAL_WEIGHT = 0.5        # share of the previous (motion-shifted) correction
EDGE_REFINE_WEIGHT = 0.85         # share of the image-model alpha inside the unknown band


def build_trimap(alpha, band_px):
    """Pure: uint8 trimap (0 bg / 128 unknown / 255 fg) from a soft matte; unknown = soft band widened by band_px."""
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    r = max(1, int(round(band_px)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    fg = cv2.erode((a > 0.97).astype(np.uint8), ker)
    not_bg = cv2.dilate((a > 0.03).astype(np.uint8), ker)
    tri = np.full(a.shape, 128, np.uint8)
    tri[not_bg == 0] = 0
    tri[fg > 0] = 255
    return tri


def _tile_starts(length, tile, overlap):
    if length <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, length - tile + 1, step))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def _feather(h, w, overlap):
    ramp_y = np.minimum(np.arange(h) + 1, np.arange(h)[::-1] + 1).astype(np.float32)
    ramp_x = np.minimum(np.arange(w) + 1, np.arange(w)[::-1] + 1).astype(np.float32)
    o = float(max(1, overlap))
    return np.outer(np.clip(ramp_y / o, 0.0, 1.0), np.clip(ramp_x / o, 0.0, 1.0)).astype(np.float32) + 1e-4


def refine_alpha_tiles(image_bgr, alpha, trimap, predict_fn, tile=EDGE_TILE, overlap=EDGE_TILE_OVERLAP):
    """Run predict_fn on every tile that holds unknown pixels; returns (alpha_model float32, tiles_run)."""
    h, w = alpha.shape
    acc = np.zeros((h, w), np.float32)
    wsum = np.zeros((h, w), np.float32)
    unknown = trimap == 128
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    n = 0
    th, tw = min(tile, h), min(tile, w)
    for y0 in _tile_starts(h, th, overlap):
        for x0 in _tile_starts(w, tw, overlap):
            if not unknown[y0:y0 + th, x0:x0 + tw].any():
                continue
            pred = np.asarray(predict_fn(rgb[y0:y0 + th, x0:x0 + tw], trimap[y0:y0 + th, x0:x0 + tw]),
                              dtype=np.float32)
            pred = np.clip(pred[:th, :tw], 0.0, 1.0)
            fw = _feather(th, tw, overlap)
            acc[y0:y0 + th, x0:x0 + tw] += pred * fw
            wsum[y0:y0 + th, x0:x0 + tw] += fw
            n += 1
    model = np.where(wsum > 0, acc / np.maximum(wsum, 1e-6), alpha.astype(np.float32))
    return model.astype(np.float32), n


def shift_field(field, dx, dy):
    """Pure: translate a 2D field by (dx, dy) px (edge-replicated)."""
    if field is None or (abs(dx) < 0.05 and abs(dy) < 0.05):
        return field
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = field.shape[:2]
    return cv2.warpAffine(field, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class EdgeRefiner:
    """Stateful per-episode refiner (holds the previous correction for temporal stabilization)."""

    def __init__(self, predict_fn, band_ref_px=EDGE_UNKNOWN_REF_PX, weight=EDGE_REFINE_WEIGHT,
                 temporal_weight=EDGE_TEMPORAL_WEIGHT, ref_w=1080.0):
        self.predict_fn = predict_fn
        self.band_ref_px = band_ref_px
        self.weight = float(weight)
        self.temporal_weight = float(temporal_weight)
        self.ref_w = float(ref_w)
        self.prev_delta = None
        self.stats = {"frames": 0, "tiles": 0, "mean_abs_correction": 0.0}

    def reset(self):
        self.prev_delta = None

    def __call__(self, image_bgr, alpha_up, motion_px=(0.0, 0.0)):
        """Refine one 1080p frame. motion_px is the subject motion since the previous frame, in REF px."""
        h, w = alpha_up.shape
        k = w / self.ref_w
        tri = build_trimap(alpha_up, self.band_ref_px * k)
        unknown = tri == 128
        if not unknown.any():
            self.prev_delta = None
            return alpha_up
        model, tiles = refine_alpha_tiles(image_bgr, alpha_up, tri, self.predict_fn)
        delta = np.zeros_like(alpha_up, dtype=np.float32)
        delta[unknown] = (model[unknown] - alpha_up[unknown]) * self.weight
        if self.prev_delta is not None and self.prev_delta.shape == delta.shape and self.temporal_weight > 0:
            prev = shift_field(self.prev_delta, motion_px[0] * k, motion_px[1] * k)
            delta[unknown] = (1.0 - self.temporal_weight) * delta[unknown] + self.temporal_weight * prev[unknown]
        self.prev_delta = delta
        out = alpha_up.astype(np.float32).copy()
        out[unknown] = np.clip(alpha_up[unknown] + delta[unknown], 0.0, 1.0)
        out[tri == 255] = alpha_up[tri == 255]
        out[tri == 0] = alpha_up[tri == 0]
        n = self.stats["frames"]
        self.stats["frames"] = n + 1
        self.stats["tiles"] += tiles
        self.stats["mean_abs_correction"] = round(
            (self.stats["mean_abs_correction"] * n + float(np.abs(delta[unknown]).mean())) / (n + 1), 5)
        return out


def load_vitmatte_predictor(repo, revision, device="cuda"):
    """Real ViTMatte predictor (GPU, FP16). Returns predict_fn(rgb_tile, trimap_tile) -> alpha float32."""
    import torch
    from transformers import VitMatteForImageMatting, VitMatteImageProcessor

    processor = VitMatteImageProcessor.from_pretrained(repo, revision=revision)
    model = VitMatteForImageMatting.from_pretrained(repo, revision=revision).to(device).eval()
    use_half = str(device).startswith("cuda")
    if use_half:
        model = model.half()

    @torch.no_grad()
    def predict(rgb_tile, trimap_tile):
        h, w = trimap_tile.shape
        inputs = processor(images=rgb_tile, trimaps=trimap_tile, return_tensors="pt")
        pv = inputs["pixel_values"].to(device)
        if use_half:
            pv = pv.half()
        alphas = model(pixel_values=pv).alphas[0, 0].float().cpu().numpy()
        return alphas[:h, :w]

    return predict
