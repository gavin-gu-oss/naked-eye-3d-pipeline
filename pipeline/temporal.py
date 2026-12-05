"""
OutFrame-GG v4.13.0 temporal stability helpers (pure OpenCV / NumPy, CPU-deterministic, offline testable).

1. FlowAlphaStabilizer — motion-compensated alpha smoothing for soft subject edges.
   MatAnyone2 mattes are temporally consistent on the body but the soft edge band (hair, fur, feathers, fabric) "boils" frame to frame, which is
   most visible exactly where the subject breaks out over a flat black bar / matte border. The pre-v4.13 stabilizer
   (`stabilize_alpha`) only smooths pixels whose colour did not change, so it does nothing while the subject is moving
   towards the camera — i.e. during the whole pop-out. This stabilizer warps the previous (already stabilized) alpha
   into the current frame with dense backward optical flow and blends it in, but only:
     * inside the soft edge band (solid interior / clean background are never touched -> no lag, no trails),
     * where the flow is photometrically trustworthy (warped previous frame matches the current frame),
     * where the two alphas roughly agree (a real shape change, e.g. a limb or part entering, always wins),
   and never across a scene cut.

   It deliberately uses its own OpenCV DIS flow, not the QC engine's RAFT, so the 12D optical-flow audit in
   pipeline/qc.py stays an independent measurement rather than grading the stabilizer with the same flow field.

2. stabilize_sr_detail — temporal stabilization of the Real-ESRGAN detail layer (Stage 1).
   Per-frame super-resolution hallucinates slightly different fine texture every frame ("texture shimmer"). We split the
   SR output into a bicubic base + detail layer and, on pixels whose base did not change, average the detail with
   the previous frame's detail. Moving pixels keep their own detail, so there is no ghosting.
"""
import cv2
import numpy as np

TEMPORAL_ALPHA_FLOW_DEFAULT = True
TEMPORAL_ALPHA_WEIGHT = 0.50
STAB_FLOW_W, STAB_FLOW_H = 540, 960


def _is_scene_cut(prev_bgr, cur_bgr):
    p_g = cv2.cvtColor(cv2.resize(prev_bgr, (136, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    c_g = cv2.cvtColor(cv2.resize(cur_bgr, (136, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    mad = float(np.mean(np.abs(p_g.astype(np.float32) - c_g.astype(np.float32))))
    h1 = cv2.calcHist([p_g], [0], None, [32], [0, 256])
    h2 = cv2.calcHist([c_g], [0], None, [32], [0, 256])
    corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
    return (mad > 55.0 and corr < 0.55) or corr < 0.35


class FlowAlphaStabilizer:
    """
    Caches the DIS instance and full-resolution sampling grid; call once per frame in order.

    Why "object-motion" flow: dense flow is least reliable exactly at the silhouette, where foreground and background
    move differently and DIS smears background motion into the edge (synthetic GT test: warped-alpha error in the
    edge band 0.17 with raw DIS flow vs 0.077 with interior-propagated flow; oracle 0.035). The soft edge band moves with
    the subject, so we take the flow of the solid interior (alpha > 0.9, eroded) and propagate it outwards with a
    normalized-convolution blur. Its photometric reliability is measured on the interior and propagated the same way.
    """

    def __init__(self, weight=TEMPORAL_ALPHA_WEIGHT, band_lo=0.03, band_hi=0.97, max_disagree=0.45,
                 photo_thresh=10.0, flow_size=(STAB_FLOW_W, STAB_FLOW_H), prop_sigma=4.0):
        self.weight = float(np.clip(weight, 0.0, 0.9))
        self.band_lo, self.band_hi = float(band_lo), float(band_hi)
        self.max_disagree = float(max_disagree)
        self.photo_thresh = float(photo_thresh)
        self.flow_w, self.flow_h = int(flow_size[0]), int(flow_size[1])
        self.prop_sigma = float(prop_sigma)
        self._dis = None
        self._grid = None
        self._sgrid = None
        self.stats = {"frames": 0, "applied": 0, "scene_cuts": 0, "mean_weight_in_band": []}

    def _ensure(self, h, w):
        if self._dis is None:
            self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        if self._grid is None or self._grid[0].shape != (h, w):
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid = (gx, gy)
        if self._sgrid is None:
            sgx, sgy = np.meshgrid(np.arange(self.flow_w, dtype=np.float32), np.arange(self.flow_h, dtype=np.float32))
            self._sgrid = (sgx, sgy)

    def object_flow(self, prev_bgr, cur_bgr, cur_alpha):
        """Backward (current -> previous) object-motion flow at full resolution + reliability map. None if no body."""
        h, w = cur_alpha.shape
        self._ensure(h, w)
        fw, fh = self.flow_w, self.flow_h
        pg = cv2.cvtColor(cv2.resize(prev_bgr, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        cg = cv2.cvtColor(cv2.resize(cur_bgr, (fw, fh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        flow = self._dis.calc(cg, pg, None)
        a_s = cv2.resize(cur_alpha, (fw, fh), interpolation=cv2.INTER_AREA)
        interior = cv2.erode((a_s > 0.9).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
        if interior.sum() < 50:
            return None
        sgx, sgy = self._sgrid
        pg_w = cv2.remap(pg, sgx + flow[:, :, 0], sgy + flow[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        photo_ok = np.clip(1.0 - np.abs(pg_w.astype(np.float32) - cg.astype(np.float32)) / self.photo_thresh, 0.0, 1.0)
        sig = self.prop_sigma
        den = cv2.GaussianBlur(interior, (0, 0), sig) + 1e-4
        ffg_x = cv2.GaussianBlur(flow[:, :, 0] * interior, (0, 0), sig) / den
        ffg_y = cv2.GaussianBlur(flow[:, :, 1] * interior, (0, 0), sig) / den
        rel = cv2.GaussianBlur(photo_ok * interior, (0, 0), sig) / den
        reach = np.clip(den * 4.0, 0.0, 1.0)            # fades out far away from any interior support
        sx, sy = w / float(fw), h / float(fh)
        fx = cv2.resize(ffg_x, (w, h), interpolation=cv2.INTER_LINEAR) * sx
        fy = cv2.resize(ffg_y, (w, h), interpolation=cv2.INTER_LINEAR) * sy
        conf = cv2.resize(rel * reach, (w, h), interpolation=cv2.INTER_LINEAR)
        return fx, fy, np.clip(conf, 0.0, 1.0)

    def __call__(self, prev_bgr, cur_bgr, prev_alpha, cur_alpha):
        """Returns (alpha_out float32, info dict)."""
        self.stats["frames"] += 1
        cur_alpha = cur_alpha.astype(np.float32)
        if self.weight <= 0.0 or prev_bgr is None or prev_alpha is None:
            return cur_alpha, {"applied": False, "reason": "disabled_or_first_frame"}
        if _is_scene_cut(prev_bgr, cur_bgr):
            self.stats["scene_cuts"] += 1
            return cur_alpha, {"applied": False, "reason": "scene_cut"}
        h, w = cur_alpha.shape
        of = self.object_flow(prev_bgr, cur_bgr, cur_alpha)
        if of is None:
            return cur_alpha, {"applied": False, "reason": "no_solid_subject"}
        fx, fy, conf = of
        gx, gy = self._grid
        warped = cv2.remap(prev_alpha.astype(np.float32), gx + fx, gy + fy, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        lo, hi = self.band_lo, self.band_hi
        band = ((cur_alpha > lo) & (cur_alpha < hi)) | ((warped > lo) & (warped < hi))
        band_f = np.clip(cv2.GaussianBlur(band.astype(np.float32), (0, 0), 1.2) * 1.5, 0.0, 1.0)
        agree = np.clip(1.0 - np.abs(cur_alpha - warped) / self.max_disagree, 0.0, 1.0)
        wmap = self.weight * conf * agree * band_f
        out = np.clip(cur_alpha + wmap * (warped - cur_alpha), 0.0, 1.0).astype(np.float32)
        keep = ((cur_alpha >= hi) & (warped >= hi)) | ((cur_alpha <= lo) & (warped <= lo))
        out[keep] = cur_alpha[keep]                     # solid interior / clean background bit-identical
        mean_w = float(wmap[band].mean()) if band.any() else 0.0
        self.stats["applied"] += 1
        self.stats["mean_weight_in_band"].append(mean_w)
        return out, {"applied": True, "mean_weight_in_band": round(mean_w, 4)}

    def summary(self):
        mw = self.stats["mean_weight_in_band"]
        return {"frames": self.stats["frames"], "applied": self.stats["applied"],
                "scene_cuts": self.stats["scene_cuts"], "weight": self.weight,
                "mean_weight_in_band": round(float(np.mean(mw)), 4) if mw else 0.0}


def stabilize_sr_detail(sr, base, prev_detail, prev_base, weight_prev=0.5, static_delta=4.0, soft=4.0):
    """
    Pure function (float arrays in 0..255 or 0..1, same scale; HxWxC).
      detail = sr - base. On pixels whose base changed by < static_delta (+ soft ramp) the detail is averaged with
      the previous frame's detail. Returns (stabilized_sr, detail_out, base) so callers can chain frames.
    """
    sr = sr.astype(np.float32)
    base = base.astype(np.float32)
    detail = sr - base
    if prev_detail is None or prev_base is None or weight_prev <= 0.0:
        return sr, detail, base
    d = np.abs(base - prev_base.astype(np.float32))
    if d.ndim == 3:
        d = d.max(axis=2)
    d = cv2.GaussianBlur(d, (0, 0), 1.0)
    static_w = np.clip((static_delta + soft - d) / max(soft, 1e-6), 0.0, 1.0) * float(weight_prev)
    sw = static_w[:, :, None] if detail.ndim == 3 else static_w
    detail_out = detail * (1.0 - sw) + prev_detail.astype(np.float32) * sw
    return base + detail_out, detail_out, base
