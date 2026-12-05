"""
OutFrame-GG v4.16.0 depth cues for the break-out moment (pure NumPy / OpenCV, unit-tested).

  * Background parallax: during the pop the background recedes (a small zoom-out about the window centre, stronger
    for far pixels when a depth map is available) while the subject stays put. Only the background moves:
    new = frame + (1 - alpha) * (warp(clean) - clean), where `clean` is a push-pull fill of the background behind the
    subject, so edge errors of the fill cancel out except in the thin revealed band.
  * Light wrap: light of the layer directly behind the subject (frame or scene) bleeds a little into the subject's
    edge where it overlaps the frame, so the subject sits in the same light as the frame.
  * Motion-matched matte: where the subject moves fast its colours carry motion blur but mattes tend to stay sharp;
    the matte used over the frame is blurred along the motion by the missing amount, so no hard edge or halo appears.
  * Frame recoil: at the break-out the frame is pushed back by about 1% (scale about the window centre) and settles
    with a damped response, as if the subject punched through it.
No sound is added (v4.16.0 decision).
"""
import numpy as np
import cv2

PARALLAX_DEFAULT = 0.5
PARALLAX_MAX_SCALE = 0.03            # zoom-out of the farthest background at parallax=1
LIGHT_WRAP_DEFAULT = 0.3
LIGHT_WRAP_RADIUS_REF = 10.0         # REF px
MOTION_SHUTTER_DEFAULT = 0.5         # 180-degree shutter
MATTE_INTRINSIC_SOFTNESS_REF = 1.5   # REF px of blur a matte edge already has
FRAME_RECOIL_DEFAULT = 0.5
FRAME_RECOIL_MAX_SCALE = 0.024       # frame shrinks by up to 2.4% * strength
RECOIL_TAU_SEC = 0.10
RECOIL_LEN_SEC = 0.7


# ---------------------------------------------------------------------------------------------------------------
# Clean plate & parallax
# ---------------------------------------------------------------------------------------------------------------
def fill_clean_plate(frame_bgr, alpha, hole_thresh=0.05, work_scale=0.5):
    """Push-pull fill of the background behind the subject (alpha > hole_thresh, dilated). float32 BGR."""
    h, w = alpha.shape
    sw, sh = max(8, int(w * work_scale)), max(8, int(h * work_scale))
    img = cv2.resize(frame_bgr.astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    hole = cv2.resize((alpha > hole_thresh).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA) > 0.0
    hole = cv2.dilate(hole.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    wgt = (~hole).astype(np.float32)
    pyr_i, pyr_w = [img * wgt[:, :, None]], [wgt]
    while min(pyr_w[-1].shape) > 4:
        pyr_i.append(cv2.pyrDown(pyr_i[-1]))
        pyr_w.append(cv2.pyrDown(pyr_w[-1]))
    cur = pyr_i[-1] / np.maximum(pyr_w[-1][:, :, None], 1e-6)
    for lvl in range(len(pyr_i) - 2, -1, -1):
        up = cv2.resize(cur, (pyr_i[lvl].shape[1], pyr_i[lvl].shape[0]), interpolation=cv2.INTER_LINEAR)
        ww = np.clip(pyr_w[lvl] * 4.0, 0.0, 1.0)[:, :, None]
        known = pyr_i[lvl] / np.maximum(pyr_w[lvl][:, :, None], 1e-6)
        cur = known * ww + up * (1.0 - ww)
    filled_small = cur
    filled = cv2.resize(filled_small, (w, h), interpolation=cv2.INTER_LINEAR)
    keep = (alpha <= hole_thresh)[:, :, None]
    return np.where(keep, frame_bgr.astype(np.float32), filled)


def parallax_scale_field(h, w, amount, depth=None, max_scale=PARALLAX_MAX_SCALE):
    """Per-pixel zoom-out factor s <= 1 (1 = no move). Far pixels (depth small) move most when depth is given."""
    amt = float(np.clip(amount, 0.0, 1.0)) * max_scale
    if depth is None:
        return np.full((h, w), 1.0 - amt, np.float32)
    d = cv2.resize(depth.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    far = 1.0 - np.clip((d - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    return (1.0 - amt * (0.35 + 0.65 * far)).astype(np.float32)


def parallax_background(frame_bgr, alpha, amount, center, depth=None, max_scale=PARALLAX_MAX_SCALE, clean=None):
    """
    Background-only recede about `center` (x, y px). Returns float32 BGR; pixels with alpha == 1 are unchanged.
    """
    scene = frame_bgr.astype(np.float32)
    if amount <= 0.005:
        return scene
    h, w = alpha.shape
    a = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    if clean is None:
        clean = fill_clean_plate(frame_bgr, a)
    s = parallax_scale_field(h, w, amount, depth, max_scale)
    cx, cy = float(center[0]), float(center[1])
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = cx + (xx - cx) / s
    map_y = cy + (yy - cy) / s
    warped = cv2.remap(clean, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    return scene + (1.0 - a)[:, :, None] * (warped - clean)


# ---------------------------------------------------------------------------------------------------------------
# Light wrap
# ---------------------------------------------------------------------------------------------------------------
def light_wrap(fg_bgr, behind_bgr, alpha, strength, radius_px, apply_mask=None):
    """
    Bleed blurred light of `behind` into the subject edge. The edge comes from the subject's own silhouette
    (`alpha`), never from where the frame starts, so no seam appears across the subject at the window edge;
    `apply_mask` (e.g. the frame region) limits where the wrap is applied. float32 BGR.
    """
    fg = fg_bgr.astype(np.float32)
    if strength <= 0.005 or not np.any(alpha > 0.01):
        return fg
    r = max(0.5, float(radius_px))
    light = cv2.GaussianBlur(behind_bgr.astype(np.float32), (0, 0), r)
    c = np.clip(alpha.astype(np.float32), 0.0, 1.0)
    edge = np.clip(c * cv2.GaussianBlur(1.0 - c, (0, 0), r) * 2.0, 0.0, 1.0)
    if apply_mask is not None:
        edge = edge * np.clip(apply_mask.astype(np.float32), 0.0, 1.0)
    m = (float(strength) * edge)[:, :, None]
    return fg + m * (light - fg)


# ---------------------------------------------------------------------------------------------------------------
# Motion-matched matte
# ---------------------------------------------------------------------------------------------------------------
def alpha_centroid(alpha, thresh=0.5):
    m = alpha > thresh
    if m.sum() < 20:
        return None
    ys, xs = np.nonzero(m)
    return float(xs.mean()), float(ys.mean())


def motion_track_from_centroids(centroids, smooth=3):
    """Pure: per-frame subject motion (dx, dy) from centroids (None = unknown), central differences, smoothed."""
    n = len(centroids)
    out = np.zeros((n, 2), np.float32)
    pts = [None if c is None else np.asarray(c, np.float32) for c in centroids]
    for i in range(n):
        a = pts[i - 1] if i > 0 else None
        b = pts[i + 1] if i + 1 < n else None
        c = pts[i]
        if a is not None and b is not None:
            out[i] = (b - a) / 2.0
        elif c is not None and b is not None:
            out[i] = b - c
        elif c is not None and a is not None:
            out[i] = c - a
    if smooth > 1 and n > 1:
        k = np.ones(smooth, np.float32) / smooth
        for d in range(2):
            pad = np.pad(out[:, d], (smooth // 2, smooth - 1 - smooth // 2), mode="edge")
            out[:, d] = np.convolve(pad, k, mode="valid")
    return out


def motion_blur_alpha(alpha, motion_px, shutter=MOTION_SHUTTER_DEFAULT, intrinsic_px=MATTE_INTRINSIC_SOFTNESS_REF):
    """Blur the matte along the motion by the blur the colours have but the matte lacks (px of this canvas)."""
    dx, dy = float(motion_px[0]), float(motion_px[1])
    length = np.hypot(dx, dy) * float(shutter) - float(intrinsic_px)
    if length < 1.0:
        return alpha
    L = int(np.ceil(length)) | 1
    ker = np.zeros((L, L), np.float32)
    c = L // 2
    ux, uy = dx / max(1e-6, np.hypot(dx, dy)), dy / max(1e-6, np.hypot(dx, dy))
    for t in np.linspace(-length / 2.0, length / 2.0, num=max(2, L * 2)):
        x, y = int(round(c + ux * t)), int(round(c + uy * t))
        if 0 <= x < L and 0 <= y < L:
            ker[y, x] = 1.0
    ker /= max(1e-6, ker.sum())
    return np.clip(cv2.filter2D(alpha.astype(np.float32), -1, ker, borderType=cv2.BORDER_REPLICATE), 0.0, 1.0)


# ---------------------------------------------------------------------------------------------------------------
# Frame recoil
# ---------------------------------------------------------------------------------------------------------------
def recoil_schedule(pop_weights, fps, tau_sec=RECOIL_TAU_SEC, length_sec=RECOIL_LEN_SEC):
    """Pure: damped push-back response (0..1) to every rise of the pop weight; peaks ~tau after the break-out."""
    p = np.clip(np.asarray(pop_weights, np.float32), 0.0, 1.0)
    if p.size < 2:
        return np.zeros_like(p)
    onset = np.clip(np.diff(p, prepend=p[0]), 0.0, 1.0)
    fps = float(fps or 24.0)
    n = max(2, int(round(length_sec * fps)))
    t = np.arange(n, dtype=np.float32) / fps
    tau = max(1e-3, float(tau_sec))
    ker = (t / tau) * np.exp(1.0 - t / tau)
    resp = np.convolve(onset, ker)[: p.size]
    return np.clip(resp, 0.0, 1.0).astype(np.float32)


def recoil_matrix(scale, center):
    cx, cy = float(center[0]), float(center[1])
    s = float(scale)
    return np.float32([[s, 0.0, (1.0 - s) * cx], [0.0, s, (1.0 - s) * cy]])


_RECOIL_KEYS = ("O", "Fa", "outer_mask", "bracket_alpha", "hairline_alpha", "card_border_alpha", "backdrop_mask",
                "inner_mask")


def recoil_overlay(overlay, scale, center):
    """Scale every per-pixel overlay array about `center` (frame recedes when scale < 1). Returns a new dict."""
    if abs(1.0 - float(scale)) < 1e-4:
        return overlay
    M = recoil_matrix(scale, center)
    out = dict(overlay)
    for k in _RECOIL_KEYS:
        arr = overlay.get(k)
        if isinstance(arr, np.ndarray):
            h, w = arr.shape[:2]
            out[k] = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out


def recoil_mask(mask, scale, center):
    if abs(1.0 - float(scale)) < 1e-4:
        return mask
    h, w = mask.shape
    M = recoil_matrix(scale, center)
    return cv2.warpAffine(mask.astype(np.float32), M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE) >= 0.5


def frame_center(layout, w, h, ref_w=1080.0, ref_h=1920.0):
    """Centre of the open window (canvas px) from a resolved frame layout; canvas centre as fallback."""
    k = w / ref_w
    if layout:
        if "window" in layout:
            x1, y1, x2, y2 = layout["window"]
            return 0.5 * (x1 + x2) * k, 0.5 * (y1 + y2) * k
        if "bar_top" in layout:
            return 0.5 * w, 0.5 * (layout["bar_top"] + (ref_h - layout["bar_bottom"])) * k
    return 0.5 * w, 0.5 * h
