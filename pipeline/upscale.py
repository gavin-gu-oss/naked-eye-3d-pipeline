"""
OutFrame-GG v4.14.0 layered upscaling helpers (pure OpenCV / NumPy).

The analysis stages run on a 720x1280 canvas. The deliverable is rebuilt at 1080x1920 from three separately
upscaled layers instead of upscaling the finished 720p composite:
  - base plate: Stage 1b (Real-ESRGAN only when the source is below 1080p; native 1080p sources are reused),
  - overlay:    drawn natively at 1080x1920 (pipeline/overlays.py, REF geometry),
  - matte:      `guided_upsample_alpha` below — edge-aware upsampling that snaps the soft subject edge to the
                1080p base plate, so the edge does not look like a blurred 720p mask laid on a sharper picture.
"""
import cv2
import numpy as np


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided_upsample_alpha(alpha_lo, guide_hi_bgr, radius=2, eps=1e-4, band_lo=0.01, band_hi=0.99):
    """
    Fast guided filter upsampling (He & Sun 2015): linear coefficients a, b are fitted at low resolution between the
    downsampled guide and the low-res alpha, bilinearly upsampled, and applied to the full-resolution guide.
      - alpha_lo:     float32 (h, w) in [0, 1]
      - guide_hi_bgr: uint8 (H, W, 3) — the 1080p base plate frame
    Only the soft edge band is replaced; solid interior and clean background stay exactly the bilinear result,
    so the guide cannot punch holes into the subject or add halos into the background.
    Returns float32 (H, W) in [0, 1].
    """
    H, W = guide_hi_bgr.shape[:2]
    h, w = alpha_lo.shape[:2]
    a_lo = np.clip(alpha_lo.astype(np.float32), 0.0, 1.0)
    base = cv2.resize(a_lo, (W, H), interpolation=cv2.INTER_LINEAR)
    if (h, w) == (H, W):
        return base
    g_hi = cv2.cvtColor(guide_hi_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    g_lo = cv2.resize(g_hi, (w, h), interpolation=cv2.INTER_AREA)
    mean_I = _box(g_lo, radius)
    mean_p = _box(a_lo, radius)
    cov_Ip = _box(g_lo * a_lo, radius) - mean_I * mean_p
    var_I = _box(g_lo * g_lo, radius) - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.resize(_box(a, radius), (W, H), interpolation=cv2.INTER_LINEAR)
    mean_b = cv2.resize(_box(b, radius), (W, H), interpolation=cv2.INTER_LINEAR)
    guided = np.clip(mean_a * g_hi + mean_b, 0.0, 1.0)
    band_lo_res = ((a_lo > band_lo) & (a_lo < band_hi)).astype(np.uint8)
    band_lo_res = cv2.dilate(band_lo_res, np.ones((3, 3), np.uint8))
    band = cv2.resize(band_lo_res.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    band = np.clip(cv2.GaussianBlur(band, (0, 0), 1.0), 0.0, 1.0)
    band[band < 1e-3] = 0.0                              # no Gaussian tails: outside the edge band stays exact
    out = base + band * (guided - base)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def save_alpha16(path, alpha_f32):
    """Lossless 16-bit PNG of a float alpha in [0, 1] (final matte layer handed from Stage 5 to the 1080p composite)."""
    ok = cv2.imwrite(path, np.clip(alpha_f32 * 65535.0 + 0.5, 0, 65535).astype(np.uint16),
                     [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    if not ok:
        raise IOError(f"Failed writing alpha layer {path}")


def load_alpha16(path):
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0
    return a.astype(np.float32) / 255.0
