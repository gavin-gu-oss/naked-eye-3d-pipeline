"""
OutFrame-GG v4.20.0 — reproducible renders and stage fingerprints.

The v4.19 noise check rendered G01 twice from the same source and code and got different outputs (13 vs 3 visible
suspect frames); the difference already existed before auto-repair. `enable_determinism` removes the avoidable
sources (unseeded RNGs, cuDNN autotuning, non-deterministic kernels where PyTorch has a deterministic one), and the
fingerprints written into render-manifest.json show which stage two runs first differ in:
  - `sha`: hash of the quantised data (equal = same result at that precision);
  - `sig`: 8x8 block means per sampled frame, so `signature_distance` says how far apart two runs are, not only
    that they differ (a hash flips on a value that straddles a rounding step).
"""
import glob
import hashlib
import os
import random

import numpy as np

REPRO_SEED = 20261206
GRID = 8


def enable_determinism(seed=REPRO_SEED):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    info = {"seed": int(seed), "cudnn_deterministic": True, "cudnn_benchmark": False,
            "torch_deterministic": None, "cuda": False}
    try:
        import torch
    except ImportError:
        return info
    try:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            info["cuda"] = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except AttributeError as exc:                     # stubbed or partial torch (CPU CI)
        info["torch_deterministic"] = f"unavailable: {exc}"
        return info
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        info["torch_deterministic"] = "warn_only"
    except Exception as exc:  # very old torch
        info["torch_deterministic"] = f"unavailable: {exc}"
    return info


def _unit(a):
    a = np.asarray(a)
    if a.dtype == np.uint8:
        return a.astype(np.float32) / 255.0
    if a.dtype == np.uint16:
        return a.astype(np.float32) / 65535.0
    return a.astype(np.float32)


def fingerprint_array(a, q=8):
    """sha256 of the array scaled to 0..1 and quantised to `q` bits."""
    x = np.round(np.clip(_unit(a), 0.0, 1.0) * (2 ** q - 1)).astype(np.uint16)
    h = hashlib.sha256()
    h.update(str(x.shape).encode())
    h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def array_signature(a, grid=GRID):
    """GRID x GRID block means of a 2-D (or HxWxC, averaged over channels) array, rounded to 4 decimals."""
    x = _unit(a)
    if x.ndim == 3:
        x = x.mean(axis=2)
    h, w = x.shape
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    return [round(float(x[ys[i]:ys[i + 1], xs[j]:xs[j + 1]].mean()), 4) for i in range(grid) for j in range(grid)]


def signature_distance(s1, s2):
    if len(s1) != len(s2):
        return float("inf")
    return float(np.max(np.abs(np.asarray(s1, np.float32) - np.asarray(s2, np.float32)))) if s1 else 0.0


def _small(img, size):
    import cv2
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def fingerprint_dir(path, pattern, every=24, size=(90, 160)):
    """Fingerprint of every `every`-th file (sorted names) of an image directory, e.g. the PNG matte."""
    import cv2

    files = sorted(glob.glob(os.path.join(path, pattern)))[::every]
    sig, h = [], hashlib.sha256()
    for f in files:
        img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        s = _small(img, size)
        sig += array_signature(s)
        h.update(fingerprint_array(s).encode())
    return {"sha": h.hexdigest(), "sig": sig, "files": len(files)}


def fingerprint_video(path, frames=(0, 60, 120, 180, 239), size=(90, 160)):
    """Fingerprint of a few decoded frames of a video (frames past the end are skipped)."""
    import cv2

    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    sig, used, h = [], [], hashlib.sha256()
    for f in frames:
        if n and f >= n:
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        s = _small(img, size)
        sig += array_signature(s)
        h.update(fingerprint_array(s).encode())
        used.append(int(f))
    cap.release()
    return {"sha": h.hexdigest(), "sig": sig, "frames": used}
