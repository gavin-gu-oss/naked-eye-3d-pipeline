#!/usr/bin/env python3
"""
Plan B v4.6.0 Maximum-Quality Naked-Eye 3D Renderer (NVIDIA L4 minimum; A100 fallback; T4 banned)

v4.6.0 = Technique consolidation (A / F1 / F2 only) + 100% all-frame QC & numbered review sheets + frame-indexed
         targeted repair (frame_fixes.json / --patch-frames / --export-review-cache) + -16 LUFS audio loudnorm.
v4.5.0 = Stage-isolated subprocess architecture + streaming disk-cached matte + Colab Python 3.13 root-cause fixes:
  1. Colab Python 3.13 dependency fixes (real root cause of v4.4.0 Stage 3 failures):
     - ensure_dependencies checks packages via importlib.util.find_spec (no premature __import__ into sys.modules)
       and installs missing packages together, eliminating the omegaconf 2.4.0 (in-memory) vs 2.3.0 (on-disk)
       ModuleNotFoundError (`omegaconf.vendor.antlr4.LL1Analyzer`) when hydra-core downgrades omegaconf.
     - Clones pinned MatAnyone2 (0079197) and MatAnyone (e5ddc53) pure-Python repos directly and adds them to
       sys.path / PYTHONPATH (bypassing fragile pip --no-deps / hatchling builds); preserves both install and
       import tracebacks separately.
     - Verifies OmegaConf `${...}` interpolation in a fresh subprocess and auto-repairs if broken.
  2. Stage-level subprocess isolation + streaming disk-cached lossless PNG matte (zero quality loss, O(1) RAM/VRAM):
     - Stage 1 (prepare / batched RealESRGAN_x2plus FP16), Stage 2 (BiRefNet 1024 FP16), Stage 3 (full-clip
       continuous streaming MatAnyone2/1 writing lossless pha/00000.png.. directly to disk with zero full-clip RAM
       buffer), Stage 4 (Video-Depth-Anything at max_res=960 computing only compact stage4_depth.json curves), and
       Stage 5 (lightweight 1-frame-at-a-time 1080P compositing, audio mix, cover scoring, hard QC, atomic delivery)
       each run in an isolated child subprocess so the OS reclaims 100% of RAM, VRAM and allocator fragmentation
       between stages while preserving full-clip temporal continuity (no 50-frame chunk seams).
     - Silent fallback to memory-heavy upstream MatAnyone.process_video is disabled by default (opt-in via
       --allow-upstream-matting-fallback).
     - Stage-level disk cache ({cache_dir}/{ep}/) keyed by source SHA-256 and stage inputs enables fast resume on
       failure without re-running completed GPU stages; cleaned on success unless --keep-cache is passed.
  3. Observability:
     - Live unbuffered subprocess output streaming (no swallowed Colab logs) + built-in 5-second ResourceMonitor
       logging RAM, GPU VRAM/util and disk headroom to resource_monitor.txt and recording peaks in the manifest.

v4.4.0: real-clip preflight, real frame-count & pop-out QC, complete audio graph, one-layer RGBA overlays,
        streaming MatAnyone, dynamic 3:4 cover scoring, batch resilience & render-key reuse.
v4.3.0: lossless matte, foreground decontamination, gentle matte refinement, pop hysteresis, SR shimmer control.
v4.1.x / v4.2.0: aligned mattes, hard QC + atomic delivery, source revision resolve, cover scoring, pinned deps.
"""
import argparse
import datetime
import gc
import glob
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.request
from fractions import Fraction

import cv2
import numpy as np

PIPELINE_VERSION = "4.6.0"

DEFAULT_BASE_DIR = "/content/drive/MyDrive/小红书视频工作流/裸眼3D大系列-第一批25条"
DEFAULT_BGM_DIR = "/content/drive/MyDrive/小红书视频工作流/_BGM库"
WORK_DIR = "/content/planb_work"
CACHE_ROOT_DIR = None             # defaults to os.path.join(WORK_DIR, "cache")
VDA_DIR = "/content/Video-Depth-Anything"
MATANYONE2_DIR = os.environ.get("PLANB_MATANYONE2_DIR", "/content/MatAnyone2")
MATANYONE1_DIR = os.environ.get("PLANB_MATANYONE1_DIR", "/content/MatAnyone")
WEIGHTS_DIR = "/content/weights"
TARGET_W, TARGET_H = 1080, 1920
BATCH_STATE_FILE = "_planb_batch_state.json"
VDA_MAX_RES = 960                 # exact half-res 540x960 for 9:16 portrait (short side >= 518 ViT input, ~44% less RAM than 1280)
SR_BATCH_SIZE = 4                 # batched Real-ESRGAN FP16 inference on L4/A100 (falls back to 1 on OOM)

# ---- render tunables (planb_config.json keys in brackets) -------------------------------------------------
DEFAULT_SR_STRENGTH = 0.70        # [sr_strength] 0 = no Real-ESRGAN at all, 1 = raw Real-ESRGAN
POP_ON_MARGIN = 0.02              # pop out when subject depth >= z_frame + margin
POP_OFF_MARGIN = 0.05             # retreat (only if allowed) when depth <= z_frame - margin ...
POP_RETREAT_HOLD_SEC = 1.0        # ... for at least this long
POP_MIN_DWELL_SEC = 0.5           # minimum time between two state changes
POP_RAMP_SEC = 0.12               # [pop_ramp_sec] fade length; short so the frame line barely shows through
POP_TRIGGERS = ("median", "p90", "border_touch")   # [pop_trigger]; [pop_t] forces "manual"
DEFAULT_POP_TRIGGER = "median"
BORDER_TOUCH_PX = 800             # subject pixels on the frame that count as "touching" (border_touch trigger)
MAX_POP_TRANSITIONS = 2           # hard QC: pop out once, optionally retreat once
QC_POP_FRAME_PX = 1500            # [qc_min_pop_frame_px] subject pixels over the frame for a frame to count
QC_MIN_POP_PEAK_PX = 4000         # [qc_min_pop_px] peak visible pop-out area
QC_MIN_POP_SEC = 0.5              # [qc_min_pop_sec] longest continuous visible pop-out
BGM_GAIN_DB = -15.0
TARGET_LUFS = -16.0               # v4.6.0 unified integrated loudness target across all episodes
TARGET_LRA = 11.0
TARGET_TP_DB = -2.0
LIMITER_DB = -3.0                 # sample-peak ceiling before AAC (measured: -3 dB -> <= -2.0 dBTP after AAC on worst case)
MAX_TRUE_PEAK_DBTP = -1.0

# v4.6.0 full-frame programmatic audit thresholds (all 0..N-1 frames checked; zero blindspot)
FRAME_QC_THRESHOLDS = {
    "min_alpha_iou": 0.88,
    "max_fg_area_jump": 0.18,
    "max_border_semi_alpha_ratio": 0.35,
    "min_border_active_px": 400,
    "max_floating_blob_px": 120,
    "max_pop_drop_ratio": 0.35,
    "min_pop_prev_px": 3000,
}
REVIEW_SHEET_COLS = 8
REVIEW_SHEET_ROWS = 5
REVIEW_THUMB_W = 216
REVIEW_THUMB_H = 384
MAX_SUSPECT_TRIPTYCHS = 30
REVIEW_CACHE_DIRNAME = "_review_cache"
N_WARMUP = 10                     # MatAnyone defaults (process_video): n_warmup, r_erode, r_dilate
R_ERODE = 10
R_DILATE = 10

# P1-5: pinned upstream commits / tags. Hugging Face weight refs are env-pinnable; the resolved commit is
# always written to the manifest so an unpinned "main" can be locked from a verified run.
PINNED_DEPS = {
    "matanyone2_repo": "https://github.com/pq-yang/MatAnyone2.git",
    "matanyone2_ref": os.environ.get("PLANB_MATANYONE2_REF", "0079197"),
    "matanyone1_repo": "https://github.com/pq-yang/MatAnyone.git",
    "matanyone1_ref": os.environ.get("PLANB_MATANYONE1_REF", "e5ddc53"),
    "vda_repo": "https://github.com/DepthAnything/Video-Depth-Anything.git",
    "vda_ref": os.environ.get("PLANB_VDA_REF", "v1.3.1"),
    "vda_hf": "depth-anything/Video-Depth-Anything-Small",
    "vda_hf_rev": os.environ.get("PLANB_VDA_HF_REV", "main"),
    "esrgan_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "birefnet_repo": "ZhengPeng7/BiRefNet",
    "birefnet_rev": os.environ.get("PLANB_BIREFNET_REV", "main"),
    "matanyone2_hf": "PeiqingYang/MatAnyone2",
    "matanyone2_hf_rev": os.environ.get("PLANB_MATANYONE2_HF_REV", "main"),
    "matanyone1_hf": "PeiqingYang/MatAnyone",
    "matanyone1_hf_rev": os.environ.get("PLANB_MATANYONE1_HF_REV", "main"),
}

# Single source of truth for pip pins (requirements.txt mirrors this list).
PINNED_PIP_PKGS = [
    ("spandrel", "spandrel>=0.3.4,<0.5.0"),
    ("timm", "timm>=0.9.16,<1.1.0"),
    ("kornia", "kornia>=0.7.2,<0.9.0"),
    ("transformers", "transformers>=4.40.0,<5.0.0"),
    ("einops", "einops>=0.7.0,<0.9.0"),
    ("omegaconf", "omegaconf>=2.3.0,<2.4.0"),
    ("hydra", "hydra-core>=1.3.2,<1.4.0"),
    ("imageio", "imageio>=2.31.0,<3.0.0"),
    ("imageio_ffmpeg", "imageio-ffmpeg>=0.4.9,<1.0.0"),
    ("huggingface_hub", "huggingface-hub>=0.23.0,<2.0.0"),
    ("safetensors", "safetensors>=0.4.0,<1.0.0"),
    ("tqdm", "tqdm>=4.65.0,<5.0.0"),
    ("scipy", "scipy>=1.10.0,<2.0.0"),
    ("matplotlib", "matplotlib>=3.7.0,<4.0.0"),
]

ESRGAN_PATH = os.path.join(WEIGHTS_DIR, "RealESRGAN_x2plus.pth")
DEFAULT_Z_BY_TECH = {"A": 0.50, "F1": 0.50, "F2": 0.52}
VALID_TECHS = ("A", "F1", "F2")

# (tech, default_z, cover_t, nominal_duration_sec) — v4.6.0 25-episode remap (A: 13, F1: 11, F2: 1).
# Real duration always comes from the source clip (or an explicit planb_config.json value that must match it).
KNOWN_PRESETS = {
    "3D-01": ("A", 0.50, 7.5, 9.0),
    "3D-02": ("F1", 0.50, 16.5, 20.0),
    "3D-03": ("A", 0.50, 8.2, 10.0),
    "3D-04": ("F1", 0.50, 8.2, 10.0),
    "3D-05": ("A", 0.50, 8.2, 10.0),
    "3D-06": ("A", 0.50, 7.2, 10.0),
    "3D-07": ("A", 0.50, 8.2, 10.0),
    "3D-08": ("F1", 0.50, 8.0, 10.0),
    "3D-09": ("F1", 0.50, 7.2, 10.0),
    "3D-10": ("A", 0.50, 8.5, 10.0),
    "3D-11": ("A", 0.50, 8.2, 10.0),
    "3D-12": ("A", 0.50, 8.0, 10.0),
    "3D-13": ("F1", 0.50, 8.2, 10.0),
    "3D-14": ("F1", 0.50, 8.2, 10.0),
    "3D-15": ("A", 0.50, 8.2, 10.0),
    "3D-16": ("F1", 0.50, 8.0, 10.0),
    "3D-17": ("F2", 0.52, 8.2, 10.0),
    "3D-18": ("A", 0.50, 8.2, 10.0),
    "3D-19": ("F1", 0.50, 8.2, 10.0),
    "3D-20": ("F1", 0.50, 8.2, 10.0),
    "3D-21": ("A", 0.50, 8.2, 10.0),
    "3D-22": ("F1", 0.50, 8.2, 10.0),
    "3D-23": ("A", 0.50, 8.2, 10.0),
    "3D-24": ("A", 0.50, 8.2, 10.0),
    "3D-25": ("F1", 0.50, 8.2, 10.0),
}

GPU_NAME = "UNINITIALIZED"
VRAM_GB = 0.0
DEVICE = None

_ELLIPSE = {k: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)) for k in (7, 21, 31)}


# =========================================================================================================
# Environment
# =========================================================================================================
def _get_host_ram_gb():
    try:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024 ** 3)
    except Exception:
        return None


def verify_gpu_runtime():
    """Enforce CUDA GPU presence and L4/A100 class VRAM & RAM (T4 16GB/12.7GB RAM banned due to OOM)."""
    global GPU_NAME, VRAM_GB, DEVICE
    import torch

    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    assert torch.cuda.is_available(), "ABORT: No CUDA GPU detected! Silent CPU downgrade is strictly forbidden."
    GPU_NAME = torch.cuda.get_device_name(0)
    VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    ram_gb = _get_host_ram_gb()
    ram_info = f", {ram_gb:.1f} GB Host RAM" if ram_gb is not None else ""
    print(f"[PROOF][GPU] {GPU_NAME} ({VRAM_GB:.1f} GB VRAM{ram_info})", flush=True)
    assert "T4" not in GPU_NAME.upper() and VRAM_GB >= 22.0, (
        f"ABORT: Unsupported GPU {GPU_NAME} ({VRAM_GB:.1f} GB VRAM). NVIDIA L4 is the minimum; "
        "Colab T4 (16GB VRAM / 12.7GB RAM) is banned. Use A100 ONLY after verifying L4 is unavailable twice."
    )
    if ram_gb is not None:
        assert ram_gb >= 20.0, f"ABORT: Insufficient Host RAM ({ram_gb:.1f} GB < 20 GB). Use Colab L4 (53GB RAM)."
    DEVICE = torch.device("cuda")
    return GPU_NAME, VRAM_GB


def free_vram():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def sha256_file(path, chunk_size=1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_git_head_sha(repo_dir):
    try:
        return subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def get_ffmpeg_version():
    try:
        out = subprocess.check_output(["ffmpeg", "-version"], text=True, stderr=subprocess.DEVNULL)
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def run_cmd(cmd, cwd=None, env=None):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def run_cmd_stream(cmd, cwd=None, env=None):
    """Run subprocess streaming merged stdout/stderr line by line to sys.stdout (never swallowed in Colab)."""
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
    finally:
        proc.stdout.close()
    rc = proc.wait()
    if rc != 0:
        if rc < 0 or rc == 137:
            sig = -rc if rc < 0 else 9
            print(f"[ERROR][SUBPROCESS-KILLED] Process killed by signal {sig} (rc={rc}; possible OS OOM killer — check resource_monitor.txt).", flush=True)
        raise subprocess.CalledProcessError(rc, cmd)
    return rc


def _sample_resources(work_dir=WORK_DIR):
    """Sample host RAM (MB), GPU VRAM/util (MB/%), and disk headroom (GB). Best-effort, never raises."""
    ram_used = ram_avail = ram_total = None
    try:
        if os.path.exists("/proc/meminfo"):
            mi = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        mi[parts[0].rstrip(":")] = int(parts[1])
            if "MemTotal" in mi:
                ram_total = round(mi["MemTotal"] / 1024.0, 1)
                avail_kb = mi.get("MemAvailable", mi.get("MemFree", 0))
                ram_avail = round(avail_kb / 1024.0, 1)
                ram_used = round((mi["MemTotal"] - avail_kb) / 1024.0, 1)
    except Exception:
        pass
    vram_used = vram_total = gpu_util = None
    try:
        if shutil.which("nvidia-smi"):
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                stderr=subprocess.DEVNULL, text=True, timeout=3,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            if len(parts) >= 3:
                vram_used, vram_total, gpu_util = float(parts[0]), float(parts[1]), float(parts[2])
    except Exception:
        pass
    disk_avail_gb = None
    try:
        check_path = work_dir if os.path.exists(work_dir) else os.path.dirname(work_dir) or "/"
        if os.path.exists(check_path):
            du = shutil.disk_usage(check_path)
            disk_avail_gb = round(du.free / (1024 ** 3), 2)
    except Exception:
        pass
    return {
        "ram_used_mb": ram_used,
        "ram_avail_mb": ram_avail,
        "ram_total_mb": ram_total,
        "vram_used_mb": vram_used,
        "vram_total_mb": vram_total,
        "gpu_util_pct": gpu_util,
        "disk_avail_gb": disk_avail_gb,
    }


class ResourceMonitor:
    """Background probe writing RAM / VRAM / Disk watermarks every interval_sec to resource_monitor.txt."""

    def __init__(self, log_path=None, interval_sec=5.0, work_dir=WORK_DIR):
        self.log_path = log_path
        self.interval_sec = float(interval_sec)
        self.work_dir = work_dir
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._stage = "init"
        self._thread = None
        self.peak_ram_used_mb = None
        self.peak_vram_used_mb = None
        self.samples = 0

    def set_stage(self, label):
        with self._lock:
            self._stage = str(label)

    def _record_once(self):
        s = _sample_resources(self.work_dir)
        with self._lock:
            stage = self._stage
            if s["ram_used_mb"] is not None:
                self.peak_ram_used_mb = max(self.peak_ram_used_mb or 0.0, s["ram_used_mb"])
            if s["vram_used_mb"] is not None:
                self.peak_vram_used_mb = max(self.peak_vram_used_mb or 0.0, s["vram_used_mb"])
            self.samples += 1
        if self.log_path:
            ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            ram_s = (f"RAM used={s['ram_used_mb']:.0f}MB avail={s['ram_avail_mb']:.0f}MB/{s['ram_total_mb']:.0f}MB"
                     if s["ram_used_mb"] is not None else "RAM=n/a")
            gpu_s = (f"GPU util={s['gpu_util_pct']:.0f}% vram={s['vram_used_mb']:.0f}/{s['vram_total_mb']:.0f}MB"
                     if s["vram_used_mb"] is not None else "GPU=n/a")
            disk_s = f"DISK avail={s['disk_avail_gb']:.2f}GB" if s["disk_avail_gb"] is not None else "DISK=n/a"
            line = f"{ts} | stage={stage} | {ram_s} | {gpu_s} | {disk_s}\n"
            try:
                os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
            except Exception:
                pass
        return s

    def start(self):
        if self._thread is not None:
            return self
        self._stop.clear()
        self._record_once()

        def _loop():
            while not self._stop.wait(self.interval_sec):
                self._record_once()

        self._thread = threading.Thread(target=_loop, name="planb-resource-monitor", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_sec))
            self._thread = None
        self._record_once()

    def summary(self):
        return {
            "peak_ram_used_mb": round(self.peak_ram_used_mb, 1) if self.peak_ram_used_mb is not None else None,
            "peak_vram_used_mb": round(self.peak_vram_used_mb, 1) if self.peak_vram_used_mb is not None else None,
            "samples": self.samples,
            "monitor_log": self.log_path,
        }


def hf_resolved_sha(repo_id, revision="main"):
    """Commit sha a Hugging Face ref resolves to (recorded in the manifest); None when offline."""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(repo_id, revision=revision).sha
    except Exception:
        return None


def _cv2_read_video_compat(
    filename,
    start_pts=0,
    end_pts=None,
    pts_unit="pts",
    output_format="THWC",
    **kwargs,
):
    """
    Drop-in replacement for torchvision.io.read_video (removed in torchvision >= 0.24/0.26).
    Uses OpenCV to decode RGB uint8 frames without downgrading Colab's preinstalled PyTorch/CUDA stack.
    Returns (vframes, aframes, info) matching torchvision.io.read_video.
    """
    import torch

    cap = cv2.VideoCapture(str(filename))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video via OpenCV read_video shim: {filename}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 24.0
    start_val = float(start_pts) if start_pts is not None else 0.0
    end_val = float(end_pts) if end_pts is not None else None

    frames = []
    idx = 0
    while True:
        ret, bgr = cap.read()
        if not ret:
            break
        pos = (idx / fps) if pts_unit == "sec" else float(idx)
        if pos >= start_val and (end_val is None or pos <= end_val):
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        idx += 1
        if end_val is not None and pos > end_val:
            break
    cap.release()

    if frames:
        arr = np.stack(frames, axis=0)
        del frames
        vframes = torch.from_numpy(arr)
    else:
        vframes = torch.empty((0, 0, 0, 3), dtype=torch.uint8)

    fmt = str(output_format or "THWC").upper()
    if fmt == "TCHW":
        vframes = vframes.permute(0, 3, 1, 2)
    elif fmt != "THWC":
        raise ValueError(f"Unsupported output_format: {output_format!r} (expected 'THWC' or 'TCHW')")
    aframes = torch.empty((0, 0), dtype=torch.float32)
    return vframes, aframes, {"video_fps": fps}


def ensure_torchvision_read_video_compat(tv_io_module=None):
    """Install the OpenCV read_video shim if torchvision.io.read_video is missing. Returns True if patched."""
    if tv_io_module is None:
        import torchvision
        import torchvision.io as _tv_io
        tv_io_module = _tv_io
        tv_ver = getattr(torchvision, "__version__", "unknown")
    else:
        tv_ver = "injected"
    if hasattr(tv_io_module, "read_video") and callable(getattr(tv_io_module, "read_video")):
        return False
    setattr(tv_io_module, "read_video", _cv2_read_video_compat)
    print(f"[PROOF][COMPAT] Patched missing torchvision.io.read_video with OpenCV shim (torchvision={tv_ver}).", flush=True)
    return True


def _import_check(module_name):
    """Returns (ok, traceback_text)."""
    try:
        __import__(module_name)
        return True, None
    except Exception:
        return False, traceback.format_exc()


def _spec_exists(module_name):
    """Check if module exists on disk WITHOUT importing it into sys.modules."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _installed_dist_version(dist_name):
    try:
        return importlib.metadata.version(dist_name)
    except Exception:
        return None


def _purge_modules(prefixes):
    for name in list(sys.modules.keys()):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _extra_python_paths():
    paths = []
    for d, pkg in ((MATANYONE2_DIR, "matanyone2"), (MATANYONE1_DIR, "matanyone")):
        if d and os.path.isdir(os.path.join(d, pkg)):
            paths.append(d)
    return paths


def configure_matanyone_paths():
    """Ensure cloned MatAnyone2 / MatAnyone pure-Python repos are importable without hatchling wheel builds."""
    added = []
    for d in reversed(_extra_python_paths()):
        if d not in sys.path:
            sys.path.insert(0, d)
            added.append(d)
    return added


def _subprocess_env_with_repos():
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    extra = _extra_python_paths()
    if extra:
        prev = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join(extra + ([prev] if prev else []))
    return env


def _ensure_git_repo(repo_url, ref, target_dir):
    """Clone (if missing) and checkout an exact pinned commit SHA or tag."""
    if not os.path.isdir(os.path.join(target_dir, ".git")):
        if os.path.exists(target_dir):
            shutil.rmtree(target_dir)
        run_cmd(["git", "clone", repo_url, target_dir])
    else:
        subprocess.run(["git", "-C", target_dir, "fetch", "--all", "--tags"], check=False)
    run_cmd(["git", "-C", target_dir, "checkout", ref])


def _subprocess_import_check(module_name, extra_code=""):
    """Verify import (and optional smoke snippet) in a fresh Python subprocess so sys.modules never lies."""
    code = f"import {module_name}\n{extra_code}"
    res = subprocess.run(
        [sys.executable, "-c", code],
        env=_subprocess_env_with_repos(),
        text=True,
        capture_output=True,
        check=False,
    )
    if res.returncode == 0:
        return True, None
    err = (res.stderr or res.stdout or f"exit_code={res.returncode}").strip()
    return False, err


def verify_omegaconf_interpolation():
    """Check OmegaConf `${...}` interpolation works in a fresh process (catches Colab Python 3.13 antlr4 mismatch)."""
    return _subprocess_import_check(
        "omegaconf",
        "from omegaconf import OmegaConf; c = OmegaConf.create({'a': 256, 'b': '${a}'}); assert c.b == 256",
    )


INSTALL_LOG = {}


def ensure_dependencies(matting_engine="matanyone2"):
    # v4.5: Check installed packages via find_spec (WITHOUT importing them into sys.modules!) and install all
    # missing specs in ONE pip invocation. This fixes the Colab Python 3.13 crash where importing preinstalled
    # omegaconf 2.4.0 before `pip install hydra-core` downgraded omegaconf to 2.3.0 on disk while leaving 2.4.0
    # in memory (ModuleNotFoundError: No module named 'omegaconf.vendor.antlr4.LL1Analyzer').
    missing_specs = []
    for mod, spec in PINNED_PIP_PKGS:
        if not _spec_exists(mod):
            missing_specs.append(spec)
    oc_ver = _installed_dist_version("omegaconf")
    if oc_ver and oc_ver.startswith("2.4") and any("hydra-core" in s for s in missing_specs):
        # Keep omegaconf & hydra-core aligned in a single pip resolution pass
        oc_spec = next(spec for mod, spec in PINNED_PIP_PKGS if mod == "omegaconf")
        if oc_spec not in missing_specs:
            missing_specs.append(oc_spec)
    if missing_specs:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", *missing_specs])
        _purge_modules(["omegaconf", "hydra", "antlr4"])

    # Verify OmegaConf interpolation in a clean subprocess; auto-repair if Colab's wheel is broken.
    oc_ok, oc_err = verify_omegaconf_interpolation()
    if not oc_ok:
        print(f"[WARN][DEPS] OmegaConf interpolation check failed ({oc_err}); reinstalling omegaconf + antlr4...", flush=True)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--force-reinstall",
                 "omegaconf>=2.3.0,<2.4.0", "antlr4-python3-runtime==4.9.3"])
        _purge_modules(["omegaconf", "hydra", "antlr4"])
        oc_ok, oc_err = verify_omegaconf_interpolation()
    INSTALL_LOG["omegaconf_interpolation"] = {"import_ok": oc_ok, "traceback": oc_err}
    print(f"[PROOF][DEPS] omegaconf interpolation: {'OK' if oc_ok else 'FAILED'}", flush=True)
    if not oc_ok:
        raise RuntimeError(f"OmegaConf interpolation broken even after reinstall:\n{oc_err}")

    # MatAnyone2 / MatAnyone are 100% pure Python. Clone pinned commits directly into MATANYONE2_DIR /
    # MATANYONE1_DIR and add to sys.path / PYTHONPATH, avoiding hatchling/pip --no-deps failures on Python 3.13.
    ensure_torchvision_read_video_compat()
    repos = [("matanyone", "matanyone1", MATANYONE1_DIR)]
    if matting_engine == "matanyone2":
        repos.insert(0, ("matanyone2", "matanyone2", MATANYONE2_DIR))
    for mod, key, target_dir in repos:
        clone_err = None
        pinned_ref = PINNED_DEPS[key + "_ref"]
        cur_sha = get_git_head_sha(target_dir) if os.path.isdir(os.path.join(target_dir, ".git")) else None
        if not os.path.isdir(os.path.join(target_dir, mod)) or not (cur_sha and cur_sha.startswith(pinned_ref)):
            try:
                _ensure_git_repo(PINNED_DEPS[key + "_repo"], pinned_ref, target_dir)
            except Exception:
                clone_err = traceback.format_exc()
        configure_matanyone_paths()
        ok, import_err = _subprocess_import_check(mod)
        if not ok and clone_err is None:
            # Last-resort fallback to pip --no-deps if git tree layout ever differed
            try:
                run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                         f"git+{PINNED_DEPS[key + '_repo']}@{PINNED_DEPS[key + '_ref']}"])
                ok, import_err = _subprocess_import_check(mod)
            except Exception:
                clone_err = traceback.format_exc()
        combined_err = "\n\n".join(x for x in (clone_err, import_err) if x) or None
        INSTALL_LOG[mod] = {
            "import_ok": ok,
            "repo_dir": target_dir if os.path.isdir(os.path.join(target_dir, mod)) else None,
            "git_sha": get_git_head_sha(target_dir) if os.path.isdir(target_dir) else None,
            "clone_error": clone_err,
            "import_error": import_err,
            "traceback": combined_err,
        }
        print(f"[PROOF][DEPS] import {mod}: {'OK' if ok else 'FAILED'} (dir={INSTALL_LOG[mod]['repo_dir']})", flush=True)
        if not ok:
            print(combined_err, flush=True)

    if not os.path.exists(VDA_DIR):
        run_cmd(["git", "clone", "--depth", "1", "--branch", PINNED_DEPS["vda_ref"], PINNED_DEPS["vda_repo"], VDA_DIR])
    else:
        subprocess.run(["git", "-C", VDA_DIR, "fetch", "--tags", "--depth", "1", "origin", PINNED_DEPS["vda_ref"]], check=False)
        subprocess.run(["git", "-C", VDA_DIR, "checkout", PINNED_DEPS["vda_ref"]], check=False)
    vda_ckpt_dir = os.path.join(VDA_DIR, "checkpoints")
    os.makedirs(vda_ckpt_dir, exist_ok=True)
    vda_ckpt = os.path.join(vda_ckpt_dir, "video_depth_anything_vits.pth")
    if not os.path.exists(vda_ckpt):
        url = f"https://huggingface.co/{PINNED_DEPS['vda_hf']}/resolve/{PINNED_DEPS['vda_hf_rev']}/video_depth_anything_vits.pth"
        print("[INFO] Downloading Video-Depth-Anything-Small weights...", flush=True)
        urllib.request.urlretrieve(url, vda_ckpt)


# =========================================================================================================
# Source preflight
# =========================================================================================================
def _parse_rate(rate_str):
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    try:
        return float(Fraction(rate_str))
    except Exception:
        try:
            return float(rate_str)
        except Exception:
            return None


def probe_video(path, count_frames=True):
    """ffprobe facts of a clip: width, height, fps, frames (counted packets), duration, audio, rotation."""
    entries = "format=duration:stream=index,codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,sample_rate,channels:stream_tags=rotate:stream_side_data=rotation"
    cmd = ["ffprobe", "-v", "error"]
    if count_frames:
        cmd += ["-count_packets"]
        entries = entries.replace("stream=index", "stream=index,nb_read_packets")
    cmd += ["-show_entries", entries, "-of", "json", path]
    probe = json.loads(subprocess.check_output(cmd).decode())
    streams = probe.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    rotation = 0
    if v:
        rotation = int(float((v.get("tags") or {}).get("rotate", 0) or 0))
        for sd in v.get("side_data_list", []) or []:
            if "rotation" in sd:
                rotation = int(float(sd["rotation"]))
    fps = (_parse_rate(v.get("avg_frame_rate")) or _parse_rate(v.get("r_frame_rate"))) if v else None
    return {
        "has_video": v is not None,
        "codec": v.get("codec_name") if v else None,
        "width": v.get("width") if v else None,
        "height": v.get("height") if v else None,
        "pix_fmt": v.get("pix_fmt") if v else None,
        "fps": round(fps, 4) if fps else None,
        "r_fps": _parse_rate(v.get("r_frame_rate")) if v else None,
        "frames": int(v["nb_read_packets"]) if v and v.get("nb_read_packets") not in (None, "N/A") else None,
        "duration_sec": float(probe.get("format", {}).get("duration")) if probe.get("format", {}).get("duration") else None,
        "has_audio": a is not None,
        "audio_sample_rate": int(a["sample_rate"]) if a and a.get("sample_rate") else None,
        "audio_channels": int(a["channels"]) if a and a.get("channels") else None,
        "rotation": rotation,
    }


def decode_check(path, n_frames):
    """Decodes the first and the last frame. Returns (ok, message)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return False, "cannot open"
    ok0, f0 = cap.read()
    if not ok0 or f0 is None:
        cap.release()
        return False, "first frame unreadable"
    if n_frames and n_frames > 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, n_frames - 1)
        ok1, f1 = cap.read()
        if not ok1 or f1 is None:
            cap.release()
            return False, "last frame unreadable"
    cap.release()
    return True, "ok"


def check_source_against_config(probe, cfg):
    """Pure (unit-tested). Returns (errors, warnings) for the real clip vs planb_config.json target specs."""
    errors, warnings = [], []
    if not probe.get("has_video"):
        errors.append("no_video_stream")
        return errors, warnings
    if not probe.get("frames"):
        errors.append("frame_count_unreadable")
    if not probe.get("fps"):
        errors.append("fps_unreadable")
    if probe.get("r_fps") and probe.get("fps") and abs(probe["r_fps"] - probe["fps"]) > 0.05:
        warnings.append(f"variable_frame_rate:avg={probe['fps']}_r={probe['r_fps']}")
    if probe.get("rotation"):
        warnings.append(f"rotation_metadata:{probe['rotation']}")
    w, h = probe.get("width"), probe.get("height")
    if w and h and w > h * 0.9:
        errors.append(f"not_portrait:{w}x{h}")
    exp_dur = cfg.get("expected_duration_sec")
    if exp_dur is not None and probe.get("frames") and probe.get("fps"):
        real = probe["frames"] / probe["fps"]
        if abs(real - float(exp_dur)) > 0.25:
            errors.append(f"config_duration_conflict:config={exp_dur}s_source={real:.2f}s")
    exp_fps = cfg.get("expected_fps")
    if exp_fps is not None and probe.get("fps") and abs(float(exp_fps) - probe["fps"]) > 0.05:
        errors.append(f"config_fps_conflict:config={exp_fps}_source={probe['fps']}")
    if not probe.get("has_audio"):
        warnings.append("no_source_audio(BGM-only or silent mix)")
    return errors, warnings


# =========================================================================================================
# Episode discovery / config
# =========================================================================================================
def discover_episode_dir(base_dir, ep):
    exact = os.path.join(base_dir, ep)
    if os.path.isdir(exact):
        return exact
    for m in sorted(glob.glob(os.path.join(base_dir, f"{ep}-*"))):
        if os.path.isdir(m):
            return m
    raise FileNotFoundError(f"No folder found for episode '{ep}' under '{base_dir}'")


def _revision_sort_key(filename):
    """Sort approved raw clip candidates: highest -R<N> first, then unversioned 初版成片.mp4."""
    m = re.search(r"-R(\d+)\.mp4$", filename, re.IGNORECASE)
    if m:
        return (1, int(m.group(1)), filename)
    return (0, 0, filename)


def resolve_source_video(ep, fdir, cfg=None, cli_source_override=None):
    """
    P0-3: Deterministically resolve the approved raw source video.
    Priority: CLI --source-video > planb_config.json `source_video` > `source_revision` (e.g. "R5")
              > highest `{ep}-初版成片-R*.mp4` > `{ep}-初版成片.mp4`.
    Returns (abs_path, selection_reason, all_candidates_basenames).
    """
    raw_pattern = re.compile(rf"^{re.escape(ep)}-初版成片(?:-R\d+)?\.mp4$", re.IGNORECASE)
    candidates = sorted([fn for fn in os.listdir(fdir) if raw_pattern.match(fn)], key=_revision_sort_key, reverse=True)

    if cli_source_override:
        p = cli_source_override if os.path.isabs(cli_source_override) else os.path.join(fdir, cli_source_override)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{ep}] CLI --source-video not found: {p}")
        return p, "cli_override", candidates

    if cfg and cfg.get("source_video"):
        sv = cfg["source_video"]
        p = sv if os.path.isabs(sv) else os.path.join(fdir, sv)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{ep}] planb_config.json source_video not found: {p} (available raw clips: {candidates})")
        return p, "planb_config.json", candidates

    if cfg and cfg.get("source_revision"):
        rev = str(cfg["source_revision"]).upper().lstrip("-")
        fn = f"{ep}-初版成片.mp4" if rev in ("R0", "BASE", "") else f"{ep}-初版成片-{rev}.mp4"
        p = os.path.join(fdir, fn)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{ep}] planb_config.json source_revision={rev} not found: {fn} (available: {candidates})")
        return p, f"planb_config.json:{rev}", candidates

    if candidates:
        chosen = os.path.join(fdir, candidates[0])
        reason = "auto_highest_revision" if re.search(r"-R\d+\.mp4$", candidates[0], re.IGNORECASE) else "auto_default_raw"
        return chosen, reason, candidates

    raise FileNotFoundError(f"[{ep}] No approved raw clip found matching '{ep}-初版成片[-R*].mp4' in '{fdir}'.")


def _doc_tech_hint(fdir):
    """Reads production notes ONLY to warn about conflicts among active v4.6.0 techs (A/F1/F2)."""
    for doc_p in sorted(glob.glob(os.path.join(fdir, "*.md")) + glob.glob(os.path.join(fdir, "*.txt"))):
        try:
            with open(doc_p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
        except Exception:
            continue
        for pat, tech in ((r"手法\s*F2|四角取景框", "F2"), (r"手法\s*F1|手法\s*F\b|手机圆角框", "F1"),
                          (r"手法\s*A\b|上下纯黑", "A")):
            if re.search(pat, txt):
                return tech, os.path.basename(doc_p)
    return None, None


def resolve_episode_spec(ep, fdir, cli_source_override=None):
    """
    Episode spec from planb_config.json > built-in presets. Production notes (.md/.txt) are NOT parsed for
    parameters any more (they caused e.g. 10 s clips to be checked as 20 s); a differing tech in the notes is only
    reported as a warning. expected_duration_sec / expected_fps default to the real clip at preflight.
    """
    cfg_path = os.path.join(fdir, "planb_config.json")
    cfg = {}
    config_source = "preset_or_default"
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        config_source = "planb_config.json"

    preset_tech, preset_z, preset_cover_t, _ = KNOWN_PRESETS.get(ep, ("A", 0.50, 8.2, 10.0))
    tech = str(cfg.get("tech") or preset_tech).upper()
    if tech not in VALID_TECHS:
        raise ValueError(f"[{ep}] Unknown tech '{tech}' (valid: {VALID_TECHS})")
    warnings = []
    doc_tech, doc_name = _doc_tech_hint(fdir)
    if doc_tech and doc_tech != tech:
        warnings.append(f"notes_tech_conflict:{doc_name}_says_{doc_tech}_render_uses_{tech}")

    pop_t = float(cfg["pop_t"]) if cfg.get("pop_t") is not None else None
    trigger = "manual" if pop_t is not None else str(cfg.get("pop_trigger", DEFAULT_POP_TRIGGER))
    if trigger not in POP_TRIGGERS + ("manual",):
        raise ValueError(f"[{ep}] Unknown pop_trigger '{trigger}' (valid: {POP_TRIGGERS} or pop_t)")

    source_video, source_reason, source_candidates = resolve_source_video(ep, fdir, cfg=cfg, cli_source_override=cli_source_override)
    if len(source_candidates) > 1 and source_reason.startswith("auto"):
        warnings.append(f"multiple_revisions_auto_selected:{os.path.basename(source_video)}(set source_revision)")

    return {
        "episode": ep,
        "folder": fdir,
        "config": cfg,
        "config_source": config_source,
        "tech": tech,
        "manual_z": float(cfg["z_thresh"]) if cfg.get("z_thresh") is not None else None,
        "default_z": DEFAULT_Z_BY_TECH.get(tech, preset_z),
        "cover_t": float(cfg["cover_t"]) if cfg.get("cover_t") is not None else (preset_cover_t if ep in KNOWN_PRESETS else None),
        "cover_window": cfg.get("cover_window"),
        "expected_duration_sec": float(cfg["expected_duration_sec"]) if cfg.get("expected_duration_sec") is not None else None,
        "expected_fps": float(cfg["expected_fps"]) if cfg.get("expected_fps") is not None else None,
        "source_video": source_video,
        "source_reason": source_reason,
        "source_candidates": source_candidates,
        "pop_t": pop_t,
        "pop_end_t": float(cfg["pop_end_t"]) if cfg.get("pop_end_t") is not None else None,
        "pop_trigger": trigger,
        "pop_allow_retreat": bool(cfg.get("pop_allow_retreat", False)),
        "pop_ramp_sec": float(cfg.get("pop_ramp_sec", POP_RAMP_SEC)),
        "sr_strength": float(cfg.get("sr_strength", DEFAULT_SR_STRENGTH)),
        "composite_linear": bool(cfg.get("composite_linear", False)),
        "qc_min_pop_px": int(cfg.get("qc_min_pop_px", QC_MIN_POP_PEAK_PX)),
        "qc_min_pop_frame_px": int(cfg.get("qc_min_pop_frame_px", QC_POP_FRAME_PX)),
        "qc_min_pop_sec": float(cfg.get("qc_min_pop_sec", QC_MIN_POP_SEC)),
        "loudnorm_enabled": bool(cfg.get("loudnorm_enabled", True)),
        "target_lufs": float(cfg.get("target_lufs", TARGET_LUFS)),
        "warnings": warnings,
    }


# =========================================================================================================
# Matte: alignment, integrity, refinement, stabilisation, decontamination
# =========================================================================================================
def align_alpha_frame(alpha_gray, target_w=TARGET_W, target_h=TARGET_H):
    """Align a (possibly macroblock-padded, e.g. 1088x1920) matte back to target size. Returns (aligned, resized)."""
    if alpha_gray.ndim == 3:
        alpha_gray = cv2.cvtColor(alpha_gray, cv2.COLOR_BGR2GRAY)
    h, w = alpha_gray.shape[:2]
    if (h, w) == (target_h, target_w):
        return alpha_gray, False
    src_ar = w / float(h)
    tgt_ar = target_w / float(target_h)
    if abs(src_ar - tgt_ar) / tgt_ar > 0.05:
        raise ValueError(f"Matte resolution {w}x{h} has incompatible aspect ratio vs target {target_w}x{target_h}!")
    return cv2.resize(alpha_gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR), True


class MatteCache:
    """All alpha frames of one episode as uint8 (N, H, W), validated once and shared by every stage."""

    def __init__(self, frames_u8, kind, info=None):
        self.frames = frames_u8
        self.kind = kind
        self.info = dict(info or {})
        self.info.update({"alpha_source": kind, "matte_frame_count": int(len(frames_u8)),
                          "target_resolution": f"{TARGET_W}x{TARGET_H}"})

    def __len__(self):
        return len(self.frames)

    def frame_u8(self, i):
        return self.frames[i]

    def alpha(self, i):
        return self.frames[i].astype(np.float32) / 255.0

    def __iter__(self):
        for i in range(len(self.frames)):
            yield self.alpha(i)


class DiskMatteSource:
    """
    v4.5 O(1)-RAM lossless matte source backed by per-frame PNGs on disk (00000.png .. N-1.png).
    Never holds the full (N, 1920, 1080) clip in host RAM; decodes 1 frame on demand.
    """

    def __init__(self, png_paths, kind="disk_png_sequence", info=None):
        self.paths = list(png_paths)
        self.kind = kind
        self.info = dict(info or {})
        self.info.update({"alpha_source": kind, "matte_frame_count": len(self.paths),
                          "target_resolution": f"{TARGET_W}x{TARGET_H}"})

    def __len__(self):
        return len(self.paths)

    def frame_u8(self, i):
        g = cv2.imread(self.paths[i], cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"PNG matte frame {i} is not decodable: {self.paths[i]}")
        aligned, _ = align_alpha_frame(g)
        return aligned

    def alpha(self, i):
        return self.frame_u8(i).astype(np.float32) / 255.0

    def __iter__(self):
        for i in range(len(self.paths)):
            yield self.alpha(i)


def validate_png_matte_dir(pha_dir, n_frames, verify_decode=True):
    """
    v4.5 strict O(1)-RAM PNG matte validator: checks exact 0..N-1 numbering and (when verify_decode=True)
    decodes each PNG one at a time without accumulating frames in RAM. Returns DiskMatteSource.
    """
    items = {}
    for p in glob.glob(os.path.join(pha_dir, "*.png")):
        stem = os.path.splitext(os.path.basename(p))[0]
        if not re.fullmatch(r"\d+", stem):
            raise ValueError(f"Unexpected matte file name: {os.path.basename(p)}")
        items[int(stem)] = p
    if sorted(items) != list(range(n_frames)):
        missing = sorted(set(range(n_frames)) - set(items))[:10]
        extra = sorted(set(items) - set(range(n_frames)))[:10]
        raise ValueError(f"PNG matte numbering broken in {pha_dir}: missing={missing} extra={extra} (need 0..{n_frames - 1})")
    ordered = [items[i] for i in range(n_frames)]
    raw_res = None
    resized = False
    if verify_decode:
        for i, p in enumerate(ordered):
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise ValueError(f"PNG matte frame {i} is not decodable: {p}")
            raw_res = raw_res or f"{g.shape[1]}x{g.shape[0]}"
            _, r = align_alpha_frame(g)
            resized |= r
    return DiskMatteSource(
        ordered,
        kind="disk_png_sequence",
        info={"raw_resolution": raw_res or f"{TARGET_W}x{TARGET_H}",
              "aligned_via_resize": resized, "pha_dir": pha_dir},
    )


def load_png_matte(pha_dir, n_frames):
    """Strict PNG matte loader (in-memory MatteCache, kept for API compatibility): frames 0..N-1."""
    src = validate_png_matte_dir(pha_dir, n_frames, verify_decode=False)
    frames = np.empty((n_frames, TARGET_H, TARGET_W), dtype=np.uint8)
    resized = False
    raw_res = None
    for i, p in enumerate(src.paths):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"PNG matte frame {i} is not decodable: {p}")
        raw_res = raw_res or f"{g.shape[1]}x{g.shape[0]}"
        frames[i], r = align_alpha_frame(g)
        resized |= r
    return MatteCache(frames, "png_sequence", {"raw_resolution": raw_res, "aligned_via_resize": resized})


def load_mp4_matte(pha_path, n_frames):
    """Lossy MP4 fallback (loud). Requires exactly N decodable frames."""
    print(f"[WARN][MATTE] Using LOSSY MP4 matte fallback: {pha_path}", flush=True)
    cap = cv2.VideoCapture(pha_path)
    frames = np.empty((n_frames, TARGET_H, TARGET_W), dtype=np.uint8)
    raw_res, resized, i = None, False, 0
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if i >= n_frames:
            i += 1
            break
        raw_res = raw_res or f"{fr.shape[1]}x{fr.shape[0]}"
        frames[i], r = align_alpha_frame(fr)
        resized |= r
        i += 1
    cap.release()
    if i != n_frames:
        raise ValueError(f"MP4 matte frame count mismatch: got {i}{'+' if i > n_frames else ''}, need {n_frames}")
    return MatteCache(frames, "mp4_fallback", {"raw_resolution": raw_res, "aligned_via_resize": resized})


def fill_small_holes(alpha_f, max_hole_frac=0.002):
    """Fills small enclosed holes inside the subject (not gaps touching the outside, e.g. between legs)."""
    body = (alpha_f > 0.5).astype(np.uint8)
    area = int(body.sum())
    if area == 0:
        return alpha_f
    inv = (1 - body).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n <= 2:
        return alpha_f
    h, w = body.shape
    max_px = max(30, int(area * max_hole_frac))
    x, y, bw, bh, a = (stats[:, k] for k in range(5))
    small = (a <= max_px) & (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
    small[0] = False
    if not small.any():
        return alpha_f
    holes = small[labels]
    out = alpha_f.copy()
    out[holes] = np.maximum(out[holes], 1.0)
    return out


KEEP_HISTORY_FRAMES = 8


def refine_alpha(alpha_f, prev_keep=None):
    """
    Gentle matte refinement. alpha_f float32 [0,1]. prev_keep: uint8 "frames left" map from the previous frame.
    Returns (alpha_refined, keep_map_u8).
      - Main body + components >= 8% of it are kept and refreshed to KEEP_HISTORY_FRAMES.
      - A smaller component touching last frame's kept area survives on history only, decaying by 1 per frame,
        so a paw/tail tip never blinks out but a stray fragment cannot persist forever.
      - Feathered keep mask; solid interior core; soft silhouette edge (fur / whiskers) untouched; small holes filled.
    """
    alpha_f = alpha_f.astype(np.float32)
    bin_mask = (alpha_f > 0.20).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    life = np.zeros(num_labels, dtype=np.int16)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_keep = max(400, int(int(areas.max()) * 0.08))
        life[1:][areas >= min_keep] = KEEP_HISTORY_FRAMES
        if prev_keep is not None and np.any(prev_keep):
            prev_d = cv2.dilate(prev_keep, _ELLIPSE[31])
            prev_life = np.zeros(num_labels, dtype=np.int16)
            np.maximum.at(prev_life, labels.ravel(), prev_d.ravel().astype(np.int16))
            hist = (life == 0) & (prev_life > 0) & (stats[:, cv2.CC_STAT_AREA] >= 40)
            hist[0] = False
            life[hist] = prev_life[hist] - 1
    keep_map = life[labels].clip(0, 255).astype(np.uint8)
    keep = (keep_map > 0).astype(np.uint8)
    keep_soft = cv2.GaussianBlur(cv2.dilate(keep, _ELLIPSE[21]).astype(np.float32), (0, 0), 4.0)
    a = alpha_f * np.clip(keep_soft, 0.0, 1.0)
    a = fill_small_holes(a)
    core = cv2.erode((a > 0.85).astype(np.uint8), _ELLIPSE[7])
    core_soft = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 1.5)
    a = np.maximum(a, core_soft * (a > 0.5))
    a[a < 0.02] = 0.0
    return np.clip(a, 0.0, 1.0).astype(np.float32), keep_map


def clean_cat_alpha(alpha_u8):
    """Backward-compatible wrapper (single frame, no temporal history)."""
    if alpha_u8.ndim == 3:
        alpha_u8 = cv2.cvtColor(alpha_u8, cv2.COLOR_BGR2GRAY)
    return refine_alpha(alpha_u8.astype(np.float32) / 255.0)[0]


def motion_signature(frame_bgr):
    """Small blurred colour image used for the static-pixel test (colour-aware, not grey-only)."""
    return cv2.GaussianBlur(frame_bgr, (5, 5), 0).astype(np.int16)


def stabilize_alpha(alpha, prev_alpha, sig, prev_sig, static_delta=6.0, max_jump=0.20, weight_prev=0.45):
    """Causal EMA on pixels whose COLOUR did not change (a cat and a background of equal brightness still count as
    motion), removing residual matte shimmer without motion trails. sig = motion_signature(frame) (H,W,3) or grey."""
    if prev_alpha is None or prev_sig is None:
        return alpha
    d = np.abs(sig.astype(np.int16) - prev_sig.astype(np.int16))
    if d.ndim == 3:
        d = d.max(axis=2)
    static = (d < static_delta) & (np.abs(alpha - prev_alpha) < max_jump)
    out = alpha.copy()
    out[static] = alpha[static] * (1.0 - weight_prev) + prev_alpha[static] * weight_prev
    return out


def _blur_fusion_step(image, F, B, alpha, r):
    a3 = alpha[:, :, None]
    blurred_alpha = cv2.blur(alpha, (r, r))[:, :, None]
    blurred_F = cv2.blur(F * a3, (r, r)) / (blurred_alpha + 1e-5)
    blurred_B = cv2.blur(B * (1.0 - a3), (r, r)) / ((1.0 - blurred_alpha) + 1e-5)
    F = blurred_F + a3 * (image - a3 * blurred_F - (1.0 - a3) * blurred_B)
    return np.clip(F, 0.0, 1.0), blurred_B


def estimate_foreground(image_bgr_u8, alpha):
    """Forte & Pitie (2021) approximate fast foreground colour estimation (two-pass blur fusion). Float 0..255."""
    img = image_bgr_u8.astype(np.float32) / 255.0
    a = alpha.astype(np.float32)
    F, B = _blur_fusion_step(img, img, img, a, 90)
    F, _ = _blur_fusion_step(img, F, B, a, 6)
    return F * 255.0


# =========================================================================================================
# Virtual frames as ONE RGBA overlay layer (drawing == compositing)
# =========================================================================================================
def _fill_rounded_rect(m, xa, ya, xb, yb, rad, color=255, line_type=cv2.LINE_8):
    cv2.rectangle(m, (xa + rad, ya), (xb - rad, yb), color, -1)
    cv2.rectangle(m, (xa, ya + rad), (xb, yb - rad), color, -1)
    for cx, cy in [(xa + rad, ya + rad), (xb - rad, ya + rad), (xa + rad, yb - rad), (xb - rad, yb - rad)]:
        cv2.circle(m, (cx, cy), rad, color, -1, lineType=line_type)


def _aa_rounded_mask(xa, ya, xb, yb, rad, ss=4):
    """Anti-aliased rounded-rectangle coverage (supersampled), float32 0..1."""
    m = np.zeros((TARGET_H * ss, TARGET_W * ss), dtype=np.uint8)
    _fill_rounded_rect(m, xa * ss, ya * ss, xb * ss + ss - 1, yb * ss + ss - 1, rad * ss)
    return cv2.resize(m, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


# Window (open area) rectangles for active v4.6.0 techs (A, F1, F2).
F1_SCREEN = (92, 152, 988, 1768, 72)
F2_WINDOW = (118, 210, 962, 1710)


def build_static_overlay(tech, window_rgba=None):
    """
    Returns dict {O: float32 HxWx3 colour, Fa: float32 HxW opacity, dynamic: False}.
    v4.6.0 supports only A (black letterbox bars), F1 (rounded phone bezel), and F2 (4-corner viewfinder).
    """
    H, W = TARGET_H, TARGET_W
    O = np.zeros((H, W, 3), dtype=np.float32)
    Fa = np.zeros((H, W), dtype=np.float32)
    if tech == "A":
        Fa[:419, :] = 1.0
        Fa[1501:, :] = 1.0
    elif tech == "F1":
        x1, y1, x2, y2, r = F1_SCREEN
        screen = _aa_rounded_mask(x1, y1, x2, y2, r)
        outer = _aa_rounded_mask(x1 - 14, y1 - 14, x2 + 14, y2 + 14, r + 10)
        base = np.array([34, 32, 30], dtype=np.float32)
        ring = np.array([14, 14, 15], dtype=np.float32)
        O[:] = base * (1 - outer[:, :, None]) + ring * outer[:, :, None]
        Fa = 1.0 - screen
    elif tech == "F2":
        x1, y1, x2, y2 = F2_WINDOW
        dim = np.full((H, W), 0.15, dtype=np.float32)
        dim[y1:y2, x1:x2] = 0.0
        br = np.zeros((H, W), dtype=np.uint8)
        L, t = 72, 4
        for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(br, (cx, cy), (cx + dx * L, cy), 255, t, cv2.LINE_AA)
            cv2.line(br, (cx, cy), (cx, cy + dy * L), 255, t, cv2.LINE_AA)
        ab = br.astype(np.float32) / 255.0
        Fa = ab + dim * (1.0 - ab)
        O = (255.0 * ab / np.maximum(Fa, 1e-6))[:, :, None].repeat(3, axis=2)
    else:
        raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")
    return {"O": O, "Fa": Fa, "dynamic": False}


def overlay_for_frame(tech, frame_bgr, overlay):
    """Returns (O, Fa) for this frame."""
    return overlay["O"], overlay["Fa"]


def make_phone_bezel_overlay(frame_bgr, bg_bgr=(34, 32, 30)):
    ov = build_static_overlay("F1")
    fa = ov["Fa"][:, :, None]
    return np.clip(frame_bgr.astype(np.float32) * (1 - fa) + ov["O"] * fa + 0.5, 0, 255).astype(np.uint8)


def make_viewfinder_overlay(frame_bgr):
    ov = build_static_overlay("F2")
    fa = ov["Fa"][:, :, None]
    return np.clip(frame_bgr.astype(np.float32) * (1 - fa) + ov["O"] * fa + 0.5, 0, 255).astype(np.uint8)


def get_frame_border_mask(tech, window_rgba=None):
    """Boolean mask of the virtual frame / border pixels (pop-out is measured only here)."""
    mask = np.zeros((TARGET_H, TARGET_W), dtype=bool)
    if tech == "A":
        mask[:419, :] = True
        mask[1501:, :] = True
        return mask
    if tech == "F1":
        x1, y1, x2, y2, r = F1_SCREEN
        inner = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
        _fill_rounded_rect(inner, x1, y1, x2, y2, r)
        return inner == 0
    if tech == "F2":
        x1, y1, x2, y2 = F2_WINDOW
        mask[:, :] = True
        mask[y1:y2, x1:x2] = False
        return mask
    raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")


_SRGB_LUT = None


def _to_linear(x):
    x = np.clip(x / 255.0, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055) * 255.0


def composite_depth_3d(frame_bgr, alpha_f32, depth_f32, tech, z_thresh, window_rgba=None, border_mask=None, obj_pop_weight=None,
                       decontaminate=True, overlay=None, linear=False, return_overlap_px=False):
    """
    Layer model:  scene  <  frame overlay (colour O, opacity Fa)  <  popped subject (decontaminated colour, eff_a).
        out = scene                                              where Fa == 0  (inside the open window: untouched)
        out = fg*eff_a + (1-eff_a) * (scene*(1-Fa) + O'*Fa)      where Fa  > 0
    O' is the overlay colour with the contact shadow cast on it (shadow never darkens the scene).
    A edges stay sharp, F2 brackets / F1 AA corners preserved.
    eff_a = alpha * obj_pop_weight (object-level gate) or alpha * per-pixel depth gate (legacy path).
    Returns (out_bgr, border_overlap_ratio, eff_a[, overlap_px]).
    """
    assert frame_bgr.shape == (TARGET_H, TARGET_W, 3), f"Unexpected frame shape: {frame_bgr.shape}"
    if tech not in VALID_TECHS:
        raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")
    if alpha_f32.shape != (TARGET_H, TARGET_W):
        alpha_f32 = cv2.resize(alpha_f32.astype(np.float32), (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    if overlay is None:
        overlay = build_static_overlay(tech)
    O, Fa = overlay_for_frame(tech, frame_bgr, overlay)

    if obj_pop_weight is not None:
        eff_a = np.clip(alpha_f32 * float(obj_pop_weight), 0.0, 1.0).astype(np.float32)
    else:
        depth_1080 = cv2.resize(depth_f32, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        eff_a = np.clip(alpha_f32 * np.clip((depth_1080 - (z_thresh - 0.04)) / 0.08, 0.0, 1.0), 0.0, 1.0).astype(np.float32)

    if border_mask is None:
        border_mask = get_frame_border_mask(tech)
    overlap_px = int(np.sum((eff_a > 0.5) & border_mask))
    border_px = int(border_mask.sum())
    border_overlap_ratio = overlap_px / float(border_px) if border_px else 0.0

    region = Fa > 1e-3
    scene = frame_bgr.astype(np.float32)
    # Continuous, depth-responsive contact shadow cast on the frame colour only.
    # (Skip shadow blur on pure-black Tech A bars where O == 0 -> O * factor == 0 identically.)
    pop_drive = min(1.0, border_overlap_ratio * 5.0)
    if tech != "A" and np.any(eff_a > 0.002):
        M = np.float32([[1, 0, 6 + 10 * pop_drive], [0, 1, 8 + 14 * pop_drive]])
        sigma = 9.0 + 5.0 * pop_drive
        sh = cv2.GaussianBlur(cv2.warpAffine(eff_a, M, (TARGET_W, TARGET_H)), (0, 0), sigma)
        O = O * (1.0 - np.clip(sh * 0.34, 0.0, 0.45))[:, :, None]

    fg = scene
    hit = (eff_a > 0.002) & region
    if decontaminate and np.any(hit):
        fg = scene.copy()
        ys, xs = np.where(hit)
        pad = 120
        y0, y1 = max(0, ys.min() - pad), min(TARGET_H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(TARGET_W, xs.max() + pad + 1)
        fg[y0:y1, x0:x1] = estimate_foreground(frame_bgr[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1])

    fa3, ea3 = Fa[:, :, None], eff_a[:, :, None]
    if linear:
        s_l, o_l, f_l = _to_linear(scene), _to_linear(O), _to_linear(fg)
        mixed = _to_srgb(f_l * ea3 + (1.0 - ea3) * (s_l * (1.0 - fa3) + o_l * fa3))
    else:
        mixed = fg * ea3 + (1.0 - ea3) * (scene * (1.0 - fa3) + O * fa3)
    out = np.where(region[:, :, None], mixed, scene)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if return_overlap_px:
        return out, border_overlap_ratio, eff_a, overlap_px
    return out, border_overlap_ratio, eff_a


# =========================================================================================================
# Cover (3:4) selection
# =========================================================================================================
def build_cover_windows(dur_sec, cover_t=None, custom_window=None):
    """Three cover sampling windows honouring custom_window, cover_t and the real duration (10 s and 20 s clips)."""
    safe_end = max(1.0, dur_sec - 0.3)
    if custom_window and len(custom_window) == 2:
        t0 = max(0.2, min(float(custom_window[0]), safe_end - 0.6))
        t1 = min(safe_end, max(float(custom_window[1]), t0 + 0.6))
    elif cover_t is not None and 0.5 < float(cover_t) < safe_end:
        half_span = 2.5 if dur_sec >= 15.0 else 1.4
        t0 = max(0.5, float(cover_t) - half_span)
        t1 = min(safe_end, float(cover_t) + half_span)
        if t1 - t0 < 0.9:
            t0 = max(0.2, safe_end - 1.5)
            t1 = safe_end
    else:
        t0 = max(0.5, dur_sec * 0.68)
        t1 = min(safe_end, dur_sec * 0.95)
    step = (t1 - t0) / 3.0
    return [(round(t0 + k * step, 3), round(t0 + (k + 1) * step, 3)) for k in range(3)]


COVER_H = 1440
COVER_OFFSETS = list(range(0, TARGET_H - COVER_H + 1, 40))


def score_cover_crops(comp_bgr, alpha_f, eff_a, border_mask, tech, s=4):
    """
    Picks the best 3:4 crop (1080x1440) of one composited frame and scores what remains VISIBLE after the crop:
      visible pop-out (popped subject over the frame inside the crop), eye-region sharpness (upper subject area),
      ear integrity (subject truncated by the crop's top edge). Ears crossing the virtual frame are fine; only the
      final crop cutting them is penalised. Returns (score, crop_y, metrics).
    """
    hs, ws = TARGET_H // s, TARGET_W // s
    gray = cv2.cvtColor(cv2.resize(comp_bgr, (ws, hs), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    a = cv2.resize(alpha_f.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA) if alpha_f is not None else None
    pop = None
    if eff_a is not None and border_mask is not None:
        pop = (cv2.resize(eff_a, (ws, hs), interpolation=cv2.INTER_AREA) > 0.5) & \
              (cv2.resize(border_mask.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0)
    ch = COVER_H // s
    best = None
    for y in COVER_OFFSETS:
        ys = y // s
        crop_lap = lap[ys:ys + ch]
        if a is not None and np.any(a[ys:ys + ch] > 0.5):
            ca = a[ys:ys + ch] > 0.5
            rows = np.where(ca.any(axis=1))[0]
            top = rows[0] + int((rows[-1] - rows[0] + 1) * 0.35)
            eye = ca.copy()
            eye[top:] = False
            sharp = float(crop_lap[eye].var()) if eye.sum() > 50 else float(crop_lap[ca].var())
            cut_top = float(np.mean(ca[0:3]))
            cut_bottom_frac = float(a[ys + ch:].sum() / max(1.0, a.sum())) if ys + ch < hs else 0.0
        else:
            sharp, cut_top, cut_bottom_frac = float(crop_lap.var()), 0.0, 0.0
        vis_pop = float(pop[ys:ys + ch].sum() * s * s) if pop is not None else 0.0
        ear = max(0.30, 1.0 - 4.0 * cut_top)
        body = max(0.5, 1.0 - cut_bottom_frac)
        pop_mult = 0.25 + 6.0 * min(1.0, vis_pop / 60000.0)
        score = sharp * pop_mult * ear * body
        if best is None or score > best[0]:
            best = (score, y, {"score": round(score, 3), "crop_y": y, "eye_sharpness": round(sharp, 3),
                               "visible_pop_px": int(vis_pop), "top_cut_ratio": round(cut_top, 4),
                               "ear_intact_factor": round(ear, 3), "body_kept_factor": round(body, 3)})
    return best


# =========================================================================================================
# QC
# =========================================================================================================
def summarize_pop_visibility(overlap_px_per_frame, fps, frame_px=QC_POP_FRAME_PX):
    """Pure. Peak visible pop-out area and the longest continuous visible run (seconds)."""
    ov = np.asarray(overlap_px_per_frame, dtype=np.int64)
    vis = ov >= frame_px
    longest = run = 0
    for v in vis:
        run = run + 1 if v else 0
        longest = max(longest, run)
    return {"peak_pop_px": int(ov.max()) if len(ov) else 0, "visible_frames": int(vis.sum()),
            "longest_visible_sec": round(longest / float(fps), 3) if fps else 0.0, "frame_px_threshold": frame_px}


def evaluate_qc_metrics(
    probe,
    true_peak_dbtp,
    expected_duration_sec,
    expected_fps=24.0,
    require_audio=True,
    max_true_peak_dbtp=MAX_TRUE_PEAK_DBTP,
    expected_frames=None,
    matte_frames=None,
    tech="A",
    pop_transitions=None,
    video_frames=None,
    pop_visibility=None,
    min_pop_px=QC_MIN_POP_PEAK_PX,
    min_pop_sec=QC_MIN_POP_SEC,
):
    """Pure hard-QC evaluator. Returns report dict with `passed` and itemised `failures`."""
    failures = []
    streams = probe.get("streams", [])
    fmt = probe.get("format", {})
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    width = vstream.get("width") if vstream else None
    height = vstream.get("height") if vstream else None
    pix_fmt = vstream.get("pix_fmt") if vstream else None
    actual_fps = (_parse_rate(vstream.get("avg_frame_rate")) or _parse_rate(vstream.get("r_frame_rate"))) if vstream else None
    duration_sec = float(fmt["duration"]) if fmt.get("duration") is not None else None

    if vstream is None:
        failures.append("missing_video_stream")
    else:
        if width != TARGET_W or height != TARGET_H:
            failures.append(f"wrong_resolution:{width}x{height}!=1080x1920")
        if pix_fmt and pix_fmt != "yuv420p":
            failures.append(f"wrong_pix_fmt:{pix_fmt}!=yuv420p")
        if actual_fps is None or abs(actual_fps - expected_fps) > 0.25:
            failures.append(f"wrong_fps:{actual_fps} (expected {expected_fps}+/-0.25)")

    tol = 0.25
    if duration_sec is None or abs(duration_sec - expected_duration_sec) > tol:
        failures.append(f"wrong_duration:{duration_sec}s (expected {expected_duration_sec:.3f}+/-{tol}s)")
    if expected_frames is not None and video_frames is not None and int(video_frames) != int(expected_frames):
        failures.append(f"video_frame_count_mismatch:{video_frames}!={expected_frames}")
    if expected_frames is not None and matte_frames is not None and matte_frames != expected_frames:
        failures.append(f"matte_frame_mismatch:{matte_frames}!={expected_frames}")
    if pop_transitions is not None and pop_transitions > MAX_POP_TRANSITIONS:
        failures.append(f"pop_flicker:{pop_transitions}_transitions>{MAX_POP_TRANSITIONS}")
    if pop_visibility is not None:
        if pop_visibility["peak_pop_px"] < min_pop_px:
            failures.append(f"no_real_pop_out:peak={pop_visibility['peak_pop_px']}px<{min_pop_px}px")
        if pop_visibility["longest_visible_sec"] < min_pop_sec:
            failures.append(f"pop_out_too_brief:{pop_visibility['longest_visible_sec']}s<{min_pop_sec}s")

    audio_sr = astream.get("sample_rate") if astream else None
    audio_ch = astream.get("channels") if astream else None
    if require_audio:
        if astream is None:
            failures.append("missing_audio_stream")
        else:
            if audio_sr is not None and int(audio_sr) != 48000:
                failures.append(f"wrong_audio_sample_rate:{audio_sr}!=48000")
            if audio_ch is not None and int(audio_ch) != 2:
                failures.append(f"wrong_audio_channels:{audio_ch}!=2")
        if true_peak_dbtp is None:
            failures.append("missing_true_peak_measurement")
        elif true_peak_dbtp > max_true_peak_dbtp:
            failures.append(f"true_peak_exceeded:{true_peak_dbtp:.2f}dBTP>{max_true_peak_dbtp:.2f}dBTP")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "width": width,
        "height": height,
        "pix_fmt": pix_fmt,
        "fps": round(actual_fps, 4) if actual_fps is not None else None,
        "duration_sec": round(duration_sec, 4) if duration_sec is not None else None,
        "video_frames": video_frames,
        "expected_frames": expected_frames,
        "has_audio": astream is not None,
        "audio_sample_rate": int(audio_sr) if audio_sr is not None else None,
        "audio_channels": int(audio_ch) if audio_ch is not None else None,
        "true_peak_dbtp": true_peak_dbtp,
        "expected_duration_sec": expected_duration_sec,
        "expected_fps": expected_fps,
        "max_true_peak_dbtp": max_true_peak_dbtp,
        "pop_transitions": pop_transitions,
        "max_pop_transitions": MAX_POP_TRANSITIONS,
        "pop_visibility": pop_visibility,
    }


def parse_ebur128_true_peak(stderr_text):
    """Final summary True Peak from ffmpeg ebur128=peak=true stderr (digital silence -> -inf)."""
    if not stderr_text:
        return None
    summary_idx = stderr_text.rfind("True peak:")
    zone = stderr_text[summary_idx:] if summary_idx != -1 else stderr_text
    matches = re.findall(r"Peak:\s*(-?inf|-?\d+(?:\.\d+)?)\s*dBFS", zone)
    if not matches:
        return None
    return float("-inf") if "inf" in matches[-1] else float(matches[-1])


def qc_grid_fps(duration_sec, tiles=20):
    return max(0.25, round(tiles / max(1.0, duration_sec), 3))


def run_automated_qc(
    ep,
    stage_mp4,
    stage_qc_grid_jpg,
    expected_duration_sec,
    expected_fps=24.0,
    require_audio=True,
    max_true_peak_dbtp=MAX_TRUE_PEAK_DBTP,
    expected_frames=None,
    matte_frames=None,
    tech="A",
    pop_transitions=None,
    pop_visibility=None,
    min_pop_px=QC_MIN_POP_PEAK_PX,
    min_pop_sec=QC_MIN_POP_SEC,
    extra_metrics=None,
):
    """Hard machine QC on the staged output (after AAC encode) BEFORE promoting anything to Drive."""
    probe_raw = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries",
        "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,sample_rate,channels",
        "-of", "json", stage_mp4,
    ]).decode()
    probe = json.loads(probe_raw)
    video_frames = probe_video(stage_mp4, count_frames=True)["frames"]
    ebur = subprocess.run(["ffmpeg", "-i", stage_mp4, "-af", "ebur128=peak=true", "-f", "null", "-"],
                          text=True, capture_output=True, check=False)
    true_peak = parse_ebur128_true_peak(ebur.stderr)
    qc_report = evaluate_qc_metrics(
        probe=probe, true_peak_dbtp=true_peak, expected_duration_sec=expected_duration_sec, expected_fps=expected_fps,
        require_audio=require_audio, max_true_peak_dbtp=max_true_peak_dbtp, expected_frames=expected_frames,
        matte_frames=matte_frames, tech=tech, pop_transitions=pop_transitions, video_frames=video_frames,
        pop_visibility=pop_visibility, min_pop_px=min_pop_px, min_pop_sec=min_pop_sec,
    )
    if qc_report["true_peak_dbtp"] == float("-inf"):
        qc_report["true_peak_dbtp"] = None
        qc_report["true_peak_note"] = "digital_silence"
    if extra_metrics:
        qc_report.update(extra_metrics)
    print(f"[PROOF][QC] {ep}: passed={qc_report['passed']} | {qc_report['width']}x{qc_report['height']} @ {qc_report['fps']}fps "
          f"| frames={video_frames}/{expected_frames} | dur={qc_report['duration_sec']}s | TruePeak={true_peak} dBTP "
          f"| pop_transitions={pop_transitions} | pop={pop_visibility} | failures={qc_report['failures']}", flush=True)
    grid = qc_grid_fps(expected_duration_sec)
    subprocess.run(["ffmpeg", "-y", "-v", "warning", "-i", stage_mp4, "-vf", f"fps={grid},scale=270:480,tile=5x4",
                    "-frames:v", "1", "-update", "1", stage_qc_grid_jpg], check=True)
    return qc_report


def atomic_promote(staged_pairs, require_all=False):
    """
    Promote staged files to final destinations via temp file + os.replace. With require_all=True nothing is promoted
    unless EVERY staged file exists (a missing cover must never leave an old cover next to a new video).
    """
    if require_all:
        missing = [src for src, _ in staged_pairs if not os.path.exists(src)]
        if missing:
            raise RuntimeError(f"[DELIVERY-ABORT] Incomplete deliverable set, nothing promoted. Missing: {missing}")
    for src, dst in staged_pairs:
        if not os.path.exists(src):
            continue
        tmp_dst = f"{dst}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)


# =========================================================================================================
# Audio
# =========================================================================================================
def pick_bgm_track(bgm_dir, ep, ep_seed):
    if not bgm_dir or not os.path.isdir(bgm_dir):
        return None
    exact = sorted(glob.glob(os.path.join(bgm_dir, f"{ep}_bgm.*")))
    if exact:
        return exact[0]
    tracks = sorted(glob.glob(os.path.join(bgm_dir, "**", "*.mp3"), recursive=True) +
                    glob.glob(os.path.join(bgm_dir, "**", "*.wav"), recursive=True))
    return tracks[ep_seed % len(tracks)] if tracks else None


def build_audio_args(source_path, has_source_audio, bgm_path, dur_sec, loudnorm=True, target_lufs=TARGET_LUFS):
    """
    Pure (unit-tested). Returns (extra_input_args, filter_args, map_args). Video is input 0 (raw pipe).
    v4.6.0: normalizes non-silent audio to target_lufs (default -16 LUFS) before the hard -3 dB limiter,
    eliminating episode-to-episode loudness drift (e.g. 3D-07 hot TruePeak) while keeping True Peak <= -1.0 dBTP.
    """
    D = f"{dur_sec:.6f}"
    fmt = "aresample=48000,aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo"
    fit = f"apad,atrim=0:{D},asetpts=PTS-STARTPTS"
    if loudnorm:
        ln = f"loudnorm=I={float(target_lufs):.1f}:TP={TARGET_TP_DB:.1f}:LRA={TARGET_LRA:.1f},{fmt}"
        lim = f"{ln},alimiter=limit={LIMITER_DB}dB:level=disabled,{fit}"
    else:
        lim = f"alimiter=limit={LIMITER_DB}dB:level=disabled,{fit}"
    inputs, chains, idx = [], [], 1
    src_lbl = bgm_lbl = None
    if has_source_audio:
        inputs += ["-i", source_path]
        chains.append(f"[{idx}:a]{fmt},{fit}[src]")
        src_lbl, idx = "[src]", idx + 1
    if bgm_path:
        inputs += ["-stream_loop", "-1", "-i", bgm_path]
        fade_st = max(0.0, dur_sec - 0.5)
        chains.append(f"[{idx}:a]{fmt},atrim=0:{D},asetpts=PTS-STARTPTS,volume={BGM_GAIN_DB}dB,"
                      f"afade=t=in:st=0:d=0.15,afade=t=out:st={fade_st:.6f}:d=0.5,{fit}[bgm]")
        bgm_lbl, idx = "[bgm]", idx + 1
    if src_lbl and bgm_lbl:
        chains.append(f"{src_lbl}{bgm_lbl}amix=inputs=2:duration=longest:normalize=0,{lim}[aout]")
    elif src_lbl or bgm_lbl:
        chains.append(f"{src_lbl or bgm_lbl}{lim}[aout]")
    else:
        chains.append(f"anullsrc=r=48000:cl=stereo,atrim=0:{D},asetpts=PTS-STARTPTS[aout]")
    return inputs, ["-filter_complex", ";".join(chains)], ["-map", "0:v:0", "-map", "[aout]"]


# =========================================================================================================
# v4.6.0 Full-Frame Programmatic Audit, 100% Numbered Review Sheets & Frame-Indexed Targeted Repair
# =========================================================================================================
VALID_FIX_ACTIONS = (
    "interpolate_alpha",
    "tighten_edge",
    "fill_holes",
    "override_pop",
    "re_segment_birefnet",
    "replace_alpha",
    "replace_frame",
)


def parse_frame_spec(spec, n_frames):
    """Parse int, list of ints, or range string (e.g. '142', '142-145', '142,145-147') into sorted unique indices."""
    indices = set()
    items = spec if isinstance(spec, (list, tuple)) else [spec]
    for item in items:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            indices.add(int(item))
        elif isinstance(item, str):
            for tok in item.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "-" in tok:
                    parts = tok.split("-", 1)
                    a, b = int(parts[0].strip()), int(parts[1].strip())
                    if b < a:
                        raise ValueError(f"Invalid descending frame range: {tok!r}")
                    indices.update(range(a, b + 1))
                else:
                    indices.add(int(tok))
        else:
            raise ValueError(f"Unsupported frame spec entry: {item!r}")
    bad = [idx for idx in sorted(indices) if idx < 0 or idx >= n_frames]
    if bad:
        raise ValueError(f"Frame indices out of bounds [0..{n_frames - 1}]: {bad}")
    return sorted(indices)


def load_frame_fixes(fdir, n_frames, explicit_path=None):
    """
    Load frame-indexed repair instructions from frame_fixes.json (or explicit_path).
    Returns (fixes_by_frame: dict[int, list[dict]], meta: dict).
    """
    path = explicit_path or os.path.join(fdir, "frame_fixes.json")
    if not path or not os.path.isfile(path):
        return {}, {"path": None, "sha256": None, "fixed_frames": [], "rule_count": 0, "needs_gpu": False}
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    rules = raw.get("fixes", raw) if isinstance(raw, dict) else raw
    if not isinstance(rules, list):
        raise ValueError(f"frame_fixes.json must contain a 'fixes' list: {path}")
    by_frame = {}
    needs_gpu = False
    for rule in rules:
        action = str(rule.get("action", "")).strip()
        if action not in VALID_FIX_ACTIONS:
            raise ValueError(f"Unknown frame fix action '{action}' (valid: {VALID_FIX_ACTIONS})")
        if action == "re_segment_birefnet":
            needs_gpu = True
        idxs = parse_frame_spec(rule.get("frames", []), n_frames)
        if not idxs:
            continue
        run_start, run_end = idxs[0], idxs[-1]
        for idx in idxs:
            entry = dict(rule)
            entry["_run_start"] = run_start
            entry["_run_end"] = run_end
            by_frame.setdefault(idx, []).append(entry)
    return by_frame, {
        "path": path,
        "sha256": sha256_file(path),
        "fixed_frames": sorted(by_frame.keys()),
        "rule_count": len(rules),
        "needs_gpu": needs_gpu,
    }


def _segment_single_frame_birefnet(frame_bgr, cache_holder):
    """Lazily loads BiRefNet FP16 once per process when a frame_fixes.json rule requests re_segment_birefnet."""
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    if "model" not in cache_holder:
        verify_gpu_runtime()
        cache_holder["tf"] = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        cache_holder["model"] = AutoModelForImageSegmentation.from_pretrained(
            PINNED_DEPS["birefnet_repo"], revision=PINNED_DEPS["birefnet_rev"], trust_remote_code=True,
        ).to(DEVICE).eval().half()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        inp = cache_holder["tf"](Image.fromarray(rgb)).unsqueeze(0).half().to(DEVICE)
        pred = cache_holder["model"](inp)[-1].sigmoid().float()
        pred = F.interpolate(pred, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
        return pred[0, 0].cpu().numpy().astype(np.float32)


def apply_frame_alpha_fixes(idx, alpha_f32, frame_bgr, rules, matte, fdir, n_frames, biref_cache=None):
    """
    Apply alpha-domain fixes for frame `idx` only. Returns (new_alpha_f32, pop_override_or_None, applied_actions).
    """
    a = alpha_f32.astype(np.float32)
    pop_override = None
    applied = []
    for rule in rules:
        act = rule["action"]
        if act == "interpolate_alpha":
            f_from = int(rule["from"]) if rule.get("from") is not None else max(0, rule["_run_start"] - 1)
            f_to = int(rule["to"]) if rule.get("to") is not None else min(n_frames - 1, rule["_run_end"] + 1)
            if f_from == f_to:
                a = matte.alpha(f_from)
            else:
                w = float(np.clip((idx - f_from) / float(f_to - f_from), 0.0, 1.0))
                a = matte.alpha(f_from) * (1.0 - w) + matte.alpha(f_to) * w
            applied.append(f"interpolate_alpha({f_from}->{f_to})")
        elif act == "tighten_edge":
            low = float(rule.get("low", 0.25))
            high = float(rule.get("high", 0.80))
            a = np.clip((a - low) / max(1e-4, high - low), 0.0, 1.0).astype(np.float32)
            erode_px = int(rule.get("erode_px", 0))
            if erode_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
                a = cv2.erode(a, k)
            applied.append(f"tighten_edge({low:.2f}..{high:.2f},erode={erode_px})")
        elif act == "fill_holes":
            max_frac = float(rule.get("max_hole_frac", 0.02))
            close_px = int(rule.get("close_px", 0))
            if close_px > 0:
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
                a = np.maximum(a, cv2.morphologyEx(a, cv2.MORPH_CLOSE, k))
            a = fill_small_holes(a, max_hole_frac=max_frac)
            applied.append(f"fill_holes(frac={max_frac})")
        elif act == "override_pop":
            pop_override = float(np.clip(rule.get("value", 1.0), 0.0, 1.0))
            applied.append(f"override_pop({pop_override:.2f})")
        elif act == "re_segment_birefnet":
            blend = float(np.clip(rule.get("blend", 1.0), 0.0, 1.0))
            seg = _segment_single_frame_birefnet(frame_bgr, biref_cache if biref_cache is not None else {})
            a = np.clip(seg * blend + a * (1.0 - blend), 0.0, 1.0).astype(np.float32)
            applied.append(f"re_segment_birefnet(blend={blend:.2f})")
        elif act == "replace_alpha":
            rel = rule.get("path")
            assert rel, f"replace_alpha on frame {idx} requires 'path'"
            p = rel if os.path.isabs(rel) else os.path.join(fdir, rel)
            g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise FileNotFoundError(f"replace_alpha image not readable for frame {idx}: {p}")
            aligned, _ = align_alpha_frame(g)
            a = aligned.astype(np.float32) / 255.0
            applied.append(f"replace_alpha({os.path.basename(p)})")
    return np.clip(a, 0.0, 1.0).astype(np.float32), pop_override, applied


def apply_frame_comp_fixes(idx, comp_bgr, rules, fdir):
    """Apply post-composite direct frame replacement if requested for frame `idx`."""
    out = comp_bgr
    applied = []
    for rule in rules:
        if rule["action"] == "replace_frame":
            rel = rule.get("path")
            assert rel, f"replace_frame on frame {idx} requires 'path'"
            p = rel if os.path.isabs(rel) else os.path.join(fdir, rel)
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(f"replace_frame image not readable for frame {idx}: {p}")
            if img.shape[:2] != (TARGET_H, TARGET_W):
                img = cv2.resize(img, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
            out = img
            applied.append(f"replace_frame({os.path.basename(p)})")
    return out, applied


def analyze_frame_qc(idx, fps, alpha_f32, prev_alpha_f32, eff_a, border_mask, ov_px, prev_ov_px, obj_pop_w):
    """Compute deterministic per-frame QC metrics for frame `idx` (all 0..N-1 frames, zero blindspot)."""
    cur_bin = alpha_f32 > 0.5
    fg_area = int(cur_bin.sum())
    iou_prev = 1.0
    area_jump = 0.0
    if prev_alpha_f32 is not None:
        prev_bin = prev_alpha_f32 > 0.5
        prev_area = int(prev_bin.sum())
        if fg_area >= 500 or prev_area >= 500:
            inter = int((cur_bin & prev_bin).sum())
            union = int((cur_bin | prev_bin).sum())
            iou_prev = inter / float(max(1, union))
        if prev_area >= 500:
            area_jump = abs(fg_area - prev_area) / float(prev_area)

    border_active = border_mask & (eff_a > 0.05)
    border_active_px = int(border_active.sum())
    if border_active_px >= 200:
        semi = border_mask & (eff_a > 0.15) & (eff_a < 0.85)
        border_semi_ratio = float(semi.sum()) / float(border_active_px)
    else:
        border_semi_ratio = 0.0

    # Floating disconnected specks on the virtual border
    floating_blob_px = 0
    border_fg = (border_mask & (eff_a > 0.30)).astype(np.uint8)
    if border_fg.any():
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(border_fg, connectivity=8)
        if n_cc > 1:
            cc_areas = stats[1:, cv2.CC_STAT_AREA]
            floating_blob_px = int(cc_areas[cc_areas < 400].sum())

    pop_drop = 0.0
    if obj_pop_w > 0.9 and prev_ov_px is not None and prev_ov_px >= FRAME_QC_THRESHOLDS["min_pop_prev_px"]:
        pop_drop = max(0.0, (prev_ov_px - ov_px) / float(prev_ov_px))

    return {
        "frame": int(idx),
        "time_sec": round(idx / float(fps), 3),
        "fg_area_px": fg_area,
        "alpha_iou_prev": round(float(iou_prev), 4),
        "fg_area_jump": round(float(area_jump), 4),
        "border_active_px": border_active_px,
        "border_semi_alpha_ratio": round(float(border_semi_ratio), 4),
        "floating_blob_px": floating_blob_px,
        "pop_overlap_px": int(ov_px),
        "pop_drop_ratio": round(float(pop_drop), 4),
        "pop_weight": round(float(obj_pop_w), 4),
    }


def summarize_frame_qc(ep, frame_records, thresholds=None):
    """Flag all suspect frames across the full 0..N-1 timeline and rank them by severity."""
    th = dict(FRAME_QC_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    suspects = []
    for rec in frame_records:
        reasons = []
        sev = 0.0
        if rec["frame"] > 0 and rec["alpha_iou_prev"] < th["min_alpha_iou"]:
            reasons.append("alpha_flicker")
            sev += (th["min_alpha_iou"] - rec["alpha_iou_prev"]) * 2.0
        if rec["frame"] > 0 and rec["fg_area_jump"] > th["max_fg_area_jump"]:
            reasons.append("fg_area_jump")
            sev += rec["fg_area_jump"] - th["max_fg_area_jump"]
        if rec["border_active_px"] >= th["min_border_active_px"] and rec["border_semi_alpha_ratio"] > th["max_border_semi_alpha_ratio"]:
            reasons.append("border_ghosting")
            sev += (rec["border_semi_alpha_ratio"] - th["max_border_semi_alpha_ratio"]) * 1.5
        if rec["floating_blob_px"] >= th["max_floating_blob_px"]:
            reasons.append("floating_blob")
            sev += min(1.0, rec["floating_blob_px"] / 1000.0)
        if rec["pop_drop_ratio"] > th["max_pop_drop_ratio"]:
            reasons.append("pop_drop")
            sev += rec["pop_drop_ratio"] - th["max_pop_drop_ratio"]
        if reasons:
            suspects.append({
                "frame": rec["frame"],
                "time_sec": rec["time_sec"],
                "reasons": reasons,
                "severity": round(float(sev), 4),
                "metrics": rec,
            })
    suspects_sorted = sorted(suspects, key=lambda x: (-x["severity"], x["frame"]))
    return {
        "episode": ep,
        "total_frames": len(frame_records),
        "suspect_count": len(suspects),
        "suspect_frames": sorted(s["frame"] for s in suspects),
        "suspect_details": suspects_sorted,
        "thresholds": th,
        "frames": frame_records,
    }


def build_all_frame_review_sheets(thumbs_bgr, out_dir, suspect_set=None, fixed_set=None,
                                  cols=REVIEW_SHEET_COLS, rows=REVIEW_SHEET_ROWS):
    """
    Render 100% of frames (0..N-1) into numbered contact sheets (default 8x5 = 40 frames/sheet -> 6 sheets for 240f).
    Each tile is stamped with '#000'..'#239' so AI & human reviewers inspect EVERY frame with zero sampling error.
    """
    os.makedirs(out_dir, exist_ok=True)
    suspect_set = set(suspect_set or ())
    fixed_set = set(fixed_set or ())
    per_sheet = cols * rows
    n = len(thumbs_bgr)
    sheet_paths = []
    if n == 0:
        return sheet_paths
    th, tw = thumbs_bgr[0].shape[:2]
    for s_idx, start in enumerate(range(0, n, per_sheet), 1):
        end = min(n, start + per_sheet)
        canvas = np.full((rows * th, cols * tw, 3), (18, 18, 20), dtype=np.uint8)
        for offset, f_idx in enumerate(range(start, end)):
            rr, cc = divmod(offset, cols)
            tile = thumbs_bgr[f_idx].copy()
            is_sus = f_idx in suspect_set
            is_fix = f_idx in fixed_set
            badge_bg = (20, 20, 210) if is_sus else ((20, 150, 40) if is_fix else (20, 20, 24))
            label = f"#{f_idx:03d}" + (" !" if is_sus else (" *FIX" if is_fix else ""))
            cv2.rectangle(tile, (4, 4), (4 + len(label) * 14 + 10, 32), badge_bg, -1)
            cv2.putText(tile, label, (9, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
            if is_sus:
                cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), (30, 30, 240), 3)
            elif is_fix:
                cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), (40, 210, 60), 2)
            canvas[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = tile
        p = os.path.join(out_dir, f"sheet_{s_idx:02d}_f{start:03d}-{end - 1:03d}.jpg")
        cv2.imwrite(p, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        sheet_paths.append(p)
    return sheet_paths


def export_suspect_triptych(frame_idx, raw_bgr, alpha_f32, comp_bgr, reasons, out_dir):
    """Export a side-by-side [Raw | Alpha | Composited] high-res diagnostic image for one suspect frame."""
    os.makedirs(out_dir, exist_ok=True)
    pw, ph = 540, 960
    p_raw = cv2.resize(raw_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    a_u8 = np.clip(alpha_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    p_alp = cv2.cvtColor(cv2.resize(a_u8, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    p_cmp = cv2.resize(comp_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    banner = np.full((52, pw * 3, 3), (24, 24, 28), dtype=np.uint8)
    hdr = f"Frame #{frame_idx:03d} | Suspect: {', '.join(reasons)}   [Left: Raw | Center: Alpha | Right: Composited]"
    cv2.putText(banner, hdr, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    tri = np.vstack([banner, np.hstack([p_raw, p_alp, p_cmp])])
    p = os.path.join(out_dir, f"suspect_{frame_idx:04d}.jpg")
    cv2.imwrite(p, tri, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return p


def export_review_cache(cache_dir, dst_dir):
    """Persist Stage 1-4 artifacts (stage1 video, pha.tar, stage4_depth.json, done manifests) for fast --patch-frames."""
    os.makedirs(dst_dir, exist_ok=True)
    copied = []
    for name in ("stage1.done.json", "stage2.done.json", "stage3.done.json", "stage4.done.json",
                 "stage4_depth.json", "first_frame.png", "first_mask.png", "stage1_1080.mp4", "source_reuse.mp4"):
        src = os.path.join(cache_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
            copied.append(name)
    pha_dir = os.path.join(cache_dir, "pha")
    if os.path.isdir(pha_dir):
        tar_p = os.path.join(dst_dir, "pha.tar")
        tmp_tar = tar_p + f".tmp.{os.getpid()}"
        with tarfile.open(tmp_tar, "w") as tf:
            for fn in sorted(os.listdir(pha_dir)):
                if fn.endswith(".png"):
                    tf.add(os.path.join(pha_dir, fn), arcname=fn)
        os.replace(tmp_tar, tar_p)
        copied.append("pha.tar")
    return copied


def restore_review_cache(src_dir, cache_dir):
    """Restore persisted _review_cache into local cache_dir and rewrite internal paths for --patch-frames."""
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"Review cache not found at {src_dir}. Run render with --export-review-cache first.")
    os.makedirs(cache_dir, exist_ok=True)
    for name in ("stage1.done.json", "stage2.done.json", "stage3.done.json", "stage4.done.json",
                 "stage4_depth.json", "first_frame.png", "first_mask.png", "stage1_1080.mp4", "source_reuse.mp4"):
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(cache_dir, name))
    tar_p = os.path.join(src_dir, "pha.tar")
    pha_dir = os.path.join(cache_dir, "pha")
    if os.path.isfile(tar_p):
        if os.path.exists(pha_dir):
            shutil.rmtree(pha_dir)
        os.makedirs(pha_dir, exist_ok=True)
        with tarfile.open(tar_p, "r") as tf:
            tf.extractall(pha_dir)
    # Rebase cached file paths inside stage*.done.json to the restored local cache_dir
    for sname, keys_to_rebase in (
        ("stage1", ("work_video", "first_frame_png")),
        ("stage2", ("mask_png",)),
        ("stage3", ("pha_dir",)),
        ("stage4", ("depth_json",)),
    ):
        dp = _done_path(cache_dir, sname)
        if os.path.isfile(dp):
            with open(dp, "r", encoding="utf-8") as f:
                d = json.load(f)
            for k in keys_to_rebase:
                if d.get(k):
                    d[k] = os.path.join(cache_dir, os.path.basename(d[k]))
            with open(dp, "w", encoding="utf-8") as f:
                json.dump(d, f, ensure_ascii=False, indent=2)
    return cache_dir


# =========================================================================================================
# Stage 1: working video (reuse / resize / Real-ESRGAN)
# =========================================================================================================
def cover_crop_resize(img, w=TARGET_W, h=TARGET_H):
    ih, iw = img.shape[:2]
    scale = max(w / iw, h / ih)
    nw, nh = int(round(iw * scale)), int(round(ih * scale))
    if (nw, nh) != (iw, ih):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    y0, x0 = (nh - h) // 2, (nw - w) // 2
    return img[y0:y0 + h, x0:x0 + w]


def needs_super_resolution(src_w, src_h):
    """Native ~1080p (or larger) sources skip Real-ESRGAN: per-frame SR there only adds fur shimmer."""
    return not (src_w >= TARGET_W * 0.92 and src_h >= TARGET_H * 0.92)


def blend_sr_with_bicubic(sr, bic, strength):
    s = float(np.clip(strength, 0.0, 1.0))
    return sr * s + bic * (1.0 - s)


def plan_stage1(probe, sr_strength):
    """Pure (unit-tested): 'reuse' | 'resize' | 'realesrgan'."""
    if (probe.get("width"), probe.get("height")) == (TARGET_W, TARGET_H) and not probe.get("rotation") and \
            probe.get("codec") in ("h264", "hevc", "mpeg4", "vp9", "av1", "prores"):
        return "reuse"
    if sr_strength <= 0.0 or not needs_super_resolution(probe.get("width") or 0, probe.get("height") or 0):
        return "resize"
    return "realesrgan"


def stage1_prepare_video(in_mp4, out_1080_mp4, probe, sr_strength=DEFAULT_SR_STRENGTH, sr_batch_size=SR_BATCH_SIZE):
    """Returns (working_video_path, fps, frames, first_bgr, sr_info)."""
    mode = plan_stage1(probe, sr_strength)
    fps = probe["fps"] or 24.0
    os.makedirs(os.path.dirname(os.path.abspath(out_1080_mp4)), exist_ok=True)
    if mode == "reuse":
        local = os.path.join(os.path.dirname(out_1080_mp4), "source_reuse" + os.path.splitext(in_mp4)[1])
        if os.path.abspath(in_mp4) != os.path.abspath(local):
            shutil.copy2(in_mp4, local)      # read 3x later (matting, depth, composite): keep it off Drive FUSE
        in_mp4 = local
        cap = cv2.VideoCapture(in_mp4)
        ok, first = cap.read()
        cap.release()
        assert ok, "Cannot decode first frame of source"
        print(f"[PROOF][STAGE1] Source already {TARGET_W}x{TARGET_H} -> reused as-is (no re-encode).", flush=True)
        return in_mp4, fps, int(probe["frames"]), first, {"mode": "reuse_source", "strength": 0.0,
                                                          "source_resolution": f"{probe['width']}x{probe['height']}"}
    import torch
    import torch.nn.functional as F

    sr_model = None
    if mode == "realesrgan":
        import spandrel
        if not os.path.exists(ESRGAN_PATH):
            urllib.request.urlretrieve(PINNED_DEPS["esrgan_url"], ESRGAN_PATH)
        sr_model = spandrel.ModelLoader(device=DEVICE).load_from_file(ESRGAN_PATH)
        sr_model.eval()
        sr_model.model.half()
        print(f"[PROOF][STAGE1] {probe['width']}x{probe['height']} -> RealESRGAN_x2plus FP16 + bicubic blend "
              f"(strength={sr_strength:.2f}, batch={sr_batch_size}), anti-aliased downscale.", flush=True)
    else:
        print(f"[PROOF][STAGE1] {probe['width']}x{probe['height']} -> resize/crop only (sr_strength={sr_strength}).", flush=True)

    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "warning", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{TARGET_W}x{TARGET_H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-crf", "6", "-preset", "fast", "-pix_fmt", "yuv420p", out_1080_mp4,
    ], stdin=subprocess.PIPE)
    cap = cv2.VideoCapture(in_mp4)
    first_bgr, idx = None, 0
    t_sr = 0.0
    batch_sz = max(1, int(sr_batch_size))

    def _run_sr_batch(bgr_batch):
        nonlocal batch_sz
        rgbs = [cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) for fr in bgr_batch]
        t = torch.from_numpy(np.stack(rgbs, axis=0)).permute(0, 3, 1, 2).half().to(DEVICE) / 255.0
        sr = sr_model(t).float().clamp(0, 1)
        _, _, oh, ow = sr.shape
        scale = max(TARGET_W / ow, TARGET_H / oh)
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        sr = F.interpolate(sr, size=(nh, nw), mode="bicubic", align_corners=False, antialias=scale < 1.0)
        bic = F.interpolate(t.float(), size=(nh, nw), mode="bicubic", align_corners=False)
        out = blend_sr_with_bicubic(sr, bic, sr_strength).clamp(0, 1)
        y0, x0 = (nh - TARGET_H) // 2, (nw - TARGET_W) // 2
        out = out[:, :, y0:y0 + TARGET_H, x0:x0 + TARGET_W]
        out_np = (out.permute(0, 2, 3, 1).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        del t, sr, bic, out
        return [cv2.cvtColor(out_np[k], cv2.COLOR_RGB2BGR) for k in range(out_np.shape[0])]

    try:
        with torch.no_grad():
            pending = []
            while True:
                ret, frame = cap.read()
                if ret:
                    if sr_model is not None:
                        pending.append(frame)
                        if len(pending) < batch_sz:
                            continue
                    else:
                        bgr = cover_crop_resize(frame)
                        if first_bgr is None:
                            first_bgr = bgr.copy()
                        ff.stdin.write(np.ascontiguousarray(bgr).tobytes())
                        idx += 1
                        if idx % 48 == 0:
                            print(f"  [HEARTBEAT][STAGE1] {idx}/{probe.get('frames')} frames...", flush=True)
                        continue
                if not pending:
                    break
                t0 = time.time()
                try:
                    outs = _run_sr_batch(pending)
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and len(pending) > 1:
                        print(f"[WARN][STAGE1] CUDA OOM at batch={len(pending)}; falling back to batch=1.", flush=True)
                        batch_sz = 1
                        free_vram()
                        outs = []
                        for one in pending:
                            outs.extend(_run_sr_batch([one]))
                    else:
                        raise
                t_sr += time.time() - t0
                for bgr in outs:
                    if first_bgr is None:
                        first_bgr = bgr.copy()
                    ff.stdin.write(np.ascontiguousarray(bgr).tobytes())
                    idx += 1
                    if idx % 48 == 0:
                        print(f"  [HEARTBEAT][STAGE1] {idx}/{probe.get('frames')} frames...", flush=True)
                pending.clear()
                if not ret:
                    break
    finally:
        cap.release()
        ff.stdin.close()
        ff.wait()
    assert ff.returncode == 0, "ffmpeg failed during Stage 1"
    if sr_model is not None:
        del sr_model
    free_vram()
    info = {"mode": "realesrgan_x2_bicubic_blend" if mode == "realesrgan" else "resize_only",
            "strength": round(float(sr_strength), 3) if mode == "realesrgan" else 0.0,
            "source_resolution": f"{probe['width']}x{probe['height']}",
            "sr_ms_per_frame": round(1000 * t_sr / max(1, idx), 1) if mode == "realesrgan" else None}
    return out_1080_mp4, fps, idx, first_bgr, info


# =========================================================================================================
# Stage 2 / 3: first-frame mask + streaming temporal matting
# =========================================================================================================
def stage2_birefnet_first_mask(first_bgr, mask_png_path):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    biref_tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    birefnet = AutoModelForImageSegmentation.from_pretrained(
        PINNED_DEPS["birefnet_repo"], revision=PINNED_DEPS["birefnet_rev"], trust_remote_code=True,
    ).to(DEVICE).eval().half()
    resolved_rev = getattr(birefnet.config, "_commit_hash", None) or PINNED_DEPS["birefnet_rev"]
    print(f"[PROOF][STAGE2] BiRefNet 1024x1024 FP16 loaded (rev={resolved_rev}).", flush=True)
    rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    with torch.no_grad():
        inp = biref_tf(Image.fromarray(rgb)).unsqueeze(0).half().to(DEVICE)
        pred = birefnet(inp)[-1].sigmoid().float()
        pred = F.interpolate(pred, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
        cv2.imwrite(mask_png_path, (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255)
    del birefnet, inp, pred
    free_vram()
    return mask_png_path, resolved_rev


def _load_matanyone(engine):
    """Returns (InferenceCore, module_prefix, engine_label, ref, hf_id, hf_rev)."""
    configure_matanyone_paths()
    if engine == "matanyone2":
        from matanyone2 import InferenceCore, MatAnyone2
        hf, rev = PINNED_DEPS["matanyone2_hf"], PINNED_DEPS["matanyone2_hf_rev"]
        model = MatAnyone2.from_pretrained(hf, revision=rev)
        return InferenceCore(model, device="cuda:0"), "matanyone2", "MatAnyone2", PINNED_DEPS["matanyone2_ref"], hf, rev
    from matanyone import InferenceCore, MatAnyone
    hf, rev = PINNED_DEPS["matanyone1_hf"], PINNED_DEPS["matanyone1_hf_rev"]
    model = MatAnyone.from_pretrained(hf, revision=rev)
    return InferenceCore(model, device="cuda:0"), "matanyone", "MatAnyone1", PINNED_DEPS["matanyone1_ref"], hf, rev


def matanyone_streaming(proc, module_prefix, video_path, mask_png, n_frames, limit=None, out_pha_dir=None):
    """
    Streaming re-implementation of upstream InferenceCore.process_video (MatAnyone2 0079197 / MatAnyone e5ddc53):
    same mask dilate/erode, same n_warmup repetitions of frame 0 with first_frame_pred, same per-frame step() and
    output_prob_to_mask, same uint8 truncation — but frames are decoded one by one and only alpha is produced
    (no full-clip float32 tensor, no fgr PNGs, no MP4s).
    v4.5: when out_pha_dir is provided, each aligned uint8 alpha frame is written directly to disk as lossless
    00000.png.. (O(1) host RAM, zero full-clip array); returns (DiskMatteSource, raw_res, resized).
    When out_pha_dir is None, returns uint8 (N, H, W) for backward compatibility (e.g. verify_streaming_matting).
    """
    import torch
    from PIL import Image
    utils = importlib.import_module(f"{module_prefix}.utils.inference_utils")
    device_mod = importlib.import_module(f"{module_prefix}.utils.device")

    n = n_frames if limit is None else min(limit, n_frames)
    mask = np.array(Image.open(mask_png).convert("L"))
    if R_DILATE > 0:
        mask = utils.gen_dilate(mask, R_DILATE, R_DILATE)
    if R_ERODE > 0:
        mask = utils.gen_erosion(mask, R_ERODE, R_ERODE)
    if out_pha_dir is not None:
        if os.path.exists(out_pha_dir):
            shutil.rmtree(out_pha_dir)
        os.makedirs(out_pha_dir, exist_ok=True)
    out = None
    written_paths = []
    raw_res = None
    resized = False
    cap = cv2.VideoCapture(video_path)
    ok, f0 = cap.read()
    assert ok, "Cannot decode first frame for matting"

    def to_tensor(bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return (torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0).to(proc.device)

    try:
        with torch.inference_mode(), device_mod.safe_autocast():
            mask_t = torch.from_numpy(mask).float().to(proc.device)
            img0 = to_tensor(f0)
            pending = f0
            for ti in range(n + N_WARMUP):
                if ti < N_WARMUP:
                    image = img0
                else:
                    if ti > N_WARMUP:
                        ok, pending = cap.read()
                        assert ok, f"Video ended early at frame {ti - N_WARMUP}/{n}"
                    image = img0 if ti == N_WARMUP else to_tensor(pending)
                if ti == 0:
                    proc.step(image, mask_t, objects=[1])
                    output_prob = proc.step(image, first_frame_pred=True)
                elif ti <= N_WARMUP:
                    output_prob = proc.step(image, first_frame_pred=True)
                else:
                    output_prob = proc.step(image)
                pha = proc.output_prob_to_mask(output_prob)
                if ti >= N_WARMUP:
                    frame_idx = ti - N_WARMUP
                    a = (pha.cpu().numpy() * 255).astype(np.uint8)   # identical to upstream truncation
                    raw_res = raw_res or f"{a.shape[1]}x{a.shape[0]}"
                    if out_pha_dir is not None:
                        aligned_a, r_flag = align_alpha_frame(a)
                        resized |= r_flag
                        p = os.path.join(out_pha_dir, f"{frame_idx:05d}.png")
                        ok_w = cv2.imwrite(p, aligned_a, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
                        assert ok_w, f"Failed writing matte PNG {p}"
                        written_paths.append(p)
                    else:
                        if out is None:
                            out = np.empty((n,) + a.shape, dtype=np.uint8)
                        out[frame_idx] = a
                if ti % 48 == 0:
                    print(f"  [HEARTBEAT][MATTING] {max(0, ti - N_WARMUP)}/{n} frames...", flush=True)
    finally:
        cap.release()
    if out_pha_dir is not None:
        src = DiskMatteSource(
            written_paths,
            kind="disk_png_sequence",
            info={"raw_resolution": raw_res or f"{TARGET_W}x{TARGET_H}",
                  "aligned_via_resize": resized, "pha_dir": out_pha_dir},
        )
        return src, raw_res or f"{TARGET_W}x{TARGET_H}", resized
    return out


def stage3_temporal_matting(work_video, mask_png, mat_out, n_frames, engine="matanyone2",
                            out_pha_dir=None, allow_upstream_fallback=False):
    """
    Returns (DiskMatteSource | MatteCache, matting_info).
    v4.5: streams lossless PNGs directly to out_pha_dir (O(1) RAM) when out_pha_dir is given.
    Silent fallback to memory-heavy upstream process_video is OFF by default (opt-in via allow_upstream_fallback)
    so an import/config error never silently allocates a 26 GB full-clip float32 tensor.
    """
    ensure_torchvision_read_video_compat()
    configure_matanyone_paths()
    attempts = []
    engines = [engine] + (["matanyone1"] if engine == "matanyone2" else [])
    for eng in engines:
        mod_name = "matanyone2" if eng == "matanyone2" else "matanyone"
        if not INSTALL_LOG.get(mod_name, {"import_ok": True})["import_ok"]:
            attempts.append({"engine": eng, "mode": "import", "error": INSTALL_LOG[mod_name]["traceback"]})
            continue
        proc = None
        try:
            t0 = time.time()
            proc, prefix, label, ref, hf, rev = _load_matanyone(eng)
            mode_tag = "streaming_disk_png" if out_pha_dir is not None else "streaming"
            print(f"[PROOF][STAGE3] {label} loaded (code {ref}, weights {hf}@{rev}); {mode_tag} alpha-only inference.", flush=True)
            if out_pha_dir is not None:
                matte_src, raw_res, resized = matanyone_streaming(
                    proc, prefix, work_video, mask_png, n_frames, out_pha_dir=out_pha_dir
                )
                del proc
                free_vram()
                info = {"engine": label, "code_ref": ref, "weights": hf, "weights_rev": rev,
                        "weights_resolved_sha": hf_resolved_sha(hf, rev), "mode": mode_tag,
                        "elapsed_sec": round(time.time() - t0, 1), "attempts": attempts}
                return matte_src, info
            frames = matanyone_streaming(proc, prefix, work_video, mask_png, n_frames)
            raw_res = f"{frames.shape[2]}x{frames.shape[1]}"
            aligned = np.empty((n_frames, TARGET_H, TARGET_W), dtype=np.uint8)
            resized = False
            for i in range(n_frames):
                aligned[i], r = align_alpha_frame(frames[i])
                resized |= r
            del proc, frames
            free_vram()
            info = {"engine": label, "code_ref": ref, "weights": hf, "weights_rev": rev,
                    "weights_resolved_sha": hf_resolved_sha(hf, rev), "mode": "streaming",
                    "elapsed_sec": round(time.time() - t0, 1), "attempts": attempts}
            return MatteCache(aligned, "streaming_lossless", {"raw_resolution": raw_res, "aligned_via_resize": resized}), info
        except Exception:
            attempts.append({"engine": eng, "mode": "streaming", "error": traceback.format_exc()})
            print(f"[WARN][STAGE3] {eng} streaming failed:\n{attempts[-1]['error']}", flush=True)
            proc = None
            free_vram()

    if allow_upstream_fallback:
        print("[WARN][STAGE3] Opt-in upstream process_video fallback enabled (high RAM usage).", flush=True)
        for eng in engines:
            try:
                proc, prefix, label, ref, hf, rev = _load_matanyone(eng)
                _, pha_mp4 = proc.process_video(input_path=work_video, mask_path=mask_png, output_path=mat_out, save_image=True)
                del proc
                free_vram()
                info = {"engine": label, "code_ref": ref, "weights": hf, "weights_rev": rev,
                        "weights_resolved_sha": hf_resolved_sha(hf, rev), "mode": "upstream_process_video", "attempts": attempts}
                pha_dirs = sorted(glob.glob(os.path.join(mat_out, "*", "pha")))
                try:
                    if out_pha_dir is not None:
                        if os.path.exists(out_pha_dir):
                            shutil.rmtree(out_pha_dir)
                        shutil.copytree(pha_dirs[0], out_pha_dir)
                        return validate_png_matte_dir(out_pha_dir, n_frames, verify_decode=True), info
                    return load_png_matte(pha_dirs[0], n_frames), info
                except Exception:
                    attempts.append({"engine": eng, "mode": "png_validate", "error": traceback.format_exc()})
                    return load_mp4_matte(pha_mp4, n_frames), info
            except Exception:
                attempts.append({"engine": eng, "mode": "upstream", "error": traceback.format_exc()})
                free_vram()
    raise RuntimeError("All matting paths failed:\n" + "\n".join(a["error"] for a in attempts))


def verify_streaming_matting(work_video, mask_png, scratch_dir, engine="matanyone2", n=36):
    """L4 acceptance helper: streaming vs upstream process_video on the first n frames. Returns diff stats."""
    os.makedirs(scratch_dir, exist_ok=True)
    clip = os.path.join(scratch_dir, "equiv_clip.mkv")
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", work_video, "-frames:v", str(n), "-c:v", "ffv1", clip])
    proc, prefix, label, *_ = _load_matanyone(engine)
    a = matanyone_streaming(proc, prefix, clip, mask_png, n)
    del proc
    free_vram()
    proc, prefix, *_ = _load_matanyone(engine)
    proc.process_video(input_path=clip, mask_path=mask_png, output_path=os.path.join(scratch_dir, "ref"), save_image=True)
    ref = load_png_matte(sorted(glob.glob(os.path.join(scratch_dir, "ref", "*", "pha")))[0], n)
    del proc
    free_vram()
    aligned = np.stack([align_alpha_frame(f)[0] for f in a])
    d = np.abs(aligned.astype(np.int16) - ref.frames.astype(np.int16))
    stats = {"engine": label, "frames": n, "mean_abs_diff": round(float(d.mean()), 4), "max_abs_diff": int(d.max()),
             "equivalent": bool(d.max() <= 2)}
    print(f"[PROOF][MATTING-EQUIV] {stats}", flush=True)
    return stats


# =========================================================================================================
# Stage 4: depth + pop-out schedule
# =========================================================================================================
_VDA_SCRIPT = r"""
import sys, numpy as np, torch
sys.path.insert(0, sys.argv[1])
from video_depth_anything.video_depth import VideoDepthAnything
from utils.dc_utils import read_video_frames
max_res = int(sys.argv[5]) if len(sys.argv) > 5 else 960
m = VideoDepthAnything(encoder='vits', features=64, out_channels=[48, 96, 192, 384], metric=False)
m.load_state_dict(torch.load(sys.argv[2], map_location='cpu'), strict=True)
m = m.to('cuda').eval()
frames, fps = read_video_frames(sys.argv[3], -1, -1, max_res)
depths, _ = m.infer_video_depth(frames, fps, input_size=518, device='cuda', fp32=False)
np.save(sys.argv[4], np.asarray(depths, dtype=np.float16))
"""


def stage4_video_depth_anything(work_video, depth_out_dir, max_res=VDA_MAX_RES):
    """VDA v1.3.1 through its Python API in a subprocess: depth array only (max_res=960 -> 540x960, no _src/_vis videos)."""
    os.makedirs(depth_out_dir, exist_ok=True)
    out_npy = os.path.join(depth_out_dir, "depths.npy")
    ckpt = os.path.join(VDA_DIR, "checkpoints", "video_depth_anything_vits.pth")
    run_cmd_stream([sys.executable, "-u", "-c", _VDA_SCRIPT, VDA_DIR, ckpt, work_video, out_npy, str(int(max_res))], cwd=VDA_DIR)
    depths = np.load(out_npy).astype(np.float32)
    d_min, d_max = float(np.percentile(depths, 2)), float(np.percentile(depths, 98))
    return np.clip((depths - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)


def measure_subject_depth_both(matte_iter, depths_norm, n_frames):
    """Single-pass per-frame median and 90th-percentile subject depth (streams matte once, O(1) RAM)."""
    z_med = np.zeros(n_frames, dtype=np.float32)
    z_p90 = np.zeros(n_frames, dtype=np.float32)
    last_med, last_p90, count = 0.25, 0.25, 0
    for i, a in enumerate(matte_iter):
        if i >= n_frames:
            break
        d = depths_norm[min(i, len(depths_norm) - 1)]
        dh, dw = d.shape
        fg = d[cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA) > 0.55]
        if fg.size > 100:
            last_med = float(np.median(fg))
            last_p90 = float(np.percentile(fg, 90))
        z_med[i] = last_med
        z_p90[i] = last_p90
        count += 1
    assert count == n_frames, f"ABORT: Matte frame count mismatch (matte={count}, source={n_frames})."
    return z_med, z_p90


def measure_subject_depth(matte_iter, depths_norm, n_frames, percentile=None):
    """Per-frame subject depth: median (default) or a high percentile (head / paws first). Holds the last value."""
    z = np.zeros(n_frames, dtype=np.float32)
    last_val, count = 0.25, 0
    for i, a in enumerate(matte_iter):
        if i >= n_frames:
            break
        d = depths_norm[min(i, len(depths_norm) - 1)]
        dh, dw = d.shape
        fg = d[cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA) > 0.55]
        if fg.size > 100:
            last_val = float(np.median(fg) if percentile is None else np.percentile(fg, percentile))
        z[i] = last_val
        count += 1
    assert count == n_frames, f"ABORT: Matte frame count mismatch (matte={count}, source={n_frames})."
    return z


def subject_border_overlap(matte, border_mask, s=4):
    """Per-frame subject pixels inside the virtual-frame area (before compositing), quarter resolution."""
    bm = cv2.resize(border_mask.astype(np.uint8), (TARGET_W // s, TARGET_H // s), interpolation=cv2.INTER_NEAREST) > 0
    out = np.zeros(len(matte), dtype=np.int64)
    for i in range(len(matte)):
        fr_u8 = matte.frame_u8(i) if hasattr(matte, "frame_u8") else matte.frames[i]
        small = cv2.resize(fr_u8, (TARGET_W // s, TARGET_H // s), interpolation=cv2.INTER_AREA)
        out[i] = int(np.sum((small > 127) & bm)) * s * s
    return out


def smooth_depth_curve(z, median_win=9, mean_win=7):
    """Robust temporal smoothing: centred median (kills spikes from licks / head turns), then moving average."""
    z = np.asarray(z, dtype=np.float32)
    if len(z) == 0:
        return z
    hm, ha = median_win // 2, mean_win // 2
    zm = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(z, (hm, hm), mode="edge"), median_win), axis=1)
    return np.convolve(np.pad(zm, (ha, ha), mode="edge"), np.ones(mean_win, dtype=np.float32) / mean_win,
                       mode="valid").astype(np.float32)


def calibrate_z_frame(z_smooth, manual_z, default_z, auto_depth, quiet=False):
    """Returns (z_frame, mode). Auto: z_frame = 0.58 * z_start + 0.42 * z_end when the subject clearly approaches."""
    n = len(z_smooth)
    if manual_z is not None:
        return float(manual_z), "manual"
    if not auto_depth or n < 8:
        return float(default_z), "default"
    early_end = max(3, int(n * 0.16))
    late_start = int(n * 0.70)
    late_end = max(late_start + 3, int(n * 0.94))
    z_start = float(np.median(z_smooth[:early_end]))
    z_end = float(np.median(z_smooth[late_start:late_end]))
    if not quiet:
        print(f"[PROOF][OBJ-DEPTH] z_start={z_start:.3f}, z_end={z_end:.3f}", flush=True)
    if z_end > z_start + 0.06:
        return float(np.clip(0.58 * z_start + 0.42 * z_end, 0.35, 0.72)), "auto"
    return float(default_z), "default_flat_motion"


def schmitt_pop_target(z_smooth, fps, z_frame, on_margin=POP_ON_MARGIN, off_margin=POP_OFF_MARGIN,
                       min_dwell_sec=POP_MIN_DWELL_SEC, retreat_hold_sec=POP_RETREAT_HOLD_SEC, allow_retreat=True):
    """Hysteresis: pop at depth >= z_frame+on; retreat (if allowed) only after depth <= z_frame-off for retreat_hold_sec."""
    n = len(z_smooth)
    dwell = int(round(min_dwell_sec * fps))
    hold = int(round(retreat_hold_sec * fps))
    target = np.zeros(n, dtype=np.int8)
    state, last_change, below = 0, -10 ** 9, 0
    for i in range(n):
        z = z_smooth[i]
        if state == 0:
            if z >= z_frame + on_margin and i - last_change >= dwell:
                state, last_change = 1, i
        elif allow_retreat:
            below = below + 1 if z <= z_frame - off_margin else 0
            if below >= hold and i - last_change >= dwell:
                state, last_change, below = 0, i, 0
        target[i] = state
    return target


def timed_pop_target(n_frames, fps, pop_t, pop_end_t=None):
    t = np.arange(n_frames) / float(fps)
    target = (t >= float(pop_t)).astype(np.int8)
    if pop_end_t is not None:
        target[t >= float(pop_end_t)] = 0
    return target


def border_touch_target(overlap_px, z_smooth, fps, z_frame, ramp_sec=POP_RAMP_SEC, touch_px=BORDER_TOUCH_PX):
    """Pops so the fade completes as the subject first touches the frame while approaching (no line showing through)."""
    n = len(overlap_px)
    target = np.zeros(n, dtype=np.int8)
    ramp = int(round(ramp_sec * fps))
    for i in range(n):
        if overlap_px[i] >= touch_px and (z_smooth is None or z_smooth[i] >= z_frame - POP_OFF_MARGIN):
            target[max(0, i - ramp):] = 1
            break
    return target


def target_to_eased_pop(target, fps, ramp_sec=POP_RAMP_SEC):
    """0/1 pop-state sequence -> eased opacity ramp (smoothstep). ramp_sec=0 -> instant switch."""
    if ramp_sec <= 0:
        return np.asarray(target, dtype=np.float32)
    step = 1.0 / max(1.0, ramp_sec * fps)
    p, lin = 0.0, np.zeros(len(target), dtype=np.float32)
    for i, t in enumerate(target):
        if t > p:
            p = min(1.0, p + step)
        elif t < p:
            p = max(0.0, p - step)
        lin[i] = p
    return (lin * lin * (3.0 - 2.0 * lin)).astype(np.float32)


def count_transitions(target):
    t = np.asarray(target).astype(np.int8)
    return int(np.sum(t[1:] != t[:-1])) if len(t) > 1 else 0


def _first_on_sec(target, fps):
    return round(int(np.argmax(target > 0)) / fps, 3) if np.any(target > 0) else None


def build_pop_schedule(z_cat, fps, manual_z, default_z, auto_depth, pop_t=None, pop_end_t=None, ramp_sec=POP_RAMP_SEC,
                       allow_retreat=False, trigger=DEFAULT_POP_TRIGGER, z_p90=None, overlap_px=None):
    """
    Pure (unit-tested). Returns (obj_pop float32[N], z_frame, info). Every available trigger's start time is reported
    in info["candidates"] so the most natural one can be chosen on real footage (planb_config pop_trigger / pop_t).
    """
    n = len(z_cat) if z_cat is not None else len(overlap_px)
    candidates, z_frame, z_mode = {}, float(manual_z if manual_z is not None else default_z), "manual_or_default"
    z_med_s = None
    if z_cat is not None:
        z_med_s = smooth_depth_curve(z_cat)
        z_frame, z_mode = calibrate_z_frame(z_med_s, manual_z, default_z, auto_depth)
        candidates["median"] = schmitt_pop_target(z_med_s, fps, z_frame, allow_retreat=allow_retreat)
        if z_p90 is not None:
            z90_s = smooth_depth_curve(z_p90)
            zf90, _ = calibrate_z_frame(z90_s, manual_z, default_z, auto_depth, quiet=True)
            candidates["p90"] = schmitt_pop_target(z90_s, fps, zf90, allow_retreat=allow_retreat)
    if overlap_px is not None:
        candidates["border_touch"] = border_touch_target(overlap_px, z_med_s, fps, z_frame, ramp_sec)
    if pop_t is not None:
        candidates["manual"] = timed_pop_target(n, fps, pop_t, pop_end_t)
        trigger = "manual"
    if trigger not in candidates:
        fallback = "median" if "median" in candidates else next(iter(candidates))
        print(f"[WARN][POP] trigger '{trigger}' unavailable -> using '{fallback}'", flush=True)
        trigger = fallback
    target = candidates[trigger]
    pop = target_to_eased_pop(target, fps, ramp_sec)
    info = {
        "pop_mode": trigger,
        "z_frame": round(float(z_frame), 4),
        "z_frame_mode": z_mode,
        "pop_transitions": count_transitions(target),
        "pop_start_sec": _first_on_sec(target, fps),
        "ramp_sec": ramp_sec,
        "allow_retreat": allow_retreat,
        "candidates_start_sec": {k: _first_on_sec(v, fps) for k, v in candidates.items()},
    }
    print(f"[PROOF][POP] trigger={trigger} z_frame={z_frame:.3f} transitions={info['pop_transitions']} "
          f"start={info['pop_start_sec']}s | candidates={info['candidates_start_sec']}", flush=True)
    return pop, z_frame, info


# =========================================================================================================
# Stage-level disk cache & subprocess isolation (v4.5.0)
# =========================================================================================================
_ORIG_STAGE_FUNCS = (stage2_birefnet_first_mask, stage3_temporal_matting, stage4_video_depth_anything)


def _stages_are_monkeypatched():
    return (stage2_birefnet_first_mask, stage3_temporal_matting, stage4_video_depth_anything) != _ORIG_STAGE_FUNCS


def episode_cache_dir(ep, cache_root=None):
    root = cache_root or CACHE_ROOT_DIR or os.path.join(WORK_DIR, "cache")
    return os.path.join(root, ep)


def _hash_dict(d):
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def stage_cache_keys(spec, matting_engine):
    """
    Per-stage cache fingerprints. Downstream keys chain upstream keys so:
      - Changing pop_t / pop_trigger / tech / BGM / cover_t reuses Stages 1-4 immediately (0 GPU work).
      - Changing source_video invalidates Stages 1-4 automatically.
      - Changing sr_strength invalidates Stages 1-4; changing matting_engine invalidates Stages 3-4 only.
    """
    probe = spec.get("probe") or {}
    s1 = _hash_dict({
        "v": "4.5",
        "source_sha256": spec.get("source_sha256"),
        "sr_strength": round(float(spec.get("sr_strength", DEFAULT_SR_STRENGTH)), 4),
        "stage1_mode": plan_stage1(probe, spec.get("sr_strength", DEFAULT_SR_STRENGTH)) if probe else "unknown",
        "esrgan_url": PINNED_DEPS["esrgan_url"],
    })
    s2 = _hash_dict({
        "stage1": s1,
        "birefnet_repo": PINNED_DEPS["birefnet_repo"],
        "birefnet_rev": PINNED_DEPS["birefnet_rev"],
    })
    s3 = _hash_dict({
        "stage2": s2,
        "matting_engine": matting_engine,
        "matanyone2_ref": PINNED_DEPS["matanyone2_ref"],
        "matanyone1_ref": PINNED_DEPS["matanyone1_ref"],
        "matanyone2_hf": PINNED_DEPS["matanyone2_hf"],
        "matanyone2_hf_rev": PINNED_DEPS["matanyone2_hf_rev"],
        "matanyone1_hf": PINNED_DEPS["matanyone1_hf"],
        "matanyone1_hf_rev": PINNED_DEPS["matanyone1_hf_rev"],
        "warmup": N_WARMUP,
        "r_erode": R_ERODE,
        "r_dilate": R_DILATE,
    })
    s4 = _hash_dict({
        "stage3": s3,
        "vda_ref": PINNED_DEPS["vda_ref"],
        "vda_hf": PINNED_DEPS["vda_hf"],
        "vda_hf_rev": PINNED_DEPS["vda_hf_rev"],
        "vda_max_res": VDA_MAX_RES,
    })
    return {"stage1": s1, "stage2": s2, "stage3": s3, "stage4": s4}


def _done_path(cache_dir, stage_name):
    return os.path.join(cache_dir, f"{stage_name}.done.json")


def _read_stage_done(cache_dir, stage_name, expected_key):
    p = _done_path(cache_dir, stage_name)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("cache_key") != expected_key:
            return None
        return data
    except Exception:
        return None


def _write_stage_done(cache_dir, stage_name, payload):
    os.makedirs(cache_dir, exist_ok=True)
    p = _done_path(cache_dir, stage_name)
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def _exec_stage1(job):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    probe = spec["probe"]
    key = job["cache_keys"]["stage1"]
    first_png = os.path.join(cache_dir, "first_frame.png")
    cached = _read_stage_done(cache_dir, "stage1", key)
    if cached and os.path.isfile(cached.get("work_video", "")) and os.path.isfile(first_png):
        print(f"[PROOF][CACHE-HIT] {spec['episode']} stage1 -> {os.path.basename(cached['work_video'])}", flush=True)
        return cached, True
    os.makedirs(cache_dir, exist_ok=True)
    ts = time.time()
    out_mp4 = os.path.join(cache_dir, "stage1_1080.mp4")
    work_video, fps, n_frames, first_bgr, sr_info = stage1_prepare_video(
        spec["source_video"], out_mp4, probe, spec["sr_strength"]
    )
    assert n_frames == probe["frames"], f"ABORT: Stage 1 produced {n_frames} frames, source has {probe['frames']}."
    ok_w = cv2.imwrite(first_png, first_bgr, [int(cv2.IMWRITE_PNG_COMPRESSION), 1])
    assert ok_w, f"Failed writing {first_png}"
    data = {
        "cache_key": key,
        "work_video": work_video,
        "first_frame_png": first_png,
        "fps": float(fps),
        "n_frames": int(n_frames),
        "sr_info": sr_info,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    _write_stage_done(cache_dir, "stage1", data)
    return data, False


def _exec_stage2(job, s1):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    key = job["cache_keys"]["stage2"]
    mask_png = os.path.join(cache_dir, "first_mask.png")
    cached = _read_stage_done(cache_dir, "stage2", key)
    if cached and os.path.isfile(mask_png):
        print(f"[PROOF][CACHE-HIT] {spec['episode']} stage2 -> first_mask.png", flush=True)
        return cached, True
    first_bgr = cv2.imread(s1["first_frame_png"], cv2.IMREAD_COLOR)
    assert first_bgr is not None, f"Cannot read cached first frame: {s1['first_frame_png']}"
    ts = time.time()
    _, birefnet_rev = stage2_birefnet_first_mask(first_bgr, mask_png)
    data = {
        "cache_key": key,
        "mask_png": mask_png,
        "birefnet_rev": birefnet_rev,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    _write_stage_done(cache_dir, "stage2", data)
    return data, False


def _exec_stage3(job, s1, s2):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    key = job["cache_keys"]["stage3"]
    n_frames = int(s1["n_frames"])
    pha_dir = os.path.join(cache_dir, "pha")
    cached = _read_stage_done(cache_dir, "stage3", key)
    if cached and os.path.isdir(pha_dir):
        try:
            matte_src = validate_png_matte_dir(pha_dir, n_frames, verify_decode=True)
            print(f"[PROOF][CACHE-HIT] {spec['episode']} stage3 -> {n_frames} lossless PNGs in pha/", flush=True)
            return cached, matte_src, True
        except Exception as e:
            print(f"[WARN][CACHE] {spec['episode']} stage3 cache invalid ({e}); re-running matting.", flush=True)
    ts = time.time()
    mat_out = os.path.join(cache_dir, "mat_out")
    if stage3_temporal_matting is _ORIG_STAGE_FUNCS[1]:
        matte_src, matting_info = stage3_temporal_matting(
            s1["work_video"], s2["mask_png"], mat_out, n_frames,
            engine=job["matting_engine"],
            out_pha_dir=pha_dir,
            allow_upstream_fallback=bool(job.get("allow_upstream_matting_fallback", False)),
        )
    else:
        # Monkeypatched test hook (keeps exact 5-arg v4.4 signature)
        matte_src, matting_info = stage3_temporal_matting(
            s1["work_video"], s2["mask_png"], mat_out, n_frames, job["matting_engine"]
        )
    assert len(matte_src) == n_frames, f"ABORT: matte has {len(matte_src)} frames, video has {n_frames}."
    has_disk_pha = isinstance(matte_src, DiskMatteSource)
    data = {
        "cache_key": key,
        "pha_dir": pha_dir if has_disk_pha else None,
        "n_frames": n_frames,
        "matte_info": matte_src.info,
        "matting_info": matting_info,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    if has_disk_pha:
        _write_stage_done(cache_dir, "stage3", data)
    print(f"[PROOF][MATTE] source={matte_src.kind} frames={len(matte_src)} engine={matting_info['engine']} mode={matting_info['mode']}", flush=True)
    return data, matte_src, False


def _exec_stage4(job, s1, s3, matte_src=None):
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    key = job["cache_keys"]["stage4"]
    n_frames = int(s1["n_frames"])
    depth_json = os.path.join(cache_dir, "stage4_depth.json")
    cached = _read_stage_done(cache_dir, "stage4", key)
    if cached and os.path.isfile(depth_json):
        print(f"[PROOF][CACHE-HIT] {spec['episode']} stage4 -> stage4_depth.json", flush=True)
        return cached, True
    if matte_src is None:
        matte_src = validate_png_matte_dir(s3["pha_dir"], n_frames, verify_decode=False)
    ts = time.time()
    vda_out = os.path.join(cache_dir, "vda_out")
    if stage4_video_depth_anything is _ORIG_STAGE_FUNCS[2]:
        depths_norm = stage4_video_depth_anything(s1["work_video"], vda_out, max_res=VDA_MAX_RES)
    else:
        depths_norm = stage4_video_depth_anything(s1["work_video"], vda_out)
    assert len(depths_norm) == n_frames, f"ABORT: depth has {len(depths_norm)} frames, video has {n_frames}."
    z_med, z_p90 = measure_subject_depth_both(iter(matte_src), depths_norm, n_frames)
    del depths_norm
    shutil.rmtree(vda_out, ignore_errors=True)      # discard raw depths.npy immediately (only curves are needed)
    gc.collect()
    vda_ckpt_path = os.path.join(VDA_DIR, "checkpoints", "video_depth_anything_vits.pth")
    curves = {
        "z_med": [round(float(x), 6) for x in z_med],
        "z_p90": [round(float(x), 6) for x in z_p90],
        "depth_frames": n_frames,
    }
    tmp = f"{depth_json}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(curves, f)
    os.replace(tmp, depth_json)
    data = {
        "cache_key": key,
        "depth_json": depth_json,
        "depth_frames": n_frames,
        "vda_max_res": VDA_MAX_RES,
        "vda_git_sha": get_git_head_sha(VDA_DIR),
        "vda_ckpt_sha256": sha256_file(vda_ckpt_path) if os.path.exists(vda_ckpt_path) else None,
        "elapsed_sec": round(time.time() - ts, 1),
    }
    _write_stage_done(cache_dir, "stage4", data)
    return data, False


def _export_suspect_triptychs_from_files(work_video, out_mp4, matte, suspect_details, out_dir,
                                         max_triptychs=MAX_SUSPECT_TRIPTYCHS):
    """Export full-res [Raw | Alpha | Composited] triptychs only for flagged suspect frame indices (O(1) RAM)."""
    if not suspect_details:
        return []
    selected = suspect_details[:max_triptychs]
    cap_raw = cv2.VideoCapture(work_video)
    cap_cmp = cv2.VideoCapture(out_mp4)
    paths = []
    try:
        for item in selected:
            idx = int(item["frame"])
            cap_raw.set(cv2.CAP_PROP_POS_FRAMES, idx)
            cap_cmp.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok_r, raw_fr = cap_raw.read()
            ok_c, cmp_fr = cap_cmp.read()
            if not ok_r or not ok_c:
                continue
            alp = matte.alpha(idx)
            paths.append(export_suspect_triptych(idx, raw_fr, alp, cmp_fr, item["reasons"], out_dir))
    finally:
        cap_raw.release()
        cap_cmp.release()
    return paths


def _exec_stage5(job, s1, s2, s3, s4, matte_src=None):
    """Lightweight O(1)-RAM streaming 1080P compositing, full-frame 100% QC, frame-indexed fixes, audio loudnorm, cover & delivery."""
    t_stage5 = time.time()
    spec = job["spec"]
    ep, fdir, tech, in_mp4 = spec["episode"], spec["folder"], spec["tech"], spec["source_video"]
    probe = spec["probe"]
    cache_dir = job["cache_dir"]
    bgm_dir = job["bgm_dir"]
    matting_engine = job["matting_engine"]
    auto_depth = bool(job["auto_depth"])
    render_key_value = job.get("render_key")
    env_meta = job.get("env_meta") or {}
    timings = dict(job.get("timings") or {})

    m_num = re.search(r"(\d+)$", ep)
    ep_seed = int(m_num.group(1)) if m_num else sum(ord(c) for c in ep)
    finals = deliverable_paths(fdir, ep, spec["expected_duration_sec"])
    review_final_dir = os.path.join(fdir, f"{ep}-全帧复核")
    stage_dir = os.path.join(cache_dir, "stage")
    if os.path.exists(stage_dir):
        shutil.rmtree(stage_dir)
    os.makedirs(stage_dir, exist_ok=True)
    stage = {k: os.path.join(stage_dir, os.path.basename(v)) for k, v in finals.items()}
    stage_review_dir = os.path.join(stage_dir, f"{ep}-全帧复核")

    work_video = s1["work_video"]
    fps = float(s1["fps"])
    n_frames = int(s1["n_frames"])
    sr_info = s1["sr_info"]
    dur_sec = n_frames / fps

    border_mask = get_frame_border_mask(tech)
    z_thresh = spec["manual_z"] if spec["manual_z"] is not None else spec["default_z"]
    matte = matte_src
    birefnet_rev = s2["birefnet_rev"] if s2 else None
    matting_info = s3["matting_info"] if s3 else None

    if matte is None:
        assert s3 and s3.get("pha_dir"), f"Missing cached PNG matte directory for {ep}"
        matte = validate_png_matte_dir(s3["pha_dir"], n_frames, verify_decode=True)
    overlap_pre = subject_border_overlap(matte, border_mask)
    z_med = z_p90 = None
    if spec["pop_t"] is None and s4 and os.path.isfile(s4.get("depth_json", "")):
        with open(s4["depth_json"], "r", encoding="utf-8") as f:
            curves = json.load(f)
        z_med = np.asarray(curves["z_med"], dtype=np.float32)
        z_p90 = np.asarray(curves["z_p90"], dtype=np.float32)
    elif spec["pop_t"] is not None:
        print(f"[PROOF][STAGE4] Manual pop_t={spec['pop_t']}s -> depth estimation skipped.", flush=True)
    obj_pop, z_thresh, pop_info = build_pop_schedule(
        z_med, fps, spec["manual_z"], spec["default_z"], auto_depth, pop_t=spec["pop_t"], pop_end_t=spec["pop_end_t"],
        ramp_sec=spec["pop_ramp_sec"], allow_retreat=spec["pop_allow_retreat"], trigger=spec["pop_trigger"],
        z_p90=z_p90, overlap_px=overlap_pre)

    fixes_by_frame, fixes_meta = load_frame_fixes(fdir, n_frames, explicit_path=job.get("frame_fixes_path"))
    if fixes_meta["fixed_frames"]:
        print(f"[PROOF][FRAME-FIXES] {ep}: loaded {fixes_meta['rule_count']} rule(s) covering "
              f"{len(fixes_meta['fixed_frames'])} frame(s): {fixes_meta['fixed_frames'][:20]}", flush=True)

    # ---- encode graph ------------------------------------------------------------------------------------
    bgm_path = pick_bgm_track(bgm_dir, ep, ep_seed)
    loudnorm_on = bool(spec.get("loudnorm_enabled", True))
    target_lufs = float(spec.get("target_lufs", TARGET_LUFS))
    a_inputs, a_filter, a_map = build_audio_args(
        in_mp4, probe["has_audio"], bgm_path, dur_sec, loudnorm=loudnorm_on, target_lufs=target_lufs
    )
    ff_cmd = ["ffmpeg", "-y", "-v", "warning", "-f", "rawvideo", "-vcodec", "rawvideo",
              "-s", f"{TARGET_W}x{TARGET_H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}", "-i", "-"]
    ff_cmd += a_inputs + a_filter + a_map
    ff_cmd += ["-c:v", "libx264", "-crf", "17", "-preset", "slow", "-g", "48", "-keyint_min", "24", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", stage["mp4"]]

    overlay = build_static_overlay(tech)
    cover_windows = build_cover_windows(dur_sec, cover_t=spec["cover_t"], custom_window=spec["cover_window"])
    best_per_win = [None, None, None]

    ts = time.time()
    cap_up = cv2.VideoCapture(work_video)
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    prev_keep = prev_alpha = prev_sig = prev_ov_px = None
    edge_jitter, overlap_px_frames, frame_qc_records, thumbs_bgr = [], [], [], []
    applied_fixes_log = {}
    biref_cache = {}
    written = 0
    try:
        for i in range(n_frames):
            ret, fr = cap_up.read()
            assert ret, f"Working video ended early at frame {i}/{n_frames}"
            alpha_f32, prev_keep = refine_alpha(matte.alpha(i), prev_keep)
            sig = motion_signature(fr)
            frame_rules = fixes_by_frame.get(i)
            pop_w = float(obj_pop[i])
            applied_a = []
            if frame_rules:
                alpha_f32, pop_ovr, applied_a = apply_frame_alpha_fixes(
                    i, alpha_f32, fr, frame_rules, matte, fdir, n_frames, biref_cache=biref_cache
                )
                if pop_ovr is not None:
                    pop_w = pop_ovr
            else:
                alpha_f32 = stabilize_alpha(alpha_f32, prev_alpha, sig, prev_sig)
            if prev_alpha is not None and pop_w > 0.5:
                band = (alpha_f32 > 0.05) & (alpha_f32 < 0.95)
                if band.any():
                    edge_jitter.append(float(np.mean(np.abs(alpha_f32[band] - prev_alpha[band]))))
            comp, _, eff_a, ov_px = composite_depth_3d(
                fr, alpha_f32, None, tech, z_thresh, border_mask=border_mask,
                obj_pop_weight=pop_w, overlay=overlay, linear=spec["composite_linear"], return_overlap_px=True)
            applied_c = []
            if frame_rules:
                comp, applied_c = apply_frame_comp_fixes(i, comp, frame_rules, fdir)
            if applied_a or applied_c:
                applied_fixes_log[str(i)] = applied_a + applied_c

            rec = analyze_frame_qc(i, fps, alpha_f32, prev_alpha, eff_a, border_mask, ov_px, prev_ov_px, pop_w)
            frame_qc_records.append(rec)
            thumbs_bgr.append(cv2.resize(comp, (REVIEW_THUMB_W, REVIEW_THUMB_H), interpolation=cv2.INTER_AREA))
            overlap_px_frames.append(ov_px)
            prev_alpha, prev_sig, prev_ov_px = alpha_f32, sig, ov_px

            proc.stdin.write(np.ascontiguousarray(comp).tobytes())
            written += 1

            t_sec = i / fps
            for wi, (ta, tb) in enumerate(cover_windows):
                if ta <= t_sec < tb and (i % 3 == 0):
                    sc, crop_y, metrics = score_cover_crops(comp, alpha_f32, eff_a, border_mask, tech)
                    if best_per_win[wi] is None or sc > best_per_win[wi][0]:
                        best_per_win[wi] = (sc, t_sec, comp[crop_y:crop_y + COVER_H].copy(), metrics)
            if i % 48 == 0:
                print(f"  [HEARTBEAT][COMPOSITE] {i}/{n_frames} frames...", flush=True)
    finally:
        cap_up.release()
        proc.stdin.close()
        proc.wait()
        if biref_cache:
            biref_cache.clear()
            free_vram()
    assert proc.returncode == 0, f"ffmpeg failed on {ep}"
    assert written == n_frames, f"ABORT: wrote {written} frames, expected {n_frames}"
    timings["composite_sec"] = round(time.time() - ts, 1)
    timings["composite_ms_per_frame"] = round(1000 * timings["composite_sec"] / max(1, n_frames), 1)

    # ---- v4.6.0 full-frame 100% QC report, numbered review sheets & suspect triptychs --------------------
    frame_qc = summarize_frame_qc(ep, frame_qc_records)
    sheet_paths = build_all_frame_review_sheets(
        thumbs_bgr, stage_review_dir,
        suspect_set=frame_qc["suspect_frames"],
        fixed_set=fixes_meta["fixed_frames"],
    )
    del thumbs_bgr
    triptych_paths = _export_suspect_triptychs_from_files(
        work_video, stage["mp4"], matte, frame_qc["suspect_details"],
        os.path.join(stage_review_dir, "suspects"),
    )
    frame_qc["review_sheets"] = [os.path.basename(p) for p in sheet_paths]
    frame_qc["suspect_triptychs"] = [os.path.basename(p) for p in triptych_paths]
    with open(stage["frame_qc"], "w", encoding="utf-8") as f:
        json.dump(frame_qc, f, ensure_ascii=False, indent=2)
    print(f"[PROOF][FRAME-QC] {ep}: audited {frame_qc['total_frames']}/{n_frames} frames (100%) | "
          f"suspects={frame_qc['suspect_count']} {frame_qc['suspect_frames'][:15]} | "
          f"sheets={len(sheet_paths)} | triptychs={len(triptych_paths)}", flush=True)

    valid_cands = [c for c in best_per_win if c is not None]
    cover_cand_meta = []
    if valid_cands:
        best_overall = max(valid_cands, key=lambda x: x[0])
        cv2.imwrite(stage["cover"], best_overall[2], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        tiles = []
        for idx_c, (sc, ts_c, img34, metrics) in enumerate(valid_cands, 1):
            sm = cv2.resize(img34, (540, 720), interpolation=cv2.INTER_AREA)
            cv2.putText(sm, f"#{idx_c} t={ts_c:.2f}s pop={metrics['visible_pop_px']}px", (16, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            tiles.append(sm)
            cover_cand_meta.append({"index": idx_c, "time_sec": round(ts_c, 3), **metrics})
        cv2.imwrite(stage["cover3"], np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    pop_vis = summarize_pop_visibility(overlap_px_frames, fps, spec["qc_min_pop_frame_px"])
    qc_report = run_automated_qc(
        ep=ep, stage_mp4=stage["mp4"], stage_qc_grid_jpg=stage["grid"],
        expected_duration_sec=spec["expected_duration_sec"], expected_fps=spec["expected_fps"],
        expected_frames=n_frames, matte_frames=len(matte), tech=tech,
        pop_transitions=pop_info.get("pop_transitions"), pop_visibility=pop_vis,
        min_pop_px=spec["qc_min_pop_px"], min_pop_sec=spec["qc_min_pop_sec"],
        extra_metrics={
            "edge_alpha_jitter_mean": round(float(np.mean(edge_jitter)), 5) if edge_jitter else 0.0,
            "edge_alpha_jitter_p95": round(float(np.percentile(edge_jitter, 95)), 5) if edge_jitter else 0.0,
            "occlusion_rule": "virtual_frame_pop_out",
            "all_frame_audit": {
                "total_frames": frame_qc["total_frames"],
                "suspect_count": frame_qc["suspect_count"],
                "suspect_frames": frame_qc["suspect_frames"],
                "review_sheets": frame_qc["review_sheets"],
                "suspect_triptychs": frame_qc["suspect_triptychs"],
            },
        },
    )

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    total_elapsed = round(time.time() - float(job.get("started_at", t_stage5)), 2)
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_git_sha": get_git_head_sha(repo_root),
        "render_key": render_key_value,
        "rendered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": total_elapsed,
        "timings": timings,
        "environment": {
            "gpu_name": env_meta.get("gpu_name", GPU_NAME),
            "vram_gb": env_meta.get("vram_gb", round(VRAM_GB, 2)),
            "host_ram_gb": _get_host_ram_gb(),
            "python_version": sys.version.split()[0],
            "torch_version": env_meta.get("torch_version"),
            "cuda_version": env_meta.get("cuda_version"),
            "ffmpeg_version": get_ffmpeg_version(),
        },
        "cache": {
            "cache_dir": cache_dir,
            "stage_isolation": bool(job.get("stage_isolation", False)),
            "cache_hits": job.get("cache_hits", {}),
            "patch_frames_mode": bool(job.get("patch_frames", False)),
        },
        "resources": env_meta.get("resources"),
        "input": {"episode": ep, "folder": os.path.basename(fdir), "source_video": os.path.basename(in_mp4),
                  "source_reason": spec["source_reason"], "source_candidates": spec["source_candidates"],
                  "source_sha256": spec.get("source_sha256"), "source_size_bytes": os.path.getsize(in_mp4),
                  "source_probe": probe, "preflight_warnings": spec.get("warnings", [])},
        "config": {"config_source": spec["config_source"], "planb_config": spec.get("config"), "tech": tech,
                   "z_thresh": round(float(z_thresh), 4), "auto_depth_enabled": bool(auto_depth and spec["manual_z"] is None),
                   "expected_duration_sec": spec["expected_duration_sec"], "expected_fps": spec["expected_fps"],
                   "cover_t": spec["cover_t"], "cover_windows": cover_windows, "composite_linear": spec["composite_linear"]},
        "super_resolution": sr_info,
        "pop": pop_info,
        "frame_fixes": {**fixes_meta, "applied": applied_fixes_log},
        "models": {"esrgan_url": PINNED_DEPS["esrgan_url"],
                   "esrgan_sha256": sha256_file(ESRGAN_PATH) if sr_info["mode"].startswith("realesrgan") and os.path.exists(ESRGAN_PATH) else None,
                   "birefnet_repo": PINNED_DEPS["birefnet_repo"], "birefnet_rev": birefnet_rev,
                   "matting_requested": matting_engine, "matting": matting_info,
                   "install_log": env_meta.get("install_log", INSTALL_LOG),
                   "vda_ref": PINNED_DEPS["vda_ref"],
                   "vda_max_res": s4.get("vda_max_res") if s4 else None,
                   "vda_git_sha": s4.get("vda_git_sha") if s4 else None,
                   "vda_ckpt_sha256": s4.get("vda_ckpt_sha256") if s4 else None},
        "matte": matte.info,
        "audio": {"source_audio": probe["has_audio"], "bgm": os.path.basename(bgm_path) if bgm_path else None,
                  "bgm_sha256": sha256_file(bgm_path) if bgm_path and os.path.exists(bgm_path) else None,
                  "bgm_gain_db": BGM_GAIN_DB, "loudnorm_enabled": loudnorm_on, "target_lufs": target_lufs,
                  "limiter_db": LIMITER_DB, "limiter_auto_level": False},
        "cover_candidates": cover_cand_meta,
        "qc": qc_report,
        "outputs": {**{k: os.path.basename(v) for k, v in finals.items()}, "review_dir": os.path.basename(review_final_dir)},
    }
    manifest["outputs"]["output_sha256"] = sha256_file(stage["mp4"]) if os.path.exists(stage["mp4"]) else None
    with open(stage["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if not qc_report["passed"]:
        failed_manifest = os.path.join(fdir, f"{ep}-render-manifest-FAILED.json")
        shutil.copy2(stage["manifest"], failed_manifest)
        raise RuntimeError(f"[QC-ABORT] {ep} failed hard QC ({qc_report['failures']}). Existing deliverables left "
                           f"UNTOUCHED. Diagnostic manifest: {failed_manifest}")

    atomic_promote([(stage[k], finals[k]) for k in ("mp4", "cover", "cover3", "grid", "frame_qc", "manifest")], require_all=True)
    if os.path.isdir(stage_review_dir):
        if os.path.exists(review_final_dir):
            shutil.rmtree(review_final_dir)
        shutil.copytree(stage_review_dir, review_final_dir)
    stale = os.path.join(fdir, f"{ep}-render-manifest-FAILED.json")
    if os.path.exists(stale):
        os.remove(stale)
    print(f"[PROOF][DONE] {ep} | v{PIPELINE_VERSION} | GPU={env_meta.get('gpu_name', GPU_NAME)} | matte={matte.kind} | "
          f"pop={pop_info.get('pop_mode')} x{pop_info.get('pop_transitions')} | suspects={frame_qc['suspect_count']} | "
          f"fixed={len(fixes_meta['fixed_frames'])} | elapsed={total_elapsed:.1f}s", flush=True)
    _write_stage_done(cache_dir, "stage5", {"cache_key": render_key_value or "stage5", "manifest_path": finals["manifest"]})
    return manifest


def _run_stage_worker(stage_name, job_path):
    """Entry point for `--run-stage`: executes one stage in an isolated subprocess, then exits so OS reclaims 100% RAM/VRAM."""
    with open(job_path, "r", encoding="utf-8") as f:
        job = json.load(f)
    cache_dir = job["cache_dir"]
    spec = job["spec"]
    keys = job["cache_keys"]
    if job.get("install_log"):
        INSTALL_LOG.update(job["install_log"])

    if stage_name == "stage1":
        if plan_stage1(spec["probe"], spec["sr_strength"]) == "realesrgan":
            verify_gpu_runtime()
        _exec_stage1(job)
        return 0
    if stage_name == "stage2":
        verify_gpu_runtime()
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        assert s1 is not None, "Stage 1 cache missing before Stage 2"
        _exec_stage2(job, s1)
        return 0
    if stage_name == "stage3":
        verify_gpu_runtime()
        configure_matanyone_paths()
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
        assert s1 is not None and s2 is not None, "Stage 1/2 cache missing before Stage 3"
        _exec_stage3(job, s1, s2)
        return 0
    if stage_name == "stage4":
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
        assert s1 is not None and s3 is not None, "Stage 1/3 cache missing before Stage 4"
        _exec_stage4(job, s1, s3)
        return 0
    if stage_name == "stage5":
        s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        assert s1 is not None, "Stage 1 cache missing before Stage 5"
        s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
        s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
        s4 = _read_stage_done(cache_dir, "stage4", keys["stage4"]) if spec["pop_t"] is None else None
        _exec_stage5(job, s1, s2, s3, s4)
        return 0
    raise ValueError(f"Unknown stage: {stage_name}")


def _collect_env_meta(monitor=None):
    torch_ver = cuda_ver = None
    try:
        import torch
        torch_ver = getattr(torch, "__version__", None)
        cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    except Exception:
        pass
    return {
        "gpu_name": GPU_NAME,
        "vram_gb": round(VRAM_GB, 2),
        "torch_version": torch_ver,
        "cuda_version": cuda_ver,
        "install_log": dict(INSTALL_LOG),
        "resources": monitor.summary() if monitor is not None else None,
    }


def _invoke_stage_subprocess(stage_name, job):
    cache_dir = job["cache_dir"]
    os.makedirs(cache_dir, exist_ok=True)
    job_path = os.path.join(cache_dir, f"_job_{stage_name}.json")
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, ensure_ascii=False)
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--run-stage", stage_name, "--stage-job", job_path]
    run_cmd_stream(cmd, env=_subprocess_env_with_repos())


# =========================================================================================================
# Episode render
# =========================================================================================================
def render_key(spec, bgm_path, matting_engine, auto_depth, repo_sha, frame_fixes_sha256=None):
    """Identity of a render: same key + passed QC + complete deliverables => reusable."""
    if frame_fixes_sha256 is None and spec.get("folder"):
        ff_p = os.path.join(spec["folder"], "frame_fixes.json")
        if os.path.isfile(ff_p):
            frame_fixes_sha256 = sha256_file(ff_p)
    payload = {
        "pipeline_version": PIPELINE_VERSION, "repo_sha": repo_sha, "source_sha256": spec.get("source_sha256"),
        "config": spec.get("config"), "tech": spec["tech"], "bgm": os.path.basename(bgm_path) if bgm_path else None,
        "bgm_sha256": sha256_file(bgm_path) if bgm_path and os.path.exists(bgm_path) else None,
        "deps": PINNED_DEPS, "matting_engine": matting_engine, "auto_depth": auto_depth,
        "loudnorm_enabled": bool(spec.get("loudnorm_enabled", True)),
        "target_lufs": float(spec.get("target_lufs", TARGET_LUFS)),
        "frame_fixes_sha256": frame_fixes_sha256,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def deliverable_paths(fdir, ep, dur_sec):
    grid = qc_grid_fps(dur_sec)
    return {
        "mp4": os.path.join(fdir, f"{ep}-最终剪辑版-B块-PlanB.mp4"),
        "cover": os.path.join(fdir, f"{ep}-封面底图-PlanB.jpg"),
        "cover3": os.path.join(fdir, f"{ep}-封面3选1-PlanB.jpg"),
        "grid": os.path.join(fdir, f"{ep}-质检拼图-{grid:g}fps.jpg"),
        "frame_qc": os.path.join(fdir, f"{ep}-frame-qc.json"),
        "manifest": os.path.join(fdir, f"{ep}-render-manifest.json"),
    }


def is_reusable(spec, key):
    paths = deliverable_paths(spec["folder"], spec["episode"], spec["expected_duration_sec"])
    if not all(os.path.exists(p) for p in paths.values()):
        return False
    try:
        with open(paths["manifest"], "r", encoding="utf-8") as f:
            m = json.load(f)
        return m.get("render_key") == key and m.get("qc", {}).get("passed") is True and \
            m.get("outputs", {}).get("output_sha256") == sha256_file(paths["mp4"])
    except Exception:
        return False


def process_episode(
    spec,
    bgm_dir,
    window_rgba=None,
    matting_engine="matanyone2",
    auto_depth=True,
    render_key_value=None,
    isolated_stages=True,
    cache_root=None,
    keep_cache=False,
    clear_cache=False,
    monitor=None,
    allow_upstream_matting_fallback=False,
    export_review_cache_flag=False,
    patch_frames=False,
    frame_fixes_path=None,
):
    t0 = time.time()
    ep, fdir, tech, in_mp4 = spec["episode"], spec["folder"], spec["tech"], spec["source_video"]
    cache_dir = episode_cache_dir(ep, cache_root=cache_root)
    if clear_cache and not patch_frames and os.path.exists(cache_dir):
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)

    # Use isolated child subprocesses in production; auto-fall back to in-process if unit tests monkeypatched stages.
    use_subproc = bool(isolated_stages) and not _stages_are_monkeypatched()
    keys = stage_cache_keys(spec, matting_engine)
    timings = {}
    cache_hits = {}

    if patch_frames:
        s1_chk = _read_stage_done(cache_dir, "stage1", keys["stage1"])
        s3_chk = _read_stage_done(cache_dir, "stage3", keys["stage3"])
        if not (s1_chk and s3_chk and os.path.isdir(s3_chk.get("pha_dir", ""))):
            review_cache_src = os.path.join(fdir, REVIEW_CACHE_DIRNAME)
            print(f"[PROOF][PATCH-FRAMES] Restoring review cache from {review_cache_src} -> {cache_dir}", flush=True)
            restore_review_cache(review_cache_src, cache_dir)

    print(f"\n================ [PLAN B v{PIPELINE_VERSION} | {GPU_NAME} | isolated={use_subproc} | patch={patch_frames}] {ep} "
          f"({os.path.basename(fdir)}, Tech={tech}, Source={os.path.basename(in_mp4)}) ================", flush=True)

    job = {
        "spec": spec,
        "bgm_dir": bgm_dir,
        "matting_engine": matting_engine,
        "auto_depth": auto_depth,
        "render_key": render_key_value,
        "cache_dir": cache_dir,
        "cache_keys": keys,
        "started_at": t0,
        "stage_isolation": use_subproc,
        "allow_upstream_matting_fallback": allow_upstream_matting_fallback,
        "install_log": dict(INSTALL_LOG),
        "patch_frames": bool(patch_frames),
        "frame_fixes_path": frame_fixes_path,
    }

    # ---- Stage 1 -----------------------------------------------------------------------------------------
    if monitor:
        monitor.set_stage(f"{ep}:stage1")
    s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
    if s1 and os.path.isfile(s1.get("work_video", "")) and os.path.isfile(s1.get("first_frame_png", "")):
        print(f"[PROOF][CACHE-HIT] {ep} stage1 -> {os.path.basename(s1['work_video'])}", flush=True)
        cache_hits["stage1"] = True
        timings["stage1_sec"] = 0.0
    else:
        if patch_frames:
            raise FileNotFoundError(f"[PATCH-FRAMES] {ep} stage1 cache missing or stale in {cache_dir}.")
        cache_hits["stage1"] = False
        ts = time.time()
        if use_subproc:
            _invoke_stage_subprocess("stage1", job)
            s1 = _read_stage_done(cache_dir, "stage1", keys["stage1"])
            assert s1 is not None, f"Stage 1 subprocess did not write stage1.done.json for {ep}"
        else:
            s1, _ = _exec_stage1(job)
        timings["stage1_sec"] = round(time.time() - ts, 1)

    matte_src = None
    # ---- Stage 2 (BiRefNet first-frame mask) -------------------------------------------------------------
    if monitor:
        monitor.set_stage(f"{ep}:stage2")
    s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
    if s2 and os.path.isfile(s2.get("mask_png", "")):
        print(f"[PROOF][CACHE-HIT] {ep} stage2 -> first_mask.png", flush=True)
        cache_hits["stage2"] = True
        timings["stage2_sec"] = 0.0
    else:
        if patch_frames:
            cache_hits["stage2"] = "skipped_patch_frames"
            timings["stage2_sec"] = 0.0
        else:
            cache_hits["stage2"] = False
            ts = time.time()
            if use_subproc:
                _invoke_stage_subprocess("stage2", job)
                s2 = _read_stage_done(cache_dir, "stage2", keys["stage2"])
                assert s2 is not None, f"Stage 2 subprocess did not write stage2.done.json for {ep}"
            else:
                s2, _ = _exec_stage2(job, s1)
            timings["stage2_sec"] = round(time.time() - ts, 1)

    # ---- Stage 3 (MatAnyone2/1 full-clip continuous streaming -> lossless PNGs on disk) ------------------
    if monitor:
        monitor.set_stage(f"{ep}:stage3")
    s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
    s3_valid = False
    if s3 and s3.get("pha_dir") and os.path.isdir(s3["pha_dir"]):
        try:
            validate_png_matte_dir(s3["pha_dir"], int(s1["n_frames"]), verify_decode=False)
            s3_valid = True
        except Exception:
            s3_valid = False
    if s3_valid:
        print(f"[PROOF][CACHE-HIT] {ep} stage3 -> {s1['n_frames']} lossless PNGs in pha/", flush=True)
        cache_hits["stage3"] = True
        timings["matting_sec"] = 0.0
    else:
        if patch_frames:
            raise FileNotFoundError(f"[PATCH-FRAMES] {ep} stage3 matte PNG cache missing or stale in {cache_dir}.")
        cache_hits["stage3"] = False
        ts = time.time()
        if use_subproc:
            _invoke_stage_subprocess("stage3", job)
            s3 = _read_stage_done(cache_dir, "stage3", keys["stage3"])
            assert s3 is not None, f"Stage 3 subprocess did not write stage3.done.json for {ep}"
        else:
            s3, matte_src, _ = _exec_stage3(job, s1, s2)
        timings["matting_sec"] = round(time.time() - ts, 1)

    # ---- Stage 4 (Video-Depth-Anything at max_res=960 -> compact stage4_depth.json) ----------------------
    s4 = None
    if spec["pop_t"] is None:
        if monitor:
            monitor.set_stage(f"{ep}:stage4")
        s4 = _read_stage_done(cache_dir, "stage4", keys["stage4"])
        if s4 and os.path.isfile(s4.get("depth_json", "")):
            print(f"[PROOF][CACHE-HIT] {ep} stage4 -> stage4_depth.json", flush=True)
            cache_hits["stage4"] = True
            timings["depth_sec"] = 0.0
        else:
            if patch_frames:
                raise FileNotFoundError(f"[PATCH-FRAMES] {ep} stage4 depth cache missing or stale in {cache_dir}.")
            cache_hits["stage4"] = False
            ts = time.time()
            if use_subproc:
                _invoke_stage_subprocess("stage4", job)
                s4 = _read_stage_done(cache_dir, "stage4", keys["stage4"])
                assert s4 is not None, f"Stage 4 subprocess did not write stage4.done.json for {ep}"
            else:
                s4, _ = _exec_stage4(job, s1, s3, matte_src=matte_src)
            timings["depth_sec"] = round(time.time() - ts, 1)
    else:
        print(f"[PROOF][STAGE4] Manual pop_t={spec['pop_t']}s -> depth estimation skipped.", flush=True)
        cache_hits["stage4"] = "skipped_manual_pop_t"

    # ---- Stage 5 (Lightweight 1-frame-at-a-time 1080P composite + full-frame QC + fixes + promote) -------
    if monitor:
        monitor.set_stage(f"{ep}:stage5")
    job["timings"] = timings
    job["cache_hits"] = cache_hits
    job["env_meta"] = _collect_env_meta(monitor=monitor)
    if use_subproc:
        _invoke_stage_subprocess("stage5", job)
        finals = deliverable_paths(fdir, ep, spec["expected_duration_sec"])
        with open(finals["manifest"], "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = _exec_stage5(job, s1, s2, s3, s4, matte_src=matte_src)

    if export_review_cache_flag:
        dst_rc = os.path.join(fdir, REVIEW_CACHE_DIRNAME)
        copied = export_review_cache(cache_dir, dst_rc)
        print(f"[PROOF][REVIEW-CACHE] Exported {len(copied)} item(s) -> {dst_rc}", flush=True)

    # On full success, clean up local episode cache unless --keep-cache was requested (on failure, cache is
    # deliberately preserved so --only-failed resumes without re-running completed GPU stages).
    if not keep_cache:
        shutil.rmtree(cache_dir, ignore_errors=True)
    return manifest


# =========================================================================================================
# Preflight / batch
# =========================================================================================================
def preflight_episodes(base_dir, episodes, cli_source_override=None, probe_sources=True):
    """
    Resolve specs and check every REAL source clip before any GPU work. Errors for one episode are collected and
    reported together; returns (specs_ok, failures_dict).
    """
    if cli_source_override and len(episodes) > 1:
        raise ValueError("--source-video can only be used when rendering a single episode.")
    specs, failures = [], {}
    print(f"\n[PLAN][PREFLIGHT] Plan B v{PIPELINE_VERSION} — validating {len(episodes)} episode(s):", flush=True)
    for ep in episodes:
        try:
            fdir = discover_episode_dir(base_dir, ep)
            spec = resolve_episode_spec(ep, fdir, cli_source_override=cli_source_override)
            if probe_sources:
                probe = probe_video(spec["source_video"])
                errors, warns = check_source_against_config(probe, spec["config"])
                ok, msg = decode_check(spec["source_video"], probe.get("frames"))
                if not ok:
                    errors.append(f"source_unreadable:{msg}")
                spec["warnings"] += warns
                if errors:
                    raise ValueError("; ".join(errors))
                spec["probe"] = probe
                if spec["expected_duration_sec"] is None:
                    spec["expected_duration_sec"] = round(probe["frames"] / probe["fps"], 4)
                if spec["expected_fps"] is None:
                    spec["expected_fps"] = probe["fps"]
                spec["source_sha256"] = sha256_file(spec["source_video"])
            print(f"  - {ep}: '{os.path.basename(fdir)}' | source='{os.path.basename(spec['source_video'])}' ({spec['source_reason']}) "
                  f"| {spec.get('probe', {}).get('width')}x{spec.get('probe', {}).get('height')} @ {spec['expected_fps']}fps "
                  f"| {spec.get('probe', {}).get('frames')} frames = {spec['expected_duration_sec']}s "
                  f"| audio={spec.get('probe', {}).get('has_audio')} | tech={spec['tech']} | trigger={spec['pop_trigger']} "
                  f"| sr={spec['sr_strength']} | loudnorm={spec['loudnorm_enabled']}({spec['target_lufs']}LUFS)", flush=True)
            for w in spec["warnings"]:
                print(f"      [WARN] {w}", flush=True)
            specs.append(spec)
        except Exception as e:
            failures[ep] = f"preflight: {e}"
            print(f"  - {ep}: [PREFLIGHT-ERROR] {e}", flush=True)
    return specs, failures


def load_batch_state(base_dir):
    p = os.path.join(base_dir, BATCH_STATE_FILE)
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"episodes": {}}


def save_batch_state(base_dir, state):
    p = os.path.join(base_dir, BATCH_STATE_FILE)
    tmp = p + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def main():
    parser = argparse.ArgumentParser(description=f"Plan B v{PIPELINE_VERSION} Naked-Eye 3D Renderer")
    parser.add_argument("--episodes", nargs="*", default=[])
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--bgm-dir", default=DEFAULT_BGM_DIR)
    parser.add_argument("--matting-engine", choices=["matanyone2", "matanyone1"], default="matanyone2")
    parser.add_argument("--no-auto-depth", action="store_true")
    parser.add_argument("--source-video", default=None, help="Optional explicit raw clip (single-episode only)")
    parser.add_argument("--preflight-only", action="store_true", help="Check sources/specs and exit (no GPU)")
    parser.add_argument("--only-failed", action="store_true", help="Re-run only episodes that failed in the last batch")
    parser.add_argument("--force", action="store_true", help="Re-render even if an identical passed render exists")
    parser.add_argument("--check-streaming-matting", action="store_true",
                        help="Compare streaming vs upstream MatAnyone on the first 36 frames of the first episode, then exit")
    # v4.5 stage-cache, isolation & observability controls
    parser.add_argument("--cache-dir", default=None, help="Stage disk cache root (default: WORK_DIR/cache)")
    parser.add_argument("--keep-cache", action="store_true", help="Preserve per-stage disk cache after an episode passes")
    parser.add_argument("--clear-cache", action="store_true", help="Clear existing per-stage disk cache before rendering")
    parser.add_argument("--no-stage-isolation", action="store_true", help="Run all stages in-process instead of child subprocesses")
    parser.add_argument("--allow-upstream-matting-fallback", action="store_true",
                        help="Opt-in fallback to high-RAM upstream MatAnyone.process_video if streaming fails")
    parser.add_argument("--monitor-log", default=None, help="Write 5s RAM/VRAM/disk resource probe to this file")
    parser.add_argument("--monitor-interval", type=float, default=5.0, help="Resource probe interval in seconds (default 5.0)")
    # v4.6 frame-indexed review & repair controls
    parser.add_argument("--export-review-cache", action="store_true",
                        help="Persist Stage 1-4 cache into {ep_folder}/_review_cache for future fast --patch-frames")
    parser.add_argument("--patch-frames", action="store_true",
                        help="Fast frame-indexed repair mode: restore _review_cache, apply frame_fixes.json, re-composite Stage 5 only (CPU-only unless re_segment_birefnet is used)")
    parser.add_argument("--frame-fixes", default=None,
                        help="Optional explicit path to frame_fixes.json (single-episode only)")
    # Internal worker dispatch for isolated stage subprocesses
    parser.add_argument("--run-stage", choices=["stage1", "stage2", "stage3", "stage4", "stage5"], default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--stage-job", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.run_stage:
        assert args.stage_job, "--run-stage requires --stage-job"
        return _run_stage_worker(args.run_stage, args.stage_job)

    state = load_batch_state(args.base_dir)
    episodes = list(args.episodes)
    if args.only_failed:
        failed_before = [ep for ep, st in state.get("episodes", {}).items() if st.get("status") != "passed"]
        episodes = [ep for ep in (episodes or failed_before) if ep in failed_before]
        print(f"[PLAN] --only-failed -> {episodes}", flush=True)
    if not episodes:
        print("[PLAN] Nothing to render.", flush=True)
        return 0
    if args.frame_fixes and len(episodes) > 1:
        raise ValueError("--frame-fixes can only be used when rendering a single episode.")

    specs, failures = preflight_episodes(args.base_dir, episodes, cli_source_override=args.source_video)
    if args.preflight_only:
        print(f"[PLAN][PREFLIGHT] {'OK' if not failures else 'FAILED: ' + json.dumps(failures, ensure_ascii=False)} "
              f"(preflight-only, no GPU run).", flush=True)
        return 1 if failures else 0

    # Determine if GPU is actually required (pure CPU --patch-frames skips GPU check & pip deps!)
    needs_gpu = not args.patch_frames
    if args.patch_frames:
        for spec in specs:
            _, fm = load_frame_fixes(spec["folder"], int(spec["probe"]["frames"]), explicit_path=args.frame_fixes)
            if fm["needs_gpu"]:
                needs_gpu = True
                break

    monitor = ResourceMonitor(log_path=args.monitor_log, interval_sec=args.monitor_interval, work_dir=args.cache_dir or WORK_DIR)
    if args.monitor_log:
        monitor.start()
        print(f"[PROOF][MONITOR] Logging RAM/VRAM/Disk every {args.monitor_interval:g}s -> {args.monitor_log}", flush=True)

    try:
        if needs_gpu:
            monitor.set_stage("gpu_check_and_deps")
            verify_gpu_runtime()
            ensure_dependencies(args.matting_engine)
        else:
            print("[PROOF][PATCH-FRAMES] Pure CPU frame-indexed repair mode (0 GPU required).", flush=True)
        repo_sha = get_git_head_sha(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

        if args.check_streaming_matting and specs:
            spec = specs[0]
            work = os.path.join(WORK_DIR, "_equiv")
            os.makedirs(work, exist_ok=True)
            video, _, _, first, _ = stage1_prepare_video(spec["source_video"], os.path.join(work, "up1080.mp4"), spec["probe"], spec["sr_strength"])
            mask_png, _ = stage2_birefnet_first_mask(first, os.path.join(work, "mask.png"))
            stats = verify_streaming_matting(video, mask_png, work, args.matting_engine)
            return 0 if stats["equivalent"] else 1

        results = {ep: {"status": "failed", "error": err} for ep, err in failures.items()}
        for spec in specs:
            ep = spec["episode"]
            bgm = pick_bgm_track(args.bgm_dir, ep, int(re.search(r"(\d+)$", ep).group(1)) if re.search(r"(\d+)$", ep) else sum(ord(c) for c in ep))
            ff_sha = sha256_file(args.frame_fixes) if (args.frame_fixes and os.path.isfile(args.frame_fixes)) else None
            key = render_key(spec, bgm, args.matting_engine, not args.no_auto_depth, repo_sha, frame_fixes_sha256=ff_sha)
            if not args.force and not args.patch_frames and is_reusable(spec, key):
                print(f"[PLAN] {ep}: identical passed render already delivered -> reused (use --force to re-render).", flush=True)
                results[ep] = {"status": "passed", "reused": True, "render_key": key}
                continue
            try:
                process_episode(
                    spec,
                    args.bgm_dir,
                    None,
                    args.matting_engine,
                    not args.no_auto_depth,
                    render_key_value=key,
                    isolated_stages=not args.no_stage_isolation,
                    cache_root=args.cache_dir,
                    keep_cache=args.keep_cache,
                    clear_cache=args.clear_cache,
                    monitor=monitor if args.monitor_log else None,
                    allow_upstream_matting_fallback=args.allow_upstream_matting_fallback,
                    export_review_cache_flag=args.export_review_cache,
                    patch_frames=args.patch_frames,
                    frame_fixes_path=args.frame_fixes,
                )
                results[ep] = {"status": "passed", "render_key": key}
            except Exception as e:
                results[ep] = {"status": "failed", "error": str(e), "traceback": traceback.format_exc()}
                print(f"[ERROR] {ep} failed (stage cache preserved for --only-failed resume):\n{traceback.format_exc()}", flush=True)
                free_vram()
            finally:
                state.setdefault("episodes", {})[ep] = {**results[ep], "pipeline_version": PIPELINE_VERSION,
                                                        "updated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
                save_batch_state(args.base_dir, state)

        print("\n[PROOF][BATCH-SUMMARY]", flush=True)
        for ep in episodes:
            r = results.get(ep, {"status": "skipped"})
            print(f"  {ep}: {r['status'].upper()}{' (reused)' if r.get('reused') else ''}{' - ' + r['error'].splitlines()[0] if r.get('error') else ''}", flush=True)
        if args.monitor_log:
            print(f"[PROOF][RESOURCES] {monitor.summary()}", flush=True)
        n_fail = sum(1 for r in results.values() if r["status"] != "passed")
        print(f"[PROOF][COMPLETE] Plan B v{PIPELINE_VERSION} on {GPU_NAME}: {len(results) - n_fail} passed, {n_fail} failed."
              + (" Re-run failures with --only-failed." if n_fail else ""), flush=True)
        return 1 if n_fail else 0
    finally:
        if args.monitor_log:
            monitor.stop()


if __name__ == "__main__":
    sys.exit(main())
