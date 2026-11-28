#!/usr/bin/env python3
"""
Plan B v4.3.0 Maximum-Quality Naked-Eye 3D Renderer

v4.3.0 fixes for "pop-out flickers / jumps" and "pop-out edges look dark and blurry":
  - Lossless matte: MatAnyone is asked for per-frame PNGs (save_image=True) instead of reading its lossy
    imageio MP4 (quality=7, macroblock-padded to 1088px), which blurred and block-quantised fur edges.
  - Foreground colour decontamination (Forte & Pitie blur-fusion) before compositing onto bars / frames:
    edge pixels no longer drag the old background colour onto black bars (dark halo).
    Pixels inside the open window are left untouched.
  - Gentle matte refinement (refine_alpha): no (alpha-0.10)/0.62 stretch that cut whiskers and amplified
    edge noise; only the interior core is made solid; small paw / tail components are kept when they were kept
    in the previous frame (temporal hysteresis); feathered keep mask. Static matte pixels are EMA-stabilised.
  - Pop-out hysteresis state machine (pop / retreat thresholds, min dwell, retreat hold, eased ramp) instead of
    the 0.07-wide depth ramp, or a deterministic `pop_t` from planb_config.json. Hard QC on pop transitions.
  - Super-resolution shimmer control: native 1080p sources skip Real-ESRGAN; otherwise Real-ESRGAN is blended
    with bicubic (`sr_strength`, default 0.7). Near-lossless (CRF 6) intermediate.

Plan B v4.1.2 Maximum-Quality Naked-Eye 3D Renderer (L4 Primary -> A100 Fallback after 2x L4 check; T4 Banned)
Upgrades in v4.1.x (addressing P0-1 .. P1-5, Colab torchvision >= 0.24 compat, and T4 RAM OOM guard):
  - P0-1: Align MatAnyone/MatAnyone2 ImageIO macroblock-padded masks (e.g. 1088x1920 -> 1080x1920)
          and assert matte + depth resolution and frame counts BEFORE compositing.
  - P0-2: Hard machine QC assertions (1080x1920, yuv420p, native fps, expected duration, audio stream,
          True Peak <= -1.0 dBTP, matte frame count) + atomic staging-to-final delivery so a failed run
          never overwrites an existing good render.
  - P0-3: Deterministic approved source video discovery (planb_config.json `source_video` > highest
          revision `{ep}-初版成片-R*.mp4` > `{ep}-初版成片.mp4`) with pre-load preflight summary.
  - P1-4: True border-overlap pop-out cover scoring (only counts foreground overlapping the actual
          virtual frame/border mask, plus foreground sharpness & ear-intactness) and dynamic cover
          windows honoring `cover_t` and full video duration (10s & 20s episodes).
  - P1-5: Pinned upstream dependency commits/tags + per-episode `render-manifest.json` recording
          source SHA-256, model versions/revisions, fallback reason, alignment info, and QC proof.
"""
import argparse
import datetime
import gc
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from fractions import Fraction

import cv2
import numpy as np

PIPELINE_VERSION = "4.3.0"

# v4.3 render tunables (overridable per episode in planb_config.json where noted)
DEFAULT_SR_STRENGTH = 0.70        # planb_config `sr_strength`: 0 = bicubic only, 1 = raw Real-ESRGAN
POP_ON_MARGIN = 0.02              # pop out when subject depth >= z_frame + margin
POP_OFF_MARGIN = 0.05             # retreat only when depth <= z_frame - margin ...
POP_RETREAT_HOLD_SEC = 1.0        # ... for at least this long
POP_MIN_DWELL_SEC = 0.5           # minimum time between two state changes
POP_RAMP_SEC = 0.33               # planb_config `pop_ramp_sec`: eased transition length (~8 frames at 24 fps)
MAX_POP_TRANSITIONS = 2           # hard QC: pop out once, optionally retreat once

DEFAULT_BASE_DIR = "/content/drive/MyDrive/小红书视频工作流/裸眼3D大系列-第一批25条"
DEFAULT_BGM_DIR = "/content/drive/MyDrive/小红书视频工作流/_BGM库"
WORK_DIR = "/content/planb_work"
VDA_DIR = "/content/Video-Depth-Anything"
WEIGHTS_DIR = "/content/weights"
TARGET_W, TARGET_H = 1080, 1920

# P1-5: Pinned upstream commits / tags for reproducible renders
PINNED_DEPS = {
    "matanyone2_repo": "https://github.com/pq-yang/MatAnyone2.git",
    "matanyone2_ref": os.environ.get("PLANB_MATANYONE2_REF", "0079197"),
    "matanyone1_repo": "https://github.com/pq-yang/MatAnyone.git",
    "matanyone1_ref": os.environ.get("PLANB_MATANYONE1_REF", "e5ddc53"),
    "vda_repo": "https://github.com/DepthAnything/Video-Depth-Anything.git",
    "vda_ref": os.environ.get("PLANB_VDA_REF", "v1.3.1"),
    "vda_ckpt_url": "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth",
    "esrgan_url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
    "birefnet_repo": "ZhengPeng7/BiRefNet",
    "birefnet_rev": os.environ.get("PLANB_BIREFNET_REV", "main"),
    "matanyone2_hf": "PeiqingYang/MatAnyone2",
    "matanyone1_hf": "PeiqingYang/MatAnyone",
}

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
]

ESRGAN_PATH = os.path.join(WEIGHTS_DIR, "RealESRGAN_x2plus.pth")
DEFAULT_Z_BY_TECH = {"A": 0.50, "B": 0.52, "C": 0.54, "D": 0.50, "E": 0.50, "F1": 0.50, "F2": 0.52}

# (tech, default_z, cover_t, expected_duration_sec)
KNOWN_PRESETS = {
    "3D-01": ("A", 0.50, 7.5, 9.0),
    "3D-02": ("C", 0.54, 16.5, 20.0),
    "3D-03": ("B", 0.52, 8.2, 10.0),
    "3D-04": ("D", 0.50, 8.2, 10.0),
    "3D-05": ("E", 0.50, 8.2, 10.0),
    "3D-06": ("B", 0.52, 7.2, 10.0),
    "3D-07": ("A", 0.50, 8.2, 10.0),
    "3D-08": ("C", 0.54, 8.0, 10.0),
    "3D-09": ("D", 0.50, 7.2, 10.0),
    "3D-10": ("E", 0.50, 8.5, 10.0),
    "3D-11": ("A", 0.50, 8.2, 10.0),
    "3D-12": ("B", 0.52, 8.0, 10.0),
    "3D-13": ("F1", 0.50, 8.2, 10.0),
    "3D-14": ("C", 0.54, 8.2, 10.0),
    "3D-15": ("A", 0.50, 8.2, 10.0),
    "3D-16": ("D", 0.50, 8.0, 10.0),
    "3D-17": ("F2", 0.52, 8.2, 10.0),
    "3D-18": ("E", 0.50, 8.2, 10.0),
    "3D-19": ("C", 0.54, 8.2, 10.0),
    "3D-20": ("F1", 0.50, 8.2, 10.0),
    "3D-21": ("A", 0.50, 8.2, 10.0),
    "3D-22": ("C", 0.54, 8.2, 10.0),
    "3D-23": ("E", 0.50, 8.2, 10.0),
    "3D-24": ("B", 0.52, 8.2, 10.0),
    "3D-25": ("D", 0.50, 8.2, 10.0),
}

GPU_NAME = "UNINITIALIZED"
VRAM_GB = 0.0
DEVICE = None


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
        f"ABORT: Unsupported GPU {GPU_NAME} ({VRAM_GB:.1f} GB VRAM). "
        "Colab T4 (16GB VRAM / 12.7GB RAM) is banned due to host RAM OOM! "
        "Prefer Colab L4 (24GB); switch to A100 ONLY after verifying L4 is unavailable twice."
    )
    if ram_gb is not None:
        assert ram_gb >= 20.0, (
            f"ABORT: Insufficient Host RAM ({ram_gb:.1f} GB < 20 GB). "
            "Use Colab L4 (53GB RAM) first, or A100 only after verifying L4 is unavailable twice."
        )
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
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def get_git_head_sha(repo_dir):
    try:
        out = subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return None


def get_ffmpeg_version():
    try:
        out = subprocess.check_output(["ffmpeg", "-version"], text=True, stderr=subprocess.DEVNULL)
        return out.splitlines()[0].strip() if out else None
    except Exception:
        return None


def run_cmd(cmd, cwd=None):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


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
    info = {"video_fps": fps}
    return vframes, aframes, info


def ensure_torchvision_read_video_compat(tv_io_module=None):
    """
    Ensure torchvision.io.read_video exists for MatAnyone2 and MatAnyone v1 on torchvision >= 0.24/0.26.
    Returns True if the OpenCV compatibility shim was installed, False if native read_video already exists.
    """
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
    print(
        f"[PROOF][COMPAT] Patched missing torchvision.io.read_video with OpenCV shim (torchvision={tv_ver}).",
        flush=True,
    )
    return True


def ensure_dependencies(matting_engine="matanyone2"):
    for mod, spec in PINNED_PIP_PKGS:
        try:
            __import__(mod)
        except ImportError:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", spec])

    # Install MatAnyone2 / MatAnyone1 with --no-deps so MatAnyone2's GUI/legacy pyproject.toml
    # entries (e.g. cchardet >= 2.1.7, PySide6, pyqtdarktheme) never fail on Colab Python 3.12+
    # and Colab's preinstalled CUDA-matched torch/torchvision stack is never disturbed.
    if matting_engine == "matanyone2":
        try:
            import matanyone2  # noqa
        except ImportError:
            try:
                run_cmd([
                    sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    f"git+{PINNED_DEPS['matanyone2_repo']}@{PINNED_DEPS['matanyone2_ref']}",
                ])
            except Exception as e:
                print(f"[WARN] MatAnyone2 install failed ({e}); will fallback to MatAnyone v1.", flush=True)

    try:
        import matanyone  # noqa
    except ImportError:
        run_cmd([
            sys.executable, "-m", "pip", "install", "-q", "--no-deps",
            f"git+{PINNED_DEPS['matanyone1_repo']}@{PINNED_DEPS['matanyone1_ref']}",
        ])

    ensure_torchvision_read_video_compat()

    if not os.path.exists(VDA_DIR):
        run_cmd([
            "git", "clone", "--depth", "1", "--branch", PINNED_DEPS["vda_ref"],
            PINNED_DEPS["vda_repo"], VDA_DIR,
        ])
    else:
        # Ensure pinned tag/commit is checked out if directory already exists
        subprocess.run(["git", "-C", VDA_DIR, "fetch", "--tags", "--depth", "1", "origin", PINNED_DEPS["vda_ref"]], check=False)
        subprocess.run(["git", "-C", VDA_DIR, "checkout", PINNED_DEPS["vda_ref"]], check=False)

    vda_ckpt_dir = os.path.join(VDA_DIR, "checkpoints")
    os.makedirs(vda_ckpt_dir, exist_ok=True)
    vda_ckpt = os.path.join(vda_ckpt_dir, "video_depth_anything_vits.pth")
    if not os.path.exists(vda_ckpt):
        print("[INFO] Downloading Video-Depth-Anything-Small weights...", flush=True)
        urllib.request.urlretrieve(PINNED_DEPS["vda_ckpt_url"], vda_ckpt)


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
    Priority:
      1. CLI --source-video override
      2. planb_config.json `source_video`
      3. Highest revision `{ep}-初版成片-R*.mp4` in fdir
      4. Unversioned `{ep}-初版成片.mp4` in fdir
    Returns (abs_path, selection_reason, all_candidates_basenames).
    """
    raw_pattern = re.compile(rf"^{re.escape(ep)}-初版成片(?:-R\d+)?\.mp4$", re.IGNORECASE)
    candidates = sorted(
        [fn for fn in os.listdir(fdir) if raw_pattern.match(fn)],
        key=_revision_sort_key,
        reverse=True,
    )

    if cli_source_override:
        p = cli_source_override if os.path.isabs(cli_source_override) else os.path.join(fdir, cli_source_override)
        if not os.path.isfile(p):
            raise FileNotFoundError(f"[{ep}] CLI --source-video not found: {p}")
        return p, "cli_override", candidates

    if cfg and cfg.get("source_video"):
        sv = cfg["source_video"]
        p = sv if os.path.isabs(sv) else os.path.join(fdir, sv)
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"[{ep}] planb_config.json source_video not found: {p} (available raw clips: {candidates})"
            )
        return p, "planb_config.json", candidates

    if candidates:
        chosen = os.path.join(fdir, candidates[0])
        reason = "auto_highest_revision" if re.search(r"-R\d+\.mp4$", candidates[0], re.IGNORECASE) else "auto_default_raw"
        return chosen, reason, candidates

    raise FileNotFoundError(
        f"[{ep}] No approved raw clip found matching '{ep}-初版成片[-R*].mp4' in '{fdir}'."
    )


def resolve_episode_spec(ep, fdir, cli_source_override=None):
    """
    Resolve full episode specification dict:
      tech, manual_z, default_z, cover_t, cover_window, expected_duration_sec, expected_fps,
      source_video, source_reason, source_candidates, config_source
    """
    cfg_path = os.path.join(fdir, "planb_config.json")
    cfg = {}
    config_source = "preset_or_default"
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        config_source = "planb_config.json"

    preset_tech, preset_z, preset_cover_t, preset_dur = KNOWN_PRESETS.get(ep, ("A", 0.50, 8.2, 10.0))

    doc_tech = None
    doc_z = None
    doc_cover_t = None
    doc_dur = None
    if not cfg.get("tech") or "expected_duration_sec" not in cfg:
        for doc_p in sorted(glob.glob(os.path.join(fdir, "*.md")) + glob.glob(os.path.join(fdir, "*.txt"))):
            try:
                with open(doc_p, "r", encoding="utf-8", errors="ignore") as f:
                    txt = f.read()
                if doc_tech is None:
                    if re.search(r"手法\s*F2|四角取景框", txt):
                        doc_tech = "F2"
                    elif re.search(r"手法\s*F1|手法\s*F\b|手机圆角框", txt):
                        doc_tech = "F1"
                    elif re.search(r"手法\s*A\b|上下纯黑", txt):
                        doc_tech = "A"
                    elif re.search(r"手法\s*B\b|双白竖线", txt):
                        doc_tech = "B"
                    elif re.search(r"手法\s*C\b|木窗框|月洞门框|飘窗框|纸箱框", txt):
                        doc_tech = "C"
                    elif re.search(r"手法\s*D\b|拍立得", txt):
                        doc_tech = "D"
                    elif re.search(r"手法\s*E\b|前景.*遮挡|龟背竹", txt):
                        doc_tech = "E"
                if doc_z is None:
                    zm = re.search(r"z_thresh\s*=\s*(0\.\d+)", txt)
                    if zm:
                        doc_z = float(zm.group(1))
                if doc_cover_t is None:
                    cm = re.search(r"cover_t\s*=\s*(\d+(?:\.\d+)?)|峰值帧.*?t\s*=\s*(\d+(?:\.\d+)?)s", txt)
                    if cm:
                        doc_cover_t = float(cm.group(1) or cm.group(2))
                if doc_dur is None:
                    if re.search(r"20\s*秒|Flow\s*20s|20\.0s", txt):
                        doc_dur = 20.0
                    elif re.search(r"10\s*秒|10\.0s", txt):
                        doc_dur = 10.0
                if doc_tech and config_source == "preset_or_default":
                    config_source = os.path.basename(doc_p)
            except Exception:
                pass

    tech = str(cfg.get("tech") or doc_tech or preset_tech).upper()
    manual_z = float(cfg["z_thresh"]) if cfg.get("z_thresh") is not None else None
    default_z = doc_z if doc_z is not None else DEFAULT_Z_BY_TECH.get(tech, preset_z)
    expected_duration_sec = float(
        cfg["expected_duration_sec"]
        if cfg.get("expected_duration_sec") is not None
        else (doc_dur if doc_dur is not None else preset_dur)
    )
    expected_fps = float(cfg.get("expected_fps", 24.0))
    cover_t = (
        float(cfg["cover_t"])
        if cfg.get("cover_t") is not None
        else (doc_cover_t if doc_cover_t is not None else (preset_cover_t if ep in KNOWN_PRESETS else round(expected_duration_sec * 0.82, 2)))
    )
    cover_window = cfg.get("cover_window")  # optional [t_start, t_end]

    source_video, source_reason, source_candidates = resolve_source_video(
        ep, fdir, cfg=cfg, cli_source_override=cli_source_override
    )

    return {
        "episode": ep,
        "folder": fdir,
        "config_source": config_source,
        "tech": tech,
        "manual_z": manual_z,
        "default_z": default_z,
        "cover_t": cover_t,
        "cover_window": cover_window,
        "expected_duration_sec": expected_duration_sec,
        "expected_fps": expected_fps,
        "source_video": source_video,
        "source_reason": source_reason,
        "source_candidates": source_candidates,
        # v4.3 pop-out timing / super-resolution controls
        "pop_t": float(cfg["pop_t"]) if cfg.get("pop_t") is not None else None,
        "pop_end_t": float(cfg["pop_end_t"]) if cfg.get("pop_end_t") is not None else None,
        "pop_ramp_sec": float(cfg.get("pop_ramp_sec", POP_RAMP_SEC)),
        "sr_strength": float(cfg.get("sr_strength", DEFAULT_SR_STRENGTH)),
    }


def align_alpha_frame(alpha_gray, target_w=TARGET_W, target_h=TARGET_H):
    """
    P0-1: Safely align MatAnyone/MatAnyone2 alpha frames back to (target_h, target_w).
    ImageIO-ffmpeg resizes non-multiple-of-16 widths (1080 -> 1088) when writing video.
    Resizing back to (1080, 1920) restores exact 1:1 alignment without cropping shift.
    """
    if alpha_gray.ndim == 3:
        alpha_gray = cv2.cvtColor(alpha_gray, cv2.COLOR_BGR2GRAY)
    h, w = alpha_gray.shape[:2]
    if (h, w) == (target_h, target_w):
        return alpha_gray, False

    src_ar = w / float(h)
    tgt_ar = target_w / float(target_h)
    if abs(src_ar - tgt_ar) / tgt_ar > 0.05:
        raise ValueError(
            f"Matte resolution {w}x{h} has incompatible aspect ratio vs target {target_w}x{target_h}!"
        )
    aligned = cv2.resize(alpha_gray, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return aligned, True


def refine_alpha(alpha_f, prev_keep=None):
    """
    v4.3 gentle matte refinement. alpha_f: float32 [0,1]. Returns (alpha_refined, keep_mask_u8).
      - Keeps the main body and any component >= 8% of it, PLUS any component touching last frame's keep mask,
        so a paw / tail tip never blinks out when it gets small or detaches for a frame.
      - Feathered keep mask (no binary cut through fur).
      - Solid interior core only; the soft silhouette edge (fur / whiskers) is left untouched
        (v4.2 stretched alpha by (a-0.10)/0.62, cutting whiskers and amplifying edge noise 1.6x).
    """
    alpha_f = alpha_f.astype(np.float32)
    bin_mask = (alpha_f > 0.20).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    keep = np.zeros_like(bin_mask)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        min_keep = max(400, int(int(areas.max()) * 0.08))
        keep_lbl = np.zeros(num_labels, dtype=bool)
        keep_lbl[1:] = areas >= min_keep
        if prev_keep is not None:
            prev_d = cv2.dilate(prev_keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
            touched = np.unique(labels[prev_d > 0])
            touched = touched[touched > 0]
            keep_lbl[touched] |= stats[touched, cv2.CC_STAT_AREA] >= 40
        keep = keep_lbl[labels].astype(np.uint8)
    keep_soft = cv2.GaussianBlur(
        cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))).astype(np.float32), (0, 0), 4.0)
    a = alpha_f * np.clip(keep_soft, 0.0, 1.0)
    core = cv2.erode((a > 0.85).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    core_soft = cv2.GaussianBlur(core.astype(np.float32), (0, 0), 1.5)
    a = np.maximum(a, core_soft * (a > 0.5))
    a[a < 0.02] = 0.0
    return np.clip(a, 0.0, 1.0).astype(np.float32), keep


def clean_cat_alpha(alpha_u8):
    """Backward-compatible wrapper (single frame, no temporal history)."""
    if alpha_u8.ndim == 3:
        alpha_u8 = cv2.cvtColor(alpha_u8, cv2.COLOR_BGR2GRAY)
    return refine_alpha(alpha_u8.astype(np.float32) / 255.0)[0]


def stabilize_alpha(alpha, prev_alpha, gray, prev_gray, static_luma=6.0, max_jump=0.20, weight_prev=0.45):
    """Causal EMA on pixels where the picture did not move: removes residual matte shimmer without motion lag."""
    if prev_alpha is None or prev_gray is None:
        return alpha
    static = (np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)) < static_luma) & \
             (np.abs(alpha - prev_alpha) < max_jump)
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
    """Forte & Pitie (2021) approximate fast foreground colour estimation (two-pass blur fusion). Returns float 0..255."""
    img = image_bgr_u8.astype(np.float32) / 255.0
    a = alpha.astype(np.float32)
    F, B = _blur_fusion_step(img, img, img, a, 90)
    F, _ = _blur_fusion_step(img, F, B, a, 6)
    return F * 255.0


def list_matte_pngs(mat_out_dir, n_frames):
    """Lossless per-frame matte written by MatAnyone with save_image=True: <mat_out>/<video>/pha/00000.png..."""
    for d in sorted(glob.glob(os.path.join(mat_out_dir, "*", "pha"))):
        items = []
        for p in glob.glob(os.path.join(d, "*.png")):
            try:
                items.append((int(os.path.splitext(os.path.basename(p))[0]), p))
            except ValueError:
                continue
        frames = [p for _, p in sorted(items)]
        if len(frames) == n_frames:
            return frames
        if frames:
            print(f"[WARN] PNG matte count {len(frames)} != {n_frames} frames in {d}; ignoring PNG sequence.", flush=True)
    return None


class MatteSource:
    """Iterable alpha source (float32 [0,1], 1080x1920): lossless PNG sequence, or the MatAnyone MP4 as fallback."""

    def __init__(self, n_frames, png_paths=None, mp4_path=None):
        assert png_paths or mp4_path, "No matte source available"
        self.n_frames = n_frames
        self.png_paths = png_paths
        self.mp4_path = mp4_path
        self.kind = "png_sequence" if png_paths else "mp4_fallback"

    def __iter__(self):
        if self.png_paths:
            for p in self.png_paths:
                g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                yield align_alpha_frame(g, TARGET_W, TARGET_H)[0].astype(np.float32) / 255.0
            return
        cap = cv2.VideoCapture(self.mp4_path)
        try:
            for _ in range(self.n_frames):
                ret, fr = cap.read()
                if not ret:
                    break
                yield align_alpha_frame(fr, TARGET_W, TARGET_H)[0].astype(np.float32) / 255.0
        finally:
            cap.release()


def validate_matte_and_depth(pha_path, expected_frames, depths_norm):
    """P0-1: Pre-compositing resolution & frame-count validation."""
    cap = cv2.VideoCapture(pha_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open matte video: {pha_path}")
    matte_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    matte_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    matte_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ret, sample = cap.read()
    cap.release()
    if not ret or sample is None:
        raise RuntimeError(f"Matte video has 0 readable frames: {pha_path}")

    _, needed_resize = align_alpha_frame(sample, TARGET_W, TARGET_H)
    if needed_resize:
        print(
            f"[PROOF][MATTE-ALIGN] Detected padded matte {matte_w}x{matte_h}; "
            f"will align every frame cleanly to {TARGET_W}x{TARGET_H}.",
            flush=True,
        )

    assert matte_frames == expected_frames, (
        f"ABORT: Matte frame count mismatch (matte={matte_frames}, source={expected_frames})."
    )
    depth_frames = len(depths_norm)
    assert depth_frames == expected_frames, (
        f"ABORT: Depth map frame count mismatch (depth={depth_frames}, source={expected_frames})."
    )
    return {
        "raw_resolution": f"{matte_w}x{matte_h}",
        "target_resolution": f"{TARGET_W}x{TARGET_H}",
        "aligned_via_resize": needed_resize,
        "matte_frame_count": matte_frames,
        "depth_frame_count": depth_frames,
    }


def make_photographic_window_frame():
    rgba = np.zeros((TARGET_H, TARGET_W, 4), dtype=np.uint8)
    rgba[:, :, :3] = (24, 26, 30)
    mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    mask[:148, :] = 255
    mask[1748:, :] = 255
    mask[:, :54] = 255
    mask[:, TARGET_W - 54:] = 255
    rgba[:, :, 3] = cv2.GaussianBlur(mask, (25, 25), 7.0)
    return rgba


def _fill_rounded_rect(m, xa, ya, xb, yb, rad):
    cv2.rectangle(m, (xa + rad, ya), (xb - rad, yb), 255, -1)
    cv2.rectangle(m, (xa, ya + rad), (xb, yb - rad), 255, -1)
    for cx, cy in [(xa + rad, ya + rad), (xb - rad, ya + rad), (xa + rad, yb - rad), (xb - rad, yb - rad)]:
        cv2.circle(m, (cx, cy), rad, 255, -1)


def make_polaroid_overlay(frame_bgr):
    bg = cv2.GaussianBlur(frame_bgr, (65, 65), 28)
    bg = (bg.astype(np.float32) * 0.28 + np.array([40, 36, 33], dtype=np.float32) * 0.72).astype(np.uint8)
    canvas = bg.copy()
    cv2.rectangle(canvas, (94, 165), (1002, 1775), (12, 12, 12), -1)
    canvas = cv2.GaussianBlur(canvas, (25, 25), 10)
    cv2.rectangle(canvas, (86, 155), (994, 1765), (235, 242, 245), -1)
    canvas[211:1495, 142:938] = frame_bgr[211:1495, 142:938]
    cv2.rectangle(canvas, (142, 211), (938, 1495), (195, 200, 205), 2)
    return canvas


def make_phone_bezel_overlay(frame_bgr, bg_bgr=(34, 32, 30)):
    canvas = np.full((TARGET_H, TARGET_W, 3), bg_bgr, dtype=np.uint8)
    x1, y1, x2, y2, r = 92, 152, 988, 1768, 72
    outer_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    inner_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    _fill_rounded_rect(outer_mask, x1 - 14, y1 - 14, x2 + 14, y2 + 14, r + 10)
    _fill_rounded_rect(inner_mask, x1, y1, x2, y2, r)
    canvas[outer_mask > 0] = (14, 14, 15)
    canvas[inner_mask > 0] = frame_bgr[inner_mask > 0]
    return canvas


def make_viewfinder_overlay(frame_bgr):
    framed = (frame_bgr.astype(np.float32) * 0.85).astype(np.uint8)
    x1, y1, x2, y2 = 118, 210, 962, 1710
    framed[y1:y2, x1:x2] = frame_bgr[y1:y2, x1:x2]
    L, t, white = 72, 4, (255, 255, 255)
    for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(framed, (cx, cy), (cx + dx * L, cy), white, t, cv2.LINE_AA)
        cv2.line(framed, (cx, cy), (cx, cy + dy * L), white, t, cv2.LINE_AA)
    return framed


def get_frame_border_mask(tech, window_rgba=None):
    """
    P1-4: Boolean mask (TARGET_H, TARGET_W) marking ONLY the virtual frame / border pixels.
    Foreground pixels outside this mask (inside the open window) do NOT count as pop-out.
    """
    mask = np.zeros((TARGET_H, TARGET_W), dtype=bool)
    if tech == "A":
        mask[:419, :] = True
        mask[1501:, :] = True
        return mask
    if tech == "B":
        mask[:, 313:333] = True
        mask[:, 747:767] = True
        return mask
    if tech == "C":
        if window_rgba is None:
            window_rgba = make_photographic_window_frame()
        return window_rgba[:, :, 3] > 20
    if tech == "D":
        mask[:, :] = True
        mask[211:1495, 142:938] = False
        return mask
    if tech == "F1":
        inner_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
        _fill_rounded_rect(inner_mask, 92, 152, 988, 1768, 72)
        return inner_mask == 0
    if tech == "F2":
        mask[:, :] = True
        mask[210:1710, 118:962] = False
        return mask
    return None


def composite_depth_3d(frame_bgr, alpha_f32, depth_f32, tech, z_thresh, window_rgba, border_mask=None, obj_pop_weight=None,
                       decontaminate=True):
    """
    Composite 3D pop-out with dynamic contact shadow.
    When obj_pop_weight (v4.2 object-level smooth depth gate) is provided, the whole subject emerges
    solidly without per-pixel chest slicing or semi-transparent ghost paws.
    v4.3: pixels inside the open window are returned untouched; on the virtual frame / bars the decontaminated
    foreground colour is composited (no dark halo from the old background), and the contact shadow is cast on the
    frame only (not on the scene behind the cat).
    Returns (out_bgr, border_overlap_ratio, eff_a).
    """
    assert frame_bgr.shape == (TARGET_H, TARGET_W, 3), f"Unexpected frame shape: {frame_bgr.shape}"
    if tech == "E":
        return frame_bgr, 0.0, np.zeros((TARGET_H, TARGET_W), dtype=np.float32)

    if alpha_f32.shape != (TARGET_H, TARGET_W):
        alpha_f32 = cv2.resize(alpha_f32, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)

    if tech == "B":
        framed = frame_bgr.copy()
        framed[:, 313:333] = (255, 255, 255)
        framed[:, 747:767] = (255, 255, 255)
    elif tech == "A":
        framed = frame_bgr.copy()
        framed[:419, :] = (0, 0, 0)
        framed[1501:, :] = (0, 0, 0)
    elif tech == "C":
        a = window_rgba[:, :, 3:4].astype(np.float32) / 255.0
        framed = (window_rgba[:, :, :3].astype(np.float32) * a + frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)
    elif tech == "D":
        framed = make_polaroid_overlay(frame_bgr)
    elif tech == "F1":
        framed = make_phone_bezel_overlay(frame_bgr)
    elif tech == "F2":
        framed = make_viewfinder_overlay(frame_bgr)
    else:
        return frame_bgr, 0.0, np.zeros((TARGET_H, TARGET_W), dtype=np.float32)

    if obj_pop_weight is not None:
        eff_a = np.clip(alpha_f32 * float(obj_pop_weight), 0.0, 1.0)
    else:
        depth_1080 = cv2.resize(depth_f32, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
        depth_gate = np.clip((depth_1080 - (z_thresh - 0.04)) / 0.08, 0.0, 1.0)
        eff_a = np.clip(alpha_f32 * depth_gate, 0.0, 1.0)

    if border_mask is None:
        border_mask = get_frame_border_mask(tech, window_rgba)
    if border_mask is not None and np.any(border_mask):
        border_overlap_ratio = float(np.sum((eff_a > 0.5) & border_mask)) / float(np.sum(border_mask))
    else:
        border_overlap_ratio = 0.0

    # Depth-responsive dynamic contact shadow (scales offset & blur with pop-out emergence)
    pop_drive = min(1.0, border_overlap_ratio * 5.0)
    shift_x = int(round(6 + 10 * pop_drive))
    shift_y = int(round(8 + 14 * pop_drive))
    blur_k = 25 if border_overlap_ratio < 0.05 else 39
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    sh = cv2.GaussianBlur(cv2.warpAffine(eff_a, M, (TARGET_W, TARGET_H)), (blur_k, blur_k), blur_k / 2.8)
    shadow_strength = 0.34 if tech in ("B", "D", "F1", "F2") else 0.24
    framed = np.clip(
        framed.astype(np.float32) * (1.0 - np.clip(sh * shadow_strength, 0.0, 0.45)[:, :, None]),
        0,
        255,
    ).astype(np.uint8)

    # v4.3: soft weight of "this pixel belongs to the virtual frame"; everything else keeps the original pixel.
    if tech == "C":
        wb = window_rgba[:, :, 3].astype(np.float32) / 255.0
    elif border_mask is not None:
        wb = cv2.GaussianBlur(border_mask.astype(np.float32), (0, 0), 0.8)
    else:
        wb = np.ones((TARGET_H, TARGET_W), dtype=np.float32)

    fg = frame_bgr.astype(np.float32)
    hit = (eff_a > 0.002) & (wb > 0.002)
    if decontaminate and np.any(hit):
        # Only where the subject overlaps the frame (+ blur context): fast.
        ys, xs = np.where(hit)
        pad = 120
        y0, y1 = max(0, ys.min() - pad), min(TARGET_H, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(TARGET_W, xs.max() + pad + 1)
        fg[y0:y1, x0:x1] = estimate_foreground(frame_bgr[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1])

    ea3 = eff_a[:, :, None]
    over = fg * ea3 + framed.astype(np.float32) * (1.0 - ea3)
    w3 = wb[:, :, None]
    out = np.clip(frame_bgr.astype(np.float32) * (1.0 - w3) + over * w3 + 0.5, 0, 255).astype(np.uint8)
    return out, border_overlap_ratio, eff_a


def build_cover_windows(dur_sec, cover_t=None, custom_window=None):
    """
    P1-4: Build 3 cover sampling windows dynamically honoring custom_window, cover_t, and dur_sec.
    Works for both 10s clips and 20s clips (covering the second-half peak).
    """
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


def score_cover_candidate(crop_34, alpha_34, border_overlap_ratio, tech):
    """
    P1-4: Score a 3:4 cover candidate by:
      1. True border-overlap pop-out ratio (0 if cat stays inside the frame!)
      2. Foreground subject sharpness (Laplacian variance weighted on cat face/body)
      3. Ear-intactness factor (penalizes top-edge ear cropping)
    Returns (score, metrics_dict).
    """
    sm_bgr = cv2.resize(crop_34, (360, 480), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(sm_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)

    if alpha_34 is not None and np.any(alpha_34 > 0.5):
        sm_a = cv2.resize(alpha_34, (360, 480), interpolation=cv2.INTER_AREA)
        fg_mask = sm_a > 0.5
        fg_sharp = float(lap[fg_mask].var()) if int(np.sum(fg_mask)) > 200 else float(lap.var())
        top_edge_ratio = float(np.mean(sm_a[:12, :] > 0.5))
    else:
        fg_sharp = float(lap.var())
        top_edge_ratio = 0.0

    ear_intact_factor = max(0.30, 1.0 - 4.0 * top_edge_ratio)
    if tech == "E":
        pop_multiplier = 1.0
    else:
        # Zero border overlap yields minimal multiplier; real border overhang gets strong boost
        pop_multiplier = 0.25 + 6.0 * border_overlap_ratio

    score = fg_sharp * pop_multiplier * ear_intact_factor
    return score, {
        "score": round(score, 3),
        "fg_sharpness": round(fg_sharp, 3),
        "border_overlap_ratio": round(border_overlap_ratio, 5),
        "top_edge_ratio": round(top_edge_ratio, 5),
        "ear_intact_factor": round(ear_intact_factor, 3),
    }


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


def evaluate_qc_metrics(
    probe,
    true_peak_dbtp,
    expected_duration_sec,
    expected_fps=24.0,
    require_audio=True,
    max_true_peak_dbtp=-1.0,
    expected_frames=None,
    matte_frames=None,
    tech="A",
    pop_transitions=None,
):
    """
    P0-2: Pure-function hard QC evaluator (easy to unit-test with synthetic ffprobe dicts).
    Returns qc_report dict with `passed: bool` and itemized `failures: list[str]`.
    """
    failures = []
    streams = probe.get("streams", [])
    fmt = probe.get("format", {})
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    width = vstream.get("width") if vstream else None
    height = vstream.get("height") if vstream else None
    pix_fmt = vstream.get("pix_fmt") if vstream else None
    r_fps = _parse_rate(vstream.get("r_frame_rate")) if vstream else None
    avg_fps = _parse_rate(vstream.get("avg_frame_rate")) if vstream else None
    actual_fps = avg_fps or r_fps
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

    min_dur = max(8.5, expected_duration_sec - 1.0) if expected_duration_sec >= 9.0 else max(1.0, expected_duration_sec - 0.8)
    max_dur = expected_duration_sec + 1.5
    if duration_sec is None or duration_sec < min_dur or duration_sec > max_dur:
        failures.append(f"wrong_duration:{duration_sec}s (expected [{min_dur:.2f}, {max_dur:.2f}]s)")

    if tech != "E" and expected_frames is not None and matte_frames is not None:
        if matte_frames != expected_frames:
            failures.append(f"matte_frame_mismatch:{matte_frames}!={expected_frames}")

    if pop_transitions is not None and pop_transitions > MAX_POP_TRANSITIONS:
        failures.append(f"pop_flicker:{pop_transitions}_transitions>{MAX_POP_TRANSITIONS}")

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
        "has_audio": astream is not None,
        "audio_sample_rate": int(audio_sr) if audio_sr is not None else None,
        "audio_channels": int(audio_ch) if audio_ch is not None else None,
        "true_peak_dbtp": true_peak_dbtp,
        "expected_duration_sec": expected_duration_sec,
        "expected_fps": expected_fps,
        "max_true_peak_dbtp": max_true_peak_dbtp,
        "pop_transitions": pop_transitions,
        "max_pop_transitions": MAX_POP_TRANSITIONS,
    }


def parse_ebur128_true_peak(stderr_text):
    """Extract final summary True Peak (dBFS / dBTP) from ffmpeg ebur128=peak=true stderr."""
    if not stderr_text:
        return None
    summary_idx = stderr_text.rfind("True peak:")
    search_zone = stderr_text[summary_idx:] if summary_idx != -1 else stderr_text
    matches = re.findall(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", search_zone)
    return float(matches[-1]) if matches else None


def run_automated_qc(
    ep,
    stage_mp4,
    stage_qc_grid_jpg,
    expected_duration_sec,
    expected_fps=24.0,
    require_audio=True,
    max_true_peak_dbtp=-1.0,
    expected_frames=None,
    matte_frames=None,
    tech="A",
    pop_transitions=None,
    extra_metrics=None,
):
    """P0-2: Hard machine QC on staged output BEFORE promoting to final Drive path."""
    probe_raw = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries",
        "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,pix_fmt,sample_rate,channels",
        "-of", "json", stage_mp4,
    ]).decode()
    probe = json.loads(probe_raw)

    ebur = subprocess.run(
        ["ffmpeg", "-i", stage_mp4, "-af", "ebur128=peak=true", "-f", "null", "-"],
        text=True,
        capture_output=True,
        check=False,
    )
    true_peak = parse_ebur128_true_peak(ebur.stderr)

    qc_report = evaluate_qc_metrics(
        probe=probe,
        true_peak_dbtp=true_peak,
        expected_duration_sec=expected_duration_sec,
        expected_fps=expected_fps,
        require_audio=require_audio,
        max_true_peak_dbtp=max_true_peak_dbtp,
        expected_frames=expected_frames,
        matte_frames=matte_frames,
        tech=tech,
        pop_transitions=pop_transitions,
    )
    if extra_metrics:
        qc_report.update(extra_metrics)

    print(
        f"[PROOF][QC] {ep}: passed={qc_report['passed']} | {qc_report['width']}x{qc_report['height']} "
        f"@ {qc_report['fps']}fps | dur={qc_report['duration_sec']}s | audio={qc_report['has_audio']} "
        f"| TruePeak={qc_report['true_peak_dbtp']} dBTP | pop_transitions={qc_report['pop_transitions']} "
        f"| failures={qc_report['failures']}",
        flush=True,
    )
    print(f"[PROOF][FFPROBE] {probe_raw.strip()}", flush=True)

    # Generate 20-frame (5x4) QC contact sheet covering the FULL duration (2fps for 10s, 1fps for 20s)
    grid_fps = 1.0 if expected_duration_sec >= 15.0 else 2.0
    subprocess.run([
        "ffmpeg", "-y", "-v", "warning",
        "-i", stage_mp4,
        "-vf", f"fps={grid_fps},scale=270:480,tile=5x4",
        "-frames:v", "1", "-update", "1",
        stage_qc_grid_jpg,
    ], check=True)

    return qc_report


def atomic_promote(staged_pairs):
    """
    P0-2: Promote staged files to final destinations via temp file + os.replace
    so partial writes or failed QC never corrupt an existing deliverable.
    """
    for src, dst in staged_pairs:
        if not os.path.exists(src):
            continue
        tmp_dst = f"{dst}.tmp.{os.getpid()}"
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)


def pick_bgm_track(bgm_dir, ep, ep_seed):
    if not bgm_dir or not os.path.isdir(bgm_dir):
        return None
    exact = sorted(glob.glob(os.path.join(bgm_dir, f"{ep}_bgm.*")))
    if exact:
        return exact[0]
    tracks = sorted(
        glob.glob(os.path.join(bgm_dir, "**", "*.mp3"), recursive=True)
        + glob.glob(os.path.join(bgm_dir, "**", "*.wav"), recursive=True)
    )
    return tracks[ep_seed % len(tracks)] if tracks else None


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


def stage1_realesrgan_upscale(in_mp4, out_1080_mp4, sr_strength=DEFAULT_SR_STRENGTH):
    """Returns (fps, frames, first_bgr, sr_info)."""
    import torch
    import torch.nn.functional as F

    cap = cv2.VideoCapture(in_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    use_sr = needs_super_resolution(src_w, src_h)

    sr_model = None
    if use_sr:
        import spandrel
        if not os.path.exists(ESRGAN_PATH):
            urllib.request.urlretrieve(PINNED_DEPS["esrgan_url"], ESRGAN_PATH)
        sr_model = spandrel.ModelLoader(device=DEVICE).load_from_file(ESRGAN_PATH)
        sr_model.eval()
        sr_model.model.half()
        print(f"[PROOF][STAGE1] {src_w}x{src_h} -> RealESRGAN_x2plus FP16 blended with bicubic (strength={sr_strength:.2f}).", flush=True)
    else:
        print(f"[PROOF][STAGE1] Native {src_w}x{src_h} source -> Real-ESRGAN skipped (no per-frame fur shimmer).", flush=True)

    # Near-lossless intermediate so matting / depth / compositing see no extra compression loss.
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{TARGET_W}x{TARGET_H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-crf", "6", "-preset", "fast", "-pix_fmt", "yuv420p",
        out_1080_mp4,
    ], stdin=subprocess.PIPE)
    first_bgr, idx = None, 0
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if use_sr:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).half().to(DEVICE) / 255.0
                sr = sr_model(t).float().clamp(0, 1)
                _, _, oh, ow = sr.shape
                scale = max(TARGET_W / ow, TARGET_H / oh)
                nw, nh = int(round(ow * scale)), int(round(oh * scale))
                sr = F.interpolate(sr, size=(nh, nw), mode="bicubic", align_corners=False)
                bic = F.interpolate(t.float(), size=(nh, nw), mode="bicubic", align_corners=False)
                out = blend_sr_with_bicubic(sr, bic, sr_strength).clamp(0, 1)
                y0, x0 = (nh - TARGET_H) // 2, (nw - TARGET_W) // 2
                out = out[:, :, y0:y0 + TARGET_H, x0:x0 + TARGET_W]
                bgr = cv2.cvtColor((out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
            else:
                bgr = cover_crop_resize(frame)
            if first_bgr is None:
                first_bgr = bgr.copy()
            ff.stdin.write(np.ascontiguousarray(bgr).tobytes())
            idx += 1
            if idx % 48 == 0:
                print(f"  [HEARTBEAT][SR] {idx}/{total} frames...", flush=True)
    cap.release()
    ff.stdin.close()
    ff.wait()
    assert ff.returncode == 0, "ffmpeg failed during Stage 1 upscale"
    if sr_model is not None:
        del sr_model
    free_vram()
    sr_info = {
        "mode": "realesrgan_x2_bicubic_blend" if use_sr else "skipped_native_1080p",
        "strength": round(float(sr_strength), 3) if use_sr else 0.0,
        "source_resolution": f"{src_w}x{src_h}",
    }
    return fps, idx, first_bgr, sr_info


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
        PINNED_DEPS["birefnet_repo"],
        revision=PINNED_DEPS["birefnet_rev"],
        trust_remote_code=True,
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


def stage3_temporal_matting(up_1080_mp4, mask_png, mat_out, engine="matanyone2"):
    ensure_torchvision_read_video_compat()
    fallback_reason = None
    if engine == "matanyone2":
        try:
            from matanyone2 import InferenceCore as InferenceCore2
            from matanyone2 import MatAnyone2

            model = MatAnyone2.from_pretrained(PINNED_DEPS["matanyone2_hf"])
            proc = InferenceCore2(model, device="cuda:0")
            print("[PROOF][STAGE3] MatAnyone 2 (CVPR 2026 Highlight) loaded; lossless PNG matte output.", flush=True)
            _, pha_path = proc.process_video(input_path=up_1080_mp4, mask_path=mask_png, output_path=mat_out, save_image=True)
            del proc, model
            free_vram()
            return pha_path, "MatAnyone2", PINNED_DEPS["matanyone2_ref"], None
        except Exception as e:
            fallback_reason = str(e)
            print(f"[WARN] MatAnyone 2 unavailable ({e}); falling back cleanly to MatAnyone v1.", flush=True)
            free_vram()

    from matanyone import InferenceCore

    proc = InferenceCore(PINNED_DEPS["matanyone1_hf"])
    print("[PROOF][STAGE3] MatAnyone (CVPR 2025) loaded; lossless PNG matte output.", flush=True)
    _, pha_path = proc.process_video(input_path=up_1080_mp4, mask_path=mask_png, output_path=mat_out, save_image=True)
    del proc
    free_vram()
    return pha_path, "MatAnyone1", PINNED_DEPS["matanyone1_ref"], fallback_reason


def stage4_video_depth_anything(in_1080_mp4, depth_out_dir):
    os.makedirs(depth_out_dir, exist_ok=True)
    run_cmd([
        sys.executable, "run.py",
        "--input_video", in_1080_mp4,
        "--output_dir", depth_out_dir,
        "--encoder", "vits",
        "--target_fps", "-1",
        "--save_npz",
    ], cwd=VDA_DIR)
    npz_files = glob.glob(os.path.join(depth_out_dir, "*.npz"))
    assert npz_files, "Video-Depth-Anything did not produce .npz depth output!"
    data = np.load(npz_files[0])
    depths = data["depths"] if "depths" in data else data[list(data.keys())[0]]
    d_min, d_max = float(np.percentile(depths, 2)), float(np.percentile(depths, 98))
    return np.clip((depths.astype(np.float32) - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)


def measure_subject_depth(matte_iter, depths_norm, n_frames):
    """Per-frame whole-subject median depth (alpha > 0.55). Holds the last value when the subject is tiny."""
    z = np.zeros(n_frames, dtype=np.float32)
    last_val, count = 0.25, 0
    for i, a in enumerate(matte_iter):
        if i >= n_frames:
            break
        d = depths_norm[min(i, len(depths_norm) - 1)]
        dh, dw = d.shape
        a_small = cv2.resize(a, (dw, dh), interpolation=cv2.INTER_AREA)
        fg = d[a_small > 0.55]
        if fg.size > 100:
            last_val = float(np.median(fg))
        z[i] = last_val
        count += 1
    assert count == n_frames, f"ABORT: Matte frame count mismatch (matte={count}, source={n_frames})."
    return z


def smooth_depth_curve(z, median_win=9, mean_win=7):
    """Robust temporal smoothing: centred median (kills spikes from licks / head turns), then moving average."""
    z = np.asarray(z, dtype=np.float32)
    if len(z) == 0:
        return z
    hm, ha = median_win // 2, mean_win // 2
    zm = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(z, (hm, hm), mode="edge"), median_win), axis=1)
    return np.convolve(np.pad(zm, (ha, ha), mode="edge"), np.ones(mean_win, dtype=np.float32) / mean_win,
                       mode="valid").astype(np.float32)


def calibrate_z_frame(z_smooth, manual_z, default_z, auto_depth):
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
    print(f"[PROOF][OBJ-DEPTH] z_start={z_start:.3f}, z_end={z_end:.3f}", flush=True)
    if z_end > z_start + 0.06:
        return float(np.clip(0.58 * z_start + 0.42 * z_end, 0.35, 0.72)), "auto"
    return float(default_z), "default_flat_motion"


def schmitt_pop_target(z_smooth, fps, z_frame, on_margin=POP_ON_MARGIN, off_margin=POP_OFF_MARGIN,
                       min_dwell_sec=POP_MIN_DWELL_SEC, retreat_hold_sec=POP_RETREAT_HOLD_SEC):
    """Hysteresis: pop at depth >= z_frame+on; retreat only after depth <= z_frame-off for retreat_hold_sec."""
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
        else:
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


def target_to_eased_pop(target, fps, ramp_sec=POP_RAMP_SEC):
    """0/1 pop-state sequence -> eased opacity ramp (smoothstep), never an instant jump."""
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


def build_pop_schedule(z_cat, fps, manual_z, default_z, auto_depth, pop_t=None, pop_end_t=None, ramp_sec=POP_RAMP_SEC):
    """Pure (unit-tested). Returns (obj_pop float32[N], z_frame, info dict)."""
    n = len(z_cat)
    z_smooth = smooth_depth_curve(z_cat)
    z_frame, z_mode = calibrate_z_frame(z_smooth, manual_z, default_z, auto_depth)
    if pop_t is not None:
        target, mode = timed_pop_target(n, fps, pop_t, pop_end_t), "timed_pop_t"
    else:
        target, mode = schmitt_pop_target(z_smooth, fps, z_frame), "depth_hysteresis"
    pop = target_to_eased_pop(target, fps, ramp_sec)
    first = int(np.argmax(target > 0)) if np.any(target > 0) else None
    info = {
        "pop_mode": mode,
        "z_frame": round(float(z_frame), 4),
        "z_frame_mode": z_mode,
        "pop_transitions": count_transitions(target),
        "pop_start_sec": round(first / fps, 3) if first is not None else None,
        "ramp_sec": ramp_sec,
    }
    print(f"[PROOF][POP] mode={mode} z_frame={z_frame:.3f} transitions={info['pop_transitions']} "
          f"start={info['pop_start_sec']}s", flush=True)
    return pop, z_frame, info


def compute_object_pop_schedule(matte, depths_norm, n_frames, manual_z, default_z, auto_depth, fps=24.0,
                                pop_t=None, pop_end_t=None, ramp_sec=POP_RAMP_SEC):
    """v4.3 whole-subject pop-out schedule from a MatteSource. Returns (obj_pop, z_frame, pop_info)."""
    z_cat = measure_subject_depth(iter(matte), depths_norm, n_frames)
    return build_pop_schedule(z_cat, fps, manual_z, default_z, auto_depth, pop_t, pop_end_t, ramp_sec)


def process_episode(spec, bgm_dir, window_rgba, matting_engine, auto_depth):
    import torch

    t0 = time.time()
    ep = spec["episode"]
    fdir = spec["folder"]
    tech = spec["tech"]
    in_mp4 = spec["source_video"]
    m_num = re.search(r"(\d+)$", ep)
    ep_seed = int(m_num.group(1)) if m_num else sum(ord(c) for c in ep)

    # Final destinations (ONLY written atomically AFTER hard QC passes)
    final_mp4 = os.path.join(fdir, f"{ep}-最终剪辑版-B块-PlanB.mp4")
    final_cover_jpg = os.path.join(fdir, f"{ep}-封面底图-PlanB.jpg")
    final_cover_3in1_jpg = os.path.join(fdir, f"{ep}-封面3选1-PlanB.jpg")
    final_qc_grid_jpg = os.path.join(fdir, f"{ep}-质检拼图-2fps.jpg")
    final_manifest_json = os.path.join(fdir, f"{ep}-render-manifest.json")

    ep_work = os.path.join(WORK_DIR, ep)
    stage_dir = os.path.join(ep_work, "stage")
    if os.path.exists(ep_work):
        shutil.rmtree(ep_work)
    os.makedirs(stage_dir, exist_ok=True)

    stage_mp4 = os.path.join(stage_dir, os.path.basename(final_mp4))
    stage_cover_jpg = os.path.join(stage_dir, os.path.basename(final_cover_jpg))
    stage_cover_3in1_jpg = os.path.join(stage_dir, os.path.basename(final_cover_3in1_jpg))
    stage_qc_grid_jpg = os.path.join(stage_dir, os.path.basename(final_qc_grid_jpg))
    stage_manifest_json = os.path.join(stage_dir, os.path.basename(final_manifest_json))

    source_sha256 = sha256_file(in_mp4)
    print(
        f"\n================ [PLAN B v{PIPELINE_VERSION} | {GPU_NAME}] {ep} "
        f"({os.path.basename(fdir)}, Tech={tech}, Source={os.path.basename(in_mp4)}) ================",
        flush=True,
    )

    up_1080_mp4 = os.path.join(ep_work, "up1080.mp4")
    fps, n_frames, first_bgr, sr_info = stage1_realesrgan_upscale(in_mp4, up_1080_mp4, spec.get("sr_strength", DEFAULT_SR_STRENGTH))
    dur_sec = n_frames / fps

    matte = None
    pop_info = {"pop_mode": "none(TechE)", "pop_transitions": 0}
    depths_norm = None
    used_matting = "None(TechE)"
    used_matting_ref = None
    matting_fallback_reason = None
    birefnet_rev = None
    matte_alignment_info = None
    z_thresh = spec["manual_z"] if spec["manual_z"] is not None else spec["default_z"]

    obj_pop = None
    if tech != "E":
        mask_png, birefnet_rev = stage2_birefnet_first_mask(first_bgr, os.path.join(ep_work, "first_mask.png"))
        pha_path, used_matting, used_matting_ref, matting_fallback_reason = stage3_temporal_matting(
            up_1080_mp4, mask_png, os.path.join(ep_work, "mat_out"), engine=matting_engine
        )
        depths_norm = stage4_video_depth_anything(up_1080_mp4, os.path.join(ep_work, "vda_out"))
        matte_alignment_info = validate_matte_and_depth(pha_path, n_frames, depths_norm)
        png_paths = list_matte_pngs(os.path.join(ep_work, "mat_out"), n_frames)
        matte = MatteSource(n_frames, png_paths=png_paths, mp4_path=pha_path)
        matte_alignment_info["alpha_source"] = matte.kind
        print(f"[PROOF][MATTE] alpha source = {matte.kind}", flush=True)
        obj_pop, z_thresh, pop_info = compute_object_pop_schedule(
            matte, depths_norm, n_frames, spec["manual_z"], spec["default_z"], auto_depth, fps=fps,
            pop_t=spec.get("pop_t"), pop_end_t=spec.get("pop_end_t"), ramp_sec=spec.get("pop_ramp_sec", POP_RAMP_SEC),
        )

    bgm_path = pick_bgm_track(bgm_dir, ep, ep_seed)
    ff_cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{TARGET_W}x{TARGET_H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}",
        "-i", "-", "-i", in_mp4,
    ]
    if bgm_path:
        fade_out_st = max(0.0, dur_sec - 0.5)
        ff_cmd += [
            "-i", bgm_path,
            "-filter_complex",
            f"[2:a]atrim=0:{dur_sec:.3f},asetpts=PTS-STARTPTS,volume=-15dB,"
            f"afade=t=in:st=0:d=0.15,afade=t=out:st={fade_out_st:.3f}:d=0.5[bgm];"
            f"[1:a][bgm]amix=inputs=2:duration=first:normalize=0,alimiter=limit=-1.2dB[aout]",
            "-map", "0:v:0", "-map", "[aout]",
        ]
    else:
        ff_cmd += ["-map", "0:v:0", "-map", "1:a:0?"]

    ff_cmd += [
        "-c:v", "libx264", "-crf", "17", "-preset", "slow",
        "-g", "48", "-keyint_min", "24", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-shortest", stage_mp4,
    ]

    border_mask = get_frame_border_mask(tech, window_rgba)
    cover_windows = build_cover_windows(dur_sec, cover_t=spec["cover_t"], custom_window=spec["cover_window"])
    best_per_win = [None, None, None]  # (score, t_sec, crop_34, metrics)
    y0 = 120 if tech == "A" else 160

    cap_up = cv2.VideoCapture(up_1080_mp4)
    alpha_iter = iter(matte) if matte is not None else None
    prev_keep, prev_alpha, prev_gray = None, None, None
    edge_jitter = []
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    for i in range(n_frames):
        ret, fr = cap_up.read()
        if not ret:
            break
        if tech != "E":
            raw_a = next(alpha_iter, None)
            assert raw_a is not None, f"Matte stream ended early at frame {i}/{n_frames}"
            alpha_f32, prev_keep = refine_alpha(raw_a, prev_keep)
            gray = cv2.GaussianBlur(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            alpha_f32 = stabilize_alpha(alpha_f32, prev_alpha, gray, prev_gray)
            if prev_alpha is not None and obj_pop[i] > 0.5:
                band = (alpha_f32 > 0.05) & (alpha_f32 < 0.95)
                if band.any():
                    edge_jitter.append(float(np.mean(np.abs(alpha_f32[band] - prev_alpha[band]))))
            prev_alpha, prev_gray = alpha_f32, gray
            comp, border_overlap, _ = composite_depth_3d(
                fr, alpha_f32, depths_norm[i], tech, z_thresh, window_rgba,
                border_mask=border_mask, obj_pop_weight=obj_pop[i]
            )
        else:
            alpha_f32 = None
            comp, border_overlap = fr, 0.0
        proc.stdin.write(np.ascontiguousarray(comp).tobytes())

        t_sec = i / fps
        for wi, (ta, tb) in enumerate(cover_windows):
            if ta <= t_sec < tb and (i % 3 == 0):
                crop_34 = comp[y0:y0 + 1440, 0:1080]
                alpha_34 = alpha_f32[y0:y0 + 1440, 0:1080] if alpha_f32 is not None else None
                sc, metrics = score_cover_candidate(crop_34, alpha_34, border_overlap, tech)
                if best_per_win[wi] is None or sc > best_per_win[wi][0]:
                    best_per_win[wi] = (sc, t_sec, crop_34.copy(), metrics)

    cap_up.release()
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0, f"ffmpeg failed on {ep}"

    valid_cands = [c for c in best_per_win if c is not None]
    cover_cand_meta = []
    if valid_cands:
        best_overall = max(valid_cands, key=lambda x: x[0])
        cv2.imwrite(stage_cover_jpg, best_overall[2], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        tiles = []
        for idx_c, (sc, ts, img34, metrics) in enumerate(valid_cands, 1):
            sm = cv2.resize(img34, (540, 720), interpolation=cv2.INTER_AREA)
            cv2.putText(
                sm,
                f"#{idx_c} t={ts:.2f}s ov={metrics['border_overlap_ratio']*100:.1f}%",
                (16, 46),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            tiles.append(sm)
            cover_cand_meta.append({"index": idx_c, "time_sec": round(ts, 3), **metrics})
        cv2.imwrite(stage_cover_3in1_jpg, np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    qc_report = run_automated_qc(
        ep=ep,
        stage_mp4=stage_mp4,
        stage_qc_grid_jpg=stage_qc_grid_jpg,
        expected_duration_sec=spec["expected_duration_sec"],
        expected_fps=spec["expected_fps"],
        require_audio=True,
        max_true_peak_dbtp=-1.0,
        expected_frames=n_frames,
        matte_frames=matte_alignment_info["matte_frame_count"] if matte_alignment_info else None,
        tech=tech,
        pop_transitions=pop_info.get("pop_transitions") if tech != "E" else None,
        extra_metrics={
            "edge_alpha_jitter_mean": round(float(np.mean(edge_jitter)), 5) if edge_jitter else 0.0,
            "edge_alpha_jitter_p95": round(float(np.percentile(edge_jitter, 95)), 5) if edge_jitter else 0.0,
        },
    )

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    vda_ckpt_path = os.path.join(VDA_DIR, "checkpoints", "video_depth_anything_vits.pth")
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "pipeline_git_sha": get_git_head_sha(repo_root),
        "rendered_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "environment": {
            "gpu_name": GPU_NAME,
            "vram_gb": round(VRAM_GB, 2),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "ffmpeg_version": get_ffmpeg_version(),
        },
        "input": {
            "episode": ep,
            "folder": os.path.basename(fdir),
            "source_video": os.path.basename(in_mp4),
            "source_reason": spec["source_reason"],
            "source_candidates": spec["source_candidates"],
            "source_sha256": source_sha256,
            "source_size_bytes": os.path.getsize(in_mp4),
            "source_fps": round(fps, 4),
            "source_frames": n_frames,
            "source_duration_sec": round(dur_sec, 4),
        },
        "config": {
            "config_source": spec["config_source"],
            "tech": tech,
            "depth_mode": pop_info.get("pop_mode"),
            "z_thresh": round(z_thresh, 4),
            "auto_depth_enabled": bool(auto_depth and spec["manual_z"] is None),
            "expected_duration_sec": spec["expected_duration_sec"],
            "expected_fps": spec["expected_fps"],
            "cover_t": spec["cover_t"],
            "cover_windows": cover_windows,
        },
        "super_resolution": sr_info,
        "pop": pop_info,
        "models": {
            "esrgan_url": PINNED_DEPS["esrgan_url"],
            "esrgan_sha256": sha256_file(ESRGAN_PATH) if os.path.exists(ESRGAN_PATH) else None,
            "birefnet_repo": PINNED_DEPS["birefnet_repo"],
            "birefnet_rev": birefnet_rev,
            "matting_requested": matting_engine,
            "matting_used": used_matting,
            "matting_ref": used_matting_ref,
            "matting_fallback_reason": matting_fallback_reason,
            "vda_ref": PINNED_DEPS["vda_ref"],
            "vda_git_sha": get_git_head_sha(VDA_DIR),
            "vda_ckpt_sha256": sha256_file(vda_ckpt_path) if os.path.exists(vda_ckpt_path) else None,
        },
        "matte_alignment": matte_alignment_info,
        "bgm": {
            "track": os.path.basename(bgm_path) if bgm_path else None,
            "track_sha256": sha256_file(bgm_path) if bgm_path and os.path.exists(bgm_path) else None,
        },
        "cover_candidates": cover_cand_meta,
        "qc": qc_report,
        "outputs": {
            "final_mp4": os.path.basename(final_mp4),
            "output_sha256": sha256_file(stage_mp4) if os.path.exists(stage_mp4) else None,
        },
    }

    with open(stage_manifest_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if not qc_report["passed"]:
        failed_manifest = os.path.join(fdir, f"{ep}-render-manifest-FAILED.json")
        shutil.copy2(stage_manifest_json, failed_manifest)
        raise RuntimeError(
            f"[QC-ABORT] {ep} failed hard QC ({qc_report['failures']}). "
            f"Existing final deliverable left UNTOUCHED. Diagnostic manifest saved to {failed_manifest}"
        )

    atomic_promote([
        (stage_mp4, final_mp4),
        (stage_cover_jpg, final_cover_jpg),
        (stage_cover_3in1_jpg, final_cover_3in1_jpg),
        (stage_qc_grid_jpg, final_qc_grid_jpg),
        (stage_manifest_json, final_manifest_json),
    ])

    print(
        f"[PROOF][DONE] {ep} | v{PIPELINE_VERSION} | GPU={GPU_NAME} | Matting={used_matting} ({matte.kind if matte else '-'}) "
        f"| pop={pop_info.get('pop_mode')} x{pop_info.get('pop_transitions')} | z_thresh={z_thresh:.3f} "
        f"| elapsed={time.time()-t0:.1f}s | manifest={os.path.basename(final_manifest_json)}",
        flush=True,
    )
    shutil.rmtree(ep_work, ignore_errors=True)
    return manifest


def preflight_episodes(base_dir, episodes, cli_source_override=None):
    """P0-3: Resolve and print all selected source files & specs BEFORE loading GPU models."""
    if cli_source_override and len(episodes) > 1:
        raise ValueError("--source-video can only be used when rendering a single episode.")
    specs = []
    print(f"\n[PLAN][PREFLIGHT] Plan B v{PIPELINE_VERSION} — validating {len(episodes)} episode(s):", flush=True)
    for ep in episodes:
        fdir = discover_episode_dir(base_dir, ep)
        spec = resolve_episode_spec(ep, fdir, cli_source_override=cli_source_override)
        print(
            f"  - {ep}: folder='{os.path.basename(fdir)}' | source='{os.path.basename(spec['source_video'])}' "
            f"({spec['source_reason']}, candidates={spec['source_candidates']}) | tech={spec['tech']} "
            f"| expected_dur={spec['expected_duration_sec']}s | cover_t={spec['cover_t']}s "
            f"| pop_t={spec['pop_t'] if spec['pop_t'] is not None else 'auto'} | sr_strength={spec['sr_strength']}",
            flush=True,
        )
        specs.append(spec)
    return specs


def main():
    parser = argparse.ArgumentParser(description=f"Plan B v{PIPELINE_VERSION} Naked-Eye 3D Renderer")
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--bgm-dir", default=DEFAULT_BGM_DIR)
    parser.add_argument("--matting-engine", choices=["matanyone2", "matanyone1"], default="matanyone2")
    parser.add_argument("--no-auto-depth", action="store_true")
    parser.add_argument("--source-video", default=None, help="Optional explicit raw clip filename/path (single-episode only)")
    parser.add_argument("--preflight-only", action="store_true", help="Resolve and print selected source videos/specs then exit")
    args = parser.parse_args()

    # P0-3: Validate all episode folders and approved raw clips BEFORE loading models
    specs = preflight_episodes(args.base_dir, args.episodes, cli_source_override=args.source_video)
    if args.preflight_only:
        print("[PLAN][PREFLIGHT] OK (preflight-only mode, exiting without GPU run).", flush=True)
        return

    verify_gpu_runtime()
    ensure_dependencies(args.matting_engine)
    window_rgba = make_photographic_window_frame()
    for spec in specs:
        process_episode(spec, args.bgm_dir, window_rgba, args.matting_engine, not args.no_auto_depth)
    print(f"\n[PROOF][COMPLETE] ALL PLAN B v{PIPELINE_VERSION} EPISODES FINISHED ON {GPU_NAME}!", flush=True)


if __name__ == "__main__":
    main()
