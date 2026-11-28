#!/usr/bin/env python3
"""
Plan B v4.2.0 Maximum-Quality Naked-Eye 3D Renderer (L4 Primary -> T4 16GB Zero-Downgrade)
Key v4.2.0 fixes (from 3D-07 visual audit + third-party code review):
  1. Object-Level Smooth Depth Pop-Out + Monotonic Hysteresis:
     Replaces per-pixel depth slicing (which caused semi-transparent ghost paws & flat-sliced chests)
     with temporally smoothed whole-subject median depth gating so the entire cat emerges solidly.
  2. Connected-Component Noise Removal + Solid Core Tightening:
     Eliminates floating isolated fur/noise blobs on black bars & guarantees solid non-ghosting paws/ears.
  3. Exact Matte Alignment (1088 -> 1080) & Frame-Count Parity Assertion:
     Crops/aligns ImageIO 16px-macroblock padded mattes back to 1080x1920 before compositing.
  4. Strict Atomic Delivery & Hard Machine QC:
     Renders to temp file first, asserts resolution, native 24fps, duration parity, audio presence,
     and ebur128 True Peak <= -1.0 dBTP before atomically replacing the final .mp4.
  5. Smart Approved Source Selection (R5 > R2 > base or planb_config.json override) + True Border-Overlap
     Cover Scoring (supports both 10s and 20s clips) + Accurate render-manifest.json (honest matting_used).
  6. [MERGE from v4.1.1 by Muse 2] Environment fixes restored (dropped in the v4.2 rewrite):
     MatAnyone2/MatAnyone installed with --no-deps + pinned refs (0079197/e5ddc53),
     lightweight inference deps installed explicitly, and torchvision.io.read_video
     OpenCV compat shim injected before Stage 3 (v4 crashed without it).
"""
import os, re, sys, gc, glob, json, time, shutil, hashlib, argparse, subprocess, urllib.request
from datetime import datetime, timezone
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image

PIPELINE_VERSION = "4.2.0"
DEFAULT_BASE_DIR = "/content/drive/MyDrive/小红书视频工作流/裸眼3D大系列-第一批25条"
DEFAULT_BGM_DIR = "/content/drive/MyDrive/小红书视频工作流/_BGM库"
WORK_DIR = "/content/planb_work"
VDA_DIR = "/content/Video-Depth-Anything"
WEIGHTS_DIR = "/content/weights"
TARGET_W, TARGET_H = 1080, 1920

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(WEIGHTS_DIR, exist_ok=True)

assert torch.cuda.is_available(), "ABORT: No CUDA GPU detected! Silent CPU downgrade is strictly forbidden."
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
print(f"[PROOF][GPU] {GPU_NAME} ({VRAM_GB:.1f} GB VRAM) | Plan B v{PIPELINE_VERSION}", flush=True)
assert VRAM_GB >= 14.5, f"ABORT: Insufficient VRAM ({VRAM_GB:.1f} GB) for Plan B (minimum T4 16GB)."

DEVICE = torch.device("cuda")

def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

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
    # [MERGE v4.1.1] 轻量推理依赖显式补入：MatAnyone 用 --no-deps 安装时不会自动拉取这些包。
    pkgs = ["spandrel", "timm", "kornia", "transformers", "einops", "omegaconf", "hydra-core", "xformers",
            "imageio", "imageio-ffmpeg", "huggingface-hub", "safetensors", "tqdm", "scipy"]
    for p in pkgs:
        mod = p.replace("-", "_").replace("hydra_core", "hydra")
        try:
            __import__(mod)
        except ImportError:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", p])

    if matting_engine == "matanyone2":
        try:
            import matanyone2  # noqa
        except ImportError:
            try:
                # [MERGE v4.1.1] --no-deps：MatAnyone2 的 pyproject 会拉 GUI/旧版依赖
                # (cchardet, PySide6, pyqtdarktheme)，在 Colab Python 3.12+ 上安装失败；锁定 v4.1.1 的 0079197。
                run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                         "git+https://github.com/pq-yang/MatAnyone2.git@0079197"])
            except Exception as e:
                print(f"[WARN] MatAnyone2 install failed ({e}); will fallback to MatAnyone v1.", flush=True)

    try:
        import matanyone  # noqa
    except ImportError:
        # [MERGE v4.1.1] --no-deps + 锁定 e5ddc53，原因同 MatAnyone2。
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                 "git+https://github.com/pq-yang/MatAnyone.git@e5ddc53"])

    if not os.path.exists(VDA_DIR):
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/DepthAnything/Video-Depth-Anything.git", VDA_DIR])
    vda_ckpt_dir = os.path.join(VDA_DIR, "checkpoints")
    os.makedirs(vda_ckpt_dir, exist_ok=True)
    vda_ckpt = os.path.join(vda_ckpt_dir, "video_depth_anything_vits.pth")
    if not os.path.exists(vda_ckpt):
        url = "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth"
        print("[INFO] Downloading Video-Depth-Anything-Small weights...", flush=True)
        urllib.request.urlretrieve(url, vda_ckpt)

    # [MERGE v4.1.1] 注入 torchvision.io.read_video 兼容垫片（torchvision >= 0.24/0.26 已移除
    # 该接口，MatAnyone v1 的 process_video 内部会调用它；v4 就是死在这里）。
    ensure_torchvision_read_video_compat()

ESRGAN_PATH = os.path.join(WEIGHTS_DIR, "RealESRGAN_x2plus.pth")
DEFAULT_Z_BY_TECH = {"A": 0.50, "B": 0.52, "C": 0.54, "D": 0.50, "E": 0.50, "F1": 0.50, "F2": 0.52}
KNOWN_PRESETS = {
    "3D-02": ("C", 0.54, 17.5), "3D-03": ("B", 0.52, 8.2), "3D-04": ("D", 0.50, 8.2),
    "3D-05": ("A", 0.50, 8.2), "3D-06": ("B", 0.52, 7.2), "3D-07": ("A", 0.50, 8.2),
    "3D-08": ("C", 0.54, 8.0), "3D-09": ("D", 0.50, 7.2), "3D-10": ("E", 0.50, 8.5),
    "3D-11": ("A", 0.50, 8.2), "3D-12": ("B", 0.52, 8.0), "3D-13": ("F1", 0.50, 8.2),
    "3D-14": ("C", 0.54, 8.2), "3D-15": ("A", 0.50, 8.2), "3D-16": ("D", 0.50, 8.0),
    "3D-17": ("F2", 0.52, 8.2), "3D-18": ("E", 0.50, 8.2), "3D-19": ("C", 0.54, 8.2),
    "3D-20": ("F1", 0.50, 8.2), "3D-21": ("A", 0.50, 8.2), "3D-22": ("C", 0.54, 8.2),
    "3D-23": ("E", 0.50, 8.2), "3D-24": ("B", 0.52, 8.2), "3D-25": ("D", 0.50, 8.2),
}

def discover_episode_dir(base_dir, ep):
    exact = os.path.join(base_dir, ep)
    if os.path.isdir(exact):
        return exact
    for m in sorted(glob.glob(os.path.join(base_dir, f"{ep}-*"))):
        if os.path.isdir(m):
            return m
    raise FileNotFoundError(f"No folder found for episode '{ep}' under '{base_dir}'")

def select_source_video(ep, fdir, cfg):
    """Select approved source video: explicit planb_config.json > highest revision R{N} > base 初版成片.mp4."""
    candidates = sorted([
        os.path.basename(p) for p in glob.glob(os.path.join(fdir, f"{ep}-初版成片*.mp4"))
    ])
    if cfg and cfg.get("source_video"):
        chosen = cfg["source_video"]
        full = os.path.join(fdir, chosen)
        assert os.path.exists(full), f"Configured source_video not found: {full} (available: {candidates})"
        return full, chosen, "planb_config_override", candidates

    if not candidates:
        raise FileNotFoundError(f"No '{ep}-初版成片*.mp4' found in {fdir}")

    def rev_key(name):
        m = re.search(r"-R(\d+)\.mp4$", name, re.IGNORECASE)
        return (1, int(m.group(1))) if m else (0, 0)

    chosen = sorted(candidates, key=rev_key, reverse=True)[0]
    reason = "auto_highest_revision" if rev_key(chosen)[0] == 1 else "auto_default_raw"
    return os.path.join(fdir, chosen), chosen, reason, candidates

def resolve_episode_params(ep, fdir):
    cfg = None
    cfg_path = os.path.join(fdir, "planb_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tech = str(cfg.get("tech", "A")).upper()
        manual_z = float(cfg["z_thresh"]) if "z_thresh" in cfg else None
        return cfg, tech, manual_z, DEFAULT_Z_BY_TECH.get(tech, 0.50), float(cfg.get("cover_t", 8.2)), "planb_config.json"

    for doc_p in sorted(glob.glob(os.path.join(fdir, "*.md")) + glob.glob(os.path.join(fdir, "*.txt"))):
        try:
            with open(doc_p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            tech = None
            if re.search(r"手法\s*F2|四角取景框", txt): tech = "F2"
            elif re.search(r"手法\s*F1|手法\s*F\b|手机圆角框", txt): tech = "F1"
            elif re.search(r"手法\s*A\b|上下纯黑", txt): tech = "A"
            elif re.search(r"手法\s*B\b|双白竖线", txt): tech = "B"
            elif re.search(r"手法\s*C\b|木窗框|月洞门框|飘窗框", txt): tech = "C"
            elif re.search(r"手法\s*D\b|拍立得", txt): tech = "D"
            elif re.search(r"手法\s*E\b|前景.*遮挡|龟背竹", txt): tech = "E"
            if tech:
                zm = re.search(r"z_thresh\s*=\s*(0\.\d+)", txt)
                cm = re.search(r"t\s*=\s*(\d+(?:\.\d+)?)s", txt)
                dz = float(zm.group(1)) if zm else DEFAULT_Z_BY_TECH.get(tech, 0.50)
                return None, tech, None, dz, (float(cm.group(1)) if cm else 8.2), os.path.basename(doc_p)
        except Exception:
            pass

    tech, dz, ct = KNOWN_PRESETS.get(ep, ("A", 0.50, 8.2))
    return None, tech, None, dz, ct, "preset_or_default"

@torch.no_grad()
def stage1_realesrgan_upscale(in_mp4, out_1080_mp4):
    import spandrel
    if not os.path.exists(ESRGAN_PATH):
        urllib.request.urlretrieve(
            "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
            ESRGAN_PATH,
        )
    sr_model = spandrel.ModelLoader(device=DEVICE).load_from_file(ESRGAN_PATH)
    sr_model.eval()
    sr_model.model.half()
    print("[PROOF][STAGE1] RealESRGAN_x2plus FP16 loaded.", flush=True)

    cap = cv2.VideoCapture(in_mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{TARGET_W}x{TARGET_H}", "-pix_fmt", "bgr24", "-r", f"{fps:.6f}",
        "-i", "-",
        "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p",
        out_1080_mp4
    ], stdin=subprocess.PIPE)
    first_bgr, idx = None, 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).half().to(DEVICE) / 255.0
        out = sr_model(t).float().clamp(0, 1)
        _, _, oh, ow = out.shape
        scale = max(TARGET_W / ow, TARGET_H / oh)
        nw, nh = int(round(ow * scale)), int(round(oh * scale))
        out = F.interpolate(out, size=(nh, nw), mode="bicubic", align_corners=False).clamp(0, 1)
        y0, x0 = (nh - TARGET_H) // 2, (nw - TARGET_W) // 2
        out = out[:, :, y0:y0+TARGET_H, x0:x0+TARGET_W]
        bgr = cv2.cvtColor((out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        if first_bgr is None:
            first_bgr = bgr.copy()
        ff.stdin.write(bgr.tobytes())
        idx += 1
        if idx % 48 == 0:
            print(f"  [HEARTBEAT][SR] {idx}/{total} frames...", flush=True)
    cap.release()
    ff.stdin.close()
    ff.wait()
    assert ff.returncode == 0
    del sr_model
    free_vram()
    return fps, idx, first_bgr

@torch.no_grad()
def stage2_birefnet_first_mask(first_bgr, mask_png_path):
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation
    biref_tf = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    birefnet = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to(DEVICE).eval().half()
    print("[PROOF][STAGE2] BiRefNet 1024x1024 FP16 loaded.", flush=True)
    rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    inp = biref_tf(Image.fromarray(rgb)).unsqueeze(0).half().to(DEVICE)
    pred = birefnet(inp)[-1].sigmoid().float()
    pred = F.interpolate(pred, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
    cv2.imwrite(mask_png_path, (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255)
    del birefnet, inp, pred
    free_vram()
    return mask_png_path

def stage3_temporal_matting(up_1080_mp4, mask_png, mat_out, engine="matanyone2"):
    # [MERGE v4.1.1] 双保险：MatAnyone 导入前确保 read_video 垫片已就位。
    ensure_torchvision_read_video_compat()
    fallback_reason = None
    if engine == "matanyone2":
        try:
            from matanyone2 import MatAnyone2, InferenceCore as InferenceCore2
            model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2")
            proc = InferenceCore2(model, device="cuda:0")
            print("[PROOF][STAGE3] MatAnyone 2 (CVPR 2026 Highlight) loaded.", flush=True)
            _, pha_path = proc.process_video(input_path=up_1080_mp4, mask_path=mask_png, output_path=mat_out)
            del proc, model
            free_vram()
            return pha_path, "MatAnyone2", None
        except Exception as e:
            fallback_reason = str(e)
            print(f"[WARN] MatAnyone 2 unavailable ({e}); falling back cleanly to MatAnyone v1.", flush=True)
            free_vram()

    from matanyone import InferenceCore
    proc = InferenceCore("PeiqingYang/MatAnyone")
    print("[PROOF][STAGE3] MatAnyone (CVPR 2025) loaded.", flush=True)
    _, pha_path = proc.process_video(input_path=up_1080_mp4, mask_path=mask_png, output_path=mat_out)
    del proc
    free_vram()
    return pha_path, "MatAnyone1", fallback_reason

def stage4_video_depth_anything(in_1080_mp4, depth_out_dir):
    os.makedirs(depth_out_dir, exist_ok=True)
    run_cmd([sys.executable, "run.py", "--input_video", in_1080_mp4, "--output_dir", depth_out_dir, "--encoder", "vits", "--target_fps", "-1", "--save_npz"], cwd=VDA_DIR)
    npz_files = glob.glob(os.path.join(depth_out_dir, "*.npz"))
    assert npz_files, "Video-Depth-Anything did not produce .npz depth output!"
    data = np.load(npz_files[0])
    depths = data["depths"] if "depths" in data else data[list(data.keys())[0]]
    d_min, d_max = float(np.percentile(depths, 2)), float(np.percentile(depths, 98))
    return np.clip((depths.astype(np.float32) - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)

def align_matte_frame(gray_u8):
    """Exact alignment of ImageIO macroblock-padded (e.g. 1088x1920) matte back to 1080x1920."""
    h, w = gray_u8.shape[:2]
    if (w, h) == (TARGET_W, TARGET_H):
        return gray_u8
    if w > TARGET_W and h == TARGET_H and (w - TARGET_W) <= 16:
        return gray_u8[:, :TARGET_W]
    return cv2.resize(gray_u8, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)

def clean_cat_alpha(alpha_u8):
    """
    v4.2 Connected-Component Noise Removal + Solid Core Tightening:
    1. Keeps the primary cat body and any connected component >= 8% of primary area;
       completely eliminates floating isolated fur/leaf speckles on black bars.
    2. Tightens core opacity (alpha > 0.72 -> 1.0) to prevent semi-transparent ghost paws/ears,
       while preserving soft 2px fur anti-aliasing on the true silhouette edge.
    """
    bin_mask = (alpha_u8 > 55).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max()) if areas.size > 0 else 0
        keep_mask = np.zeros_like(bin_mask)
        min_keep = max(400, int(max_area * 0.08))
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= min_keep:
                keep_mask[labels == lbl] = 1
        # Dilate keep_mask slightly (5px) so soft outer fur pixels around the main cat are preserved
        keep_mask = cv2.dilate(keep_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        alpha_f = (alpha_u8.astype(np.float32) / 255.0) * keep_mask.astype(np.float32)
    else:
        alpha_f = alpha_u8.astype(np.float32) / 255.0

    # Solid core tightening without harsh stair-stepping
    alpha_f = np.clip((alpha_f - 0.10) / 0.62, 0.0, 1.0)
    return alpha_f

def compute_object_pop_schedule(pha_path, depths_norm, n_frames, manual_z, default_z, auto_depth):
    """
    v4.2 Object-Level Smooth Depth Pop-Out Schedule:
    Computes whole-cat median depth z_cat[i] per frame -> 7-frame moving average ->
    auto-calibrates z_frame -> computes scalar obj_pop[i] in [0, 1] with monotonic close-up hysteresis.
    Guarantees the whole cat pops out solidly with ZERO chest slicing and ZERO ghost paws.
    """
    cap = cv2.VideoCapture(pha_path)
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    matte_frames = 0
    z_cat = np.zeros(n_frames, dtype=np.float32)
    last_val = 0.25

    for i in range(n_frames):
        ret, fr = cap.read()
        if not ret:
            break
        matte_frames += 1
        gray = align_matte_frame(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
        d = depths_norm[min(i, len(depths_norm) - 1)]
        dh, dw = d.shape
        a_small = cv2.resize(gray, (dw, dh), interpolation=cv2.INTER_AREA)
        fg = d[a_small > 140]
        if fg.size > 100:
            last_val = float(np.median(fg))
        z_cat[i] = last_val
    cap.release()

    assert matte_frames == n_frames, f"Matte frame count mismatch: matte={matte_frames}, video={n_frames}"

    # 7-frame centered temporal smoothing
    kernel = np.ones(7, dtype=np.float32) / 7.0
    z_pad = np.pad(z_cat, (3, 3), mode="edge")
    z_smooth = np.convolve(z_pad, kernel, mode="valid")

    if manual_z is not None:
        z_frame = float(manual_z)
    elif auto_depth:
        early_end = max(3, int(n_frames * 0.16))
        late_start = int(n_frames * 0.70)
        late_end = max(late_start + 3, int(n_frames * 0.94))
        z_start = float(np.median(z_smooth[:early_end]))
        z_end = float(np.median(z_smooth[late_start:late_end]))
        if z_end > z_start + 0.06:
            z_frame = float(np.clip(0.58 * z_start + 0.42 * z_end, 0.35, 0.72))
        else:
            z_frame = float(default_z)
        print(f"[PROOF][OBJ-DEPTH] z_start={z_start:.3f}, z_end={z_end:.3f} -> z_frame={z_frame:.3f}", flush=True)
    else:
        z_frame = float(default_z)

    # Smooth scalar pop-out curve + close-up monotonic hysteresis (once fully popped >= 0.85, stay solidly out)
    obj_pop = np.clip((z_smooth - (z_frame - 0.035)) / 0.07, 0.0, 1.0)
    locked_out = False
    for i in range(n_frames):
        if obj_pop[i] >= 0.85:
            locked_out = True
        if locked_out and i >= int(n_frames * 0.35):
            obj_pop[i] = max(obj_pop[i], 1.0)

    matte_info = {
        "raw_resolution": f"{raw_w}x{raw_h}",
        "target_resolution": f"{TARGET_W}x{TARGET_H}",
        "matte_frame_count": matte_frames,
        "depth_frame_count": int(len(depths_norm)),
    }
    return obj_pop, z_frame, matte_info

def make_photographic_window_frame():
    rgba = np.zeros((TARGET_H, TARGET_W, 4), dtype=np.uint8)
    rgba[:, :, :3] = (24, 26, 30)
    mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    mask[:148, :] = 255; mask[1748:, :] = 255; mask[:, :54] = 255; mask[:, TARGET_W - 54:] = 255
    rgba[:, :, 3] = cv2.GaussianBlur(mask, (25, 25), 7.0)
    return rgba

def build_frame_and_border_mask(frame_bgr, tech, window_rgba):
    """Returns (framed_bgr, border_region_bool_mask) so cover scoring measures TRUE border overlap."""
    border_mask = np.zeros((TARGET_H, TARGET_W), dtype=bool)
    if tech == "E":
        return frame_bgr, border_mask
    if tech == "B":
        framed = frame_bgr.copy()
        framed[:, 313:333] = (255, 255, 255); framed[:, 747:767] = (255, 255, 255)
        border_mask[:, 313:333] = True; border_mask[:, 747:767] = True
        return framed, border_mask
    if tech == "A":
        framed = frame_bgr.copy()
        framed[:419, :] = (0, 0, 0); framed[1501:, :] = (0, 0, 0)
        border_mask[:419, :] = True; border_mask[1501:, :] = True
        return framed, border_mask
    if tech == "C":
        a = window_rgba[:, :, 3:4].astype(np.float32) / 255.0
        framed = (window_rgba[:, :, :3].astype(np.float32) * a + frame_bgr.astype(np.float32) * (1.0 - a)).astype(np.uint8)
        border_mask = window_rgba[:, :, 3] > 80
        return framed, border_mask
    if tech == "D":
        bg = cv2.GaussianBlur(frame_bgr, (65, 65), 28)
        bg = (bg.astype(np.float32) * 0.28 + np.array([40, 36, 33], dtype=np.float32) * 0.72).astype(np.uint8)
        canvas = bg.copy()
        cv2.rectangle(canvas, (94, 165), (1002, 1775), (12, 12, 12), -1)
        canvas = cv2.GaussianBlur(canvas, (25, 25), 10)
        cv2.rectangle(canvas, (86, 155), (994, 1765), (235, 242, 245), -1)
        canvas[211:1495, 142:938] = frame_bgr[211:1495, 142:938]
        cv2.rectangle(canvas, (142, 211), (938, 1495), (195, 200, 205), 2)
        border_mask[:, :] = True
        border_mask[211:1495, 142:938] = False
        return canvas, border_mask
    if tech == "F1":
        canvas = np.full((TARGET_H, TARGET_W, 3), (34, 32, 30), dtype=np.uint8)
        x1, y1, x2, y2, r = 92, 152, 988, 1768, 72
        outer_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
        inner_mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
        def fill_rounded(m, xa, ya, xb, yb, rad):
            cv2.rectangle(m, (xa + rad, ya), (xb - rad, yb), 255, -1)
            cv2.rectangle(m, (xa, ya + rad), (xb, yb - rad), 255, -1)
            for cx, cy in [(xa+rad, ya+rad), (xb-rad, ya+rad), (xa+rad, yb-rad), (xb-rad, yb-rad)]:
                cv2.circle(m, (cx, cy), rad, 255, -1)
        fill_rounded(outer_mask, x1 - 14, y1 - 14, x2 + 14, y2 + 14, r + 10)
        fill_rounded(inner_mask, x1, y1, x2, y2, r)
        canvas[outer_mask > 0] = (14, 14, 15)
        canvas[inner_mask > 0] = frame_bgr[inner_mask > 0]
        border_mask = inner_mask == 0
        return canvas, border_mask
    if tech == "F2":
        framed = (frame_bgr.astype(np.float32) * 0.85).astype(np.uint8)
        x1, y1, x2, y2 = 118, 210, 962, 1710
        framed[y1:y2, x1:x2] = frame_bgr[y1:y2, x1:x2]
        L, t, white = 72, 4, (255, 255, 255)
        for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(framed, (cx, cy), (cx + dx * L, cy), white, t, cv2.LINE_AA)
            cv2.line(framed, (cx, cy), (cx, cy + dy * L), white, t, cv2.LINE_AA)
        border_mask[:, :] = True
        border_mask[y1:y2, x1:x2] = False
        return framed, border_mask
    return frame_bgr, border_mask

def composite_object_3d(frame_bgr, clean_alpha, obj_pop_val, tech, window_rgba):
    """Whole-cat object-level solid pop-out + dynamic contact shadow + true border overlap measurement."""
    framed, border_mask = build_frame_and_border_mask(frame_bgr, tech, window_rgba)
    if tech == "E" or obj_pop_val <= 0.005:
        return framed, 0.0

    eff_a = np.clip(clean_alpha * float(obj_pop_val), 0.0, 1.0)
    border_px = int(border_mask.sum())
    overlap_ratio = float(np.sum((eff_a > 0.5) & border_mask) / max(1, border_px)) if border_px > 0 else 0.0

    # Dynamic soft contact shadow cast onto visible frame/bars
    if tech in ("B", "C", "D", "F1", "F2"):
        shift_x = int(round(6 + 8 * obj_pop_val))
        shift_y = int(round(8 + 10 * obj_pop_val))
        M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
        sh = cv2.GaussianBlur(cv2.warpAffine(eff_a, M, (TARGET_W, TARGET_H)), (31, 31), 11.0)
        strength = 0.34 if tech in ("B", "D", "F1", "F2") else 0.24
        framed = np.clip(framed.astype(np.float32) * (1.0 - np.clip(sh * strength, 0.0, 0.42)[:, :, None]), 0, 255).astype(np.uint8)

    ea3 = eff_a[:, :, None]
    out = np.clip(frame_bgr.astype(np.float32) * ea3 + framed.astype(np.float32) * (1.0 - ea3) + 0.5, 0, 255).astype(np.uint8)
    return out, overlap_ratio

def pick_bgm_track(bgm_dir, ep, ep_seed):
    if not bgm_dir or not os.path.isdir(bgm_dir):
        return None
    exact = sorted(glob.glob(os.path.join(bgm_dir, f"{ep}_bgm.*")))
    if exact:
        return exact[0]
    tracks = sorted(glob.glob(os.path.join(bgm_dir, "**", "*.mp3"), recursive=True) + glob.glob(os.path.join(bgm_dir, "**", "*.wav"), recursive=True))
    return tracks[ep_seed % len(tracks)] if tracks else None

def run_strict_qc(ep, tmp_mp4, expected_fps, expected_dur, qc_grid_jpg):
    """Hard machine QC with real assertions (must pass 100% before atomic publish)."""
    probe_raw = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt,sample_rate,channels",
        "-of", "json", tmp_mp4
    ]).decode()
    probe = json.loads(probe_raw)
    vstream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), None)
    astream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
    fmt = probe.get("format", {})

    failures = []
    if not vstream:
        failures.append("missing_video_stream")
    else:
        if vstream.get("width") != TARGET_W or vstream.get("height") != TARGET_H:
            failures.append(f"bad_resolution:{vstream.get('width')}x{vstream.get('height')}")
        if vstream.get("pix_fmt") != "yuv420p":
            failures.append(f"bad_pix_fmt:{vstream.get('pix_fmt')}")
        num, den = (vstream.get("r_frame_rate", "0/1").split("/") + ["1"])[:2]
        actual_fps = float(num) / max(1.0, float(den))
        if abs(actual_fps - expected_fps) > 0.15:
            failures.append(f"fps_mismatch:{actual_fps:.2f}_vs_{expected_fps:.2f}")
    actual_dur = float(fmt.get("duration", 0.0))
    if abs(actual_dur - expected_dur) > 0.35:
        failures.append(f"duration_mismatch:{actual_dur:.2f}s_vs_{expected_dur:.2f}s")
    if not astream:
        failures.append("missing_audio_stream")

    ebur = subprocess.run(["ffmpeg", "-i", tmp_mp4, "-af", "ebur128=peak=true", "-f", "null", "-"], text=True, capture_output=True, check=False)
    tp_match = re.findall(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", ebur.stderr or "")
    true_peak = float(tp_match[-1]) if tp_match else None
    if true_peak is None:
        failures.append("true_peak_unreadable")
    elif true_peak > -1.0:
        failures.append(f"true_peak_exceeded:{true_peak}dBFS")

    # Generate 2fps visual QC contact sheet (5x4 for ~10s, 5x8 for ~20s)
    rows = 4 if actual_dur <= 12.5 else 8
    subprocess.run([
        "ffmpeg", "-y", "-v", "warning", "-i", tmp_mp4,
        "-vf", f"fps=2,scale=270:480,tile=5x{rows}",
        "-frames:v", "1", "-update", "1", qc_grid_jpg
    ], check=True)

    qc_report = {
        "passed": len(failures) == 0,
        "failures": failures,
        "width": vstream.get("width") if vstream else 0,
        "height": vstream.get("height") if vstream else 0,
        "pix_fmt": vstream.get("pix_fmt") if vstream else None,
        "fps": round(actual_fps, 3) if vstream else 0.0,
        "duration_sec": round(actual_dur, 3),
        "has_audio": astream is not None,
        "true_peak_dbtp": true_peak,
        "max_true_peak_dbtp": -1.0,
    }
    print(f"[PROOF][QC] {ep}: {json.dumps(qc_report, ensure_ascii=False)}", flush=True)
    if failures:
        raise RuntimeError(f"STRICT QC FAILED for {ep}: {failures}")
    return qc_report

def process_episode(base_dir, bgm_dir, ep, window_rgba, matting_engine, auto_depth):
    t0 = time.time()
    fdir = discover_episode_dir(base_dir, ep)
    cfg, tech, manual_z, default_z, cover_t, cfg_src = resolve_episode_params(ep, fdir)
    in_mp4, src_name, src_reason, src_cands = select_source_video(ep, fdir, cfg)
    m_num = re.search(r"(\d+)$", ep)
    ep_seed = int(m_num.group(1)) if m_num else sum(ord(c) for c in ep)

    out_mp4 = os.path.join(fdir, f"{ep}-最终剪辑版-B块-PlanB.mp4")
    tmp_out_mp4 = os.path.join(WORK_DIR, f"{ep}-PlanB.tmp.mp4")
    cover_jpg = os.path.join(fdir, f"{ep}-封面底图-PlanB.jpg")
    cover_3in1_jpg = os.path.join(fdir, f"{ep}-封面3选1-PlanB.jpg")
    qc_grid_jpg = os.path.join(fdir, f"{ep}-质检拼图-2fps.jpg")
    manifest_json = os.path.join(fdir, f"{ep}-render-manifest.json")

    ep_work = os.path.join(WORK_DIR, ep)
    if os.path.exists(ep_work):
        shutil.rmtree(ep_work)
    os.makedirs(ep_work, exist_ok=True)

    print(f"\n================ [PLAN B v{PIPELINE_VERSION} | {GPU_NAME}] {ep} ================", flush=True)
    print(f"[{ep}] Selected source: {src_name} ({src_reason}; candidates={src_cands}) | Tech={tech}", flush=True)

    up_1080_mp4 = os.path.join(ep_work, "up1080.mp4")
    fps, n_frames, first_bgr = stage1_realesrgan_upscale(in_mp4, up_1080_mp4)
    dur_sec = n_frames / fps

    alpha_cap, obj_pop, used_matting, fallback_reason, matte_info = None, None, "None(TechE)", None, {}
    z_thresh = manual_z if manual_z is not None else default_z
    if tech != "E":
        mask_png = stage2_birefnet_first_mask(first_bgr, os.path.join(ep_work, "first_mask.png"))
        pha_path, used_matting, fallback_reason = stage3_temporal_matting(up_1080_mp4, mask_png, os.path.join(ep_work, "mat_out"), engine=matting_engine)
        depths_norm = stage4_video_depth_anything(up_1080_mp4, os.path.join(ep_work, "vda_out"))
        obj_pop, z_thresh, matte_info = compute_object_pop_schedule(pha_path, depths_norm, n_frames, manual_z, default_z, auto_depth)
        alpha_cap = cv2.VideoCapture(pha_path)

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
            f"[2:a]atrim=0:{dur_sec:.3f},asetpts=PTS-STARTPTS,volume=-15dB,afade=t=in:st=0:d=0.15,afade=t=out:st={fade_out_st:.3f}:d=0.5[bgm];[1:a][bgm]amix=inputs=2:duration=first:normalize=0,alimiter=limit=-1.2dB[aout]",
            "-map", "0:v:0", "-map", "[aout]",
        ]
    else:
        ff_cmd += ["-map", "0:v:0", "-map", "1:a:0?"]

    ff_cmd += [
        "-c:v", "libx264", "-crf", "17", "-preset", "slow",
        "-g", "48", "-keyint_min", "24", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-movflags", "+faststart", "-shortest", tmp_out_mp4,
    ]

    # Dynamic 3-window cover sampling supporting both 10s and 20s videos
    win_start = max(dur_sec * 0.65, min(cover_t - 1.4, dur_sec * 0.70))
    win_end = min(dur_sec - 0.3, max(cover_t + 1.4, dur_sec * 0.96))
    step = (win_end - win_start) / 3.0
    cover_windows = [(win_start + k * step, win_start + (k + 1) * step) for k in range(3)]
    best_per_win = [None, None, None]
    y0 = 120 if tech == "A" else 160

    cap_up = cv2.VideoCapture(up_1080_mp4)
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    for i in range(n_frames):
        ret, fr = cap_up.read()
        if not ret:
            break
        if tech != "E":
            ret_a, a_fr = alpha_cap.read()
            raw_gray = align_matte_frame(cv2.cvtColor(a_fr, cv2.COLOR_BGR2GRAY)) if ret_a else np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
            clean_a = clean_cat_alpha(raw_gray)
            comp, overlap_ratio = composite_object_3d(fr, clean_a, obj_pop[i], tech, window_rgba)
        else:
            comp, overlap_ratio = fr, 0.15
        proc.stdin.write(comp.tobytes())

        t_sec = i / fps
        for wi, (ta, tb) in enumerate(cover_windows):
            if ta <= t_sec < tb and (i % 3 == 0):
                crop_34 = comp[y0:y0+1440, 0:1080]
                gray = cv2.cvtColor(cv2.resize(crop_34, (360, 480)), cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                score = sharp * (0.25 + overlap_ratio * 6.0)
                if best_per_win[wi] is None or score > best_per_win[wi][0]:
                    best_per_win[wi] = (score, t_sec, overlap_ratio, crop_34.copy())

    cap_up.release()
    if alpha_cap:
        alpha_cap.release()
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0, f"ffmpeg failed on {ep}"

    # Strict QC on temp file BEFORE atomic publish to Drive
    qc_report = run_strict_qc(ep, tmp_out_mp4, fps, dur_sec, qc_grid_jpg)
    shutil.copy2(tmp_out_mp4, out_mp4 + ".staging")
    os.replace(out_mp4 + ".staging", out_mp4)
    os.remove(tmp_out_mp4)

    valid_cands = [c for c in best_per_win if c is not None]
    if valid_cands:
        best_overall = max(valid_cands, key=lambda x: x[0])
        cv2.imwrite(cover_jpg, best_overall[3], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        tiles = []
        for idx_c, (sc, ts, ov, img34) in enumerate(valid_cands, 1):
            sm = cv2.resize(img34, (540, 720), interpolation=cv2.INTER_AREA)
            cv2.putText(sm, f"#{idx_c} t={ts:.2f}s ov={ov*100:.1f}%", (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 3, cv2.LINE_AA)
            tiles.append(sm)
        cv2.imwrite(cover_3in1_jpg, np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "rendered_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "gpu": {"name": GPU_NAME, "vram_gb": round(VRAM_GB, 2)},
        "input": {"episode": ep, "source_video": src_name, "source_reason": src_reason, "source_sha256": sha256_file(in_mp4), "fps": fps, "frames": n_frames, "duration_sec": round(dur_sec, 3)},
        "config": {"config_source": cfg_src, "tech": tech, "depth_mode": "object_level_smooth_hysteresis", "z_thresh": round(z_thresh, 4), "cover_windows": [[round(a, 2), round(b, 2)] for a, b in cover_windows]},
        "models": {"matting_requested": matting_engine, "matting_used": used_matting, "matting_fallback_reason": fallback_reason},
        "matte_alignment": matte_info,
        "bgm": os.path.basename(bgm_path) if bgm_path else None,
        "qc": qc_report,
        "outputs": {"final_mp4": os.path.basename(out_mp4), "output_sha256": sha256_file(out_mp4)},
    }
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"[PROOF][DONE] {ep} | v{PIPELINE_VERSION} | GPU={GPU_NAME} | MattingUsed={used_matting} | z_frame={z_thresh:.3f} | elapsed={time.time()-t0:.1f}s", flush=True)
    shutil.rmtree(ep_work, ignore_errors=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--bgm-dir", default=DEFAULT_BGM_DIR)
    parser.add_argument("--matting-engine", choices=["matanyone2", "matanyone1"], default="matanyone2")
    parser.add_argument("--no-auto-depth", action="store_true")
    args = parser.parse_args()

    ensure_dependencies(args.matting_engine)
    window_rgba = make_photographic_window_frame()
    for ep in args.episodes:
        process_episode(args.base_dir, args.bgm_dir, ep, window_rgba, args.matting_engine, not args.no_auto_depth)
    print(f"\n[PROOF][COMPLETE] ALL PLAN B v{PIPELINE_VERSION} EPISODES FINISHED ON {GPU_NAME}!", flush=True)
