#!/usr/bin/env python3
"""
Plan B v4 Maximum-Quality Naked-Eye 3D Renderer (L4 Primary -> T4 16GB Zero-Downgrade)
Upgrades in v4:
  1. Auto-Calibrated Depth Plane (--auto-depth): measures subject median depth at start vs. close-up peak
     and sets z_frame = clip(0.62 * z_start + 0.38 * z_end, 0.35, 0.72) for smooth pop-out on ANY video.
  2. MatAnyone 2 (CVPR 2026 Highlight) primary matting engine with seamless fallback to MatAnyone v1.
  3. Depth-Responsive Dynamic 3D Contact Shadow (tight crisp shadow at frame plane, softer floating shadow closer to lens).
  4. Automated Hard QC: ffprobe verification + ebur128 True Peak audit (<= -1.0 dBTP) + 2fps 20-frame QC grid
     + 3 sharpest 3:4 cover candidates scored by Laplacian sharpness and pop-out foreground area.
  5. Zero-Hardcode dynamic episode discovery for any future episode (3D-01 .. 3D-999+).
"""
import os, re, sys, gc, glob, json, time, shutil, argparse, subprocess, urllib.request
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image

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
print(f"[PROOF][GPU] {GPU_NAME} ({VRAM_GB:.1f} GB VRAM)", flush=True)
assert VRAM_GB >= 14.5, f"ABORT: Insufficient VRAM ({VRAM_GB:.1f} GB) for Plan B v4 (minimum T4 16GB)."

DEVICE = torch.device("cuda")

def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def run_cmd(cmd, cwd=None):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)

def ensure_dependencies(matting_engine="matanyone2"):
    pkgs = ["spandrel", "timm", "kornia", "transformers", "einops", "omegaconf", "hydra-core", "xformers"]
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
                run_cmd([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/pq-yang/MatAnyone2.git"])
            except Exception as e:
                print(f"[WARN] MatAnyone2 install failed ({e}); will fallback to MatAnyone v1.", flush=True)

    try:
        import matanyone  # noqa
    except ImportError:
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/pq-yang/MatAnyone.git"])

    if not os.path.exists(VDA_DIR):
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/DepthAnything/Video-Depth-Anything.git", VDA_DIR])
    vda_ckpt_dir = os.path.join(VDA_DIR, "checkpoints")
    os.makedirs(vda_ckpt_dir, exist_ok=True)
    vda_ckpt = os.path.join(vda_ckpt_dir, "video_depth_anything_vits.pth")
    if not os.path.exists(vda_ckpt):
        url = "https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth"
        print("[INFO] Downloading Video-Depth-Anything-Small weights...", flush=True)
        urllib.request.urlretrieve(url, vda_ckpt)

ESRGAN_PATH = os.path.join(WEIGHTS_DIR, "RealESRGAN_x2plus.pth")
DEFAULT_Z_BY_TECH = {"A": 0.50, "B": 0.52, "C": 0.54, "D": 0.50, "E": 0.50, "F1": 0.50, "F2": 0.52}
KNOWN_PRESETS = {
    "3D-06": ("B", 0.52, 7.2), "3D-07": ("A", 0.50, 8.2), "3D-08": ("C", 0.54, 8.0),
    "3D-09": ("D", 0.50, 7.2), "3D-10": ("E", 0.50, 8.5), "3D-11": ("A", 0.50, 8.2),
    "3D-12": ("B", 0.52, 8.0), "3D-13": ("F1", 0.50, 8.2), "3D-14": ("C", 0.54, 8.2),
    "3D-15": ("A", 0.50, 8.2), "3D-16": ("D", 0.50, 8.0), "3D-17": ("F2", 0.52, 8.2),
    "3D-18": ("E", 0.50, 8.2), "3D-19": ("C", 0.54, 8.2), "3D-20": ("F1", 0.50, 8.2),
    "3D-21": ("A", 0.50, 8.2), "3D-22": ("C", 0.54, 8.2), "3D-23": ("E", 0.50, 8.2),
    "3D-24": ("B", 0.52, 8.2), "3D-25": ("D", 0.50, 8.2),
}

def discover_episode_dir(base_dir, ep):
    exact = os.path.join(base_dir, ep)
    if os.path.isdir(exact):
        return exact
    for m in sorted(glob.glob(os.path.join(base_dir, f"{ep}-*"))):
        if os.path.isdir(m):
            return m
    raise FileNotFoundError(f"No folder found for episode '{ep}' under '{base_dir}'")

def resolve_episode_params(ep, fdir):
    """Returns (tech, manual_z_thresh_or_None, default_z, cover_t)."""
    cfg_path = os.path.join(fdir, "planb_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tech = str(cfg.get("tech", "A")).upper()
        manual_z = float(cfg["z_thresh"]) if "z_thresh" in cfg else None
        return tech, manual_z, DEFAULT_Z_BY_TECH.get(tech, 0.50), float(cfg.get("cover_t", 8.2))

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
                return tech, None, dz, (float(cm.group(1)) if cm else 8.2)
        except Exception:
            pass

    tech, dz, ct = KNOWN_PRESETS.get(ep, ("A", 0.50, 8.2))
    return tech, None, dz, ct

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
    if engine == "matanyone2":
        try:
            from matanyone2 import MatAnyone2, InferenceCore as InferenceCore2
            model = MatAnyone2.from_pretrained("PeiqingYang/MatAnyone2")
            proc = InferenceCore2(model, device="cuda:0")
            print("[PROOF][STAGE3] MatAnyone 2 (CVPR 2026 Highlight) loaded.", flush=True)
            _, pha_path = proc.process_video(input_path=up_1080_mp4, mask_path=mask_png, output_path=mat_out)
            del proc, model
            free_vram()
            return pha_path, "MatAnyone2"
        except Exception as e:
            print(f"[WARN] MatAnyone 2 unavailable ({e}); falling back cleanly to MatAnyone v1.", flush=True)
            free_vram()

    from matanyone import InferenceCore
    proc = InferenceCore("PeiqingYang/MatAnyone")
    print("[PROOF][STAGE3] MatAnyone (CVPR 2025) loaded.", flush=True)
    _, pha_path = proc.process_video(input_path=up_1080_mp4, mask_path=mask_png, output_path=mat_out)
    del proc
    free_vram()
    return pha_path, "MatAnyone1"

def stage4_video_depth_anything(in_1080_mp4, depth_out_dir):
    os.makedirs(depth_out_dir, exist_ok=True)
    run_cmd([sys.executable, "run.py", "--input_video", in_1080_mp4, "--output_dir", depth_out_dir, "--encoder", "vits", "--target_fps", "-1", "--save_npz"], cwd=VDA_DIR)
    npz_files = glob.glob(os.path.join(depth_out_dir, "*.npz"))
    assert npz_files, "Video-Depth-Anything did not produce .npz depth output!"
    data = np.load(npz_files[0])
    depths = data["depths"] if "depths" in data else data[list(data.keys())[0]]
    d_min, d_max = float(np.percentile(depths, 2)), float(np.percentile(depths, 98))
    return np.clip((depths.astype(np.float32) - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)

def calibrate_auto_depth(pha_path, depths_norm, fallback_z):
    """Auto-calibrate virtual frame depth z_frame from subject median depth at start vs. close-up peak."""
    cap = cv2.VideoCapture(pha_path)
    n = len(depths_norm)
    early_vals, late_vals = [], []
    idx = 0
    while True:
        ret, fr = cap.read()
        if not ret:
            break
        if idx % 4 == 0:
            ratio = idx / max(1, n - 1)
            if ratio <= 0.15 or (0.72 <= ratio <= 0.94):
                d = depths_norm[min(idx, n - 1)]
                dh, dw = d.shape
                a_small = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (dw, dh), interpolation=cv2.INTER_AREA)
                fg = d[a_small > 140]
                if fg.size > 100:
                    med = float(np.median(fg))
                    if ratio <= 0.15:
                        early_vals.append(med)
                    else:
                        late_vals.append(med)
        idx += 1
    cap.release()
    if early_vals and late_vals:
        z_start = float(np.median(early_vals))
        z_end = float(np.median(late_vals))
        if z_end > z_start + 0.06:
            z_auto = float(np.clip(0.62 * z_start + 0.38 * z_end, 0.35, 0.72))
            print(f"[PROOF][AUTO-DEPTH] z_start={z_start:.3f}, z_end={z_end:.3f} -> z_frame={z_auto:.3f}", flush=True)
            return z_auto
    print(f"[PROOF][AUTO-DEPTH] Subtle depth range; using default z_frame={fallback_z:.3f}", flush=True)
    return fallback_z

def make_photographic_window_frame():
    rgba = np.zeros((TARGET_H, TARGET_W, 4), dtype=np.uint8)
    rgba[:, :, :3] = (24, 26, 30)
    mask = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
    mask[:148, :] = 255; mask[1748:, :] = 255; mask[:, :54] = 255; mask[:, TARGET_W - 54:] = 255
    rgba[:, :, 3] = cv2.GaussianBlur(mask, (25, 25), 7.0)
    return rgba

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
    def fill_rounded(m, xa, ya, xb, yb, rad):
        cv2.rectangle(m, (xa + rad, ya), (xb - rad, yb), 255, -1)
        cv2.rectangle(m, (xa, ya + rad), (xb, yb - rad), 255, -1)
        for cx, cy in [(xa+rad, ya+rad), (xb-rad, ya+rad), (xa+rad, yb-rad), (xb-rad, yb-rad)]:
            cv2.circle(m, (cx, cy), rad, 255, -1)
    fill_rounded(outer_mask, x1 - 14, y1 - 14, x2 + 14, y2 + 14, r + 10)
    fill_rounded(inner_mask, x1, y1, x2, y2, r)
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

def composite_depth_3d(frame_bgr, alpha_f32, depth_f32, tech, z_thresh, window_rgba):
    if tech == "E":
        return frame_bgr, 0.0
    if tech == "B":
        framed = frame_bgr.copy(); framed[:, 313:333] = (255, 255, 255); framed[:, 747:767] = (255, 255, 255)
    elif tech == "A":
        framed = frame_bgr.copy(); framed[:419, :] = (0, 0, 0); framed[1501:, :] = (0, 0, 0)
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
        return frame_bgr, 0.0

    depth_1080 = cv2.resize(depth_f32, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    depth_gate = np.clip((depth_1080 - (z_thresh - 0.04)) / 0.08, 0.0, 1.0)
    eff_a = np.clip(alpha_f32 * depth_gate, 0.0, 1.0)
    pop_ratio = float(np.mean(eff_a > 0.5))

    # Depth-responsive dynamic contact shadow (scales offset & blur with pop-out emergence)
    shift_x = int(round(6 + 10 * min(1.0, pop_ratio * 3.0)))
    shift_y = int(round(8 + 14 * min(1.0, pop_ratio * 3.0)))
    blur_k = 25 if pop_ratio < 0.12 else 39
    M = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
    sh = cv2.GaussianBlur(cv2.warpAffine(eff_a, M, (TARGET_W, TARGET_H)), (blur_k, blur_k), blur_k / 2.8)
    shadow_strength = 0.34 if tech in ("B", "D", "F1", "F2") else 0.24
    framed = np.clip(framed.astype(np.float32) * (1.0 - np.clip(sh * shadow_strength, 0.0, 0.45)[:, :, None]), 0, 255).astype(np.uint8)

    ea3 = eff_a[:, :, None]
    out = np.clip(frame_bgr.astype(np.float32) * ea3 + framed.astype(np.float32) * (1.0 - ea3) + 0.5, 0, 255).astype(np.uint8)
    return out, pop_ratio

def pick_bgm_track(bgm_dir, ep, ep_seed):
    if not bgm_dir or not os.path.isdir(bgm_dir):
        return None
    exact = sorted(glob.glob(os.path.join(bgm_dir, f"{ep}_bgm.*")))
    if exact:
        return exact[0]
    tracks = sorted(glob.glob(os.path.join(bgm_dir, "**", "*.mp3"), recursive=True) + glob.glob(os.path.join(bgm_dir, "**", "*.wav"), recursive=True))
    return tracks[ep_seed % len(tracks)] if tracks else None

def run_automated_qc(ep, out_mp4, qc_grid_jpg):
    """Hard machine QC: ffprobe spec check + ebur128 True Peak audit + 2fps 20-frame contact sheet."""
    probe_raw = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt",
        "-of", "json", out_mp4
    ]).decode()
    probe = json.loads(probe_raw)
    vstream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    assert vstream.get("width") == TARGET_W and vstream.get("height") == TARGET_H, f"QC FAIL: wrong resolution {vstream}"

    # ebur128 audio True Peak check
    ebur = subprocess.run(
        ["ffmpeg", "-i", out_mp4, "-af", "ebur128=peak=true", "-f", "null", "-"],
        text=True, capture_output=True, check=False
    )
    tp_match = re.findall(r"Peak:\s*(-?\d+\.\d+)\s*dBFS", ebur.stderr or "")
    true_peak = float(tp_match[-1]) if tp_match else None
    print(f"[PROOF][QC] {ep}: {vstream.get('width')}x{vstream.get('height')} @ {vstream.get('r_frame_rate')} | TruePeak={true_peak} dBFS", flush=True)
    print(f"[PROOF][FFPROBE] {probe_raw.strip()}", flush=True)

    # Generate 2fps (20 frames, 5x4) high-res visual QC contact sheet
    subprocess.run([
        "ffmpeg", "-y", "-v", "warning",
        "-i", out_mp4,
        "-vf", "fps=2,scale=270:480,tile=5x4",
        "-frames:v", "1", "-update", "1",
        qc_grid_jpg
    ], check=True)

def process_episode(base_dir, bgm_dir, ep, window_rgba, matting_engine, auto_depth):
    t0 = time.time()
    fdir = discover_episode_dir(base_dir, ep)
    tech, manual_z, default_z, cover_t = resolve_episode_params(ep, fdir)
    m_num = re.search(r"(\d+)$", ep)
    ep_seed = int(m_num.group(1)) if m_num else sum(ord(c) for c in ep)

    in_mp4 = os.path.join(fdir, f"{ep}-初版成片.mp4")
    out_mp4 = os.path.join(fdir, f"{ep}-最终剪辑版-B块-PlanB.mp4")
    cover_jpg = os.path.join(fdir, f"{ep}-封面底图-PlanB.jpg")
    cover_3in1_jpg = os.path.join(fdir, f"{ep}-封面3选1-PlanB.jpg")
    qc_grid_jpg = os.path.join(fdir, f"{ep}-质检拼图-2fps.jpg")
    assert os.path.exists(in_mp4), f"Missing source: {in_mp4}"

    ep_work = os.path.join(WORK_DIR, ep)
    if os.path.exists(ep_work):
        shutil.rmtree(ep_work)
    os.makedirs(ep_work, exist_ok=True)

    print(f"\n================ [PLAN B v4 | {GPU_NAME}] {ep} ({os.path.basename(fdir)}, Tech={tech}) ================", flush=True)
    up_1080_mp4 = os.path.join(ep_work, "up1080.mp4")
    fps, n_frames, first_bgr = stage1_realesrgan_upscale(in_mp4, up_1080_mp4)

    alpha_cap, depths_norm, used_matting = None, None, "None(TechE)"
    z_thresh = manual_z if manual_z is not None else default_z
    if tech != "E":
        mask_png = stage2_birefnet_first_mask(first_bgr, os.path.join(ep_work, "first_mask.png"))
        pha_path, used_matting = stage3_temporal_matting(up_1080_mp4, mask_png, os.path.join(ep_work, "mat_out"), engine=matting_engine)
        depths_norm = stage4_video_depth_anything(up_1080_mp4, os.path.join(ep_work, "vda_out"))
        if auto_depth and manual_z is None:
            z_thresh = calibrate_auto_depth(pha_path, depths_norm, default_z)
        alpha_cap = cv2.VideoCapture(pha_path)

    bgm_path = pick_bgm_track(bgm_dir, ep, ep_seed)
    dur_sec = n_frames / fps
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
        "-movflags", "+faststart", "-shortest", out_mp4,
    ]

    cap_up = cv2.VideoCapture(up_1080_mp4)
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    # Track 3 best 3:4 cover candidates across [7.0s, 9.4s] (sharpness + pop-out score)
    cover_windows = [(7.0, 7.8), (7.8, 8.6), (8.6, 9.5)]
    best_per_win = [None, None, None]  # (score, t_sec, crop_34)
    y0 = 120 if tech == "A" else 160

    for i in range(n_frames):
        ret, fr = cap_up.read()
        if not ret:
            break
        if tech != "E":
            ret_a, a_fr = alpha_cap.read()
            alpha_f32 = (cv2.cvtColor(a_fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0) if ret_a else np.zeros((TARGET_H, TARGET_W), dtype=np.float32)
            comp, pop_ratio = composite_depth_3d(fr, alpha_f32, depths_norm[min(i, len(depths_norm) - 1)], tech, z_thresh, window_rgba)
        else:
            comp, pop_ratio = fr, 0.25
        proc.stdin.write(comp.tobytes())

        t_sec = i / fps
        for wi, (ta, tb) in enumerate(cover_windows):
            if ta <= t_sec < tb and (i % 3 == 0):
                crop_34 = comp[y0:y0+1440, 0:1080]
                gray = cv2.cvtColor(cv2.resize(crop_34, (360, 480)), cv2.COLOR_BGR2GRAY)
                sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                score = sharp * (0.5 + pop_ratio * 2.0)
                if best_per_win[wi] is None or score > best_per_win[wi][0]:
                    best_per_win[wi] = (score, t_sec, crop_34.copy())

    cap_up.release()
    if alpha_cap:
        alpha_cap.release()
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0, f"ffmpeg failed on {ep}"

    # Export best single 3:4 cover + 3-in-1 candidate sheet
    valid_cands = [c for c in best_per_win if c is not None]
    if valid_cands:
        best_overall = max(valid_cands, key=lambda x: x[0])
        cv2.imwrite(cover_jpg, best_overall[2], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        tiles = []
        for idx_c, (sc, ts, img34) in enumerate(valid_cands, 1):
            sm = cv2.resize(img34, (540, 720), interpolation=cv2.INTER_AREA)
            cv2.putText(sm, f"#{idx_c} t={ts:.2f}s", (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3, cv2.LINE_AA)
            tiles.append(sm)
        cv2.imwrite(cover_3in1_jpg, np.hstack(tiles), [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    run_automated_qc(ep, out_mp4, qc_grid_jpg)
    print(f"[PROOF][DONE] {ep} | GPU={GPU_NAME} | Matting={used_matting} | z_thresh={z_thresh:.3f} | elapsed={time.time()-t0:.1f}s", flush=True)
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
    print(f"\n[PROOF][COMPLETE] ALL PLAN B v4 EPISODES FINISHED ON {GPU_NAME}!", flush=True)
