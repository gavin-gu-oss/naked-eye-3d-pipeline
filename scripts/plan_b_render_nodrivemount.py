#!/usr/bin/env python3
"""
Plan B Maximum-Quality Naked-Eye 3D Renderer v3.1 (No-DriveMount NVMe Ready + Dynamic Zero-Hardcode + L4/T4)
"""
import os, re, sys, gc, glob, json, time, shutil, argparse, subprocess, urllib.request
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from PIL import Image

DEFAULT_BASE_DIR = "/content/job"
DEFAULT_BGM_DIR = "/content/job/_bgm"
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
assert VRAM_GB >= 14.5, f"ABORT: Insufficient VRAM ({VRAM_GB:.1f} GB) for Plan B (minimum T4 16GB)."

DEVICE = torch.device("cuda")

def free_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def run_cmd(cmd, cwd=None):
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)

def ensure_dependencies():
    pkgs = ["spandrel", "timm", "kornia", "transformers", "einops", "omegaconf", "hydra-core", "xformers"]
    for p in pkgs:
        mod = p.replace("-", "_").replace("hydra_core", "hydra")
        try:
            __import__(mod)
        except ImportError:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", p])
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

ensure_dependencies()

import spandrel
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
from matanyone import InferenceCore

ESRGAN_PATH = os.path.join(WEIGHTS_DIR, "RealESRGAN_x2plus.pth")
if not os.path.exists(ESRGAN_PATH):
    urllib.request.urlretrieve(
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        ESRGAN_PATH,
    )

BIREF_TF = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

KNOWN_PRESETS = {
    "3D-06": ("B", 0.52, 7.2),
    "3D-07": ("A", 0.50, 8.2),
    "3D-08": ("C", 0.54, 8.0),
    "3D-09": ("D", 0.50, 7.2),
    "3D-10": ("E", 0.50, 8.5),
    "3D-11": ("A", 0.50, 8.2),
    "3D-12": ("B", 0.52, 8.0),
    "3D-13": ("F1", 0.50, 8.2),
    "3D-14": ("C", 0.54, 8.2),
    "3D-15": ("A", 0.50, 8.2),
    "3D-16": ("D", 0.50, 8.0),
    "3D-17": ("F2", 0.52, 8.2),
    "3D-18": ("E", 0.50, 8.2),
    "3D-19": ("C", 0.54, 8.2),
    "3D-20": ("F1", 0.50, 8.2),
}
DEFAULT_Z_BY_TECH = {"A": 0.50, "B": 0.52, "C": 0.54, "D": 0.50, "E": 0.50, "F1": 0.50, "F2": 0.52}

def discover_episode_dir(base_dir, ep):
    exact = os.path.join(base_dir, ep)
    if os.path.isdir(exact):
        return exact
    for m in sorted(glob.glob(os.path.join(base_dir, f"{ep}-*"))):
        if os.path.isdir(m):
            return m
    raise FileNotFoundError(f"No folder found for episode '{ep}' under '{base_dir}'")

def resolve_episode_params(ep, fdir):
    cfg_path = os.path.join(fdir, "planb_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        tech = str(cfg.get("tech", "A")).upper()
        return tech, float(cfg.get("z_thresh", DEFAULT_Z_BY_TECH.get(tech, 0.50))), float(cfg.get("cover_t", 8.2))
    for doc_p in sorted(glob.glob(os.path.join(fdir, "*.md")) + glob.glob(os.path.join(fdir, "*.txt"))):
        try:
            with open(doc_p, "r", encoding="utf-8", errors="ignore") as f:
                txt = f.read()
            tech = None
            if re.search(r"手法\s*F2|四角取景框", txt): tech = "F2"
            elif re.search(r"手法\s*F1|手法\s*F\b|手机圆角框", txt): tech = "F1"
            elif re.search(r"手法\s*A\b|上下纯黑", txt): tech = "A"
            elif re.search(r"手法\s*B\b|双白竖线", txt): tech = "B"
            elif re.search(r"手法\s*C\b|木窗框|月洞门框", txt): tech = "C"
            elif re.search(r"手法\s*D\b|拍立得", txt): tech = "D"
            elif re.search(r"手法\s*E\b|前景.*遮挡", txt): tech = "E"
            if tech:
                zm = re.search(r"z_thresh\s*=\s*(0\.\d+)", txt)
                cm = re.search(r"t\s*=\s*(\d+(?:\.\d+)?)s", txt)
                return tech, (float(zm.group(1)) if zm else DEFAULT_Z_BY_TECH.get(tech, 0.50)), (float(cm.group(1)) if cm else 8.2)
        except Exception:
            pass
    return KNOWN_PRESETS.get(ep, ("A", 0.50, 8.2))

@torch.no_grad()
def stage1_realesrgan_upscale(in_mp4, out_1080_mp4):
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
        if idx % 40 == 0:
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
    birefnet = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to(DEVICE).eval().half()
    print("[PROOF][STAGE2] BiRefNet 1024x1024 FP16 loaded.", flush=True)
    rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    inp = BIREF_TF(Image.fromarray(rgb)).unsqueeze(0).half().to(DEVICE)
    pred = birefnet(inp)[-1].sigmoid().float()
    pred = F.interpolate(pred, size=(TARGET_H, TARGET_W), mode="bilinear", align_corners=False)
    cv2.imwrite(mask_png_path, (pred[0, 0].cpu().numpy() > 0.5).astype(np.uint8) * 255)
    del birefnet, inp, pred
    free_vram()
    return mask_png_path

def stage3_matanyone_video(up_1080_mp4, mask_png, mat_out):
    mat_processor = InferenceCore("PeiqingYang/MatAnyone")
    print("[PROOF][STAGE3] MatAnyone (CVPR 2025) loaded.", flush=True)
    _, pha_path = mat_processor.process_video(input_path=up_1080_mp4, mask_path=mask_png, output_path=mat_out)
    del mat_processor
    free_vram()
    return pha_path

def stage4_video_depth_anything(in_1080_mp4, depth_out_dir):
    os.makedirs(depth_out_dir, exist_ok=True)
    run_cmd([sys.executable, "run.py", "--input_video", in_1080_mp4, "--output_dir", depth_out_dir, "--encoder", "vits", "--target_fps", "-1", "--save_npz"], cwd=VDA_DIR)
    npz_files = glob.glob(os.path.join(depth_out_dir, "*.npz"))
    assert npz_files, "Video-Depth-Anything did not produce .npz depth output!"
    data = np.load(npz_files[0])
    depths = data["depths"] if "depths" in data else data[list(data.keys())[0]]
    d_min, d_max = float(np.percentile(depths, 2)), float(np.percentile(depths, 98))
    return np.clip((depths.astype(np.float32) - d_min) / max(1e-5, d_max - d_min), 0.0, 1.0)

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
    if tech == "E": return frame_bgr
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
        return frame_bgr
    depth_1080 = cv2.resize(depth_f32, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)
    depth_gate = np.clip((depth_1080 - (z_thresh - 0.04)) / 0.08, 0.0, 1.0)
    eff_a = np.clip(alpha_f32 * depth_gate, 0.0, 1.0)[:, :, None]
    M = np.float32([[1, 0, 8], [0, 1, 12]])
    sh = cv2.GaussianBlur(cv2.warpAffine(eff_a[:, :, 0], M, (TARGET_W, TARGET_H)), (31, 31), 12)
    framed = np.clip(framed.astype(np.float32) * (1.0 - np.clip(sh * 0.30, 0.0, 0.45)[:, :, None]), 0, 255).astype(np.uint8)
    return np.clip(frame_bgr.astype(np.float32) * eff_a + framed.astype(np.float32) * (1.0 - eff_a) + 0.5, 0, 255).astype(np.uint8)

def pick_bgm_track(bgm_dir, ep, ep_seed):
    if not bgm_dir or not os.path.isdir(bgm_dir):
        return None
    exact = sorted(glob.glob(os.path.join(bgm_dir, f"{ep}_bgm.*")))
    if exact:
        return exact[0]
    tracks = sorted(glob.glob(os.path.join(bgm_dir, "**", "*.mp3"), recursive=True) + glob.glob(os.path.join(bgm_dir, "**", "*.wav"), recursive=True))
    return tracks[ep_seed % len(tracks)] if tracks else None

def process_episode(base_dir, bgm_dir, ep, window_rgba):
    t0 = time.time()
    fdir = discover_episode_dir(base_dir, ep)
    tech, z_thresh, cover_t = resolve_episode_params(ep, fdir)
    m_num = re.search(r"(\d+)$", ep)
    ep_seed = int(m_num.group(1)) if m_num else sum(ord(c) for c in ep)

    in_mp4 = os.path.join(fdir, f"{ep}-初版成片.mp4")
    out_mp4 = os.path.join(fdir, f"{ep}-最终剪辑版-B块-PlanB.mp4")
    cover_jpg = os.path.join(fdir, f"{ep}-封面底图-PlanB.jpg")
    assert os.path.exists(in_mp4), f"Missing source: {in_mp4}"

    ep_work = os.path.join(WORK_DIR, ep)
    if os.path.exists(ep_work):
        shutil.rmtree(ep_work)
    os.makedirs(ep_work, exist_ok=True)

    print(f"\n================ [PLAN B v3.1 No-DriveMount | {GPU_NAME}] {ep} ({os.path.basename(fdir)}, Tech={tech}) ================", flush=True)
    up_1080_mp4 = os.path.join(ep_work, "up1080.mp4")
    fps, n_frames, first_bgr = stage1_realesrgan_upscale(in_mp4, up_1080_mp4)
    print(f"[{ep}] Stage 1 RealESRGAN done in {time.time()-t0:.1f}s", flush=True)

    alpha_cap, depths_norm = None, None
    if tech != "E":
        mask_png = stage2_birefnet_first_mask(first_bgr, os.path.join(ep_work, "first_mask.png"))
        pha_path = stage3_matanyone_video(up_1080_mp4, mask_png, os.path.join(ep_work, "matanyone_out"))
        print(f"[{ep}] Stage 3 MatAnyone done in {time.time()-t0:.1f}s", flush=True)
        depths_norm = stage4_video_depth_anything(up_1080_mp4, os.path.join(ep_work, "vda_out"))
        print(f"[{ep}] Stage 4 Video-Depth-Anything done in {time.time()-t0:.1f}s", flush=True)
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
            f"[2:a]atrim=0:{dur_sec:.3f},asetpts=PTS-STARTPTS,volume=-15dB,afade=t=in:st=0:d=0.15,afade=t=out:st={fade_out_st:.3f}:d=0.5[bgm];[1:a][bgm]amix=inputs=2:duration=first:normalize=0[aout]",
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
    cover_saved = False
    for i in range(n_frames):
        ret, fr = cap_up.read()
        if not ret:
            break
        if tech != "E":
            ret_a, a_fr = alpha_cap.read()
            alpha_f32 = (cv2.cvtColor(a_fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0) if ret_a else np.zeros((TARGET_H, TARGET_W), dtype=np.float32)
            comp = composite_depth_3d(fr, alpha_f32, depths_norm[min(i, len(depths_norm) - 1)], tech, z_thresh, window_rgba)
        else:
            comp = fr
        proc.stdin.write(comp.tobytes())
        if not cover_saved and (i / fps) >= cover_t:
            y0 = 120 if tech == "A" else 160
            cv2.imwrite(cover_jpg, comp[y0:y0+1440, 0:1080], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            cover_saved = True
        if (i + 1) % 60 == 0:
            print(f"  [HEARTBEAT][COMP] {i+1}/{n_frames} frames...", flush=True)

    cap_up.release()
    if alpha_cap: alpha_cap.release()
    proc.stdin.close()
    proc.wait()
    assert proc.returncode == 0, f"ffmpeg failed on {ep}"

    probe = subprocess.check_output([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,pix_fmt",
        "-of", "json", out_mp4
    ]).decode()
    print(f"[PROOF][OUTPUT] {ep} finished on {GPU_NAME} in {time.time()-t0:.1f}s | BGM={os.path.basename(bgm_path) if bgm_path else 'NativeOnly'}", flush=True)
    print(f"[PROOF][FFPROBE] {probe.strip()}", flush=True)
    shutil.rmtree(ep_work, ignore_errors=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--base-dir", default=DEFAULT_BASE_DIR)
    parser.add_argument("--bgm-dir", default=DEFAULT_BGM_DIR)
    args = parser.parse_args()
    window_rgba = make_photographic_window_frame()
    for ep in args.episodes:
        process_episode(args.base_dir, args.bgm_dir, ep, window_rgba)
    print(f"\n[PROOF][COMPLETE] ALL REQUESTED PLAN B EPISODES FINISHED ON {GPU_NAME}!", flush=True)
