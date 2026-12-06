"""
OutFrame-GG v4.16.0 SeedVR2 base-plate engine.

SeedVR2 (ByteDance Seed, Apache-2.0) is a one-step diffusion-transformer video restorer that also targets AI-generated
footage. It replaces Real-ESRGAN as the default engine of the Stage 1b 1080x1920 base plate whenever the source is
smaller than 1080p. Real-ESRGAN stays available as the fast engine (`"sr_engine": "realesrgan"`).

Inference runs in a child process through the Apache-2.0 community CLI (numz/ComfyUI-SeedVR2_VideoUpscaler,
`inference_cli.py`), which adds what a single 16-24 GB GPU needs: BlockSwap, tiled VAE, temporal batch overlap,
LAB colour correction and SHA-256-verified weight downloads. The official repository needs an 80 GB H100 for 720p.

After inference two pure post-steps keep the plate faithful to the source:
  * low-frequency anchoring: the plate keeps SeedVR2's fine detail but takes its low-frequency structure and colour from
    the bicubic-upscaled source, so a diffusion model can never shift geometry, exposure or hue (the guided matte
    upsampling and the 720p audit stay aligned with the plate);
  * a fidelity report (PSNR of the plate downscaled back to the source canvas) recorded in the manifest.
Everything here except `run_seedvr2_cli` is pure NumPy / OpenCV and unit-tested without a GPU.
"""
import glob
import os
import subprocess
import sys

import cv2
import numpy as np

SR_ENGINES = ("seedvr2", "realesrgan")
DEFAULT_SR_ENGINE = "seedvr2"
SEEDVR2_DEFAULT_STRENGTH = 1.0       # full SeedVR2 detail (fidelity is enforced by low-frequency anchoring instead)
SEEDVR2_ANCHOR_SIGMA_REF = 2.0       # REF px: structure below this scale comes from the source
SEEDVR2_TEMPORAL_OVERLAP = 4
SEEDVR2_PREPEND_FRAMES = 4
SEEDVR2_SEED = 42
SEEDVR2_FIDELITY_MIN_PSNR = 30.0     # dB, plate downscaled to the source canvas vs. the source (reported, not blocking)

# Quality tiers by GPU memory. Batch sizes follow SeedVR2's 4n+1 rule; larger batches give better temporal consistency.
SEEDVR2_TIERS = {
    # v4.19.0: 7b needs a clear margin. L40S hosts report 44.4-47.4 GB, so a 45 GB line picked 7b on some hosts and
    # 3b on others for the same GPU type; "auto" now gives every 48 GB-class card the same 3b model.
    "7b_fp16": {"dit_model": "seedvr2_ema_7b_fp16.safetensors", "min_vram_gb": 60.0, "batch_size": 45,
                "blocks_to_swap": 0, "swap_io": False, "offload": "none"},
    "3b_fp16": {"dit_model": "seedvr2_ema_3b_fp16.safetensors", "min_vram_gb": 22.0, "batch_size": 21,
                "blocks_to_swap": 16, "swap_io": False, "offload": "cpu"},
    "3b_q8":   {"dit_model": "seedvr2_ema_3b-Q8_0.gguf", "min_vram_gb": 14.0, "batch_size": 9,
                "blocks_to_swap": 32, "swap_io": True, "offload": "cpu"},
}
SEEDVR2_VAE = "ema_vae_fp16.safetensors"
SEEDVR2_TIER_ORDER = ("7b_fp16", "3b_fp16", "3b_q8")


LOW_VRAM_TIERS = ("3b_q8",)          # T4-class model: used only on an approved T4 run (v4.16.3)


def pick_seedvr2_tier(vram_gb, requested="auto", low_vram_approved=False):
    """
    Pure: the best tier that fits `vram_gb`; an explicit tier is honoured. Raises when nothing fits.
    The low-VRAM (T4) tier is a different model, so it is chosen only when the T4 run was approved by the owner
    (`--allow-t4` / OUTFRAME_ALLOW_T4=1); otherwise the run stops instead of switching models silently.
    """
    req = str(requested or "auto").strip().lower()
    if req != "auto":
        if req not in SEEDVR2_TIERS:
            raise ValueError(f"Unknown sr_model '{requested}' (valid: auto, {', '.join(SEEDVR2_TIER_ORDER)})")
        if req in LOW_VRAM_TIERS and not low_vram_approved:
            raise RuntimeError(f"SeedVR2 tier '{req}' is the T4 model; it needs an approved T4 run (--allow-t4).")
        return req
    for name in SEEDVR2_TIER_ORDER:
        if float(vram_gb or 0.0) >= SEEDVR2_TIERS[name]["min_vram_gb"]:
            if name in LOW_VRAM_TIERS and not low_vram_approved:
                raise RuntimeError(
                    f"This GPU has {vram_gb} GB VRAM, so SeedVR2 would switch to the T4 model ({name}). That needs the "
                    f"owner's approval: run with --allow-t4 once approved, or set \"sr_engine\": \"realesrgan\".")
            return name
    raise RuntimeError(
        f"SeedVR2 needs a GPU with >= {SEEDVR2_TIERS['3b_q8']['min_vram_gb']:.0f} GB VRAM (found {vram_gb} GB). "
        f"Use a GPU channel, or set \"sr_engine\": \"realesrgan\" in outframe_config.json on purpose.")


def seedvr2_batch_size(tier, n_frames, override=None):
    """Pure: 4n+1 batch size, never longer than the clip (a whole short clip in one batch is the best case)."""
    b = int(override) if override else int(SEEDVR2_TIERS[tier]["batch_size"])
    n = max(1, int(n_frames))
    b = min(b, n if (n - 1) % 4 == 0 else ((n - 1) // 4) * 4 + 1)
    b = max(1, b)
    return b if (b - 1) % 4 == 0 else ((b - 1) // 4) * 4 + 1


def seedvr2_cli_args(cli_path, input_mp4, out_dir, tier, n_frames, model_dir=None, short_side=1080, long_side=1920,
                     batch_override=None, seed=SEEDVR2_SEED, python=None):
    """Pure: the full argv for one SeedVR2 run (PNG sequence out, LAB colour correction, tiled VAE, overlap)."""
    t = SEEDVR2_TIERS[tier]
    args = [python or sys.executable, cli_path, input_mp4,
            "--output", out_dir, "--output_format", "png",
            "--dit_model", t["dit_model"],
            "--resolution", str(int(short_side)), "--max_resolution", str(int(long_side)),
            "--batch_size", str(seedvr2_batch_size(tier, n_frames, batch_override)), "--uniform_batch_size",
            "--temporal_overlap", str(SEEDVR2_TEMPORAL_OVERLAP), "--prepend_frames", str(SEEDVR2_PREPEND_FRAMES),
            "--color_correction", "lab", "--seed", str(int(seed)),
            "--vae_encode_tiled", "--vae_decode_tiled",
            "--tensor_offload_device", "cpu"]
    if model_dir:
        args += ["--model_dir", model_dir]
    if t["offload"] != "none":
        args += ["--dit_offload_device", t["offload"], "--vae_offload_device", t["offload"]]
    if t["blocks_to_swap"]:
        args += ["--blocks_to_swap", str(int(t["blocks_to_swap"]))]
    if t["swap_io"]:
        args.append("--swap_io_components")
    return args


def run_seedvr2_cli(argv, log_path=None, env=None):
    """Run the SeedVR2 CLI in a child process (frees all VRAM on exit). Raises on failure with the log tail."""
    with open(log_path or os.devnull, "w", encoding="utf-8") as logf:
        proc = subprocess.run(argv, stdout=logf, stderr=subprocess.STDOUT, env=env)
    if proc.returncode != 0:
        tail = ""
        if log_path and os.path.isfile(log_path):
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                tail = "".join(f.readlines()[-40:])
        raise RuntimeError(f"SeedVR2 inference failed (exit {proc.returncode}).\n{tail}")


def list_seedvr2_frames(out_dir):
    """Sorted PNG frames written by the CLI (it nests them in a folder named after the input)."""
    files = sorted(glob.glob(os.path.join(out_dir, "**", "*.png"), recursive=True))
    return files


def anchor_low_frequency(sr_bgr, ref_up_bgr, sigma):
    """
    Pure: keep the high-frequency detail of `sr_bgr` and take low frequencies (structure, exposure, hue) from
    `ref_up_bgr` (the source upscaled with bicubic to the same size). float32 in, float32 out.
    """
    sr = sr_bgr.astype(np.float32)
    ref = ref_up_bgr.astype(np.float32)
    if sigma <= 0:
        return sr
    return cv2.GaussianBlur(ref, (0, 0), sigma) + (sr - cv2.GaussianBlur(sr, (0, 0), sigma))


def plate_fidelity_psnr(plate_bgr, src_bgr):
    """Pure: PSNR (dB) of the plate area-downscaled to the source canvas vs. the source, both lightly blurred."""
    h, w = src_bgr.shape[:2]
    small = cv2.resize(plate_bgr, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    a = cv2.GaussianBlur(small, (0, 0), 0.8)
    b = cv2.GaussianBlur(src_bgr.astype(np.float32), (0, 0), 0.8)
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 1e-6 else float(10.0 * np.log10(255.0 ** 2 / mse))


def summarize_fidelity(psnrs, min_psnr=SEEDVR2_FIDELITY_MIN_PSNR):
    arr = np.asarray(psnrs, dtype=np.float32)
    if arr.size == 0:
        return {"frames": 0}
    return {"frames": int(arr.size), "mean_psnr_db": round(float(arr.mean()), 2),
            "min_psnr_db": round(float(arr.min()), 2), "min_frame": int(arr.argmin()),
            "frames_below_threshold": int(np.sum(arr < min_psnr)), "threshold_db": min_psnr}
