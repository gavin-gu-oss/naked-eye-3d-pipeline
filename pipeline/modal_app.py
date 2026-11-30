"""
Plan B v4.10.0 — Modal Serverless Third Render Channel (pipeline/modal_app.py).

Workspace: gavin409477287 (Starter plan, $30/month free compute credit, hard spend cap $30).
GPU: L4 24GB ($0.80/hr, ~$0.30-$0.50 per 10s episode); optional A10 fallback ($1.10/hr).
Models: Identical 4 FP16 models as Colab/Kaggle (Real-ESRGAN x2plus, BiRefNet 1024, MatAnyone2/1,
        Video-Depth-Anything-Small) + ffmpeg + OpenCV. Zero CPU/Lanczos/u2net/mp4v/30fps downgrade.
Delivery: Direct formal mode (--no-export-review-sheets), 12D QC, BGM mix (-15 dB, 0.5s fade-out),
          outputs renamed with -Modal-<GPU> suffix (e.g. 3D-XX-最终剪辑版-B块-PlanB-Modal-L4.mp4).

Volumes:
  - planb-sources -> /vol/sources  (episode folders containing raw 3D-XX-初版成片*.mp4 & planb_config.json)
  - planb-outputs -> /vol/outputs  (finished -Modal-<GPU>.mp4, covers, manifests, frame-qc.json, _logs)
  - planb-bgm     -> /vol/bgm      (instrumental BGM library)

Usage:
  modal deploy pipeline/modal_app.py
  modal run pipeline/modal_app.py --episode 3D-08 --gpu L4
"""
import datetime
import json
import os
import shutil
import subprocess
import time

try:
    import modal
except ImportError:  # pragma: no cover - allows offline unit testing without modal SDK installed
    modal = None

from pipeline.config import (
    MODAL_GPU_RATES_USD_HR,
    MODAL_MONTHLY_BUDGET_USD,
    PIPELINE_VERSION,
    channel_output_filename,
)

APP_NAME = "planb-naked-eye-3d"
VOL_SOURCES_NAME = "planb-sources"
VOL_OUTPUTS_NAME = "planb-outputs"
VOL_BGM_NAME = "planb-bgm"
VOL_SOURCES_MOUNT = "/vol/sources"
VOL_OUTPUTS_MOUNT = "/vol/outputs"
VOL_BGM_MOUNT = "/vol/bgm"
REPO_MOUNT = "/root/naked-eye-3d-pipeline"


def estimate_modal_cost_usd(elapsed_sec, gpu="L4"):
    """Estimate Modal compute cost in USD (per-second billing)."""
    rate = float(MODAL_GPU_RATES_USD_HR.get(str(gpu).upper(), MODAL_GPU_RATES_USD_HR["L4"]))
    return round((max(0.0, float(elapsed_sec)) / 3600.0) * rate, 4)


def check_modal_budget(spend_log_path, planned_cost_usd=0.50, budget_usd=MODAL_MONTHLY_BUDGET_USD):
    """
    Hard monthly spend gate ($30.00 default, resets on 1st of month).
    Returns (allowed: bool, month_spent_usd: float, remaining_usd: float).
    """
    month_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    spent = 0.0
    if spend_log_path and os.path.isfile(spend_log_path):
        try:
            with open(spend_log_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            spent = float(data.get("months", {}).get(month_key, {}).get("total_usd", 0.0))
        except Exception:
            spent = 0.0
    remaining = round(max(0.0, float(budget_usd) - spent), 4)
    allowed = (spent + float(planned_cost_usd)) <= float(budget_usd)
    return allowed, round(spent, 4), remaining


def record_modal_spend(spend_log_path, ep, gpu, elapsed_sec, status="passed"):
    """Append per-episode Modal spend entry into _logs/modal_spend.json."""
    month_key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    cost = estimate_modal_cost_usd(elapsed_sec, gpu=gpu)
    data = {"budget_usd": MODAL_MONTHLY_BUDGET_USD, "months": {}}
    if spend_log_path and os.path.isfile(spend_log_path):
        try:
            with open(spend_log_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            pass
    m_entry = data.setdefault("months", {}).setdefault(month_key, {"total_usd": 0.0, "runs": []})
    m_entry["runs"].append({
        "episode": ep,
        "gpu": gpu,
        "elapsed_sec": round(float(elapsed_sec), 2),
        "est_cost_usd": cost,
        "status": status,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    m_entry["total_usd"] = round(sum(float(r.get("est_cost_usd", 0.0)) for r in m_entry["runs"]), 4)
    os.makedirs(os.path.dirname(os.path.abspath(spend_log_path)), exist_ok=True)
    tmp = f"{spend_log_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, spend_log_path)
    return cost, m_entry["total_usd"]


def build_modal_render_cmd(ep, base_dir, bgm_dir, cache_dir, profile="standard",
                           export_review_sheets=False, auto_repair=False, force=False):
    """Build deterministic Plan B v4.10.0 render CLI invocation inside Modal container."""
    cmd = [
        "python3", "-u", os.path.join(REPO_MOUNT, "scripts", "plan_b_render_v4.py"),
        "--episodes", ep,
        "--base-dir", base_dir,
        "--bgm-dir", bgm_dir,
        "--cache-dir", cache_dir,
        "--profile", profile,
        "--keep-cache",  # preserve stage checkpoints across preemption retries
    ]
    if export_review_sheets:
        cmd.append("--export-review-sheets")
    else:
        cmd.append("--no-export-review-sheets")
    if auto_repair:
        cmd.append("--auto-repair")
    if force:
        cmd.append("--force")
    return cmd


if modal is not None:
    app = modal.App(APP_NAME)

    vol_sources = modal.Volume.from_name(VOL_SOURCES_NAME, create_if_missing=True)
    vol_outputs = modal.Volume.from_name(VOL_OUTPUTS_NAME, create_if_missing=True)
    vol_bgm = modal.Volume.from_name(VOL_BGM_NAME, create_if_missing=True)

    _REPO_LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
        .pip_install(
            "torch>=2.3.0",
            "torchvision>=0.18.0",
            "opencv-python-headless>=4.9.0",
            "Pillow>=10.0.0",
            "numpy>=1.26.0,<2.0.0",
            "spandrel>=0.3.4,<0.5.0",
            "timm>=0.9.16,<1.1.0",
            "kornia>=0.7.2,<0.9.0",
            "transformers>=4.40.0,<5.0.0",
            "einops>=0.7.0,<0.9.0",
            "omegaconf>=2.3.0,<2.4.0",
            "hydra-core>=1.3.2,<1.4.0",
            "imageio>=2.31.0,<3.0.0",
            "imageio-ffmpeg>=0.4.9,<1.0.0",
            "huggingface-hub>=0.23.0,<2.0.0",
            "safetensors>=0.4.0,<1.0.0",
            "tqdm>=4.65.0,<5.0.0",
            "scipy>=1.10.0,<2.0.0",
            "matplotlib>=3.7.0,<4.0.0",
        )
        .add_local_dir(_REPO_LOCAL, remote_path=REPO_MOUNT)
    )

    @app.function(
        image=image,
        gpu="L4",
        timeout=3600,
        retries=modal.Retries(max_retries=2, initial_delay=15.0, backoff_coefficient=2.0),
        volumes={
            VOL_SOURCES_MOUNT: vol_sources,
            VOL_OUTPUTS_MOUNT: vol_outputs,
            VOL_BGM_MOUNT: vol_bgm,
        },
    )
    def render_episode_modal(
        episode: str,
        gpu_label: str = "L4",
        profile: str = "standard",
        export_review_sheets: bool = False,
        auto_repair: bool = False,
        force: bool = False,
    ) -> dict:
        """
        Render one episode on Modal L4 Serverless container using the exact Plan B v4.10.0 pipeline.
        Copies deliverables to /vol/outputs/<ep>/ with -Modal-<GPU> suffix and logs spend.
        """
        t0 = time.time()
        spend_log = os.path.join(VOL_OUTPUTS_MOUNT, "_logs", "modal_spend.json")
        allowed, spent, remaining = check_modal_budget(spend_log)
        if not allowed:
            raise RuntimeError(
                f"[MODAL-BUDGET-ABORT] Monthly spend ${spent:.2f} reached/exceeds ${MODAL_MONTHLY_BUDGET_USD:.2f} cap."
            )

        # Copy source folder to fast container-local /tmp workspace so FUSE I/O never bottlenecks
        vol_sources.reload()
        vol_bgm.reload()
        work_base = "/tmp/planb_modal_work"
        cache_dir = os.path.join(VOL_OUTPUTS_MOUNT, "_cache", episode)
        os.makedirs(work_base, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        # Locate episode folder in /vol/sources
        src_ep_dir = None
        for entry in sorted(os.listdir(VOL_SOURCES_MOUNT)):
            full = os.path.join(VOL_SOURCES_MOUNT, entry)
            if os.path.isdir(full) and (entry == episode or entry.startswith(f"{episode}-")):
                src_ep_dir = full
                break
        if src_ep_dir is None:
            raise FileNotFoundError(f"Episode folder for {episode} not found in {VOL_SOURCES_MOUNT}")

        local_ep_dir = os.path.join(work_base, os.path.basename(src_ep_dir))
        if os.path.exists(local_ep_dir):
            shutil.rmtree(local_ep_dir)
        shutil.copytree(src_ep_dir, local_ep_dir)

        cmd = build_modal_render_cmd(
            episode,
            base_dir=work_base,
            bgm_dir=VOL_BGM_MOUNT,
            cache_dir=cache_dir,
            profile=profile,
            export_review_sheets=export_review_sheets,
            auto_repair=auto_repair,
            force=force,
        )
        status = "passed"
        try:
            subprocess.run(cmd, check=True)
        except Exception:
            status = "failed"
            elapsed = time.time() - t0
            record_modal_spend(spend_log, episode, gpu_label, elapsed, status="failed")
            vol_outputs.commit()
            raise

        # Stage outputs into /vol/outputs/<ep_folder>/ with -Modal-<GPU> suffix
        out_ep_dir = os.path.join(VOL_OUTPUTS_MOUNT, os.path.basename(src_ep_dir))
        os.makedirs(out_ep_dir, exist_ok=True)
        rename_map = {
            f"{episode}-最终剪辑版-B块-PlanB.mp4": channel_output_filename(episode, "modal", gpu_label, "mp4"),
            f"{episode}-封面底图-PlanB.jpg": channel_output_filename(episode, "modal", gpu_label, "cover"),
            f"{episode}-封面3选1-PlanB.jpg": channel_output_filename(episode, "modal", gpu_label, "cover3"),
            f"{episode}-render-manifest.json": channel_output_filename(episode, "modal", gpu_label, "manifest"),
            f"{episode}-frame-qc.json": channel_output_filename(episode, "modal", gpu_label, "frame_qc"),
        }
        copied_files = {}
        for src_name, dst_name in rename_map.items():
            sp = os.path.join(local_ep_dir, src_name)
            if os.path.isfile(sp):
                dp = os.path.join(out_ep_dir, dst_name)
                shutil.copy2(sp, dp)
                copied_files[dst_name] = dp

        # Also copy quality summary & qc grid
        for fn in os.listdir(local_ep_dir):
            if fn.endswith("-quality-summary.json") or "质检拼图" in fn:
                shutil.copy2(os.path.join(local_ep_dir, fn), os.path.join(out_ep_dir, fn))

        elapsed = time.time() - t0
        est_cost, month_total = record_modal_spend(spend_log, episode, gpu_label, elapsed, status=status)
        # Clean per-episode cache on success
        shutil.rmtree(cache_dir, ignore_errors=True)
        vol_outputs.commit()
        return {
            "episode": episode,
            "channel": "modal",
            "gpu": gpu_label,
            "pipeline_version": PIPELINE_VERSION,
            "status": status,
            "elapsed_sec": round(elapsed, 2),
            "est_cost_usd": est_cost,
            "month_total_usd": month_total,
            "outputs": sorted(copied_files.keys()),
            "output_dir": out_ep_dir,
        }

    @app.local_entrypoint()
    def cli_entry(
        episode: str,
        gpu: str = "L4",
        profile: str = "standard",
        export_review_sheets: bool = False,
        auto_repair: bool = False,
        force: bool = False,
    ):
        res = render_episode_modal.remote(
            episode=episode,
            gpu_label=gpu,
            profile=profile,
            export_review_sheets=export_review_sheets,
            auto_repair=auto_repair,
            force=force,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
