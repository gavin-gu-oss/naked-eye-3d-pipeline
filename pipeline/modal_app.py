"""
OutFrame-GG v4.10.0 — Modal Serverless Third Render Channel (pipeline/modal_app.py).

Workspace: gavin409477287 (Starter plan, $30/month free compute credit, hard spend cap $30).
GPU: L4 24GB ($0.80/hr, ~$0.30-$0.50 per 10s episode); optional A10 fallback ($1.10/hr).
Models: Identical 4 FP16 models as Colab/Kaggle (Real-ESRGAN x2plus, BiRefNet 1024, MatAnyone2/1,
        Video-Depth-Anything-Small) + ffmpeg + OpenCV. Zero CPU/Lanczos/u2net/mp4v/30fps downgrade.
Delivery: Direct formal mode (--no-export-review-sheets), 12D QC, BGM mix (-15 dB, 0.5s fade-out),
          outputs renamed with -Modal-<GPU> suffix (e.g. 3D-XX-最终剪辑版-B块-Modal-L4.mp4).

Volumes:
  - outframe-sources -> /vol/sources  (episode folders containing raw 3D-XX-初版成片*.mp4 & outframe_config.json)
  - outframe-outputs -> /vol/outputs  (finished -Modal-<GPU>.mp4, covers, manifests, frame-qc.json, _logs)
  - outframe-bgm     -> /vol/bgm      (instrumental BGM library)

Usage:
  modal deploy pipeline/modal_app.py
  modal run pipeline/modal_app.py --episode 3D-08 --gpu L4
"""
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _candidate_root in (_REPO_ROOT, "/root/naked-eye-3d-pipeline", "/root"):
    if os.path.isdir(_candidate_root) and _candidate_root not in sys.path:
        sys.path.insert(0, _candidate_root)

try:
    import modal
except ImportError:  # pragma: no cover - allows offline unit testing without modal SDK installed
    modal = None

from pipeline.config import (
    MODAL_GPU_RATES_USD_HR,
    MODAL_GPU_SPEC_MAP,
    MODAL_MONTHLY_BUDGET_USD,
    MODAL_SUPPORTED_GPUS,
    PIPELINE_VERSION,
    channel_output_filename,
    resolve_pinned_deps,
)

APP_NAME = "outframe-gg"
VOL_SOURCES_NAME = "outframe-sources"
VOL_OUTPUTS_NAME = "outframe-outputs"
VOL_BGM_NAME = "outframe-bgm"
VOL_SOURCES_MOUNT = "/vol/sources"
VOL_OUTPUTS_MOUNT = "/vol/outputs"
VOL_BGM_MOUNT = "/vol/bgm"
REPO_MOUNT = "/root/naked-eye-3d-pipeline"
VDA_DIR = "/content/Video-Depth-Anything"

VDA_EXCLUDED_PKGS = frozenset({"torch", "torchvision", "torchaudio", "xformers", "opencv-python", "numpy"})
VDA_CORE_PIP_PKGS = (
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
    "easydict>=1.10,<2.0",
    "decord>=0.6.0,<1.0.0",
    "scikit-image>=0.22.0,<1.0.0",
    "imageio>=2.31.0,<3.0.0",
    "imageio-ffmpeg>=0.4.9,<1.0.0",
    "huggingface-hub>=0.23.0,<2.0.0",
    "safetensors>=0.4.0,<1.0.0",
    "tqdm>=4.65.0,<5.0.0",
    "scipy>=1.10.0,<2.0.0",
    "matplotlib>=3.7.0,<4.0.0",
)

BUILD_IMPORT_CHECK_CODE = (
    "import sys; "
    "import pipeline, pipeline.config, pipeline.overlays, pipeline.matting, pipeline.qc, pipeline.repair, pipeline.delivery; "
    "import easydict, einops, timm, decord, imageio, imageio_ffmpeg, matplotlib, scipy, skimage, huggingface_hub, safetensors; "
    "import cv2, spandrel, kornia, transformers, omegaconf, hydra, torch, torchvision; "
    f"sys.path.insert(0, {VDA_DIR!r}); "
    "from video_depth_anything.video_depth import VideoDepthAnything; "
    "from utils.dc_utils import read_video_frames; "
    "print('[BUILD-CHECK] OK: pipeline + Video-Depth-Anything + runtime deps verified.')"
)


# v4.28: the image check runs before the repo is added (third-party deps and Video-Depth-Anything only), so the repo
# can be mounted at container start (copy=False): changing the code no longer rebuilds the image.
DEPS_IMPORT_CHECK_CODE = (
    "import sys; "
    "import easydict, einops, timm, decord, imageio, imageio_ffmpeg, matplotlib, scipy, skimage, huggingface_hub, safetensors; "
    "import cv2, spandrel, kornia, transformers, omegaconf, hydra, torch, torchvision; "
    f"sys.path.insert(0, {VDA_DIR!r}); "
    "from video_depth_anything.video_depth import VideoDepthAnything; "
    "from utils.dc_utils import read_video_frames; "
    "print('[BUILD-CHECK] OK: Video-Depth-Anything + runtime deps verified (repo is mounted at start).')"
)
REPO_MOUNT_IGNORE = ["__pycache__", "*.pyc", ".pytest_cache", ".git", ".github"]


def filter_vda_requirements(lines, excluded=VDA_EXCLUDED_PKGS):
    """Filter VDA requirements.txt lines, excluding torch/torchvision/torchaudio/xformers/opencv-python/numpy."""
    out = []
    excluded_norm = {p.lower().replace("_", "-") for p in excluded}
    for raw in lines:
        line = str(raw).split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"^([A-Za-z0-9_.-]+)", line)
        if not m:
            continue
        pkg_norm = m.group(1).lower().replace("_", "-")
        if pkg_norm in excluded_norm or pkg_norm == "math":
            continue
        out.append(line)
    return out


MODAL_EPISODE_TIMEOUT_SEC = 7200   # v4.16.2: SeedVR2 base plate adds GPU time per episode (was 3600)


PREFLIGHT_GPU = "T4"                # v4.26: raw-clip preflight (BiRefNet + Depth Anything V2 Small, 40 frames per clip)
PREFLIGHT_TIMEOUT_SEC = 1800
PREFLIGHT_PLANNED_USD = 0.05
PREFLIGHT_JSON_MARK = "OUTFRAME_PREFLIGHT_JSON:"
# v4.28.1: `modal run --detach ... --spawn-only` prints this once the render call exists on Modal, then the local
# client exits. The batch tool waits for this line, not for the app id (3D-05, 2026-12-07: the client was gone
# before `.remote()` once, and a 20-minute render was cancelled at the final encode the second time).
SPAWN_MARK = "[SPAWNED]"


def run_clip_preflight_jobs(jobs, root, models, check_clip, fps_sample=4.0, break_window=None):
    """
    v4.26: score raw clips that sit in the sources volume. `jobs` items: {"ep", "folder", "clip", "frame", "tech"}
    (folder relative to `root`, clip / frame plain file names). Returns {ep: report}; a clip that cannot be read
    becomes a FAIL report instead of stopping the other episodes.
    """
    from pipeline.rules_3d import BREAK_WINDOW_SEC

    window = tuple(break_window or BREAK_WINDOW_SEC)
    out = {}
    for job in jobs:
        ep = job["ep"]
        folder = os.path.join(root, job["folder"])
        clip = os.path.join(folder, job["clip"])
        frame = os.path.join(folder, job["frame"]) if job.get("frame") else None
        t0 = time.time()
        try:
            rep = check_clip(clip, models, job.get("tech") or "F1", fps_sample, window,
                             first_frame=frame, progress=ep)
        except Exception as exc:  # one broken clip must not cost the rest of the batch
            rep = {"verdict": "FAIL", "score": 0.0, "checks": [
                {"check": "clip_unreadable", "level": "fail", "detail": f"{job['clip']}: {exc}", "value": None}]}
        rep["elapsed_sec"] = round(time.time() - t0, 2)
        print(f"[PREFLIGHT] {ep}: {rep['verdict']} ({rep['score']}/10) in {rep['elapsed_sec']} s", flush=True)
        out[ep] = rep
    return out


def parse_preflight_output(text):
    """The JSON line the preflight entrypoint prints after PREFLIGHT_JSON_MARK, or None."""
    for line in reversed(str(text or "").splitlines()):
        i = line.find(PREFLIGHT_JSON_MARK)
        if i >= 0:
            try:
                return json.loads(line[i + len(PREFLIGHT_JSON_MARK):])
            except ValueError:
                return None
    return None


def resolve_modal_gpu(gpu="L40S"):
    """Normalize user GPU tier (L40S/L4/A100/A10/H100/T4) -> (canonical_label, modal_gpu_spec)."""
    g = str(gpu or "L40S").strip().upper()
    if g not in MODAL_GPU_SPEC_MAP:
        raise ValueError(f"Unsupported Modal GPU '{gpu}' (supported: {MODAL_SUPPORTED_GPUS})")
    label = "A100" if g.startswith("A100") else g
    return label, MODAL_GPU_SPEC_MAP[g]


def estimate_modal_cost_usd(elapsed_sec, gpu="L4"):
    """Estimate Modal compute cost in USD (per-second billing)."""
    _, spec = resolve_modal_gpu(gpu) if str(gpu or "L4").strip().upper() in MODAL_GPU_SPEC_MAP else (str(gpu).upper(), str(gpu).upper())
    rate = float(MODAL_GPU_RATES_USD_HR.get(spec, MODAL_GPU_RATES_USD_HR["L4"]))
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


def record_modal_spend(spend_log_path, ep, gpu, elapsed_sec, status="passed", kind="render"):
    """Append a Modal spend entry into _logs/modal_spend.json (`kind`: render, or preflight for v4.26 clip checks)."""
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
        "kind": kind,
        "recorded_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    })
    m_entry["total_usd"] = round(sum(float(r.get("est_cost_usd", 0.0)) for r in m_entry["runs"]), 4)
    os.makedirs(os.path.dirname(os.path.abspath(spend_log_path)), exist_ok=True)
    tmp = f"{spend_log_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, spend_log_path)
    return cost, m_entry["total_usd"]


def interrupt_status(exc):
    """v4.28.1: "cancelled" for Modal's InputCancellation (a BaseException) or a keyboard interrupt, else "failed"."""
    if isinstance(exc, KeyboardInterrupt) or type(exc).__name__ == "InputCancellation":
        return "cancelled"
    return "failed"


def record_interrupted_run(spend_log_path, ep, gpu, elapsed_sec, exc):
    """v4.28.1: record a render that raised or was cancelled, so its GPU time still counts toward the $30 cap."""
    status = interrupt_status(exc)
    print(f"[MODAL-{status.upper()}] {ep} on {gpu} after {float(elapsed_sec):.0f} s: {type(exc).__name__}: {exc}",
          flush=True)
    return record_modal_spend(spend_log_path, ep, gpu, elapsed_sec, status=status)


def resolve_modal_source_dir(root, episode, source_folder=""):
    """
    v4.17.0: pick the episode folder inside the sources volume.
    With `source_folder` (a path relative to the volume root, e.g. "_golden/3D-25-G01-..."), exactly that folder is used
    and its last part must belong to the episode. Golden samples live under "_golden/", which the old top-level scan
    never enters, so production runs and golden runs can never pick up each other's folder.
    Without it, the old rule stays: first sorted top-level entry equal to the episode or starting with "<episode>-".
    """
    if source_folder:
        rel = str(source_folder).strip().strip("/")
        parts = [p for p in rel.split("/") if p]
        if not parts or any(p in (".", "..") for p in parts):
            raise ValueError(f"source_folder '{source_folder}' must be a plain relative path")
        name = parts[-1]
        if not (name == episode or name.startswith(f"{episode}-")):
            raise ValueError(f"source_folder '{name}' does not belong to episode {episode}")
        full = os.path.join(root, *parts)
        if not os.path.isdir(full):
            raise FileNotFoundError(f"source_folder '{name}' not found in {root}")
        return full
    for entry in sorted(os.listdir(root)):
        full = os.path.join(root, entry)
        if os.path.isdir(full) and (entry == episode or entry.startswith(f"{episode}-")):
            return full
    raise FileNotFoundError(f"Episode folder for {episode} not found in {root}")


def build_modal_render_cmd(ep, base_dir, bgm_dir, cache_dir, profile="standard",
                           export_review_sheets=False, auto_repair=True, force=False,
                           frame_fixes=None, export_review_cache=False, patch_frames=False,
                           reanchor_tail=True, allow_t4=False):
    """Build deterministic OutFrame-GG render CLI invocation inside Modal container (supports L40S/L4/A100/A10/H100/T4 + OutFrame-GG+)."""
    cmd = [
        "python3", "-u", os.path.join(REPO_MOUNT, "scripts", "outframe_render.py"),
        "--episodes", ep,
        "--base-dir", base_dir,
        "--bgm-dir", bgm_dir,
        "--cache-dir", cache_dir,
        "--profile", profile,
        "--keep-cache",
    ]
    if export_review_sheets:
        cmd.append("--export-review-sheets")
    else:
        cmd.append("--no-export-review-sheets")
    if auto_repair:
        cmd.append("--auto-repair")
    else:
        cmd.append("--no-auto-repair")
    if force:
        cmd.append("--force")
    if frame_fixes:
        cmd += ["--frame-fixes", str(frame_fixes)]
    if export_review_cache:
        cmd.append("--export-review-cache")
    if patch_frames:
        cmd.append("--patch-frames")
    if not reanchor_tail:
        cmd.append("--no-reanchor-tail")
    if allow_t4:
        cmd.append("--allow-t4")
    return cmd


if modal is not None:
    app = modal.App(APP_NAME)

    vol_sources = modal.Volume.from_name(VOL_SOURCES_NAME, create_if_missing=True)
    vol_outputs = modal.Volume.from_name(VOL_OUTPUTS_NAME, create_if_missing=True)
    vol_bgm = modal.Volume.from_name(VOL_BGM_NAME, create_if_missing=True)

    _REPO_LOCAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _PINNED = resolve_pinned_deps()
    _VDA_REPO = _PINNED["vda_repo"]
    _VDA_REF = _PINNED["vda_ref"]
    _VDA_FILTER_INSTALL_CMD = (
        f"git clone --depth 1 --branch {_VDA_REF} {_VDA_REPO} {VDA_DIR} && "
        "python3 -c \""
        "import re, pathlib; "
        f"excl = {sorted(VDA_EXCLUDED_PKGS)!r}; "
        f"lines = pathlib.Path('{VDA_DIR}/requirements.txt').read_text(encoding='utf-8').splitlines(); "
        "kept = []; "
        "[kept.append(l) for raw in lines for l in [raw.split('#', 1)[0].strip()] "
        "if l and not l.startswith('-') and re.match(r'^([A-Za-z0-9_.-]+)', l) "
        "and re.match(r'^([A-Za-z0-9_.-]+)', l).group(1).lower().replace('_', '-') not in set(excl) | {'math'}]; "
        "pathlib.Path('/tmp/vda_requirements_filtered.txt').write_text('\\n'.join(kept) + '\\n', encoding='utf-8'); "
        "pathlib.Path('/tmp/vda_constraints.txt').write_text('numpy>=1.26.0,<2.0.0\\n', encoding='utf-8'); "
        "print('[BUILD-VDA-REQS]', kept)"
        "\" && "
        "pip install --no-cache-dir -c /tmp/vda_constraints.txt -r /tmp/vda_requirements_filtered.txt"
    )
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("ffmpeg", "git", "libgl1", "libglib2.0-0")
        .pip_install(*VDA_CORE_PIP_PKGS)
        .run_commands(_VDA_FILTER_INSTALL_CMD)
        .env({
            "PYTHONPATH": f"{REPO_MOUNT}:/root",
            "OUTFRAME_MODEL_LOCK": f"{REPO_MOUNT}/models/model_lock.json",
        })
        .run_commands(f'python3 -c "{DEPS_IMPORT_CHECK_CODE}"')
        # v4.28: mounted at container start, not copied into a layer, so a code change does not rebuild the image
        .add_local_dir(_REPO_LOCAL, remote_path=REPO_MOUNT, copy=False, ignore=REPO_MOUNT_IGNORE)
        .add_local_python_source("pipeline", copy=False)
    )

    _COMMON_VOLUMES = {
        VOL_SOURCES_MOUNT: vol_sources,
        VOL_OUTPUTS_MOUNT: vol_outputs,
        VOL_BGM_MOUNT: vol_bgm,
    }
    _COMMON_RETRIES = modal.Retries(max_retries=2, initial_delay=15.0, backoff_coefficient=2.0)

    def _run_episode_modal_impl(
        episode: str,
        gpu_label: str = "L40S",
        profile: str = "standard",
        export_review_sheets: bool = False,
        auto_repair: bool = True,
        force: bool = False,
        frame_fixes: str = "",
        export_review_cache: bool = False,
        patch_frames: bool = False,
        reanchor_tail: bool = True,
        source_folder: str = "",
    ) -> dict:
        t0 = time.time()
        gpu_label, _ = resolve_modal_gpu(gpu_label)
        vol_outputs.reload()
        spend_log = os.path.join(VOL_OUTPUTS_MOUNT, "_logs", "modal_spend.json")
        allowed, spent, remaining = check_modal_budget(spend_log)
        if not allowed:
            raise RuntimeError(
                f"[MODAL-BUDGET-ABORT] Monthly spend ${spent:.2f} reached/exceeds ${MODAL_MONTHLY_BUDGET_USD:.2f} cap."
            )

        vol_sources.reload()
        vol_bgm.reload()
        work_base = "/tmp/outframe_modal_work"
        src_ep_dir = resolve_modal_source_dir(VOL_SOURCES_MOUNT, episode, source_folder)
        cache_key = os.path.basename(src_ep_dir) if source_folder else episode
        cache_dir = os.path.join(VOL_OUTPUTS_MOUNT, "_cache", cache_key)
        os.makedirs(work_base, exist_ok=True)
        os.makedirs(cache_dir, exist_ok=True)

        local_ep_dir = os.path.join(work_base, os.path.basename(src_ep_dir))
        if os.path.exists(local_ep_dir):
            shutil.rmtree(local_ep_dir)
        shutil.copytree(src_ep_dir, local_ep_dir)

        resolved_fixes = None
        if frame_fixes:
            cand = frame_fixes if os.path.isabs(frame_fixes) else os.path.join(local_ep_dir, os.path.basename(frame_fixes))
            resolved_fixes = cand if os.path.isfile(cand) else frame_fixes

        cmd = build_modal_render_cmd(
            episode,
            base_dir=work_base,
            bgm_dir=VOL_BGM_MOUNT,
            cache_dir=cache_dir,
            profile=profile,
            export_review_sheets=export_review_sheets,
            auto_repair=auto_repair,
            force=force,
            frame_fixes=resolved_fixes,
            export_review_cache=export_review_cache,
            patch_frames=patch_frames,
            reanchor_tail=reanchor_tail,
            allow_t4=(gpu_label == "T4"),
        )
        status = "passed"
        try:
            subprocess.run(cmd, check=True)
        except BaseException as exc:
            # v4.28.1: Modal's InputCancellation is a BaseException; `except Exception` let it skip the spend log
            # and the volume commit. Best effort: the container may be stopped right after a cancellation.
            try:
                record_interrupted_run(spend_log, episode, gpu_label, time.time() - t0, exc)
                vol_outputs.commit()
            except BaseException:
                pass
            raise

        out_ep_dir = os.path.join(VOL_OUTPUTS_MOUNT, os.path.basename(src_ep_dir))
        os.makedirs(out_ep_dir, exist_ok=True)
        rename_map = {
            f"{episode}-最终剪辑版-B块.mp4": channel_output_filename(episode, "modal", gpu_label, "mp4"),
            f"{episode}-封面底图.jpg": channel_output_filename(episode, "modal", gpu_label, "cover"),
            f"{episode}-封面3选1.jpg": channel_output_filename(episode, "modal", gpu_label, "cover3"),
            f"{episode}-render-manifest.json": channel_output_filename(episode, "modal", gpu_label, "manifest"),
            f"{episode}-frame-qc.json": channel_output_filename(episode, "modal", gpu_label, "frame_qc"),
            f"{episode}-质检结果图.jpg": channel_output_filename(episode, "modal", gpu_label, "qc_card"),
        }
        copied_files = {}
        for src_name, dst_name in rename_map.items():
            sp = os.path.join(local_ep_dir, src_name)
            if os.path.isfile(sp):
                dp = os.path.join(out_ep_dir, dst_name)
                shutil.copy2(sp, dp)
                copied_files[dst_name] = dp

        for fn in os.listdir(local_ep_dir):
            if fn.endswith("-quality-summary.json") or fn.endswith("-repair-history.jsonl") or "质检拼图" in fn:
                shutil.copy2(os.path.join(local_ep_dir, fn), os.path.join(out_ep_dir, fn))

        # Copy review sheets & _review_cache whenever exported (explicitly or auto-triggered by NEEDS_REVIEW gate)
        rev_src = os.path.join(local_ep_dir, f"{episode}-全帧复核")
        if os.path.isdir(rev_src):
            rev_dst = os.path.join(out_ep_dir, f"{episode}-全帧复核")
            if os.path.exists(rev_dst):
                shutil.rmtree(rev_dst)
            shutil.copytree(rev_src, rev_dst)
            copied_files[f"{episode}-全帧复核"] = rev_dst

        rc_src = os.path.join(local_ep_dir, "_review_cache")
        if os.path.isdir(rc_src):
            rc_dst = os.path.join(out_ep_dir, "_review_cache")
            if os.path.exists(rc_dst):
                shutil.rmtree(rc_dst)
            shutil.copytree(rc_src, rc_dst)
            copied_files["_review_cache"] = rc_dst

        elapsed = time.time() - t0
        est_cost, month_total = record_modal_spend(spend_log, episode, gpu_label, elapsed, status=status)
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

    @app.function(image=image, gpu="L40S", timeout=MODAL_EPISODE_TIMEOUT_SEC, retries=_COMMON_RETRIES, volumes=_COMMON_VOLUMES)
    def render_episode_modal_l40s(
        episode: str, gpu_label: str = "L40S", profile: str = "standard",
        export_review_sheets: bool = False, auto_repair: bool = True, force: bool = False,
        frame_fixes: str = "", export_review_cache: bool = False, patch_frames: bool = False,
        reanchor_tail: bool = True, source_folder: str = "",
    ) -> dict:
        return _run_episode_modal_impl(
            episode, "L40S", profile, export_review_sheets, auto_repair, force,
            frame_fixes, export_review_cache, patch_frames, reanchor_tail, source_folder,
        )

    @app.function(image=image, gpu="T4", timeout=MODAL_EPISODE_TIMEOUT_SEC, retries=_COMMON_RETRIES, volumes=_COMMON_VOLUMES)
    def render_episode_modal_t4(
        episode: str, gpu_label: str = "T4", profile: str = "standard",
        export_review_sheets: bool = False, auto_repair: bool = True, force: bool = False,
        frame_fixes: str = "", export_review_cache: bool = False, patch_frames: bool = False,
        reanchor_tail: bool = True, source_folder: str = "",
    ) -> dict:
        return _run_episode_modal_impl(
            episode, "T4", profile, export_review_sheets, auto_repair, force,
            frame_fixes, export_review_cache, patch_frames, reanchor_tail, source_folder,
        )

    @app.function(image=image, gpu="L4", timeout=MODAL_EPISODE_TIMEOUT_SEC, retries=_COMMON_RETRIES, volumes=_COMMON_VOLUMES)
    def render_episode_modal(
        episode: str, gpu_label: str = "L4", profile: str = "standard",
        export_review_sheets: bool = False, auto_repair: bool = True, force: bool = False,
        frame_fixes: str = "", export_review_cache: bool = False, patch_frames: bool = False,
        reanchor_tail: bool = True, source_folder: str = "",
    ) -> dict:
        return _run_episode_modal_impl(
            episode, "L4", profile, export_review_sheets, auto_repair, force,
            frame_fixes, export_review_cache, patch_frames, reanchor_tail, source_folder,
        )

    @app.function(image=image, gpu="A10", timeout=MODAL_EPISODE_TIMEOUT_SEC, retries=_COMMON_RETRIES, volumes=_COMMON_VOLUMES)
    def render_episode_modal_a10(
        episode: str, gpu_label: str = "A10", profile: str = "standard",
        export_review_sheets: bool = False, auto_repair: bool = True, force: bool = False,
        frame_fixes: str = "", export_review_cache: bool = False, patch_frames: bool = False,
        reanchor_tail: bool = True, source_folder: str = "",
    ) -> dict:
        return _run_episode_modal_impl(
            episode, "A10", profile, export_review_sheets, auto_repair, force,
            frame_fixes, export_review_cache, patch_frames, reanchor_tail, source_folder,
        )

    @app.function(image=image, gpu="A100-40GB", timeout=MODAL_EPISODE_TIMEOUT_SEC, retries=_COMMON_RETRIES, volumes=_COMMON_VOLUMES)
    def render_episode_modal_a100(
        episode: str, gpu_label: str = "A100", profile: str = "standard",
        export_review_sheets: bool = False, auto_repair: bool = True, force: bool = False,
        frame_fixes: str = "", export_review_cache: bool = False, patch_frames: bool = False,
        reanchor_tail: bool = True, source_folder: str = "",
    ) -> dict:
        return _run_episode_modal_impl(
            episode, "A100", profile, export_review_sheets, auto_repair, force,
            frame_fixes, export_review_cache, patch_frames, reanchor_tail, source_folder,
        )

    @app.function(image=image, gpu="H100", timeout=MODAL_EPISODE_TIMEOUT_SEC, retries=_COMMON_RETRIES, volumes=_COMMON_VOLUMES)
    def render_episode_modal_h100(
        episode: str, gpu_label: str = "H100", profile: str = "standard",
        export_review_sheets: bool = False, auto_repair: bool = True, force: bool = False,
        frame_fixes: str = "", export_review_cache: bool = False, patch_frames: bool = False,
        reanchor_tail: bool = True, source_folder: str = "",
    ) -> dict:
        return _run_episode_modal_impl(
            episode, "H100", profile, export_review_sheets, auto_repair, force,
            frame_fixes, export_review_cache, patch_frames, reanchor_tail, source_folder,
        )

    _GPU_DISPATCH = {
        "L40S": render_episode_modal_l40s,
        "L4": render_episode_modal,
        "A100": render_episode_modal_a100,
        "A10": render_episode_modal_a10,
        "H100": render_episode_modal_h100,
        "T4": render_episode_modal_t4,
    }

    @app.function(image=image, gpu=PREFLIGHT_GPU, timeout=PREFLIGHT_TIMEOUT_SEC, retries=_COMMON_RETRIES,
                  volumes=_COMMON_VOLUMES)
    def preflight_clips_modal_t4(jobs_json: str, fps_sample: float = 4.0) -> str:
        """
        v4.26: raw-clip preflight on a T4 (the CPU path took about an hour per clip on Muse's cloud computer).
        Run directly: `modal run pipeline/modal_app.py::preflight_clips_modal_t4 --jobs-json '<json>' -w out.json`.
        Returns (and prints after PREFLIGHT_JSON_MARK) a JSON string, so `modal run -w` can save it.
        """
        from scripts.source_preflight import Models, check_clip

        t0 = time.time()
        vol_outputs.reload()
        spend_log = os.path.join(VOL_OUTPUTS_MOUNT, "_logs", "modal_spend.json")
        allowed, spent, _ = check_modal_budget(spend_log, planned_cost_usd=PREFLIGHT_PLANNED_USD)
        if not allowed:
            raise RuntimeError(
                f"[MODAL-BUDGET-ABORT] Monthly spend ${spent:.2f} reached/exceeds ${MODAL_MONTHLY_BUDGET_USD:.2f} cap."
            )
        vol_sources.reload()
        jobs = json.loads(jobs_json)
        models = Models(device="cuda")
        reports = run_clip_preflight_jobs(jobs, VOL_SOURCES_MOUNT, models, check_clip, fps_sample=fps_sample)
        elapsed = time.time() - t0
        label = "preflight:" + ",".join(j["ep"] for j in jobs)
        cost, month_total = record_modal_spend(spend_log, label, PREFLIGHT_GPU, elapsed, kind="preflight")
        vol_outputs.commit()
        out = json.dumps({"reports": reports, "gpu": PREFLIGHT_GPU, "elapsed_sec": round(elapsed, 2),
                          "est_cost_usd": cost, "month_total_usd": month_total}, ensure_ascii=False)
        print(PREFLIGHT_JSON_MARK + out, flush=True)
        return out

    @app.local_entrypoint()
    def cli_entry(
        episode: str,
        gpu: str = "L40S",
        profile: str = "standard",
        export_review_sheets: bool = False,
        auto_repair: bool = True,
        force: bool = False,
        frame_fixes: str = "",
        export_review_cache: bool = False,
        patch_frames: bool = False,
        no_reanchor_tail: bool = False,
        source_folder: str = "",
        spawn_only: bool = False,
    ):
        gpu_label, _ = resolve_modal_gpu(gpu)
        fn = _GPU_DISPATCH[gpu_label]
        kwargs = dict(
            episode=episode,
            gpu_label=gpu_label,
            profile=profile,
            export_review_sheets=export_review_sheets,
            auto_repair=auto_repair,
            force=force,
            frame_fixes=frame_fixes,
            export_review_cache=export_review_cache,
            patch_frames=patch_frames,
            reanchor_tail=not no_reanchor_tail,
            source_folder=source_folder,
        )
        if spawn_only:
            # v4.28.1: start the render as a spawned call and return at once. With `modal run --detach` the app
            # keeps running the call after this client exits, so nothing on the submitting machine has to stay up.
            call = fn.spawn(**kwargs)
            print(f"{SPAWN_MARK} {call.object_id} app={getattr(app, 'app_id', '') or ''}", flush=True)
            return
        res = fn.remote(**kwargs)
        print(json.dumps(res, ensure_ascii=False, indent=2))
