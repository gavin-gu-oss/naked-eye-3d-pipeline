"""
OutFrame-GG v4.10.0 configuration, unified model_lock.json loader, quality profiles (standard/premium),
25-episode presets, 8-scheme overlay registry, 3-platform render channel specs (Colab/Kaggle/Modal),
run-mode definitions, and pop-out trigger/region helpers.
"""
import hashlib
import json
import re
import os

from . import PIPELINE_VERSION  # noqa: F401

# v4.14.0 resolution model:
#   REF       1080x1920  geometry/threshold authoring units (overlay designs, QC pixel thresholds are written in these)
#   WORK       720x1280  working canvas for every analysis stage (matting, verification, depth, composite, QC, repair)
#   DELIVERY  1080x1920  final deliverable; produced by layered upscaling: base plate super-resolved (or native 1080p
#                        source), matte guided-upsampled, overlay drawn natively at 1080, then composited once.
REF_W, REF_H = 1080, 1920
WORK_W, WORK_H = 720, 1280
DELIVERY_W, DELIVERY_H = 1080, 1920
TARGET_W, TARGET_H = WORK_W, WORK_H          # compositing canvas of the analysis stages (name kept for compatibility)
GEOM_SCALE = WORK_W / float(REF_W)            # 0.6667: REF px -> WORK px


def canvas_scale(width):
    """Scale factor from REF (1080-wide) units to a canvas of the given width."""
    return float(width) / float(REF_W)

# v4.10.0: 8 consolidated overlay schemes (A, F1, F2, G1, M1, FL, TP, B2)
VALID_TECHS = ("A", "F1", "F2", "G1", "M1", "FL", "TP", "B2")
DEFAULT_Z_BY_TECH = {
    "A": 0.50,
    "F1": 0.50,
    "F2": 0.52,
    "G1": 0.50,
    "M1": 0.50,
    "FL": 0.50,
    "TP": 0.50,
    "B2": 0.50,
}
DEFAULT_BAR_RATIO = 0.218
VALID_SHADOW_DIRS = ("bottom_right", "bottom_left", "bottom")
DEFAULT_SHADOW_DIR = "bottom_right"

VALID_POP_REGIONS = ("all", "top_only", "bottom_only")
POP_TRIGGERS = ("approach", "median", "p90", "border_touch", "frame_range")
DEFAULT_POP_TRIGGER = "approach"      # v4.16.0: break out while touching the frame at the surge of the approach
RUN_MODES = ("full_render", "cpu_patch", "gpu_patch")

# Three-platform render channel definitions (2026-12-01 v4.12.0 policy):
#   - Modal (primary): L40S -> L4; approval-required backups: A100, A10, H100 (no T4)
#   - Colab (secondary): L4 -> A100; approval-required backups: H100, G4 (no T4)
#   - Kaggle (on-demand): T4 preserved when explicitly requested by user
CHANNELS = ("modal", "colab", "kaggle")
DEFAULT_EPISODE_PRESET = ("A", 0.50, 8.2, 10.0)
# v4.20.2 (2026-12-06): Gavin Gu kept 3 finished episodes (renumbered 3D-01..03) and restarts production from 3D-04
PROTECTED_EPISODES = ("3D-01", "3D-02", "3D-03")
MODAL_MONTHLY_BUDGET_USD = 30.0
MODAL_EST_COST_PER_EP_USD = 0.77  # v4.20: measured L40S full render, v4.18/v4.19 golden runs (~23 min x $1.95/hr)

MODAL_SUPPORTED_GPUS = ("L40S", "L4", "A100", "A10", "H100", "T4")
MODAL_AUTO_GPUS = ("L40S", "L4")
MODAL_APPROVAL_GPUS = ("A100", "A10", "H100")
MODAL_GPU_SPEC_MAP = {
    "L40S": "L40S",
    "L4": "L4",
    "A10": "A10",
    "A100": "A100-40GB",
    "A100-40GB": "A100-40GB",
    "A100-80GB": "A100-80GB",
    "H100": "H100",
    "T4": "T4",
}

MODAL_GPU_RATES_USD_HR = {
    "T4": 0.59,
    "L4": 0.80,
    "A10": 1.10,
    "L40S": 1.95,
    "A100": 2.10,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "RTX-PRO-6000": 3.03,
    "H100": 3.95,
    "H200": 4.54,
    "B200": 6.25,
    "B300": 7.10,
}

CHANNEL_SPECS = {
    "modal": {
        "role": "primary",
        "priority": 1,
        "gpu_primary": "L40S",
        "gpu_fallback": "L4",
        "gpu_approval_backups": MODAL_APPROVAL_GPUS,
        "gpu_banned": ("T4",),
        "vram_min_gb": 22.0,
        "billing": "Starter $30/month free compute credit (resets 1st, hard spend cap $30)",
        "monthly_budget_usd": MODAL_MONTHLY_BUDGET_USD,
        "max_concurrent": 10,
        "bgm_supported": True,
        "preemptible": True,
        "naming_suffix": "-Modal-L40S",
    },
    "colab": {
        "role": "secondary",
        "priority": 2,
        "gpu_primary": "L4",
        "gpu_fallback": "A100",
        "gpu_approval_backups": ("H100", "G4"),
        "gpu_banned": ("T4",),
        "vram_min_gb": 22.0,
        "billing": "AI Pro 200 compute units/month (L4 ~2.33 units/hr)",
        "max_concurrent": 1,
        "bgm_supported": True,
        "retry_interval_sec": 300,
        "max_retry_rounds": 5,
        "naming_suffix": "",
    },
    "kaggle": {
        "role": "on_demand",
        "priority": 3,
        "gpu_primary": "T4",
        "gpu_fallback": None,
        "gpu_approval_backups": (),
        "gpu_banned": (),
        "vram_min_gb": 10.0,  # Kaggle-side T4 opt-in only; core default stays >=22GB
        "billing": "Free 30 GPU hrs/week (shared pool with Agent #1; only after explicit owner approval)",
        "requires_approval": True,   # v4.16.3: T4 switches models, so every Kaggle T4 dispatch needs owner approval
        "max_concurrent": 2,
        "bgm_supported": False,  # Outputs tagged BGM待补
        "naming_suffix": "-Kaggle-T4",
    },
}


# v4.16.3: what changes when an episode runs on a T4 (16 GB). Shown in the dispatch plan so the owner approves it
# knowingly; the pipeline refuses these models unless the T4 run was approved (--allow-t4 / OUTFRAME_ALLOW_T4=1).
T4_MODEL_SWITCH = {
    "super_resolution": "SeedVR2 3b_fp16 -> 3b_q8 (GGUF Q8, BlockSwap 32, batch 9)",
    "reason": "T4 has 16 GB VRAM; the default 3b_fp16 tier needs >= 22 GB",
    "fast_alternative": "\"sr_engine\": \"realesrgan\" in outframe_config.json",
}


def channel_output_filename(ep, channel="colab", gpu=None, kind="mp4"):
    """
    Canonical per-channel output filename following v4.12.0 naming rules:
      - colab:  3D-XX-最终剪辑版-B块.mp4
      - kaggle: 3D-XX-最终剪辑版-B块-Kaggle-T4.mp4
      - modal:  3D-XX-最终剪辑版-B块-Modal-<GPU>.mp4 (e.g. -Modal-L40S / -Modal-L4)
    """
    ch = str(channel or "colab").strip().lower()
    if ch not in CHANNELS:
        raise ValueError(f"Unsupported channel '{ch}' (valid: {CHANNELS})")
    if ch == "colab":
        suffix = ""
    elif ch == "kaggle":
        g = str(gpu or "T4").strip().upper()
        suffix = f"-Kaggle-{g}"
    else:
        g = str(gpu or "L40S").strip().upper()
        suffix = f"-Modal-{g}"

    if kind == "mp4":
        return f"{ep}-最终剪辑版-B块{suffix}.mp4"
    if kind == "cover":
        return f"{ep}-封面底图{suffix}.jpg"
    if kind == "cover3":
        return f"{ep}-封面3选1.jpg"
    if kind == "manifest":
        return f"{ep}-render-manifest{suffix}.json"
    if kind == "frame_qc":
        return f"{ep}-frame-qc{suffix}.json"
    if kind == "qc_card":
        return f"{ep}-质检结果图{suffix}.jpg"
    raise ValueError(f"Unsupported deliverable kind '{kind}'")


# (tech, default_z, cover_t, nominal_duration_sec) — 25-episode preset map (preserved unchanged).
# First-batch (2026-11) per-episode presets: frame tech, z, cover time, duration. v4.20.2: they apply only to the
# golden-sample folders (golden/golden_samples.json), which were cut from that batch; a new episode with the same
# number starts from the defaults plus its own outframe_config.json.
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

DEFAULT_DIMENSION_WEIGHTS = {
    "subject_completeness": 0.15,
    "background_false_positive": 0.10,
    "subject_miss": 0.10,
    "edge_precision": 0.10,
    "fine_detail": 0.10,
    "temporal_consistency": 0.15,
    "popout_accuracy": 0.10,
    "spatial_occlusion": 0.05,
    "source_fidelity": 0.05,
    "lighting_shadow": 0.03,
    "sharpness": 0.04,
    "composite_naturalness": 0.03,
}

DEFAULT_GRADE_THRESHOLDS = {"S": 9.5, "A": 9.0, "B": 8.5, "C": 7.5}

DEFAULT_VETO_THRESHOLDS = {
    "min_birefnet_recall": 0.72,
    "max_birefnet_fp_ratio": 0.35,
    "min_alpha_iou": 0.80,
    "max_flow_warp_mae": 0.18,
    "max_border_semi_alpha_ratio": 0.50,
    "max_border_hard_cut_px": 45,
    "max_pop_drop_ratio": 0.45,
}

# v4.12.0 OutFrame-GG+ episode-level quality gate thresholds (user confirmed 2026-12-01: <=2 residual D frames allowed)
DEFAULT_QUALITY_GATE_THRESHOLDS = {
    "max_residual_d_frames": 2,
    "min_active_pop_avg": 8.5,
    "max_contiguous_bad_run": 4,
    "max_tail_recall_drift": 0.12,
    "min_worst_window_avg": 8.0,      # v4.18.0: lowest mean over any 1 s of popped frames
    "max_pop_flicker_frames": 2,      # v4.18.0: frames where the part over the frame blinks off / on
}

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PROFILES_DIR = os.path.join(_REPO_ROOT, "profiles")
DEFAULT_MODEL_LOCK_PATH = os.path.join(_REPO_ROOT, "models", "model_lock.json")


def load_model_lock(path=None):
    """Load unified model version lock file (models/model_lock.json) with safe defaults."""
    lock_path = path or os.environ.get("OUTFRAME_MODEL_LOCK") or DEFAULT_MODEL_LOCK_PATH
    data = {}
    if lock_path and os.path.isfile(lock_path):
        with open(lock_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    m2 = data.get("matanyone2") or {}
    m1 = data.get("matanyone1") or {}
    bf = data.get("birefnet") or {}
    s2 = data.get("sam2") or {}
    vda = data.get("video_depth_anything") or {}
    raft = data.get("raft_small") or {}
    esr = data.get("realesrgan") or {}
    sv = data.get("seedvr2") or {}
    vm = data.get("vitmatte") or {}
    return {
        "schema_version": data.get("schema_version", "1.0"),
        "lock_path": lock_path if (lock_path and os.path.isfile(lock_path)) else None,
        "matanyone2": {
            "repository": m2.get("repository", "https://github.com/pq-yang/MatAnyone2.git"),
            "source_commit": os.environ.get("OUTFRAME_MATANYONE2_REF", m2.get("source_commit", "0079197")),
            "hf_repository": m2.get("hf_repository", "PeiqingYang/MatAnyone2"),
            "weights_revision": os.environ.get("OUTFRAME_MATANYONE2_HF_REV", m2.get("weights_revision", "main")),
        },
        "matanyone1": {
            "repository": m1.get("repository", "https://github.com/pq-yang/MatAnyone.git"),
            "source_commit": os.environ.get("OUTFRAME_MATANYONE1_REF", m1.get("source_commit", "e5ddc53")),
            "hf_repository": m1.get("hf_repository", "PeiqingYang/MatAnyone"),
            "weights_revision": os.environ.get("OUTFRAME_MATANYONE1_HF_REV", m1.get("weights_revision", "main")),
        },
        "birefnet": {
            "repository": bf.get("repository", "ZhengPeng7/BiRefNet"),
            "revision": os.environ.get("OUTFRAME_BIREFNET_REV", bf.get("revision", "main")),
            "precision": bf.get("precision", "fp16"),
        },
        "sam2": {
            "repository": os.environ.get("OUTFRAME_SAM2_REPO", s2.get("repository", "facebook/sam2.1-hiera-small")),
            "revision": os.environ.get("OUTFRAME_SAM2_REV", s2.get("revision", "main")),
        },
        "video_depth_anything": {
            "repository": vda.get("repository", "https://github.com/DepthAnything/Video-Depth-Anything.git"),
            "source_ref": os.environ.get("OUTFRAME_VDA_REF", vda.get("source_ref", "v1.3.1")),
            "hf_repository": vda.get("hf_repository", "depth-anything/Video-Depth-Anything-Small"),
            "weights_revision": os.environ.get("OUTFRAME_VDA_HF_REV", vda.get("weights_revision", "main")),
            "weights_sha256": os.environ.get("OUTFRAME_VDA_SHA256") or vda.get("weights_sha256"),
        },
        "raft_small": {
            "weights_enum": raft.get("weights_enum", "Raft_Small_Weights.DEFAULT"),
            "torchvision_min_version": raft.get("torchvision_min_version", "0.15.0"),
        },
        "realesrgan": {
            "url": esr.get("url", "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth"),
            "sha256": os.environ.get("OUTFRAME_ESRGAN_SHA256") or esr.get("sha256"),
        },
        "seedvr2": {
            "repository": sv.get("repository", "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"),
            "source_commit": os.environ.get("OUTFRAME_SEEDVR2_REF", sv.get("source_commit", "f7362118d67db1045f4374428a0f5c814c7d0b7a")),
            "upstream_repository": sv.get("upstream_repository", "https://github.com/ByteDance-Seed/SeedVR.git"),
            "upstream_commit": sv.get("upstream_commit", "e4de8c24441a67e1b7df56abea10645059bb1185"),
        },
        "vitmatte": {
            "repository": vm.get("repository", "hustvl/vitmatte-base-composition-1k"),
            "revision": os.environ.get("OUTFRAME_VITMATTE_REV", vm.get("revision", "bf486d0")),
        },
    }


def resolve_pinned_deps(model_lock=None):
    """Flatten unified model_lock into legacy PINNED_DEPS dict so all callers stay 100% consistent."""
    lk = model_lock or load_model_lock()
    return {
        "matanyone2_repo": lk["matanyone2"]["repository"],
        "matanyone2_ref": lk["matanyone2"]["source_commit"],
        "matanyone1_repo": lk["matanyone1"]["repository"],
        "matanyone1_ref": lk["matanyone1"]["source_commit"],
        "vda_repo": lk["video_depth_anything"]["repository"],
        "vda_ref": lk["video_depth_anything"]["source_ref"],
        "vda_hf": lk["video_depth_anything"]["hf_repository"],
        "vda_hf_rev": lk["video_depth_anything"]["weights_revision"],
        "vda_sha256": lk["video_depth_anything"].get("weights_sha256"),
        "esrgan_url": lk["realesrgan"]["url"],
        "esrgan_sha256": lk["realesrgan"]["sha256"],
        "birefnet_repo": lk["birefnet"]["repository"],
        "birefnet_rev": lk["birefnet"]["revision"],
        "matanyone2_hf": lk["matanyone2"]["hf_repository"],
        "matanyone2_hf_rev": lk["matanyone2"]["weights_revision"],
        "matanyone1_hf": lk["matanyone1"]["hf_repository"],
        "matanyone1_hf_rev": lk["matanyone1"]["weights_revision"],
        "sam2_repo": lk["sam2"]["repository"],
        "sam2_rev": lk["sam2"]["revision"],
        "raft_weights": lk["raft_small"]["weights_enum"],
        "seedvr2_repo": lk.get("seedvr2", {}).get("repository"),
        "seedvr2_ref": lk.get("seedvr2", {}).get("source_commit"),
        "vitmatte_repo": lk.get("vitmatte", {}).get("repository"),
        "vitmatte_rev": lk.get("vitmatte", {}).get("revision"),
    }


def verify_file_sha256(path, expected_sha256, chunk_size=1024 * 1024):
    """Verify file SHA-256 when expected_sha256 is locked; returns (ok, actual_sha256)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest()
    if expected_sha256:
        return actual.lower() == str(expected_sha256).strip().lower(), actual
    return True, actual


LEGACY_DIMENSION_KEYS = {"fur_detail": "fine_detail"}     # v4.14.0: subject-agnostic dimension names


def _migrate_dimension_keys(weights):
    """Accept profiles written before v4.14.0 (e.g. "fur_detail") by mapping them to the current names."""
    return {LEGACY_DIMENSION_KEYS.get(k, k): v for k, v in dict(weights).items()}


def load_profile(name="standard"):
    """Load standard.json or premium.json quality profile with safe defaults."""
    profile_name = str(name or "standard").strip().lower()
    p = os.path.join(_PROFILES_DIR, f"{profile_name}.json")
    if os.path.isfile(p):
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif os.path.isfile(str(name)):
        with open(str(name), "r", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = {"profile": profile_name}
    target_avg = float(data.get("target_average_score", data.get("min_average_score", 9.0 if profile_name == "standard" else 9.5)))
    target_frm = float(data.get("target_frame_score", data.get("min_frame_score", 8.5 if profile_name == "standard" else 9.0)))
    out = {
        "name": data.get("profile", profile_name),
        "profile": data.get("profile", profile_name),
        "max_repair_rounds": int(data.get("max_repair_rounds", 3 if profile_name == "standard" else 5)),
        "birefnet_verify": bool(data.get("birefnet_verify", True)),
        "optical_flow": bool(data.get("optical_flow", True)),
        "enable_sam2": bool(data.get("enable_sam2", profile_name == "premium")),
        "auto_skip_depth_on_simple_triggers": bool(data.get("auto_skip_depth_on_simple_triggers", profile_name == "standard")),
        "target_lufs": float(data.get("target_lufs", -16.0)),
        "visual_score_blocks_delivery": False,  # v4.7.5+ policy: 12D visual score NEVER blocks MP4 delivery
        "grade_thresholds": dict(DEFAULT_GRADE_THRESHOLDS, **(data.get("grade_thresholds") or {})),
        "target_average_score": target_avg,
        "target_frame_score": target_frm,
        "min_average_score": target_avg,
        "min_frame_score": target_frm,
        "dimension_weights": dict(DEFAULT_DIMENSION_WEIGHTS, **_migrate_dimension_keys(data.get("dimension_weights") or {})),
        "veto_thresholds": dict(DEFAULT_VETO_THRESHOLDS, **(data.get("veto_thresholds") or {})),
    }
    return out


def should_skip_depth_stage(spec, profile=None):
    """
    v4.7.x+: Depth estimation (Video-Depth-Anything) is on-demand, not mandatory.
    Skip Stage 4 when:
      - manual pop_t is configured, OR
      - pop_frame_start is configured (exact frame-index pop control), OR
      - pop_trigger == 'border_touch' (simple forward-approach shot needs only matte-border contact).
    Returns (skip: bool, reason: str).
    """
    if spec.get("pop_t") is not None:
        return True, "manual_pop_t"
    if spec.get("pop_frame_start") is not None:
        return True, "frame_range_control"
    if spec.get("pop_trigger") == "border_touch":
        if profile is None or profile.get("auto_skip_depth_on_simple_triggers", True):
            return True, "border_touch_no_depth_needed"
    return False, "depth_required"


def measured_cost_per_ep(spend_log_path, n=10, default=None):
    """
    v4.20: mean `est_cost_usd` of the last `n` recorded Modal renders (all months), else the configured estimate.
    v4.26: preflight runs (kind "preflight", a few cents each) are left out so they do not pull the estimate down.
    """
    import json as _json

    default = MODAL_EST_COST_PER_EP_USD if default is None else float(default)
    try:
        with open(spend_log_path, "r", encoding="utf-8") as f:
            data = _json.load(f)
    except (OSError, ValueError):
        return default
    runs = []
    for key in sorted(data.get("months", {})):
        runs += [float(r.get("est_cost_usd", 0.0)) for r in data["months"][key].get("runs", [])
                 if float(r.get("est_cost_usd", 0.0)) > 0 and r.get("kind", "render") == "render"]
    runs = runs[-int(n):]
    return round(sum(runs) / len(runs), 4) if runs else default


# v4.22 (2026-12-06, Gavin Gu): the 猫咪出圈 series draws its frame template from F1 50% / A 30% / TP 20%. The choice is
# fixed by the episode number (one slot per last digit), so every ten episodes hit the mix exactly, neighbours never
# share a template and a re-render always gets the same frame. An episode's own outframe_config.json `tech` wins.
SERIES_NAME = "猫咪出圈"
SERIES_TECH_MIX = {"F1": 0.5, "A": 0.3, "TP": 0.2}
SERIES_TECH_PATTERN = ("F1", "A", "F1", "TP", "F1", "A", "F1", "TP", "F1", "A")   # slot = episode number % 10


def series_tech(ep):
    """Frame template of a series episode (`3D-XX`) under SERIES_TECH_PATTERN."""
    m = re.search(r"(\d+)$", str(ep))
    if not m:
        return DEFAULT_EPISODE_PRESET[0]
    return SERIES_TECH_PATTERN[int(m.group(1)) % len(SERIES_TECH_PATTERN)]


# v4.23 (2026-12-07, Gavin Gu chose 方案③): two leads carry ~80% of the series, guests ~20%. 橘白虎斑 is the main guest
# (the No. 3 cat, Gavin Gu 00:10): it takes every other guest slot; 布偶 and 金渐层 share the rest. Like the frame, the cat
# is fixed by the last digit, so neighbours never share a cat.
SERIES_LEADS = ("三花猫", "黑白奶牛猫")
SERIES_GUESTS = ("橘白虎斑猫", "海豹双色布偶猫", "英短金渐层")
SERIES_GUEST_CYCLE = ("英短金渐层", "橘白虎斑猫", "海豹双色布偶猫", "橘白虎斑猫")   # index = (episode number // 5) % 4
SERIES_CAST_PATTERN = ("黑白奶牛猫", "三花猫", "guest", "黑白奶牛猫", "三花猫",
                       "黑白奶牛猫", "三花猫", "guest", "黑白奶牛猫", "三花猫")   # slot = episode number % 10


def _ep_number(ep):
    m = re.search(r"(\d+)$", str(ep))
    if not m:
        raise ValueError(f"not a series episode: {ep}")
    return int(m.group(1))


def series_cast(ep):
    """Breed name (public name, V4.2 cast) of a series episode under SERIES_CAST_PATTERN."""
    n = _ep_number(ep)
    who = SERIES_CAST_PATTERN[n % len(SERIES_CAST_PATTERN)]
    return SERIES_GUEST_CYCLE[(n // 5) % len(SERIES_GUEST_CYCLE)] if who == "guest" else who


def series_plan(first, last):
    """[(episode, cat, frame)] from `first` to `last` inclusive; protected episodes are refused."""
    a, b = _ep_number(first), _ep_number(last)
    eps = [f"3D-{n:02d}" for n in range(a, b + 1)]
    bad = [e for e in eps if e in PROTECTED_EPISODES]
    if bad or a > b:
        raise ValueError(f"cannot plan {first}..{last}: protected or empty range {bad}")
    return [(e, series_cast(e), series_tech(e)) for e in eps]


def golden_folder_names():
    """Folder names of the golden samples (golden/golden_samples.json `drive_folder`), the only users of KNOWN_PRESETS."""
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "golden", "golden_samples.json")
    try:
        with open(p, "r", encoding="utf-8") as f:
            return {s["drive_folder"] for s in json.load(f).get("samples", [])}
    except (OSError, ValueError, KeyError):
        return set()


# v4.28 (Gavin Gu 2026-12-07: "白色的边框有点假，质感比较差"): series episodes keep each frame's native tone (dark bars,
# dark bezel) instead of the adaptive tone that gave the black-and-white cat light bars. Golden samples keep "auto".
SERIES_FRAME_TONE = "native"


def episode_frame_tone(folder):
    """Default `frame_tone` of an episode when its config does not set one: "auto" for golden folders, else native."""
    if os.path.basename(os.path.normpath(folder)) in golden_folder_names():
        return "auto"
    return SERIES_FRAME_TONE


def episode_preset(ep, folder):
    """(tech, z, cover_t, duration): the first-batch preset for golden folders, else the series template + defaults."""
    if os.path.basename(os.path.normpath(folder)) in golden_folder_names():
        return KNOWN_PRESETS.get(ep, DEFAULT_EPISODE_PRESET)
    return (series_tech(ep),) + tuple(DEFAULT_EPISODE_PRESET[1:])
