"""
Plan B v4.7.0 configuration, quality profiles (standard/premium), 25-episode A/F presets,
and pop-out trigger/region helpers.
"""
import json
import os

from . import PIPELINE_VERSION  # noqa: F401

TARGET_W, TARGET_H = 1080, 1920
DEFAULT_Z_BY_TECH = {"A": 0.50, "F1": 0.50, "F2": 0.52}
VALID_TECHS = ("A", "F1", "F2")
VALID_POP_REGIONS = ("all", "top_only", "bottom_only")
POP_TRIGGERS = ("median", "p90", "border_touch", "frame_range")
DEFAULT_POP_TRIGGER = "median"

# (tech, default_z, cover_t, nominal_duration_sec) — v4.6.0+ 25-episode remap (A: 13, F1: 11, F2: 1).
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
    "fur_detail": 0.10,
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
}

_PROFILES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "profiles")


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
    out = {
        "name": data.get("profile", profile_name),
        "profile": data.get("profile", profile_name),
        "max_repair_rounds": int(data.get("max_repair_rounds", 3 if profile_name == "standard" else 5)),
        "birefnet_verify": bool(data.get("birefnet_verify", True)),
        "optical_flow": bool(data.get("optical_flow", True)),
        "enable_sam2": bool(data.get("enable_sam2", profile_name == "premium")),
        "auto_skip_depth_on_simple_triggers": bool(data.get("auto_skip_depth_on_simple_triggers", profile_name == "standard")),
        "target_lufs": float(data.get("target_lufs", -16.0)),
        "grade_thresholds": dict(DEFAULT_GRADE_THRESHOLDS, **(data.get("grade_thresholds") or {})),
        "min_average_score": float(data.get("min_average_score", 9.0 if profile_name == "standard" else 9.5)),
        "min_frame_score": float(data.get("min_frame_score", 8.5 if profile_name == "standard" else 9.0)),
        "dimension_weights": dict(DEFAULT_DIMENSION_WEIGHTS, **(data.get("dimension_weights") or {})),
        "veto_thresholds": dict(DEFAULT_VETO_THRESHOLDS, **(data.get("veto_thresholds") or {})),
    }
    return out


def should_skip_depth_stage(spec, profile=None):
    """
    v4.7.0: Depth estimation (Video-Depth-Anything) is on-demand, not mandatory.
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
