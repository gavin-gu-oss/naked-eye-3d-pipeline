"""v4.20.0 first-frame preflight (synthetic 1080x1920 frames)."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.frame_check import detect_baked_border, evaluate_first_frame, render_frame_sheet  # noqa: E402

W, H = 1080, 1920


def _scene(cy=900, h_frac=0.30, w=None, cx=540, subj_luma=180, bg_luma=120, width=W, height=H):
    bgr = np.full((height, width, 3), bg_luma, np.uint8)
    mask = np.zeros((height, width), np.uint8)
    ah = int(h_frac * height / 2)
    aw = w if w is not None else int(ah * 0.8)
    cv2.ellipse(mask, (cx, cy), (aw, ah), 0, 0, 360, 1, -1)
    mask = mask.astype(bool)
    bgr[mask] = subj_luma
    depth = np.repeat(np.linspace(0.05, 0.5, height, dtype=np.float32)[:, None], width, axis=1)  # receding floor
    depth[mask] = 0.6
    return bgr, mask, depth


def _level(rep, name):
    return {c["check"]: c["level"] for c in rep["checks"]}[name]


def test_good_frame_passes():
    rep = evaluate_first_frame(*_scene())
    assert rep["verdict"] == "PASS", rep["checks"]
    assert rep["score"] == 10.0


def test_subject_cut_fails():
    rep = evaluate_first_frame(*_scene(cx=120))
    assert _level(rep, "subject_cut") == "fail"
    assert rep["verdict"] == "FAIL"


def test_outside_central_zone():
    rep = evaluate_first_frame(*_scene(cy=int(0.75 * H), h_frac=0.25))
    assert _level(rep, "central_zone") == "fail"


def test_too_large():
    assert _level(evaluate_first_frame(*_scene(h_frac=0.55)), "subject_height") == "fail"
    assert _level(evaluate_first_frame(*_scene(h_frac=0.45, cy=930)), "subject_height") == "warn"


def test_black_bar_fails():
    bgr, mask, depth = _scene()
    bgr[:60] = 0
    rep = evaluate_first_frame(bgr, mask, depth)
    assert _level(rep, "baked_border") == "fail"
    assert "top" in [c for c in rep["checks"] if c["check"] == "baked_border"][0]["detail"]
    assert detect_baked_border(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) == ["top"]


def test_foreground_occluder():
    bgr, mask, depth = _scene()
    occ = np.zeros_like(mask)
    occ[780:1000, 410:670] = True
    mask = mask & ~occ
    depth[occ] = 0.95
    rep = evaluate_first_frame(bgr, mask, depth)
    assert _level(rep, "occlusion") == "fail"


def test_path_blocked():
    bgr, mask, depth = _scene()
    depth[1250:1350, 480:600] = 0.95
    rep = evaluate_first_frame(bgr, mask, depth)
    assert _level(rep, "path_clear") == "info"          # v4.20 calibration: reported, not judged (ground geometry)


def test_dark_subject_backlit_warns():
    rep = evaluate_first_frame(*_scene(subj_luma=40, bg_luma=220))
    assert _level(rep, "light") == "warn"
    assert rep["subject_luma"] < 90


def test_wrong_aspect_fails():
    rep = evaluate_first_frame(*_scene(cy=540, h_frac=0.3, width=1080, height=1080))
    assert _level(rep, "aspect") == "fail"


def test_no_depth_skips_depth_checks():
    bgr, mask, _ = _scene()
    rep = evaluate_first_frame(bgr, mask, None)
    names = {c["check"] for c in rep["checks"]}
    assert "occlusion" not in names and rep["verdict"] == "PASS"


def test_sheet_written(tmp_path):
    items = []
    for ep, kw in (("3D-30", {}), ("3D-31", {"cx": 120}), ("3D-32", {"h_frac": 0.45, "cy": 930})):
        bgr, mask, depth = _scene(**kw)
        items.append((ep, bgr, mask, evaluate_first_frame(bgr, mask, depth)))
    out = str(tmp_path / "sheet.jpg")
    render_frame_sheet(items, out, cols=2)
    img = cv2.imread(out)
    assert img is not None and img.shape[1] == 2 * 240


def test_floor_in_front_is_not_an_obstacle():
    bgr, mask, _ = _scene()
    depth = np.repeat(np.linspace(0.2, 0.95, H, dtype=np.float32)[:, None], W, axis=1)   # ground rising to the lens
    depth[mask] = 0.6
    assert _level(evaluate_first_frame(bgr, mask, depth), "path_clear") == "pass"


def test_object_on_the_floor_still_blocks():
    bgr, mask, _ = _scene()
    depth = np.repeat(np.linspace(0.2, 0.95, H, dtype=np.float32)[:, None], W, axis=1)
    depth[mask] = 0.6
    depth[1250:1350, 480:600] += 0.3
    assert _level(evaluate_first_frame(bgr, mask, depth), "path_clear") == "info"


def test_second_object_in_mask_is_ignored():
    bgr, mask, depth = _scene()
    cup = np.zeros_like(mask)
    cup[1300:1440, 700:860] = True                       # a cup BiRefNet also picked up, below the zone
    rep = evaluate_first_frame(bgr, mask | cup, depth)
    assert _level(rep, "central_zone") == "pass"


def test_sheet_label_prefers_fail():
    from pipeline.frame_check import sheet_label

    rep = {"verdict": "FAIL", "checks": [{"check": "central_zone", "level": "warn"},
                                         {"check": "path_clear", "level": "fail"}]}
    assert sheet_label("3D-15", rep) == "3D-15 FAIL path_clear"



def test_separate_object_beside_subject_dropped():
    bgr, mask, depth = _scene()
    cup = np.zeros_like(mask)
    cup[1000:1300, 840:1060] = True                      # big bowl well apart from the subject (66000 px, ~30%)
    rep = evaluate_first_frame(bgr, mask | cup, depth)
    assert _level(rep, "central_zone") == "pass"


def test_raised_paw_outside_zone_is_not_a_warning():
    bgr, mask, depth = _scene()
    paw = np.zeros_like(mask)
    paw[600:1100, 190:312] = True                         # ~6% of the subject left of the zone, joined to it
    mask = mask | paw
    rep = evaluate_first_frame(bgr, mask, depth)
    assert _level(rep, "central_zone") == "pass"


def test_blown_out_sky_is_not_a_border():
    bgr, mask, depth = _scene()
    sky = np.linspace(250, 200, 300).astype(np.uint8)[:, None, None]   # blown sky fading into the picture (G03)
    bgr[:300] = sky
    assert detect_baked_border(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)) == []
