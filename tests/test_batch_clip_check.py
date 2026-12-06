"""v4.20.0 raw-clip spec checks and first-frame match."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.source_check import clip_spec_checks, first_frame_match  # noqa: E402


def _levels(checks):
    return {c["check"]: c["level"] for c in checks}


def test_spec_ok():
    assert "fail" not in _levels(clip_spec_checks(10.0, 24.0, 720, 1280)).values()


def test_spec_bad_duration():
    assert _levels(clip_spec_checks(8.0, 24.0, 720, 1280))["duration"] == "fail"


def test_spec_bad_fps():
    assert _levels(clip_spec_checks(10.0, 30.0, 720, 1280))["fps"] == "fail"


def test_spec_bad_aspect():
    assert _levels(clip_spec_checks(10.0, 24.0, 1280, 720))["aspect"] == "fail"


def _gradient():
    g = np.tile(np.linspace(60, 200, 720, dtype=np.float32)[None, :], (1280, 1))
    return cv2.cvtColor(g.astype(np.uint8), cv2.COLOR_GRAY2BGR)


def test_first_frame_match_identical():
    img = _gradient()
    cv2.circle(img, (360, 640), 150, (40, 40, 40), -1)
    assert first_frame_match(img, img.copy()) > 0.99


def test_first_frame_match_different():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 255, (1280, 720, 3), dtype=np.uint8)
    assert first_frame_match(noise, _gradient()) < 0.5


class _FakeModels:
    device = "cpu"

    def mask(self, bgr):
        m = np.zeros(bgr.shape[:2], np.uint8)
        cv2.ellipse(m, (bgr.shape[1] // 2, int(bgr.shape[0] * 0.45)), (90, 120), 0, 0, 360, 1, -1)
        return m.astype(bool)

    def depth_map(self, bgr):
        return None


def _write_clip(path, seconds=2.0, fps=24, size=(720, 1280)):
    w, h = size
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    base = _gradient() if (w, h) == (720, 1280) else np.full((h, w, 3), 128, np.uint8)
    for _ in range(int(seconds * fps)):
        vw.write(base)
    vw.release()
    return base


def test_check_clip_merges_spec(tmp_path):
    from scripts.source_preflight import check_clip

    p = str(tmp_path / "3D-40-初版成片.mp4")
    still = _write_clip(p)
    still_p = str(tmp_path / "3D-40-首帧.jpg")
    cv2.imwrite(still_p, still)
    rep = check_clip(p, _FakeModels(), "F1", 4, (4.5, 6.5), first_frame=still_p)
    lv = _levels(rep["checks"])
    assert lv["duration"] == "fail" and rep["verdict"] == "FAIL"
    assert lv["first_frame_match"] == "ok"
    assert lv["baked_border"] == "ok"


def test_real_generator_sizes_pass_aspect():
    # Flow / Veo raw clips come out 672x1216 and Gemini 9:16 stills 768x1344 (both ~1.7% off exact 9:16)
    assert _levels(clip_spec_checks(10.0, 24.0, 672, 1216))["aspect"] == "ok"
    assert _levels(clip_spec_checks(10.0, 24.0, 768, 1344))["aspect"] == "ok"
