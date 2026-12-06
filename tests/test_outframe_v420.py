"""v4.20.0 render stability: determinism, stage fingerprints, delivery speck cleanup, golden bench grey zone."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import repro  # noqa: E402


def test_enable_determinism_cpu():
    info = repro.enable_determinism()
    assert info["seed"] == repro.REPRO_SEED
    assert info["cudnn_deterministic"] is True and info["cudnn_benchmark"] is False
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    a = np.random.rand(3)
    repro.enable_determinism()
    assert np.allclose(a, np.random.rand(3))


def test_fingerprint_hash_and_signature():
    a = np.linspace(0, 1, 160 * 90, dtype=np.float32).reshape(160, 90)
    assert repro.fingerprint_array(a) == repro.fingerprint_array(a.copy())
    assert repro.fingerprint_array(a) != repro.fingerprint_array(np.clip(a + 0.05, 0, 1))
    s0 = repro.array_signature(a)
    noisy = a + np.random.default_rng(1).normal(0, 1e-6, a.shape).astype(np.float32)
    assert repro.signature_distance(s0, repro.array_signature(noisy)) < 1e-3
    assert repro.signature_distance(s0, repro.array_signature(np.clip(a + 0.05, 0, 1))) > 0.01


def test_fingerprint_dir_and_video(tmp_path):
    for i in (2, 0, 1):
        cv2.imwrite(str(tmp_path / f"{i:05d}.png"), np.full((64, 36), 40 * i, np.uint8))
    f1 = repro.fingerprint_dir(str(tmp_path), "*.png")
    f2 = repro.fingerprint_dir(str(tmp_path), "*.png")
    assert f1 == f2 and len(f1["sig"]) > 0
    vid = str(tmp_path / "v.mp4")
    vw = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*"mp4v"), 24, (72, 128))
    for i in range(30):
        vw.write(np.full((128, 72, 3), 4 * i, np.uint8))
    vw.release()
    fv = repro.fingerprint_video(vid, frames=(0, 10, 29))
    assert fv["frames"] == [0, 10, 29] and len(fv["sig"]) == 3 * 64


def test_stage_fingerprints_tolerates_missing_parts(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import json as _json

    import outframe_render as r

    pha = tmp_path / "pha"
    pha.mkdir()
    cv2.imwrite(str(pha / "00000.png"), np.full((64, 36), 200, np.uint8))
    dj = tmp_path / "depth.json"
    dj.write_text(_json.dumps({"z_med": [0.1, 0.2, 0.3], "z_p90": [0.2, 0.3, 0.4]}))
    fp = r.stage_fingerprints(base_video=str(tmp_path / "missing.mp4"), pha_dir=str(pha), depth_json=str(dj),
                              final_mp4=None)
    assert fp["stage1b_base"] is None and fp["final_video"] is None
    assert fp["matte_pha"]["files"] == 1 and len(fp["depth_curves"]["sha"]) == 64
