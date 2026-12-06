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


def _blob_scene():
    h, w = 1920, 1080
    region = np.zeros((h, w), bool)
    region[:400] = True                                   # frame band above the window
    alpha = np.zeros((h, w), np.float32)
    alpha[300:800, 400:700] = 1.0                         # subject crossing the frame edge, joined to the window
    return alpha, region


def test_blob_removed():
    from pipeline.qc import remove_floating_outframe_blobs

    alpha, region = _blob_scene()
    cv2.circle(alpha, (100, 100), 4, 1.0, -1)             # ~50 px speck far from the subject
    out, removed = remove_floating_outframe_blobs(alpha, region, 1.0)
    assert out[100, 100] == 0.0 and removed > 0
    assert out[350, 550] == 1.0 and out[600, 550] == 1.0


def test_large_detached_piece_kept():
    from pipeline.qc import remove_floating_outframe_blobs

    alpha, region = _blob_scene()
    alpha[100:146, 100:146] = 1.0                         # 2116 px detached piece: not a speck
    out, removed = remove_floating_outframe_blobs(alpha, region, 1.0)
    assert out[120, 120] == 1.0 and removed == 0


def test_gate_flags_remaining_blobs():
    from pipeline import qc

    fq = {"frames": [], "grade_counts": {"D": 0}, "active_pop_avg_score_12d": 9.6, "max_contiguous_bad_run": 0,
          "worst_window": {"avg": 9.6}, "delivery_qc": {"pop_flicker_frames": [], "floating_blob_frames": [7]}}
    g = qc.evaluate_episode_quality_gate(fq)
    assert not g["passed"]
    assert "delivery_floating_blob_frames:1>0" in g["reasons"]
    fq["delivery_qc"]["floating_blob_frames"] = []
    assert qc.evaluate_episode_quality_gate(fq)["passed"]


def test_composite_clean_floating_flag():
    from pipeline.overlays import composite_depth_3d, get_frame_border_mask

    h, w = 1280, 720
    frame = np.full((h, w, 3), 120, np.uint8)
    border = get_frame_border_mask("F1", size=(w, h))
    alpha = np.zeros((h, w), np.float32)
    ys, xs = np.nonzero(border)
    y0, x0 = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
    cv2.circle(alpha, (x0, y0), 3, 1.0, -1)
    info = {}
    composite_depth_3d(frame, alpha, None, "F1", 0.5, border_mask=border, obj_pop_weight=1.0, info=info,
                       outframe_anchor=False, clean_floating=True)
    assert info.get("floating_removed_px", 0) > 0


def _gb():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import golden_bench as gb
    return gb


def _res(sample, **kw):
    r = {"id": sample["id"], "episode": sample["episode"], "tier": sample["tier"], "status": "rendered",
         "source_sha256": sample["files"]["source"]["sha256"], "total_frames": 240, "ghost_frames_after": 0,
         "pop_transitions": 1, "pop_start_sec": 5.0, "avg_score_12d": 9.7, "active_pop_avg_score_12d": 9.7,
         "visible_suspect_frames": 3, "remaining_suspect_frames": 3, "worst_window_avg": 9.2, "pop_flicker_frames": 0}
    r.update(kw)
    return r


def test_grey_zone_visible_suspects():
    gb = _gb()
    m = gb.load_manifest()
    s = [x for x in m["samples"] if x["tier"] == "core"][0]
    assert gb.evaluate_sample(_res(s, visible_suspect_frames=13), s, m)[0] == "rerun"
    assert gb.evaluate_sample(_res(s, visible_suspect_frames=15), s, m)[0] == "rerun"
    assert gb.evaluate_sample(_res(s, visible_suspect_frames=16), s, m)[0] == "fail"
    assert gb.evaluate_sample(_res(s, worst_window_avg=7.8), s, m)[0] == "rerun"
    assert gb.evaluate_sample(_res(s, worst_window_avg=7.6), s, m)[0] == "fail"
    assert gb.evaluate_sample(_res(s, visible_suspect_frames=13, ghost_frames_after=1), s, m)[0] == "fail"


def test_overall_rerun(tmp_path, monkeypatch):
    gb = _gb()
    m = gb.load_manifest()
    core = [x for x in m["samples"] if x["tier"] == "core"]
    vals = {core[0]["id"]: _res(core[0], visible_suspect_frames=13)}
    for s in core[1:]:
        vals[s["id"]] = _res(s, pop_start_sec=sum(s["expected_pop_window_sec"]) / 2)
    vals[core[0]["id"]]["pop_start_sec"] = sum(core[0]["expected_pop_window_sec"]) / 2
    monkeypatch.setattr(gb, "collect_sample", lambda s, *a, **k: dict(vals.get(s["id"], _res(s, status="missing"))))
    res = gb.run_check(m, str(tmp_path), samples=core)
    assert res["overall"] == "rerun"
    assert res["rerun_commands"] and core[0]["episode"] in res["rerun_commands"][0]
    assert "--detach" in res["rerun_commands"][0]


def test_enable_determinism_with_stub_torch(monkeypatch):
    import types
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=types.SimpleNamespace()))
    info = repro.enable_determinism()                    # CPU CI stubs torch; must not raise
    assert info["seed"] == repro.REPRO_SEED


# ---- v4.20.2: a fresh start — old episode numbers carry no settings, only 3D-01..03 are protected ---------------
def _clip(path, seconds=1.0):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, (72, 128))
    for _ in range(int(24 * seconds)):
        vw.write(np.full((128, 72, 3), 120, np.uint8))
    vw.release()


def test_new_episode_ignores_legacy_preset(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import outframe_render as r

    d = tmp_path / "3D-08-布偶-新场景"
    d.mkdir()
    _clip(str(d / "3D-08-初版成片.mp4"))
    from pipeline.config import series_tech
    spec = r.resolve_episode_spec("3D-08", str(d))
    assert spec["tech"] == series_tech("3D-08")           # not the first-batch preset: the series rule


def test_golden_folder_keeps_its_preset(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import outframe_render as r

    d = tmp_path / "3D-16-G02-长毛逆光"
    d.mkdir()
    _clip(str(d / "3D-16-初版成片.mp4"))
    assert r.resolve_episode_spec("3D-16", str(d))["tech"] == "F1"


def test_only_kept_episodes_are_protected():
    from pipeline.config import PROTECTED_EPISODES
    assert PROTECTED_EPISODES == ("3D-01", "3D-02", "3D-03")


# ---- v4.22: 猫咪出圈 series — frame templates F1 50% / A 30% / TP 20%, fixed per episode number -----------------
def test_cat_series_template_mix_per_ten():
    from collections import Counter
    from pipeline.config import series_tech
    techs = [series_tech(f"3D-{n:02d}") for n in range(1, 11)]
    assert Counter(techs) == {"F1": 5, "A": 3, "TP": 2}
    cyc = techs + techs[:1]
    assert all(a != b for a, b in zip(cyc, cyc[1:]))           # neighbours never share a template


def test_cat_series_is_deterministic_and_covers_new_batch():
    from pipeline.config import series_tech
    assert [series_tech(f"3D-{n:02d}") for n in range(4, 11)] == \
        [series_tech(f"3D-{n:02d}") for n in range(4, 11)]
    assert series_tech("3D-14") == series_tech("3D-04")         # the pattern repeats every ten


def test_new_episode_gets_series_template(tmp_path):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    import outframe_render as r
    from pipeline.config import series_tech
    d = tmp_path / "3D-07-三花猫"
    d.mkdir()
    _clip(str(d / "3D-07-初版成片.mp4"))
    assert r.resolve_episode_spec("3D-07", str(d))["tech"] == series_tech("3D-07")
    (d / "outframe_config.json").write_text('{"tech": "M1"}', encoding="utf-8")
    assert r.resolve_episode_spec("3D-07", str(d))["tech"] == "M1"          # an explicit config still wins
