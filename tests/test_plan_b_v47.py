#!/usr/bin/env python3
"""
Offline (CPU, no torch required) regression tests for Plan B v4.7.0:
  1. 6-module pipeline/ architecture + standard/premium profiles + on-demand depth skipping
  2. BiRefNet independent cross-verification metrics (compare_matte_vs_reference) + pop_region (top_only / bottom_only)
  3. OpticalFlowEngine (CPU DISOpticalFlow motion-compensated warp MAE distinguishing motion vs flicker)
  4. 12-dimension interpretable scorecard (S/A/B/C/D) + Veto-First hard gates
  5. Contiguous anomaly span merging, auto-repair planner, acceptance/rollback guard & end-to-end CPU --auto-repair
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import plan_b_render_v4 as r  # noqa: E402
from pipeline import config as p_cfg  # noqa: E402
from pipeline import delivery as p_del  # noqa: E402
from pipeline import matting as p_mat  # noqa: E402
from pipeline import overlays as p_ov  # noqa: E402
from pipeline import qc as p_qc  # noqa: E402
from pipeline import repair as p_rep  # noqa: E402

H, W = r.TARGET_H, r.TARGET_W
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _make_clip(path, seconds=1.0, fps=24, w=W, h=H, audio=None):
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={w}x{h}:r={fps}:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i", f"aevalsrc={audio[1]}*sin(2*PI*300*t):s=48000:d={audio[0]}"]
    cmd += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac"]
    subprocess.run(cmd + [path], check=True)
    return path


class TestModulesAndProfilesV47(unittest.TestCase):
    def test_six_modules_and_version_470(self):
        self.assertEqual(r.PIPELINE_VERSION, "4.7.0")
        self.assertEqual(p_cfg.PIPELINE_VERSION, "4.7.0")
        for mod in (p_cfg, p_ov, p_mat, p_qc, p_rep, p_del):
            self.assertIsNotNone(mod)

    def test_standard_and_premium_profiles_load(self):
        std = p_cfg.load_profile("standard")
        prem = p_cfg.load_profile("premium")
        self.assertEqual(std["name"], "standard")
        self.assertEqual(std["max_repair_rounds"], 3)
        self.assertEqual(prem["name"], "premium")
        self.assertEqual(prem["max_repair_rounds"], 5)
        self.assertTrue(prem["enable_sam2"])
        self.assertAlmostEqual(sum(std["dimension_weights"].values()), 1.0, places=5)
        self.assertAlmostEqual(sum(prem["dimension_weights"].values()), 1.0, places=5)

    def test_on_demand_depth_skip_policy(self):
        std = p_cfg.load_profile("standard")
        self.assertTrue(p_cfg.should_skip_depth_stage({"pop_t": 5.0, "pop_trigger": "manual"}, std)[0])
        self.assertTrue(p_cfg.should_skip_depth_stage({"pop_frame_start": 96, "pop_trigger": "frame_range"}, std)[0])
        self.assertTrue(p_cfg.should_skip_depth_stage({"pop_t": None, "pop_trigger": "border_touch"}, std)[0])
        self.assertFalse(p_cfg.should_skip_depth_stage({"pop_t": None, "pop_trigger": "median"}, std)[0])
        self.assertFalse(p_cfg.should_skip_depth_stage({"pop_t": None, "pop_trigger": "p90"}, std)[0])

    def test_frame_range_pop_schedule(self):
        ov = np.zeros(48, dtype=int)
        pop, _, info = r.build_pop_schedule(None, 24.0, None, 0.5, False, pop_frame_start=12, pop_frame_end=36,
                                            ramp_sec=0.0, overlap_px=ov)
        self.assertEqual(info["pop_mode"], "frame_range")
        self.assertEqual(float(pop[11]), 0.0)
        self.assertEqual(float(pop[12]), 1.0)
        self.assertEqual(float(pop[36]), 1.0)
        self.assertEqual(float(pop[37]), 0.0)


class TestBiRefNetCrossCheckAndPopRegionV47(unittest.TestCase):
    def test_compare_matte_vs_reference_catches_missing_ears_and_fp(self):
        ref = np.zeros((H, W), dtype=np.float32)
        ref[300:1300, 340:740] = 1.0  # full cat body + ears
        # Perfect match
        m_ok = p_mat.compare_matte_vs_reference(ref, ref, border_mask=r.get_frame_border_mask("A"))
        self.assertEqual(m_ok["birefnet_core_iou"], 1.0)
        self.assertEqual(m_ok["birefnet_recall"], 1.0)
        self.assertEqual(m_ok["birefnet_upper_recall"], 1.0)
        self.assertEqual(m_ok["birefnet_fp_ratio"], 0.0)

        # Missing upper 35% (ears/head chopped off)
        prod_no_ears = ref.copy()
        prod_no_ears[300:650, :] = 0.0
        m_miss = p_mat.compare_matte_vs_reference(prod_no_ears, ref, border_mask=r.get_frame_border_mask("A"))
        self.assertLess(m_miss["birefnet_upper_recall"], 0.1)
        self.assertLess(m_miss["birefnet_recall"], 0.70)

        # Large background false positive blob
        prod_fp = ref.copy()
        prod_fp[100:600, 50:300] = 1.0
        m_fp = p_mat.compare_matte_vs_reference(prod_fp, ref)
        self.assertGreater(m_fp["birefnet_fp_ratio"], 0.20)

    def test_pop_region_top_only_and_bottom_only(self):
        scene = np.full((H, W, 3), 180, dtype=np.uint8)
        alpha = np.zeros((H, W), dtype=np.float32)
        alpha[200:1700, 340:740] = 1.0  # crosses BOTH top black bar (<419) and bottom black bar (>1501)

        out_top, _, _ = r.composite_depth_3d(
            scene, alpha, None, "A", 0.50, obj_pop_weight=1.0,
            pop_region_mask=p_ov.build_pop_region_mask("top_only"),
        )
        # Top bar popped (scene=180), bottom bar stays black (0)
        self.assertGreater(int(out_top[300, 540, 0]), 150)
        self.assertEqual(int(out_top[1600, 540, 0]), 0)

        out_bot, _, _ = r.composite_depth_3d(
            scene, alpha, None, "A", 0.50, obj_pop_weight=1.0,
            pop_region_mask=p_ov.build_pop_region_mask("bottom_only"),
        )
        # Top bar stays black (0), bottom bar popped (scene=180)
        self.assertEqual(int(out_bot[300, 540, 0]), 0)
        self.assertGreater(int(out_bot[1600, 540, 0]), 150)


class TestOpticalFlowAnd12DScorecardV47(unittest.TestCase):
    def test_optical_flow_dis_distinguishes_consistent_motion_from_flicker(self):
        eng = p_qc.OpticalFlowEngine(prefer_raft=False)
        f1 = np.full((H, W, 3), 40, dtype=np.uint8)
        f2 = np.full((H, W, 3), 40, dtype=np.uint8)
        # Draw textured square moving smoothly right by 16px
        rng = np.random.default_rng(7)
        tex = rng.integers(80, 240, (400, 400, 3), dtype=np.uint8)
        f1[600:1000, 300:700] = tex
        f2[600:1000, 316:716] = tex

        a1 = np.zeros((H, W), dtype=np.float32)
        a1[600:1000, 300:700] = 1.0
        a2_good = np.zeros((H, W), dtype=np.float32)
        a2_good[600:1000, 316:716] = 1.0
        a2_flicker = np.zeros((H, W), dtype=np.float32)
        a2_flicker[600:1000, 316:500] = 1.0  # half the subject abruptly vanished

        mae_good = eng.warp_alpha_error(f1, f2, a1, a2_good)
        mae_bad = eng.warp_alpha_error(f1, f2, a1, a2_flicker)
        self.assertEqual(eng.backend, "opencv_dis_cpu")
        self.assertLess(mae_good, mae_bad)
        self.assertGreater(mae_bad, 0.25)

    def test_12d_scorecard_grades_and_veto_first_hard_gate(self):
        std = p_cfg.load_profile("standard")
        good_rec = {
            "frame": 10, "time_sec": 0.417, "fg_area_px": 150000,
            "alpha_iou_prev": 0.98, "fg_area_jump": 0.01, "flow_warp_mae": 0.01,
            "border_active_px": 8000, "border_semi_alpha_ratio": 0.05, "floating_blob_px": 0,
            "pop_overlap_px": 8000, "pop_drop_ratio": 0.0, "pop_weight": 1.0,
            "open_window_mae": 0.0, "sharpness_var": 220.0, "soft_edge_px": 1200,
            "birefnet_core_iou": 0.96, "birefnet_recall": 0.97, "birefnet_fp_ratio": 0.02,
            "birefnet_upper_recall": 0.96, "birefnet_border_iou": 0.95,
        }
        sc_good = p_qc.score_frame_12d(good_rec, profile=std)
        self.assertEqual(len(sc_good["dimensions"]), 12)
        self.assertIn(sc_good["grade"], ("S", "A"))
        self.assertEqual(sc_good["vetoes"], [])
        self.assertFalse(sc_good["needs_repair"])

        # Veto-First: severe BiRefNet miss MUST force grade D / FAIL even if other 11 dims are perfect
        veto_rec = dict(good_rec, birefnet_recall=0.55)
        sc_veto = p_qc.score_frame_12d(veto_rec, profile=std)
        self.assertEqual(sc_veto["grade"], "D")
        self.assertEqual(sc_veto["qc_status"], "FAIL")
        self.assertTrue(any("veto_birefnet_miss" in v for v in sc_veto["vetoes"]))
        self.assertTrue(sc_veto["needs_repair"])


class TestAutoRepairClosedLoopV47(unittest.TestCase):
    def test_merge_anomaly_spans_and_plan_escalation(self):
        spans = p_rep.merge_anomaly_spans([10, 11, 13, 50, 51], max_gap=2, pad=0, n_frames=100)
        self.assertEqual(spans, [(10, 13), (50, 51)])
        suspects = [
            {"frame": 10, "reasons": ["alpha_flicker"]},
            {"frame": 11, "reasons": ["alpha_flicker"]},
            {"frame": 50, "reasons": ["birefnet_miss"]},
        ]
        p1 = p_rep.plan_auto_repair_actions(suspects, 100, round_idx=1, enable_sam2=True)
        self.assertEqual(p1[10][0]["action"], "interpolate_alpha")
        self.assertEqual(p1[10][0]["from"], 9)
        self.assertEqual(p1[10][0]["to"], 12)
        p3 = p_rep.plan_auto_repair_actions(suspects, 100, round_idx=3, enable_sam2=True)
        self.assertEqual(p3[50][0]["action"], "sam2_relocate")

    def test_evaluate_repair_acceptance_and_rollback(self):
        ok, _ = p_rep.evaluate_repair_acceptance(6.5, 8.8, 1, 0, neighbor_score_delta=0.0)
        self.assertTrue(ok)
        # Degraded score -> rollback
        bad, _ = p_rep.evaluate_repair_acceptance(8.2, 7.9, 0, 0, neighbor_score_delta=0.0)
        self.assertFalse(bad)
        # Neighbor degraded badly -> rollback
        bad_nbr, _ = p_rep.evaluate_repair_acceptance(7.5, 8.2, 0, 0, neighbor_score_delta=-0.6)
        self.assertFalse(bad_nbr)

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg not installed")
    def test_end_to_end_cpu_auto_repair_fixes_flicker_and_logs_history(self):
        saved = {k: getattr(r, k) for k in ("stage2_birefnet_first_mask", "stage3_temporal_matting",
                                            "stage4_video_depth_anything", "WORK_DIR")}
        torch_stub = "torch" not in sys.modules and types.SimpleNamespace(
            __version__="stub", version=types.SimpleNamespace(cuda=None),
            cuda=types.SimpleNamespace(is_available=lambda: False),
        )
        td = tempfile.mkdtemp()
        try:
            if torch_stub:
                sys.modules["torch"] = torch_stub
            r.WORK_DIR = os.path.join(td, "work")
            base = os.path.join(td, "base")
            ep_dir = os.path.join(base, "3D-07-自动修复测试")
            os.makedirs(ep_dir)
            _make_clip(os.path.join(ep_dir, "3D-07-初版成片.mp4"), seconds=1.0, audio=(1.0, 0.8))
            with open(os.path.join(ep_dir, "planb_config.json"), "w", encoding="utf-8") as f:
                json.dump({"tech": "A", "pop_t": 0.1}, f)
            n = 24

            def fake_mask(first_bgr, path):
                cv2.imwrite(path, np.zeros((H, W), np.uint8))
                return path, "stub"

            def fake_matting(video, mask_png, out_dir, n_frames, engine="matanyone2"):
                pha_dir = os.path.join(os.path.dirname(mask_png), "pha")
                os.makedirs(pha_dir, exist_ok=True)
                paths = []
                for i in range(n_frames):
                    a = np.zeros((H, W), np.uint8)
                    a[250:1150, 340:740] = 255
                    if i == 12:
                        # Inject single-frame severe alpha drop/flicker!
                        a[250:750, 340:740] = 0
                    p = os.path.join(pha_dir, f"{i:05d}.png")
                    cv2.imwrite(p, a)
                    paths.append(p)
                return r.DiskMatteSource(paths, "disk_png_sequence", {"pha_dir": pha_dir}), {"engine": "stub", "mode": "stub"}

            r.stage2_birefnet_first_mask = fake_mask
            r.stage3_temporal_matting = fake_matting
            r.stage4_video_depth_anything = lambda v, d: np.ones((n, 96, 54), np.float32)

            specs, fails = r.preflight_episodes(base, ["3D-07"])
            self.assertEqual(fails, {})
            spec = specs[0]
            m = r.process_episode(
                spec, None, None, "matanyone2", True,
                isolated_stages=False, cache_root=os.path.join(td, "cache"),
                profile="standard", birefnet_verify=False, optical_flow=True,
                auto_repair=True, max_repair_rounds=2,
            )
            self.assertTrue(m["qc"]["passed"], m["qc"]["failures"])
            self.assertEqual(m["profile"], "standard")
            self.assertEqual(m["qc"]["scorecard_12d"]["optical_flow_backend"], "opencv_dis_cpu")
            # Depth was skipped on demand because pop_t=0.1
            self.assertTrue(str(m["cache"]["cache_hits"]["stage4"]).startswith("skipped_on_demand"))
            # Frame 12 should be repaired & accepted, and repair-history.jsonl persisted
            self.assertIn(12, m["auto_repair"]["accepted_frames"])
            self.assertLess(m["auto_repair"]["final_suspect_count"], m["auto_repair"]["initial_suspect_count"])
            hist_p = os.path.join(ep_dir, "3D-07-repair-history.jsonl")
            self.assertTrue(os.path.isfile(hist_p))
            with open(hist_p, "r", encoding="utf-8") as f:
                lines = [json.loads(ln) for ln in f if ln.strip()]
            self.assertTrue(any(ln["frame"] == 12 and ln["accepted"] for ln in lines))
        finally:
            for k, v in saved.items():
                setattr(r, k, v)
            if torch_stub:
                sys.modules.pop("torch", None)
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
