#!/usr/bin/env python3
"""
Offline (CPU, no torch) regression tests for OutFrame-GG v4.10.0:
  1. 8 consolidated overlay schemes (A, F1, F2, G1, M1, FL, TP, B2) + configurable bar_ratio
  2. Dual-layer physical shadow (contact + drop) with shadow_dir support & open-window preservation
  3. B2 auto-default pop_trigger='border_touch' in resolve_episode_spec
  4. Three-platform render channel specs (Colab / Kaggle / Modal), naming conventions, Modal $30 budget gate,
     and unified scheduler routing / protected-episode guard / lockfile deduplication.
"""
import importlib.util
import json
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from pipeline import config as p_cfg  # noqa: E402
from pipeline import modal_app as p_modal  # noqa: E402

try:
    import cv2  # noqa: F401
    import numpy as np
    import outframe_render as r
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def _load_driver(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO_ROOT, rel_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scheduler_mod = _load_driver("outframe_scheduler", os.path.join("drivers", "scheduler.py"))
modal_driver_mod = _load_driver("outframe_modal_driver", os.path.join("drivers", "modal-run-batch.py"))


@unittest.skipUnless(HAS_CV2, "opencv-python not installed")
class TestOverlaysAndShadowsV410(unittest.TestCase):
    def test_all_8_schemes_build_composite_and_preserve_center_window(self):
        H, W = r.REF_H, r.REF_W
        scene = np.full((H, W, 3), 132, dtype=np.uint8)
        alpha = np.zeros((H, W), dtype=np.float32)
        alpha[200:1700, 220:860] = 1.0  # spans both vertical B2 bars (x=270, 810) and top/bottom/side borders

        for tech in p_cfg.VALID_TECHS:
            ov = r.build_static_overlay(tech, size=(r.REF_W, r.REF_H))
            bm = r.get_frame_border_mask(tech, size=(r.REF_W, r.REF_H))
            self.assertEqual(bm.shape, (H, W))
            self.assertTrue(bool(bm.any()), tech)
            out, ratio, eff_a, ov_px = r.composite_depth_3d(
                scene, alpha, None, tech, 0.50, obj_pop_weight=1.0,
                overlay=ov, border_mask=bm, return_overlap_px=True,
            )
            self.assertEqual(out.shape, (H, W, 3), tech)
            self.assertGreater(ov_px, 0, tech)
            # Open window pixels (Fa == 0) must remain bit-identical to scene
            open_mask = ov["Fa"] <= 1e-3
            self.assertTrue(bool(open_mask.any()), tech)
            np.testing.assert_array_equal(out[open_mask], scene[open_mask], err_msg=f"open window altered for {tech}")

    def test_bar_ratio_customizes_scheme_a(self):
        ov_default = r.build_static_overlay("A", size=(r.REF_W, r.REF_H))
        ov_narrow = r.build_static_overlay("A", bar_ratio=0.15, size=(r.REF_W, r.REF_H))
        self.assertEqual(ov_default["bar_rows"], int(round(r.REF_H * 0.218)))
        self.assertEqual(ov_narrow["bar_rows"], int(round(r.REF_H * 0.15)))
        self.assertEqual(float(ov_narrow["Fa"][300, 500]), 0.0)
        self.assertEqual(float(ov_default["Fa"][300, 500]), 1.0)

    def test_dual_layer_shadow_darkens_non_a_border_and_respects_shadow_dir(self):
        H, W = r.REF_H, r.REF_W
        scene = np.full((H, W, 3), 140, dtype=np.uint8)
        alpha = np.zeros((H, W), dtype=np.float32)
        alpha[300:1200, 340:740] = 1.0

        out_br = r.composite_depth_3d(scene, alpha, None, "M1", 0.50, obj_pop_weight=1.0, shadow_dir="bottom_right")[0]
        out_bl = r.composite_depth_3d(scene, alpha, None, "M1", 0.50, obj_pop_weight=1.0, shadow_dir="bottom_left")[0]
        # Shadow cast to right on M1 top matte (y=350, x=755) should be darker for bottom_right than bottom_left
        self.assertLess(int(out_br[350, 755, 0]), int(out_bl[350, 755, 0]))
        # Conversely on the left (y=350, x=325), bottom_left should be darker than bottom_right
        self.assertLess(int(out_bl[350, 325, 0]), int(out_br[350, 325, 0]))

    def test_b2_defaults_to_border_touch_trigger(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = os.path.join(td, "3D-18-竖线测试")
            os.makedirs(ep_dir)
            open(os.path.join(ep_dir, "3D-18-初版成片.mp4"), "wb").close()
            with open(os.path.join(ep_dir, "outframe_config.json"), "w", encoding="utf-8") as f:
                json.dump({"tech": "B2", "shadow_dir": "bottom"}, f)
            spec = r.resolve_episode_spec("3D-18", ep_dir)
            self.assertEqual(spec["tech"], "B2")
            self.assertEqual(spec["pop_trigger"], "border_touch")
            self.assertEqual(spec["shadow_dir"], "bottom")


class TestThreeChannelSchedulerV410(unittest.TestCase):
    def test_channel_specs_and_output_filenames(self):
        self.assertEqual(p_cfg.PIPELINE_VERSION, "4.20.1")
        self.assertEqual(p_cfg.CHANNELS, ("modal", "colab", "kaggle"))
        self.assertEqual(p_cfg.MODAL_MONTHLY_BUDGET_USD, 30.0)
        self.assertEqual(p_cfg.channel_output_filename("3D-08", "colab"), "3D-08-最终剪辑版-B块.mp4")
        self.assertEqual(p_cfg.channel_output_filename("3D-08", "kaggle", "T4"), "3D-08-最终剪辑版-B块-Kaggle-T4.mp4")
        self.assertEqual(p_cfg.channel_output_filename("3D-08", "modal", "L40S"), "3D-08-最终剪辑版-B块-Modal-L40S.mp4")
        self.assertEqual(p_cfg.channel_output_filename("3D-08", "modal", "L4", "cover"), "3D-08-封面底图-Modal-L4.jpg")
        self.assertEqual(p_cfg.channel_output_filename("3D-08", "modal", "L40S", "qc_card"), "3D-08-质检结果图-Modal-L40S.jpg")

    def test_modal_budget_gate_and_spend_tracking(self):
        with tempfile.TemporaryDirectory() as td:
            spend_log = os.path.join(td, "_logs", "modal_spend.json")
            ok, spent, rem = p_modal.check_modal_budget(spend_log, planned_cost_usd=0.50)
            self.assertTrue(ok)
            self.assertEqual(spent, 0.0)
            self.assertEqual(rem, 30.0)

            cost, total = p_modal.record_modal_spend(spend_log, "3D-08", "L4", elapsed_sec=1800)  # 0.5 hr * $0.80 = $0.40
            self.assertAlmostEqual(cost, 0.40, places=3)
            self.assertAlmostEqual(total, 0.40, places=3)

            # Budget cap blocks when projected spend exceeds $30
            ok_over, _, _ = p_modal.check_modal_budget(spend_log, planned_cost_usd=29.70)
            self.assertFalse(ok_over)

            plan = modal_driver_mod.plan_modal_batch(
                ["3D-01", "3D-08", "3D-09"], td, gpu="L40S", spend_log_path=spend_log, budget_usd=1.20  # v4.20: $0.40 spent + one $0.77 episode
            )
            self.assertEqual(plan["runnable"], ["3D-08"])
            self.assertEqual(plan["skipped"][0]["episode"], "3D-01")
            self.assertEqual(plan["budget_blocked"][0]["episode"], "3D-09")

    def test_unified_scheduler_routing_locks_and_coexistence(self):
        with tempfile.TemporaryDirectory() as td:
            # Create episode dirs: 3D-01 (protected), 3D-22 (has Kaggle deliverable), 3D-08/09/10/11 (pending)
            for name in ("3D-01-保护", "3D-22-已有Kaggle", "3D-08-待跑", "3D-09-待跑", "3D-10-待跑", "3D-11-待跑"):
                os.makedirs(os.path.join(td, name))
            open(os.path.join(td, "3D-22-已有Kaggle", "3D-22-最终剪辑版-B块-Kaggle-T4.mp4"), "wb").close()
            lock_path = os.path.join(td, "_logs", "scheduler_locks.json")
            scheduler_mod.acquire_episode_lock(lock_path, "3D-11", "colab")

            # Modal primary (1 ep fits $0.80 cap) -> Colab unavailable -> Kaggle on-demand T4 (2 slots) takes overflow
            plan = scheduler_mod.build_dispatch_plan(
                ["3D-01", "3D-22", "3D-08", "3D-09", "3D-10", "3D-11"],
                base_dir=td,
                colab_available=False,
                kaggle_slots_free=2,
                kaggle_weekly_hours_remaining=10.0,
                kaggle_t4_approved=True,
                modal_available=True,
                modal_budget_usd=0.80,  # v4.20: one $0.77 episode fits
                lock_path=lock_path,
            )
            assigned = {a["episode"]: a["channel"] for a in plan["assignments"]}
            self.assertEqual(assigned, {"3D-08": "modal", "3D-09": "kaggle", "3D-10": "kaggle"})
            skipped_reasons = {s["episode"]: s["reason"] for s in plan["skipped"]}
            self.assertEqual(skipped_reasons["3D-01"], "protected_existing_deliverable")
            self.assertIn("already_delivered(kaggle)", skipped_reasons["3D-22"])
            self.assertEqual(skipped_reasons["3D-11"], "locked_by_colab")
            self.assertIn("3D-22", plan["bgm_pending_episodes"])
            self.assertIn("3D-09", plan["bgm_pending_episodes"])
            self.assertNotIn("3D-08", plan["bgm_pending_episodes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
