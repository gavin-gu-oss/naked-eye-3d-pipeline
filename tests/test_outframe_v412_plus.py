"""
Unit tests for OutFrame-GG v4.12.0:
  1. GPU selection policy: Modal primary (L40S -> L4; A100/A10/H100 approval backups),
     Colab secondary (L4 -> A100; H100/G4 approval backups), Kaggle T4 preserved on-demand.
  2. OutFrame-GG+ auto-repair: border_hard_cut mapped into Round 1/2 repair actions.
  3. Episode quality gate: <=2 residual D-grade frames PASS, >=3 NEEDS_REVIEW;
     active_pop_avg, contiguous bad run, and tail recall drift gates.
  4. Final QC result card ({ep}-质检结果图.jpg) rendering & channel naming.
"""
import os
import sys
import tempfile
import types
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    np = None
    HAS_NUMPY = False

if HAS_NUMPY and "cv2" not in sys.modules:
    try:
        import cv2  # noqa: F401
    except ImportError:
        _cv2_stub = types.ModuleType("cv2")
        _cv2_stub.MORPH_ELLIPSE = 2
        _cv2_stub.LINE_AA = 16
        _cv2_stub.IMWRITE_JPEG_QUALITY = 1
        _cv2_stub.getStructuringElement = lambda *a, **k: np.ones((3, 3), dtype=np.uint8)
        sys.modules["cv2"] = _cv2_stub

from pipeline.config import (  # noqa: E402
    CHANNEL_SPECS,
    DEFAULT_QUALITY_GATE_THRESHOLDS,
    MODAL_APPROVAL_GPUS,
    MODAL_AUTO_GPUS,
    MODAL_SUPPORTED_GPUS,
    PIPELINE_VERSION,
    channel_output_filename,
)
from pipeline.modal_app import build_modal_render_cmd, resolve_modal_gpu  # noqa: E402

if HAS_NUMPY:
    from pipeline.qc import evaluate_episode_quality_gate, render_qc_summary_card, summarize_frame_qc  # noqa: E402
    from pipeline.repair import plan_auto_repair_actions  # noqa: E402


class TestV412GpuChannelPolicy(unittest.TestCase):
    def test_gpu_selection_and_approval_backup_policy(self):
        self.assertEqual(PIPELINE_VERSION, "4.22.0")
        self.assertEqual(MODAL_AUTO_GPUS, ("L40S", "L4"))
        self.assertEqual(MODAL_APPROVAL_GPUS, ("A100", "A10", "H100"))
        self.assertIn("L40S", MODAL_SUPPORTED_GPUS)
        self.assertEqual(resolve_modal_gpu(), ("L40S", "L40S"))
        self.assertEqual(CHANNEL_SPECS["modal"]["role"], "primary")
        self.assertEqual(CHANNEL_SPECS["modal"]["gpu_primary"], "L40S")
        self.assertEqual(CHANNEL_SPECS["modal"]["gpu_fallback"], "L4")
        self.assertEqual(CHANNEL_SPECS["colab"]["role"], "secondary")
        self.assertEqual(CHANNEL_SPECS["colab"]["gpu_approval_backups"], ("H100", "G4"))
        self.assertEqual(CHANNEL_SPECS["kaggle"]["role"], "on_demand")
        self.assertEqual(CHANNEL_SPECS["kaggle"]["gpu_primary"], "T4")

    def test_modal_cmd_defaults_auto_repair_on_and_supports_opt_out(self):
        cmd_on = build_modal_render_cmd("3D-08", "/tmp/w", "/vol/bgm", "/vol/cache")
        self.assertIn("--auto-repair", cmd_on)
        cmd_off = build_modal_render_cmd("3D-08", "/tmp/w", "/vol/bgm", "/vol/cache", auto_repair=False)
        self.assertIn("--no-auto-repair", cmd_off)
        self.assertEqual(channel_output_filename("3D-08", "modal", "L40S", "qc_card"), "3D-08-质检结果图-Modal-L40S.jpg")
        self.assertEqual(channel_output_filename("3D-08", "colab", kind="qc_card"), "3D-08-质检结果图.jpg")


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestV412OutFramePlusQualityGateAndCard(unittest.TestCase):
    def _make_rec(self, idx, grade="A", score=9.2, recall=0.96, pop_w=1.0, hard_cut=0):
        return {
            "frame": idx,
            "time_sec": round(idx / 24.0, 3),
            "fg_area_px": 50000,
            "alpha_iou_prev": 0.98,
            "fg_area_jump": 0.01,
            "flow_warp_mae": 0.01,
            "flow_reliable": True,
            "scene_cut": False,
            "border_active_px": 5000 if pop_w > 0.5 else 0,
            "border_semi_alpha_ratio": 0.05,
            "border_hard_cut_px": hard_cut,
            "floating_blob_px": 0,
            "pop_overlap_px": 5000 if pop_w > 0.5 else 0,
            "pop_drop_ratio": 0.0,
            "pop_weight": pop_w,
            "open_window_mae": 0.0,
            "sharpness_var": 200.0,
            "soft_edge_px": 300,
            "birefnet_recall": recall,
            "birefnet_upper_recall": recall,
            "birefnet_fp_ratio": 0.02,
            "birefnet_core_iou": recall,
            "birefnet_border_iou": recall,
        }

    def test_border_hard_cut_is_planned_for_auto_repair(self):
        suspects = [{
            "frame": 120, "time_sec": 5.0, "grade": "D", "score_12d": 6.5,
            "reasons": ["border_hard_cut"], "vetoes": ["veto_border_hard_cut:68px>=45px"], "severity": 2.1,
        }]
        plan_r1 = plan_auto_repair_actions(suspects, 240, round_idx=1, allow_gpu=True)
        acts_r1 = [r["action"] for r in plan_r1[120]]
        self.assertIn("tighten_edge", acts_r1)
        self.assertIn("fill_holes", acts_r1)

        plan_r2 = plan_auto_repair_actions(suspects, 240, round_idx=2, allow_gpu=True)
        acts_r2 = [r["action"] for r in plan_r2[120]]
        self.assertIn("re_segment_birefnet", acts_r2)

    def test_quality_gate_allows_up_to_two_residual_d_frames(self):
        self.assertEqual(DEFAULT_QUALITY_GATE_THRESHOLDS["max_residual_d_frames"], 2)
        # 2 isolated D frames -> PASS
        recs_2d = [self._make_rec(i) for i in range(20)]
        recs_2d[5]["border_hard_cut_px"] = 70
        recs_2d[12]["border_hard_cut_px"] = 70
        fqc_2d = summarize_frame_qc("3D-08", recs_2d, expected_frames=20)
        self.assertEqual(fqc_2d["grade_counts"]["D"], 2)
        gate_2d = evaluate_episode_quality_gate(fqc_2d)
        self.assertEqual(gate_2d["status"], "PASS")
        self.assertTrue(gate_2d["passed"])
        self.assertIn("subject_completeness", fqc_2d["dimension_averages"])

        # 3 D frames -> NEEDS_REVIEW
        recs_3d = [self._make_rec(i) for i in range(20)]
        for bad_i in (4, 10, 16):
            recs_3d[bad_i]["border_hard_cut_px"] = 70
        fqc_3d = summarize_frame_qc("3D-08", recs_3d, expected_frames=20)
        self.assertEqual(fqc_3d["grade_counts"]["D"], 3)
        gate_3d = evaluate_episode_quality_gate(fqc_3d)
        self.assertEqual(gate_3d["status"], "NEEDS_REVIEW")
        self.assertFalse(gate_3d["passed"])
        self.assertTrue(any("residual_d_frames:3>2" in r for r in gate_3d["reasons"]))

    def test_render_qc_summary_card_writes_jpeg(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed")
        recs = [self._make_rec(i) for i in range(12)]
        recs[6]["border_hard_cut_px"] = 65
        fqc = summarize_frame_qc("3D-08", recs, expected_frames=12)
        gate = evaluate_episode_quality_gate(fqc)
        auto_rep = {"initial_suspect_count": 4, "accepted_frames": [2, 3, 4], "final_suspect_count": 1}
        kf = [(f"Start #000", np.full((120, 80, 3), 80, dtype=np.uint8))]
        with tempfile.TemporaryDirectory() as td:
            out_jpg = os.path.join(td, "3D-08-质检结果图.jpg")
            p = render_qc_summary_card("3D-08", fqc, auto_rep, gate, out_jpg, keyframes=kf, tech="F1", gpu_name="NVIDIA L40S")
            self.assertTrue(os.path.isfile(p))
            self.assertGreater(os.path.getsize(p), 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
