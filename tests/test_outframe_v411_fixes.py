"""
Unit tests for OutFrame-GG Fix #1 (Border Alpha Clean Gate), Fix #2 (MatAnyone Tail Re-anchor Fusion),
Fix #4 (Border Hard-Cut & Active-Pop 12D Veto), and Modal A1/A2 (T4/L4/A10/A100/H100 + Repair Flags).
"""
import os
import sys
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
        _cv2_stub.LINE_8 = 8
        _cv2_stub.LINE_AA = 16
        _cv2_stub.getStructuringElement = lambda *a, **k: np.ones((3, 3), dtype=np.uint8)
        sys.modules["cv2"] = _cv2_stub

from pipeline.config import (  # noqa: E402
    DEFAULT_VETO_THRESHOLDS,
    MODAL_GPU_RATES_USD_HR,
    MODAL_SUPPORTED_GPUS,
)
from pipeline.modal_app import (  # noqa: E402
    build_modal_render_cmd,
    estimate_modal_cost_usd,
    resolve_modal_gpu,
)

if HAS_NUMPY:
    from pipeline.overlays import clean_border_alpha  # noqa: E402
    from pipeline.qc import (  # noqa: E402
        detect_border_hard_cut_run,
        score_frame_12d,
        summarize_frame_qc,
    )
    import scripts.outframe_render as pbr  # noqa: E402


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestFix1BorderAlphaGate(unittest.TestCase):
    def test_clean_border_alpha_snaps_haze_and_preserves_open_window(self):
        eff_a = np.array([
            [0.05, 0.12, 0.20, 0.30, 0.90],
            [0.05, 0.12, 0.20, 0.30, 0.90],
        ], dtype=np.float32)
        region = np.array([
            [True, True, True, True, True],
            [False, False, False, False, False],
        ], dtype=bool)
        cleaned = clean_border_alpha(eff_a, region, low=0.12, high=0.28)
        self.assertAlmostEqual(float(cleaned[0, 0]), 0.0, places=5)
        self.assertAlmostEqual(float(cleaned[0, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(cleaned[0, 2]), 0.14, places=4)
        self.assertAlmostEqual(float(cleaned[0, 3]), 0.30, places=5)
        self.assertAlmostEqual(float(cleaned[0, 4]), 0.90, places=5)
        np.testing.assert_array_equal(cleaned[1], eff_a[1])


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestFix2TailReanchor(unittest.TestCase):
    def test_select_tail_reanchor_frame(self):
        self.assertEqual(pbr.select_tail_reanchor_frame(240), 203)
        self.assertEqual(pbr.select_tail_reanchor_frame(100, tail_frac=0.85), 84)
        self.assertEqual(pbr.select_tail_reanchor_frame(2), 1)

    def test_fuse_forward_reverse_alpha_smooth_transition(self):
        fwd = np.full((8, 8), 0.2, dtype=np.float32)
        rev = np.full((8, 8), 0.9, dtype=np.float32)
        out_pre = pbr.fuse_forward_reverse_alpha(fwd, rev, 120, blend_start=130, blend_end=170)
        np.testing.assert_allclose(out_pre, fwd)
        out_mid = pbr.fuse_forward_reverse_alpha(fwd, rev, 150, blend_start=130, blend_end=170)
        np.testing.assert_allclose(out_mid, 0.55, atol=1e-5)
        out_post = pbr.fuse_forward_reverse_alpha(fwd, rev, 170, blend_start=130, blend_end=170)
        np.testing.assert_allclose(out_post, rev)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed")
class TestFix4HardCutAndActivePopQC(unittest.TestCase):
    def test_detect_border_hard_cut_run_catches_horizontal_cliff(self):
        h, w = 100, 200
        border_mask = np.zeros((h, w), dtype=bool)
        border_mask[:20, :] = True
        border_mask[80:, :] = True
        alpha = np.zeros((h, w), dtype=np.float32)
        alpha[20:80, 30:120] = 0.95
        alpha[10:20, 30:120] = 0.95
        alpha[80:90, 110:120] = 0.95
        run_px = detect_border_hard_cut_run(alpha, border_mask)
        self.assertEqual(run_px, 80)

    def test_hard_cut_and_pop_drop_trigger_veto_and_active_pop_summary(self):
        healthy_non_pop = {
            "frame": 0, "time_sec": 0.0, "fg_area_px": 50000, "alpha_iou_prev": 1.0,
            "fg_area_jump": 0.0, "flow_warp_mae": 0.0, "flow_reliable": True, "scene_cut": False,
            "border_active_px": 0, "border_semi_alpha_ratio": 0.0, "border_hard_cut_px": 0,
            "floating_blob_px": 0, "pop_overlap_px": 0, "pop_drop_ratio": 0.0,
            "pop_weight": 0.0, "open_window_mae": 0.0, "sharpness_var": 200.0, "soft_edge_px": 200,
        }
        bad_pop = {
            **healthy_non_pop, "frame": 180, "time_sec": 7.5,
            "border_active_px": 5000, "border_hard_cut_px": 70,
            "pop_overlap_px": 4000, "pop_drop_ratio": 0.55, "pop_weight": 1.0,
        }
        sc = score_frame_12d(bad_pop)
        self.assertEqual(sc["grade"], "D")
        self.assertTrue(any("veto_border_hard_cut" in v for v in sc["vetoes"]))
        self.assertTrue(any("veto_pop_flicker_drop" in v for v in sc["vetoes"]))

        summary = summarize_frame_qc("3D-23", [healthy_non_pop, bad_pop], expected_frames=2)
        self.assertEqual(summary["active_pop_frame_count"], 1)
        self.assertLess(summary["active_pop_avg_score_12d"], summary["avg_score_12d"])
        self.assertIn(180, summary["suspect_frames"])


class TestModalA1A2FiveGpusAndFlags(unittest.TestCase):
    def test_veto_thresholds_registered_in_config(self):
        self.assertEqual(DEFAULT_VETO_THRESHOLDS["max_border_hard_cut_px"], 45)
        self.assertAlmostEqual(DEFAULT_VETO_THRESHOLDS["max_pop_drop_ratio"], 0.45)

    def test_all_six_gpus_supported_and_priced(self):
        self.assertEqual(MODAL_SUPPORTED_GPUS, ("L40S", "L4", "A100", "A10", "H100", "T4"))
        for gpu in MODAL_SUPPORTED_GPUS:
            label, spec = resolve_modal_gpu(gpu)
            self.assertEqual(label, gpu)
            self.assertIn(spec, MODAL_GPU_RATES_USD_HR)
            self.assertGreater(estimate_modal_cost_usd(600, gpu=gpu), 0.0)
        self.assertEqual(resolve_modal_gpu("L40S"), ("L40S", "L40S"))
        self.assertEqual(resolve_modal_gpu("A100"), ("A100", "A100-40GB"))
        self.assertEqual(resolve_modal_gpu("H100"), ("H100", "H100"))

    def test_build_modal_render_cmd_passes_a2_and_t4_flags(self):
        cmd = build_modal_render_cmd(
            "3D-23", "/tmp/work", "/vol/bgm", "/vol/cache",
            frame_fixes="frame_fixes-3D-23.json",
            export_review_cache=True,
            patch_frames=True,
            reanchor_tail=False,
            allow_t4=True,
        )
        self.assertIn("--frame-fixes", cmd)
        self.assertIn("frame_fixes-3D-23.json", cmd)
        self.assertIn("--export-review-cache", cmd)
        self.assertIn("--patch-frames", cmd)
        self.assertIn("--no-reanchor-tail", cmd)
        self.assertIn("--allow-t4", cmd)

    def test_vda_requirements_filter_and_modal_volume_invariants(self):
        from pipeline import modal_app as ma

        sample_reqs = [
            "# VDA requirements",
            "torch==2.1.1",
            "torchvision>=0.16.0",
            "torchaudio",
            "xformers==0.0.23",
            "opencv-python>=4.8.0",
            "numpy==1.24.0",
            "easydict",
            "einops>=0.7.0",
            "timm",
            "decord",
            "imageio==2.34.0",
            "imageio-ffmpeg==0.4.9",
            "matplotlib",
            "scipy",
            "scikit-image",
            "huggingface-hub",
            "safetensors",
            "math",
        ]
        filtered = ma.filter_vda_requirements(sample_reqs)
        for excluded in ("torch", "torchvision", "torchaudio", "xformers", "opencv-python", "numpy", "math"):
            self.assertFalse(any(x.startswith(excluded) for x in filtered), excluded)
        for required in ("easydict", "einops", "timm", "decord", "imageio", "imageio-ffmpeg",
                         "matplotlib", "scipy", "scikit-image", "huggingface-hub", "safetensors"):
            self.assertTrue(any(x.startswith(required) for x in filtered), required)

        # Verify Volume names, mount paths, and build-time import check remain intact
        self.assertEqual(ma.VOL_SOURCES_NAME, "outframe-sources")
        self.assertEqual(ma.VOL_OUTPUTS_NAME, "outframe-outputs")
        self.assertEqual(ma.VOL_BGM_NAME, "outframe-bgm")
        self.assertEqual(ma.VOL_SOURCES_MOUNT, "/vol/sources")
        self.assertEqual(ma.VOL_OUTPUTS_MOUNT, "/vol/outputs")
        self.assertEqual(ma.VOL_BGM_MOUNT, "/vol/bgm")
        self.assertIn("VideoDepthAnything", ma.BUILD_IMPORT_CHECK_CODE)
        self.assertIn("import pipeline", ma.BUILD_IMPORT_CHECK_CODE)
        self.assertTrue(os.path.isfile(os.path.join(_REPO_ROOT, "pipeline", "__init__.py")))


if __name__ == "__main__":
    unittest.main()
