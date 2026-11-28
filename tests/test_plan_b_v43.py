#!/usr/bin/env python3
"""
Offline regression tests for Plan B v4.3 (no GPU / no torch required).
Each test reproduces one root cause of "pop-out flicker" or "dark / blurry pop-out edges" with synthetic data
and checks that v4.3 removes it. The v4.1/v4.2 API regression tests stay in tests/test_plan_b_v41.py. Run: python -m unittest -v tests/test_plan_b_v43.py
"""
import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import plan_b_render_v4 as r  # noqa: E402

H, W = r.TARGET_H, r.TARGET_W


def legacy_v42_pop(z_cat, z_frame):
    """v4.2 compute_object_pop_schedule core (7-frame mean + 0.07-wide ramp + lock after 35%)."""
    n = len(z_cat)
    zp = np.pad(z_cat, (3, 3), mode="edge")
    zs = np.convolve(zp, np.ones(7) / 7.0, mode="valid")
    pop = np.clip((zs - (z_frame - 0.035)) / 0.07, 0.0, 1.0)
    locked = False
    for i in range(n):
        if pop[i] >= 0.85:
            locked = True
        if locked and i >= int(n * 0.35):
            pop[i] = 1.0
    return pop


def crossings(pop, thr=0.5):
    s = (np.asarray(pop) > thr).astype(int)
    return int(np.sum(s[1:] != s[:-1]))


class TestImport(unittest.TestCase):
    def test_module_imports_without_gpu_and_version(self):
        self.assertEqual(r.PIPELINE_VERSION, "4.3.0")
        self.assertEqual(r.PINNED_DEPS["vda_ref"], "v1.3.1")


class TestLosslessMatte(unittest.TestCase):
    def test_png_sequence_is_numerically_ordered_and_frame_exact(self):
        n = 12
        with tempfile.TemporaryDirectory() as td:
            pha = os.path.join(td, "up1080", "pha")
            os.makedirs(pha)
            for k in range(n):
                cv2.imwrite(os.path.join(pha, f"{k:05d}.png"), np.full((H, W), k * 20, np.uint8))
            paths = r.list_matte_pngs(td, n)
            self.assertEqual(len(paths), n)
            src = r.MatteSource(n, png_paths=paths)
            self.assertEqual(src.kind, "png_sequence")
            self.assertEqual([round(float(a[100, 100]) * 255) for a in src], [k * 20 for k in range(n)])
            self.assertIsNone(r.list_matte_pngs(td, n + 1))      # count mismatch -> fall back to MP4

    def test_mp4_fallback_aligns_1088_padding(self):
        n = 3
        with tempfile.TemporaryDirectory() as td:
            mp4 = os.path.join(td, "pha.mp4")
            vw = cv2.VideoWriter(mp4, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (1088, H))
            for v in (30, 120, 210):
                vw.write(np.full((H, 1088, 3), v, np.uint8))
            vw.release()
            frames = list(r.MatteSource(n, mp4_path=mp4))
            self.assertEqual(len(frames), n)
            self.assertEqual(frames[0].shape, (H, W))
            for f, want in zip(frames, (30, 120, 210)):
                self.assertAlmostEqual(float(f[500, 500]) * 255, want, delta=12)


class TestEdgeQuality(unittest.TestCase):
    def _scene(self):
        """Orange cat disk with soft fur edge, shot over a bright green field, placed over the Tech A top bar."""
        yy, xx = np.mgrid[0:H, 0:W]
        dist = np.sqrt((yy - 330) ** 2 + (xx - 540) ** 2)
        alpha = np.clip((260 - dist) / 40.0, 0.0, 1.0).astype(np.float32)
        fg = np.zeros((H, W, 3), np.float32); fg[:] = (40, 140, 240)
        bg = np.zeros((H, W, 3), np.float32); bg[:] = (60, 200, 60)
        img = (fg * alpha[..., None] + bg * (1 - alpha[..., None])).astype(np.uint8)
        return img, alpha, fg

    def test_decontaminated_edges_have_no_dark_green_halo(self):
        img, alpha, fg = self._scene()
        win = r.make_photographic_window_frame()
        out, ov, _ = r.composite_depth_3d(img, alpha, None, "A", 0.5, win, obj_pop_weight=1.0)
        self.assertGreater(ov, 0.0)
        band = (alpha > 0.2) & (alpha < 0.8)
        band[419:, :] = False                                   # only the part over the black bar
        ideal = fg * alpha[..., None]                            # true fur colour over black
        legacy = img.astype(np.float32) * alpha[..., None]       # v4.2: source pixel * alpha
        err_new = np.abs(out.astype(np.float32) - ideal)[band].mean()
        err_old = np.abs(legacy - ideal)[band].mean()
        self.assertLess(err_new, err_old * 0.5, (err_new, err_old))
        green_leak = (out[..., 1].astype(np.float32) - ideal[..., 1])[band].mean()
        self.assertLess(green_leak, 10.0)

    def test_inside_window_pixels_are_untouched(self):
        img, alpha, _ = self._scene()
        win = r.make_photographic_window_frame()
        for tech in ("A", "B", "D", "F1", "F2"):
            out, _, _ = r.composite_depth_3d(img, alpha, None, tech, 0.5, win, obj_pop_weight=1.0)
            np.testing.assert_array_equal(out[800:1100, 350:740], img[800:1100, 350:740])

    def test_soft_fur_survives_refinement_and_noise_is_removed(self):
        a = np.zeros((H, W), np.float32)
        a[600:1300, 300:800] = 1.0
        a[900:904, 800:980] = 0.25            # whisker strand attached to the body
        a[100:110, 100:110] = 0.9             # floating speck (100 px) far from the cat
        out, _ = r.refine_alpha(a)
        self.assertGreater(out[902, 820], 0.25 * 0.85)        # v4.2 crushed this to ~0.24
        self.assertEqual(float(out[105, 105]), 0.0)
        self.assertGreater(out[1000, 500], 0.99)

    def test_small_paw_does_not_blink_out(self):
        body = np.zeros((H, W), np.float32); body[600:1300, 300:800] = 1.0
        f1 = body.copy(); f1[1400:1560, 820:1000] = 1.0          # paw ~ 8% of body -> kept
        _, keep1 = r.refine_alpha(f1)
        f2 = body.copy(); f2[1410:1470, 830:900] = 1.0           # paw shrinks to ~1% for one frame
        out_no_hist, _ = r.refine_alpha(f2)
        out_hist, _ = r.refine_alpha(f2, prev_keep=keep1)
        self.assertLess(out_no_hist[1440, 860], 0.5)             # would vanish without temporal keep
        self.assertGreater(out_hist[1440, 860], 0.95)            # v4.3 keeps it

    def test_static_shimmer_is_damped_motion_is_not(self):
        rng = np.random.default_rng(0)
        prev = np.full((64, 64), 0.5, np.float32)
        cur = prev + rng.normal(0, 0.05, prev.shape).astype(np.float32)
        g = np.full((64, 64), 100, np.uint8)
        g_moving = g.copy(); g_moving[:, 32:] = 180
        out = r.stabilize_alpha(cur, prev, g_moving, g)
        self.assertLess(np.abs(out[:, :32] - prev[:, :32]).mean(), np.abs(cur[:, :32] - prev[:, :32]).mean() * 0.7)
        np.testing.assert_array_equal(out[:, 32:], cur[:, 32:])


class TestPopSchedule(unittest.TestCase):
    @staticmethod
    def _walk_in_depth(n=240, seed=1, amp=0.04, cycles=9, noise=0.015):
        """Cat walks toward camera (depth 0.40 -> 0.68) while licking / turning its head on the way."""
        rng = np.random.default_rng(seed)
        t = np.linspace(0, 1, n)
        z = 0.40 + 0.28 * np.clip(t / 0.75, 0, 1)
        z += amp * np.sin(t * 2 * np.pi * cycles) + rng.normal(0, noise, n)
        return z.astype(np.float32)

    def test_v43_pops_once_where_v42_flickers(self):
        """90 synthetic walk-ins: v4.2 flickers (>=3 crossings) in a large share, v4.3 never more than once."""
        old_bad, new_bad, total = 0, 0, 0
        for amp in (0.03, 0.04, 0.05):
            for cycles in (5, 9, 14):
                for seed in range(10):
                    z = self._walk_in_depth(seed=seed, amp=amp, cycles=cycles)
                    total += 1
                    if crossings(legacy_v42_pop(z, 0.55)) >= 3:
                        old_bad += 1
                    pop, _, info = r.build_pop_schedule(z, 24.0, 0.55, 0.5, True)
                    self.assertLessEqual(info["pop_transitions"], 1)
                    self.assertTrue(np.all(np.diff(pop) >= -1e-6))
                    if crossings(pop) > 1:
                        new_bad += 1
        self.assertGreaterEqual(old_bad, total // 4, "synthetic set should reproduce the v4.2 flicker")
        self.assertEqual(new_bad, 0)

    def test_ramp_is_eased_not_a_jump(self):
        target = np.r_[np.zeros(50), np.ones(50)].astype(np.int8)
        pop = r.target_to_eased_pop(target, 24.0, 0.33)
        self.assertLess(np.max(np.abs(np.diff(pop))), 0.25)
        self.assertEqual(pop[-1], 1.0)

    def test_timed_pop_t_from_config(self):
        z = np.full(240, 0.3, np.float32)                        # depth says "never pop"
        pop, _, info = r.build_pop_schedule(z, 24.0, None, 0.5, True, pop_t=5.6)
        self.assertEqual(info["pop_mode"], "timed_pop_t")
        self.assertEqual(float(pop[int(5.5 * 24)]), 0.0)
        self.assertEqual(float(pop[int(6.2 * 24)]), 1.0)
        self.assertEqual(info["pop_transitions"], 1)

    def test_genuine_retreat_is_allowed_after_hold(self):
        z = np.r_[np.full(30, 0.40), np.full(60, 0.70), np.full(80, 0.40)].astype(np.float32)
        target = r.schmitt_pop_target(z, 24.0, 0.55)
        self.assertEqual(int(target[0]), 0)
        self.assertEqual(int(target[60]), 1)
        self.assertEqual(int(target[-1]), 0)
        self.assertEqual(r.count_transitions(target), 2)


class TestSRAndQC(unittest.TestCase):
    def test_native_1080p_skips_super_resolution(self):
        self.assertFalse(r.needs_super_resolution(1080, 1920))
        self.assertTrue(r.needs_super_resolution(720, 1280))
        a, b = np.ones(4), np.zeros(4)
        np.testing.assert_allclose(r.blend_sr_with_bicubic(a, b, 0.7), 0.7)

    def test_qc_rejects_pop_flicker(self):
        good = {"format": {"duration": "10.00"},
                "streams": [{"codec_type": "video", "width": 1080, "height": 1920, "r_frame_rate": "24/1",
                             "avg_frame_rate": "24/1", "pix_fmt": "yuv420p"},
                            {"codec_type": "audio", "sample_rate": "48000", "channels": 2}]}
        ok = r.evaluate_qc_metrics(good, -1.2, 10.0, 24.0, pop_transitions=1)
        self.assertTrue(ok["passed"], ok["failures"])
        bad = r.evaluate_qc_metrics(good, -1.2, 10.0, 24.0, pop_transitions=5)
        self.assertFalse(bad["passed"])
        self.assertIn("pop_flicker", " ".join(bad["failures"]))

    def test_cover_windows_20s_and_border_overlap(self):
        wins = r.build_cover_windows(20.0, cover_t=16.5)
        self.assertGreaterEqual(wins[0][0], 13.0)
        self.assertGreaterEqual(wins[-1][1], 18.5)
        frame = np.full((H, W, 3), 140, np.uint8)
        win = r.make_photographic_window_frame()
        inside = np.zeros((H, W), np.float32); inside[500:1400, 200:880] = 1.0
        self.assertEqual(r.composite_depth_3d(frame, inside, None, "A", 0.5, win, obj_pop_weight=1.0)[1], 0.0)
        pop = np.zeros((H, W), np.float32); pop[250:1400, 200:880] = 1.0
        self.assertGreater(r.composite_depth_3d(frame, pop, None, "A", 0.5, win, obj_pop_weight=1.0)[1], 0.05)


class TestConfigAndNotebook(unittest.TestCase):
    def test_pop_t_and_sr_strength_from_config(self):
        with tempfile.TemporaryDirectory() as td:
            ep_dir = os.path.join(td, "3D-07-测试")
            os.makedirs(ep_dir)
            open(os.path.join(ep_dir, "3D-07-初版成片.mp4"), "wb").close()
            spec = r.resolve_episode_spec("3D-07", ep_dir)
            self.assertIsNone(spec["pop_t"])
            self.assertEqual(spec["sr_strength"], r.DEFAULT_SR_STRENGTH)
            with open(os.path.join(ep_dir, "planb_config.json"), "w", encoding="utf-8") as f:
                json.dump({"tech": "A", "pop_t": 5.6, "sr_strength": 0.5}, f)
            spec = r.resolve_episode_spec("3D-07", ep_dir)
            self.assertEqual(spec["pop_t"], 5.6)
            self.assertEqual(spec["sr_strength"], 0.5)

    def test_notebook_json_valid(self):
        with open(os.path.join(REPO_ROOT, "notebooks", "PlanB_Colab_Runner.ipynb"), "r", encoding="utf-8") as f:
            nb = json.load(f)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 4)
        for c in code:
            compile("".join(c["source"]), "nb", "exec")


if __name__ == "__main__":
    unittest.main(verbosity=2)
