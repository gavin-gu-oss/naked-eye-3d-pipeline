"""
Unit tests for OutFrame-GG v4.13.0 (effect, quality & finished-video stability):
  1. Final MP4 encode: BT.709 matrix + explicit colour tags (pre-v4.13 untagged BT.601 shifted colours on phones).
  2. FlowAlphaStabilizer: object-motion flow smoothing of the fur edge band (less boiling, no lag on real shape
     changes, interior/background bit-identical, scene cuts untouched).
  3. stabilize_sr_detail: Real-ESRGAN detail shimmer reduced on static pixels, moving pixels untouched.
  4. Focus pull: background softened/dimmed during pop, subject interior bit-identical, no fur-colour halo,
     smooth schedule; QC fidelity/sharpness measured against the intended background.
  5. Stage 1 cache key changes for sr_temporal only when Real-ESRGAN actually runs.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import cv2

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import outframe_render as r  # noqa: E402
from pipeline.delivery import final_video_encode_args  # noqa: E402
from pipeline.overlays import (  # noqa: E402
    build_static_overlay,
    composite_depth_3d,
    focus_pull_background,
    focus_pull_schedule,
    get_frame_border_mask,
)
from pipeline.qc import analyze_frame_qc  # noqa: E402
from pipeline.temporal import FlowAlphaStabilizer, stabilize_sr_detail  # noqa: E402

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def _textured(h, w, sigma, seed, lo, hi):
    t = cv2.GaussianBlur(np.random.default_rng(seed).random((h, w, 3)).astype(np.float32), (0, 0), sigma)
    return (t - t.min()) / (t.max() - t.min()) * (hi - lo) + lo


class _Scene:
    """Small synthetic clip: a textured, wavy-edged 'cat' walking toward the camera over a textured background."""
    H, W, N = 960, 540, 12

    def __init__(self):
        self.bg = _textured(self.H + 100, self.W + 100, 3, 1, 40, 220)
        self.fur = _textured(self.H, self.W, 1.5, 2, 110, 230)
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        self.yy, self.xx = yy, xx

    def frame(self, t):
        cy = 450 + 250 * t / self.N
        cx = 270 + 30 * np.sin(t / 5)
        rad = 130 + 160 * t / self.N
        d = np.sqrt((self.yy - cy) ** 2 + ((self.xx - cx) * 1.1) ** 2)
        ang = np.arctan2(self.yy - cy, self.xx - cx)
        gt = np.clip((rad + 7 * np.sin(ang * 23) - d) / 5.0 + 0.5, 0, 1).astype(np.float32)
        sc = rad / 130.0
        m = np.float32([[sc, 0, cx - sc * 270], [0, sc, cy - sc * 450]])
        f = cv2.warpAffine(self.fur, m, (self.W, self.H), borderMode=cv2.BORDER_REFLECT)
        b = self.bg[50 - t:50 - t + self.H, 50:50 + self.W]
        img = f * gt[..., None] + b * (1 - gt[..., None])
        return np.clip(img, 0, 255).astype(np.uint8), gt

    @staticmethod
    def noisy(gt, seed, amp=0.07):
        n = cv2.GaussianBlur(np.random.default_rng(seed).standard_normal(gt.shape).astype(np.float32), (0, 0), 1.5)
        n = n / (n.std() + 1e-6) * amp
        band = cv2.GaussianBlur(((gt > 0.02) & (gt < 0.98)).astype(np.float32), (0, 0), 2)
        return np.clip(gt + n * np.clip(band * 2, 0, 1), 0, 1).astype(np.float32)


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe required")
class TestV413FinalEncodeColour(unittest.TestCase):
    def test_bt709_matrix_and_tags_preserve_colour_on_709_players(self):
        tmp = tempfile.mkdtemp()
        try:
            out = os.path.join(tmp, "o.mp4")
            raw = np.full((r.TARGET_H, r.TARGET_W, 3), (80, 192, 48), np.uint8)   # BGR green
            cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{r.TARGET_W}x{r.TARGET_H}", "-r", "24", "-i", "-"]
            cmd += final_video_encode_args(crf=10, preset="ultrafast") + [out]
            subprocess.run(cmd, input=raw.tobytes() * 2, check=True)
            dec = subprocess.run(["ffmpeg", "-v", "error", "-i", out, "-vf",
                                  "scale=in_color_matrix=bt709:in_range=tv,format=bgr24",
                                  "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
            px = np.frombuffer(dec, np.uint8).reshape(r.TARGET_H, r.TARGET_W, 3)[960, 540].astype(int)
            self.assertLessEqual(int(np.abs(px - np.array([80, 192, 48])).max()), 4, px)
            meta = json.loads(subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=color_space,color_primaries,color_transfer",
                 "-of", "json", out], capture_output=True, check=True).stdout)["streams"][0]
            self.assertEqual(meta.get("color_space"), "bt709")
            self.assertEqual(meta.get("color_primaries"), "bt709")
            self.assertEqual(meta.get("color_transfer"), "bt709")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class _SceneFull(_Scene):
    """Production resolution (1080x1920): the stabilizer's flow scale and band width are tuned for it."""
    H, W, N = 1920, 1080, 12

    def frame(self, t):
        cy = 900 + 500 * t / self.N
        cx = 540 + 60 * np.sin(t / 5)
        rad = 260 + 320 * t / self.N
        d = np.sqrt((self.yy - cy) ** 2 + ((self.xx - cx) * 1.1) ** 2)
        ang = np.arctan2(self.yy - cy, self.xx - cx)
        gt = np.clip((rad + 14 * np.sin(ang * 23) - d) / 10.0 + 0.5, 0, 1).astype(np.float32)
        sc = rad / 260.0
        m = np.float32([[sc, 0, cx - sc * 540], [0, sc, cy - sc * 900]])
        f = cv2.warpAffine(self.fur, m, (self.W, self.H), borderMode=cv2.BORDER_REFLECT)
        b = self.bg[50 - t:50 - t + self.H, 50:50 + self.W]
        img = f * gt[..., None] + b * (1 - gt[..., None])
        return np.clip(img, 0, 255).astype(np.uint8), gt


class TestV413FlowAlphaStabilizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc = _SceneFull()
        cls.frames = [cls.sc.frame(t) for t in range(cls.sc.N)]
        cls.raw = [cls.sc.noisy(g, 100 + t) for t, (_, g) in enumerate(cls.frames)]

    def _flicker(self, seq):
        vals = []
        for t in range(1, len(seq)):
            g, gp = self.frames[t][1], self.frames[t - 1][1]
            b = (g > 0.02) & (g < 0.98) & (gp > 0.02) & (gp < 0.98)
            vals.append(np.abs((seq[t] - g) - (seq[t - 1] - gp))[b].mean())
        return float(np.mean(vals))

    def test_reduces_edge_boiling_on_moving_subject(self):
        st = FlowAlphaStabilizer()
        out, prev, prev_img = [], None, None
        for (img, _), a in zip(self.frames, self.raw):
            a2, _ = st(prev_img, img, prev, a)
            out.append(a2)
            prev, prev_img = a2, img
        raw_f, stab_f = self._flicker(self.raw), self._flicker(out)
        self.assertLess(stab_f, raw_f * 0.97, f"raw={raw_f:.4f} stab={stab_f:.4f}")
        self.assertGreater(st.summary()["applied"], 0)

    def test_pixels_far_from_any_edge_are_bit_identical(self):
        st = FlowAlphaStabilizer()
        (i0, _), (i1, _) = self.frames[4], self.frames[5]
        a0, a1 = self.raw[4], self.raw[5]
        out, info = st(i0, i1, a0, a1)
        self.assertTrue(info["applied"])
        edges = ((a0 > 0.0) & (a0 < 1.0)) | ((a1 > 0.0) & (a1 < 1.0))
        near = cv2.dilate(edges.astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
        self.assertTrue(np.array_equal(out[~near], a1[~near]))
        self.assertGreater(int((~near).sum()), 100000)

    def test_real_shape_change_is_not_smeared(self):
        st = FlowAlphaStabilizer()
        (i0, _), (i1, _) = self.frames[4], self.frames[5]
        a0, a1 = self.raw[4].copy(), self.raw[5].copy()
        a1[1500:1600, 80:180] = 1.0                      # a paw enters this frame
        out, _ = st(i0, i1, a0, a1)
        self.assertGreater(float(out[1500:1600, 80:180].mean()), 0.97)

    def test_scene_cut_passthrough(self):
        st = FlowAlphaStabilizer()
        img, g = self.frames[3]
        other = np.full_like(img, 250)
        out, info = st(other, img, g, self.raw[3])
        self.assertFalse(info["applied"])
        self.assertTrue(np.array_equal(out, self.raw[3]))

    def test_first_frame_and_disabled(self):
        img, g = self.frames[0]
        out, info = FlowAlphaStabilizer()(None, img, None, g)
        self.assertFalse(info["applied"])
        out, info = FlowAlphaStabilizer(weight=0.0)(img, img, g, g)
        self.assertFalse(info["applied"])


class TestV413SrDetailStabilization(unittest.TestCase):
    def test_static_shimmer_reduced_and_moving_untouched(self):
        rng = np.random.default_rng(0)
        base0 = np.full((120, 120, 3), 120, np.float32)
        base0[:, 60:] = 40
        outs, pd, pb = [], None, None
        for t in range(16):
            b = base0.copy()
            b[:, 60:] += t * 8                          # right half changes fast -> "moving"
            sr = b + rng.normal(0, 6, b.shape).astype(np.float32)
            o, pd, pb = stabilize_sr_detail(sr, b, pd, pb)
            outs.append((o, sr, b))

        def ff(idx):
            return float(np.mean([np.abs((outs[t][idx] - outs[t][2]) - (outs[t - 1][idx] - outs[t - 1][2]))[:, :50].mean()
                                  for t in range(4, 16)]))
        self.assertLess(ff(0), ff(1) * 0.6)
        moving_dev = max(float(np.abs(o[:, 70:] - sr[:, 70:]).max()) for o, sr, _ in outs[1:])
        self.assertEqual(moving_dev, 0.0)

    def test_first_frame_is_identity(self):
        sr = np.random.default_rng(1).random((8, 8, 3)).astype(np.float32) * 255
        base = sr * 0.9
        o, d, b = stabilize_sr_detail(sr, base, None, None)
        self.assertTrue(np.allclose(o, sr))


class TestV413FocusPull(unittest.TestCase):
    def setUp(self):
        h, w = r.REF_H, r.REF_W
        self.bg = _textured(h, w, 1.0, 7, 30, 220).astype(np.uint8)
        self.bg[..., 2] = 20                           # background has almost no red
        yy, xx = np.mgrid[0:h, 0:w]
        self.alpha = np.clip((380 - np.hypot(yy - 1350, xx - 540)) / 4.0 + 0.5, 0, 1).astype(np.float32)
        self.img = self.bg.copy()
        red = np.zeros_like(self.img)
        red[..., 2] = 230
        a3 = self.alpha[..., None]
        self.img = (red * a3 + self.img * (1 - a3)).astype(np.uint8)

    def test_amount_zero_is_identity(self):
        out = focus_pull_background(self.img, self.alpha, 0.0)
        self.assertTrue(np.array_equal(out, self.img.astype(np.float32)))

    def test_background_soft_subject_intact_no_halo(self):
        out = focus_pull_background(self.img, self.alpha, 1.0)
        inner = self.alpha >= 1.0
        self.assertEqual(float(np.abs(out[inner] - self.img[inner]).max()), 0.0)
        lap_raw = cv2.Laplacian(cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY), cv2.CV_32F)[:800].var()
        lap_fp = cv2.Laplacian(cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY),
                               cv2.CV_32F)[:800].var()
        self.assertLess(lap_fp, lap_raw * 0.6)
        ring = (self.alpha == 0) & (cv2.dilate((self.alpha > 0).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
        self.assertLess(float(out[ring][:, 2].mean()), 40.0)   # red fur did not bleed into the background

    def test_pipeline_composite_keeps_subject_and_returns_reference(self):
        ov = build_static_overlay("M1", size=(r.REF_W, r.REF_H))
        res = composite_depth_3d(self.img, self.alpha, None, "M1", 0.5, obj_pop_weight=1.0, overlay=ov,
                                 focus_pull=0.6, return_overlap_px=True, return_background=True)
        self.assertEqual(len(res), 5)
        out, _, _, _, ref = res
        self.assertIsNotNone(ref)
        base = composite_depth_3d(self.img, self.alpha, None, "M1", 0.5, obj_pop_weight=1.0, overlay=ov)[0]
        inner = self.alpha >= 0.999
        self.assertEqual(int(np.abs(out[inner].astype(int) - base[inner].astype(int)).max()), 0)
        off = composite_depth_3d(self.img, self.alpha, None, "M1", 0.5, obj_pop_weight=0.0, overlay=ov,
                                 focus_pull=0.6, return_background=True)
        self.assertIsNone(off[3])

    def test_schedule_is_smooth_and_anticipates(self):
        pop = np.zeros(48, np.float32)
        pop[20:] = 1.0
        s = focus_pull_schedule(pop, 24.0, ramp_sec=0.4)
        self.assertEqual(len(s), 48)
        self.assertLess(float(np.abs(np.diff(s)).max()), 0.35)
        self.assertGreater(float(s[19]), 0.05)
        self.assertAlmostEqual(float(s[-1]), 1.0, places=4)
        self.assertAlmostEqual(float(s[0]), 0.0, places=4)

    def test_qc_scores_focus_pull_against_intended_background(self):
        tech = "A"
        ov = build_static_overlay(tech, size=(r.REF_W, r.REF_H))
        border = get_frame_border_mask(tech, size=(r.REF_W, r.REF_H))
        win = ov["Fa"] <= 1e-3
        out_fp, _, eff_fp, ov_fp, ref = composite_depth_3d(
            self.img, self.alpha, None, tech, 0.5, obj_pop_weight=1.0, overlay=ov, focus_pull=1.0,
            return_overlap_px=True, return_background=True)
        out_0, _, eff_0, ov_0 = composite_depth_3d(
            self.img, self.alpha, None, tech, 0.5, obj_pop_weight=1.0, overlay=ov, return_overlap_px=True)
        rec_fp = analyze_frame_qc(5, 24.0, self.alpha, self.alpha, eff_fp, border, ov_fp, ov_fp, 1.0,
                                  raw_bgr=self.img, comp_bgr=out_fp, open_window_mask=win, focus_ref_bgr=ref)
        rec_0 = analyze_frame_qc(5, 24.0, self.alpha, self.alpha, eff_0, border, ov_0, ov_0, 1.0,
                                 raw_bgr=self.img, comp_bgr=out_0, open_window_mask=win)
        self.assertLess(rec_fp["open_window_mae"], 0.5)
        self.assertTrue(rec_fp["focus_pull_active"])
        self.assertLess(abs(rec_fp["sharpness_var"] - rec_0["sharpness_var"]), rec_0["sharpness_var"] * 0.05 + 1)


class TestV413RenameCompat(unittest.TestCase):
    """OutFrame-GG rename: new names are primary, legacy Plan B files keep working, migration never overwrites."""

    def test_config_prefers_new_name_and_falls_back_to_legacy(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(r.find_episode_config(td), (None, None))
            with open(os.path.join(td, "planb_config.json"), "w") as f:
                json.dump({"tech": "M1"}, f)
            p, name = r.find_episode_config(td)
            self.assertEqual(name, "planb_config.json")
            with open(os.path.join(td, "outframe_config.json"), "w") as f:
                json.dump({"tech": "A"}, f)
            p, name = r.find_episode_config(td)
            self.assertEqual(name, "outframe_config.json")

    def test_legacy_batch_state_is_read(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "_planb_batch_state.json"), "w") as f:
                json.dump({"episodes": {"3D-07": {"status": "passed"}}}, f)
            self.assertIn("3D-07", r.load_batch_state(td)["episodes"])
            r.save_batch_state(td, {"episodes": {"3D-08": {}}})
            self.assertTrue(os.path.isfile(os.path.join(td, r.LOGS_SUBDIR, "_outframe_batch_state.json")))
            self.assertIn("3D-08", r.load_batch_state(td)["episodes"])

    def test_migration_script_dry_run_apply_and_no_overwrite(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "outframe_migrate", os.path.join(_REPO_ROOT, "drivers", "migrate_legacy_names.py"))
        mig = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mig)
        with tempfile.TemporaryDirectory() as td:
            a, b = os.path.join(td, "3D-01"), os.path.join(td, "3D-02")
            os.makedirs(a)
            os.makedirs(b)
            for d in (a, b):
                with open(os.path.join(d, "planb_config.json"), "w") as f:
                    f.write("{}")
            with open(os.path.join(b, "outframe_config.json"), "w") as f:
                f.write('{"keep": 1}')
            mig.main(["--base-dir", td])                                   # dry run changes nothing
            self.assertTrue(os.path.isfile(os.path.join(a, "planb_config.json")))
            mig.main(["--base-dir", td, "--apply"])
            self.assertTrue(os.path.isfile(os.path.join(a, "outframe_config.json")))
            self.assertFalse(os.path.isfile(os.path.join(a, "planb_config.json")))
            with open(os.path.join(b, "outframe_config.json")) as f:
                self.assertEqual(json.load(f), {"keep": 1})                # never overwritten
            self.assertTrue(os.path.isfile(os.path.join(b, "planb_config.json")))

    def test_modal_names(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("outframe_modal_names", os.path.join(_REPO_ROOT, "pipeline", "modal_app.py"))
        src = open(os.path.join(_REPO_ROOT, "pipeline", "modal_app.py"), encoding="utf-8").read()
        self.assertIn('APP_NAME = "outframe-gg"', src)
        for v in ("outframe-sources", "outframe-outputs", "outframe-bgm"):
            self.assertIn(v, src)
        self.assertNotIn("planb", src.lower())


class TestV413SpecAndCacheKeys(unittest.TestCase):
    def _spec(self, w, h, sr_temporal):
        return {"source_sha256": "x", "sr_strength": 0.7, "sr_temporal": sr_temporal,
                "probe": {"width": w, "height": h, "codec": "h264", "rotation": 0}}

    def test_sr_temporal_changes_base_plate_key_only_when_sr_runs(self):
        k = lambda w, h, t, st="stage1b": r.stage_cache_keys(self._spec(w, h, t), "matanyone2")[st]  # noqa: E731
        self.assertNotEqual(k(720, 1280, True), k(720, 1280, False))      # 720p source -> Real-ESRGAN base plate
        self.assertEqual(k(1080, 1920, True), k(1080, 1920, False))       # native 1080p source -> reused
        self.assertEqual(k(720, 1280, True, "stage1"), k(720, 1280, False, "stage1"))   # matting never re-runs
        self.assertEqual(k(720, 1280, True, "stage2"), k(720, 1280, False, "stage2"))

    def test_version(self):
        self.assertEqual(r.PIPELINE_VERSION, "4.14.0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
