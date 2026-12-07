"""
Unit tests for OutFrame-GG v4.15.0 (parametric frame engine, platform safe zone, adaptive frame tone):
  1. With safe_zone="none", native tone and no edge line, every preset renders as in v4.14 (golden fixture).
  2. Xiaohongshu safe zone: window / bar edges keep a pop band of frame visible outside the measured UI bands.
  3. Tone picker: dark subjects get light bars, bright subjects get a dark matte; near ties keep the native tone.
  4. Light bars / dark matte / light bezel colors, A edge line, and shadows on light bars only.
  5. Spec parsing: defaults, custom safe-zone dicts, invalid values rejected.
  6. UI band mask and subject edge luminance helpers.
  7. End-to-end: a dark subject with frame A picks light bars; the manifest records the layout and the
     "pop visible outside UI" reference metric.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import outframe_render as r  # noqa: E402
from pipeline import overlays as ov  # noqa: E402

_GOLDEN = os.path.join(_REPO_ROOT, "tests", "data", "overlay_golden_v414_720.npz")
_W, _H = 720, 1280


def _disc(w, h, cx_f=0.5, cy_f=0.6, r_f=0.28):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx_f * w) ** 2 + (yy - cy_f * h) ** 2) - r_f * w
    return np.clip(0.5 - d / 2.0, 0.0, 1.0).astype(np.float32)


class TestV415LegacyIdentity(unittest.TestCase):
    def test_every_preset_matches_v414_golden(self):
        g = np.load(_GOLDEN)
        for tech in ov.VALID_TECHS:
            for br in ([None, 0.15] if tech == "A" else [None]):
                key = f"{tech}_{br}_720"
                for layout in (None, ov.resolve_frame_layout(tech, bar_ratio=br, safe_zone="none")):
                    o = ov.build_static_overlay(tech, bar_ratio=br, size=(_W, _H), layout=layout)
                    fa = np.round(o["Fa"] * 255).astype(np.int16)
                    oo = np.clip(np.round(o["O"]), 0, 255).astype(np.int16)
                    bm = ov.get_frame_border_mask(tech, bar_ratio=br, size=(_W, _H), layout=layout)
                    self.assertLessEqual(int(np.abs(fa - g[key + "_Fa"]).max()), 1, key)
                    self.assertLessEqual(int(np.abs(oo - g[key + "_O"]).max()), 1, key)
                    gbm = np.unpackbits(g[key + "_bm"])[: _W * _H].reshape(_H, _W).astype(bool)
                    self.assertLessEqual(int(np.count_nonzero(bm != gbm)), 0, key)

    def test_tiers(self):
        self.assertEqual(ov.CORE_TECHS, ("A", "M1", "G1", "TP"))
        self.assertEqual(ov.OPTIONAL_TECHS, ("F1", "FL", "F2"))
        self.assertEqual(ov.SPECIAL_TECHS, ("B2",))
        self.assertEqual(set(ov.FRAME_PRESETS), set(ov.VALID_TECHS))


class TestV415SafeZone(unittest.TestCase):
    def test_bars_clear_ui_bands(self):
        lay = ov.resolve_frame_layout("A", safe_zone="xiaohongshu")
        sz = ov.PLATFORM_SAFE_ZONES["xiaohongshu"]
        self.assertEqual(lay["bar_top"], sz["top"] + ov.DEFAULT_POP_BAND_PX)
        self.assertEqual(lay["bar_bottom"], sz["bottom"] + ov.DEFAULT_POP_BAND_PX)
        self.assertGreaterEqual(ov.REF_H - lay["bar_top"] - lay["bar_bottom"], ov.MIN_WINDOW_H)

    def test_windows_clear_ui_bands_and_keep_min_height(self):
        sz = ov.PLATFORM_SAFE_ZONES["xiaohongshu"]
        band = ov.DEFAULT_POP_BAND_PX
        for tech in ("M1", "G1", "TP", "F1", "FL", "F2"):
            lay = ov.resolve_frame_layout(tech, safe_zone="xiaohongshu")
            x1, y1, x2, y2 = lay["window"]
            self.assertGreaterEqual(y1, sz["top"] + band, tech)
            self.assertLessEqual(y2, ov.REF_H - sz["bottom"] - band, tech)
            self.assertGreaterEqual(y2 - y1, ov.MIN_WINDOW_H, tech)
            self.assertEqual((x1, x2), (ov.FRAME_PRESETS[tech]["window"][0], ov.FRAME_PRESETS[tech]["window"][2]))

    def test_visible_frame_band_between_ui_and_window(self):
        sz = ov.PLATFORM_SAFE_ZONES["xiaohongshu"]
        for tech in ("A", "M1", "G1", "TP", "F2"):
            lay = ov.resolve_frame_layout(tech, safe_zone="xiaohongshu")
            bm = ov.get_frame_border_mask(tech, size=(ov.REF_W, ov.REF_H), layout=lay)
            col = bm[:, ov.REF_W // 2]
            top_band = col[sz["top"]:sz["top"] + 150]
            bot_band = col[ov.REF_H - sz["bottom"] - 150:ov.REF_H - sz["bottom"]]
            self.assertTrue(top_band.all(), tech)
            self.assertTrue(bot_band.all(), tech)

    def test_small_band_leaves_native_geometry(self):
        lay = ov.resolve_frame_layout("M1", safe_zone={"top": 10, "bottom": 10, "side": 0}, pop_band_px=10)
        self.assertEqual(lay["window"], ov.M1_WINDOW)
        self.assertEqual(lay["safe_zone"], "custom")

    def test_unknown_safe_zone_rejected(self):
        with self.assertRaises(ValueError):
            ov.resolve_frame_layout("A", safe_zone="tiktok-ish")


class TestV415Tone(unittest.TestCase):
    def test_pick_frame_tone(self):
        self.assertEqual(ov.pick_frame_tone(25, "dark"), "light")       # black cat on black bars -> light bars
        self.assertEqual(ov.pick_frame_tone(235, "light"), "dark")      # white subject on a white matte -> dark
        self.assertEqual(ov.pick_frame_tone(120, "dark"), "dark")       # mid-gray: keep native
        self.assertEqual(ov.pick_frame_tone(None, "light"), "light")

    def test_auto_tone_only_for_tone_families(self):
        self.assertEqual(ov.resolve_frame_layout("A", tone="auto", subject_luma=20)["tone"], "light")
        self.assertEqual(ov.resolve_frame_layout("M1", tone="auto", subject_luma=240)["tone"], "dark")
        self.assertEqual(ov.resolve_frame_layout("F1", tone="auto", subject_luma=20)["tone"], "light")
        self.assertIsNone(ov.resolve_frame_layout("G1", tone="auto", subject_luma=20)["tone"])
        self.assertEqual(ov.resolve_frame_layout("A", tone="native", subject_luma=20)["tone"], "dark")
        self.assertEqual(r._validated_tone("Native", "ep"), "native")

    def test_light_bars_and_edge_line(self):
        lay = ov.resolve_frame_layout("A", tone="light", edge_line=True)
        o = ov.build_static_overlay("A", size=(_W, _H), layout=lay)
        top = o["bar_top"]
        self.assertTrue(np.allclose(o["O"][5, 5], (226, 230, 234)))
        self.assertTrue(np.allclose(o["O"][top - 1, _W // 2], (150, 154, 158)))
        dark = ov.build_static_overlay("A", size=(_W, _H), layout=ov.resolve_frame_layout("A", edge_line=True))
        self.assertTrue(np.allclose(dark["O"][5, 5], 0))
        self.assertTrue(np.allclose(dark["O"][dark["bar_top"] - 1, _W // 2], (88, 88, 90)))

    def test_dark_matte_colors(self):
        o = ov.build_static_overlay("M1", size=(ov.REF_W, ov.REF_H), layout=ov.resolve_frame_layout("M1", tone="dark"))
        self.assertTrue(np.allclose(o["O"][5, 5], (40, 42, 44)))

    def test_shadow_only_on_light_bars(self):
        a = _disc(_W, _H, cy_f=0.2, r_f=0.2)
        O = np.zeros((_H, _W, 3), np.float32)
        same = ov.apply_dual_layer_shadow(O.copy(), a, "A", 1.0, tone="dark")
        self.assertTrue(np.array_equal(same, O))
        O_light = np.full((_H, _W, 3), 230, np.float32)
        shaded = ov.apply_dual_layer_shadow(O_light.copy(), a, "A", 1.0, tone="light")
        self.assertLess(float(shaded.min()), 229.0)


class TestV415SpecAndHelpers(unittest.TestCase):
    def test_spec_validators(self):
        self.assertEqual(r._validated_safe_zone(None, "ep"), "none")
        self.assertEqual(r._validated_safe_zone("XiaoHongShu", "ep"), "xiaohongshu")
        self.assertEqual(r._validated_safe_zone({"top": 1, "bottom": 2, "side": 3}, "ep"),
                         {"top": 1, "bottom": 2, "side": 3})
        with self.assertRaises(ValueError):
            r._validated_safe_zone({"top": 1}, "ep")
        with self.assertRaises(ValueError):
            r._validated_tone("sepia", "ep")
        spec = {"tech": "A", "bar_ratio": None, "safe_zone": "xiaohongshu", "pop_band_px": 180,
                "frame_tone": "auto", "edge_line": True}
        geo = r.frame_layout_for_spec(spec, geometry_only=True)
        self.assertFalse(geo["edge_line"])
        self.assertEqual(geo["tone"], "dark")
        full = r.frame_layout_for_spec(spec, subject_luma=15)
        self.assertEqual((full["tone"], full["edge_line"]), ("light", True))
        self.assertEqual((geo["bar_top"], geo["bar_bottom"]), (full["bar_top"], full["bar_bottom"]))

    def test_ui_band_mask(self):
        m = r.ui_band_mask("xiaohongshu", _W, _H)
        k = _W / float(r.REF_W)
        self.assertTrue(m[int(249 * k), _W // 2])
        self.assertFalse(m[int(260 * k), _W // 2])
        self.assertTrue(m[_H - 1 - int(320 * k), _W // 2])
        self.assertTrue(m[_H // 2, 5])
        self.assertFalse(m[_H // 2, _W // 2])
        self.assertFalse(r.ui_band_mask("none", _W, _H).any())

    def test_subject_edge_luma(self):
        td = tempfile.mkdtemp()
        try:
            n, w, h = 6, 180, 320
            path = os.path.join(td, "v.mp4")
            vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
            a = _disc(w, h)
            for _ in range(n):
                fr = np.full((h, w, 3), 200, np.float32) * (1 - a[..., None]) + 30 * a[..., None]
                vw.write(np.clip(fr, 0, 255).astype(np.uint8))
            vw.release()
            matte = r.MatteCache(np.stack([(a * 255).astype(np.uint8)] * n), "streaming_lossless")
            luma = r.estimate_subject_edge_luma(path, matte, n, samples=4, ring_px=6)
            self.assertIsNotNone(luma)
            self.assertLess(luma, 60)
        finally:
            shutil.rmtree(td, ignore_errors=True)


class TestV415EndToEndFrameLayout(unittest.TestCase):
    def test_dark_subject_gets_light_bars_and_safe_zone_metric(self):
        saved = {k: getattr(r, k) for k in ("stage2_birefnet_first_mask", "stage3_temporal_matting",
                                            "stage4_video_depth_anything", "WORK_DIR")}
        td = tempfile.mkdtemp()
        try:
            r.WORK_DIR = os.path.join(td, "work")
            base = os.path.join(td, "base")
            ep_dir = os.path.join(base, "3D-92-安全区")
            os.makedirs(ep_dir)
            n, w, h = 24, r.WORK_W, r.WORK_H
            src = os.path.join(ep_dir, "3D-92-初版成片.mp4")
            alphas = []
            p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                  "-r", "24", "-i", "-", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                                  "-shortest", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", src],
                                 stdin=subprocess.PIPE)
            for t in range(n):
                a = _disc(w, h, cy_f=0.42 - 0.1 * t / n, r_f=0.30 + 0.06 * t / n)
                alphas.append(a)
                bg = np.full((h, w, 3), (60, 140, 70), np.float32)
                fr = np.full(3, 28, np.float32) * a[..., None] + bg * (1 - a[..., None])
                p.stdin.write(np.clip(fr, 0, 255).astype(np.uint8).tobytes())
            p.stdin.close()
            p.wait()
            with open(os.path.join(ep_dir, "outframe_config.json"), "w", encoding="utf-8") as f:
                json.dump({"tech": "A", "pop_t": 0.2, "sr_strength": 0.0, "frame_tone": "auto"}, f)   # v4.28: series default is native

            def fake_mask(first_bgr, path):
                cv2.imwrite(path, (alphas[0] * 255).astype(np.uint8))
                return path, "stub"

            def fake_matting(video, mask_png, out_dir, n_frames, engine="matanyone2"):
                frames = np.stack([(a * 255 + 0.5).astype(np.uint8) for a in alphas[:n_frames]])
                return r.MatteCache(frames, "streaming_lossless"), {"engine": "stub", "mode": "stub"}

            r.stage2_birefnet_first_mask = fake_mask
            r.stage3_temporal_matting = fake_matting
            r.stage4_video_depth_anything = lambda v, d: np.ones((n, 96, 54), np.float32)
            specs, fails = r.preflight_episodes(base, ["3D-92"])
            self.assertEqual(fails, {})
            self.assertEqual(specs[0]["safe_zone"], "xiaohongshu")
            self.assertTrue(specs[0]["edge_line"])
            m = r.process_episode(specs[0], None, None, "matanyone2", True, isolated_stages=False,
                                  cache_root=os.path.join(td, "cache"), profile="standard", birefnet_verify=False,
                                  optical_flow=True, auto_repair=True, max_repair_rounds=1, allow_gpu_repair=False)
            frame = m["frame"]
            self.assertEqual(frame["tone"], "light")
            self.assertLess(frame["subject_luma"], 60)
            self.assertEqual(frame["safe_zone"], "xiaohongshu")
            self.assertEqual(frame["bar_top"], 250 + ov.DEFAULT_POP_BAND_PX)
            self.assertIn("pop_visible_outside_ui", m["qc"])
            self.assertIsNotNone(m["qc"]["pop_visible_outside_ui"])
            finals = r.deliverable_paths(ep_dir, "3D-92", specs[0]["expected_duration_sec"])
            cap = cv2.VideoCapture(finals["mp4"])
            ok, fr = cap.read()
            cap.release()
            self.assertTrue(ok)
            self.assertGreater(float(fr[10, r.DELIVERY_W // 2].mean()), 180.0)     # light bar at the top
        finally:
            for k, v in saved.items():
                setattr(r, k, v)
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
