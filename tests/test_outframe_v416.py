"""
Unit tests for OutFrame-GG v4.16.0 (SeedVR2 base plate, 1080p edge refinement, depth cues, approach trigger):
  1. SeedVR2: tier choice by VRAM, 4n+1 batches, CLI argv, low-frequency anchoring, fidelity, Stage 1b with a stub CLI.
  2. Edge refinement: trimap, tiled model fusion only inside the unknown band, temporal stabilization of corrections.
  3. Depth cues: clean plate, background-only parallax, light wrap, motion-matched matte, frame recoil.
  4. Compositor: every cue off -> bit-identical to v4.15; recoil reports its border mask.
  5. Approach trigger and new spec defaults.
  6. End-to-end: depth-weighted parallax + stub edge refiner + approach trigger recorded in the manifest.
No real footage or GPU is used (stubs only).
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
from pipeline import cues, edge_refine as er, overlays as ov, seedvr2 as sv  # noqa: E402

_W, _H = 720, 1280


def _disc(w, h, cx_f=0.5, cy_f=0.6, r_f=0.28, soft=1.0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx_f * w) ** 2 + (yy - cy_f * h) ** 2) - r_f * w
    return np.clip(0.5 - d / (2.0 * soft), 0.0, 1.0).astype(np.float32)


def _textured(h, w, seed=0):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 4) * 255
    return np.clip(base, 0, 255).astype(np.uint8)


class TestV416SeedVR2(unittest.TestCase):
    def test_tier_choice(self):
        self.assertEqual(sv.pick_seedvr2_tier(80), "7b_fp16")
        self.assertEqual(sv.pick_seedvr2_tier(23.6), "3b_fp16")     # L4
        self.assertEqual(sv.pick_seedvr2_tier(15.0, low_vram_approved=True), "3b_q8")   # approved T4
        with self.assertRaises(RuntimeError):
            sv.pick_seedvr2_tier(15.0)                                   # T4 model needs approval
        with self.assertRaises(RuntimeError):
            sv.pick_seedvr2_tier(80, "3b_q8")
        self.assertEqual(sv.pick_seedvr2_tier(15.0, "7b_fp16"), "7b_fp16")
        with self.assertRaises(RuntimeError):
            sv.pick_seedvr2_tier(8.0)
        with self.assertRaises(ValueError):
            sv.pick_seedvr2_tier(24, "13b")

    def test_batch_rule(self):
        for tier in sv.SEEDVR2_TIERS:
            for n in (1, 5, 24, 240):
                b = sv.seedvr2_batch_size(tier, n)
                self.assertEqual((b - 1) % 4, 0)
                self.assertLessEqual(b, n)
        self.assertEqual(sv.seedvr2_batch_size("3b_fp16", 240, override=33), 33)

    def test_cli_args(self):
        argv = sv.seedvr2_cli_args("cli.py", "in.mp4", "out", "3b_q8", 240, model_dir="m")
        for flag in ("--uniform_batch_size", "--vae_encode_tiled", "--vae_decode_tiled", "--swap_io_components"):
            self.assertIn(flag, argv)
        self.assertEqual(argv[argv.index("--resolution") + 1], "1080")
        self.assertEqual(argv[argv.index("--max_resolution") + 1], "1920")
        self.assertEqual(argv[argv.index("--color_correction") + 1], "lab")
        self.assertEqual(argv[argv.index("--dit_model") + 1], "seedvr2_ema_3b-Q8_0.gguf")
        self.assertNotIn("--blocks_to_swap", sv.seedvr2_cli_args("c", "i", "o", "7b_fp16", 240))

    def test_low_frequency_anchoring(self):
        ref = _textured(256, 256, 1).astype(np.float32)
        detail = (np.random.default_rng(2).random((256, 256, 3)).astype(np.float32) - 0.5) * 30
        sr = np.clip(ref * 1.15 + 12 + detail, 0, 255)                 # exposure drift + new detail
        out = sv.anchor_low_frequency(sr, ref, sigma=2.0)
        lp = lambda x: cv2.GaussianBlur(x, (0, 0), 6.0)
        self.assertLess(np.abs(lp(out) - lp(ref)).mean(), 1.0)          # structure/exposure from the source
        hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), 0.8)
        self.assertLess(np.abs(hp(out) - hp(sr)).mean(), 0.1 * np.abs(hp(sr)).mean())   # detail from SeedVR2

    def test_input_canvas_and_engine_planning(self):
        self.assertEqual(r.sr_input_canvas(720, 1280), (720, 1280))
        self.assertEqual(r.sr_input_canvas(1280, 720), (404, 720))
        base = {"fps": 24.0, "codec": "h264", "pix_fmt": "yuv420p", "rotation": 0}
        self.assertEqual(r.plan_base_plate({**base, "width": 720, "height": 1280}, 1.0), "seedvr2")
        self.assertEqual(r.plan_base_plate({**base, "width": 720, "height": 1280}, 1.0, engine="realesrgan"),
                         "realesrgan")
        with self.assertRaises(ValueError):
            r._validated_sr_engine("topaz", "ep")

    def test_stage1b_with_stub_cli(self):
        td = tempfile.mkdtemp()
        try:
            n, w, h = 9, 360, 640
            src = os.path.join(td, "src.mp4")
            vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
            frames = [_textured(h, w, s) for s in range(n)]
            for f in frames:
                vw.write(f)
            vw.release()
            probe = {"width": w, "height": h, "fps": 24.0, "frames": n}

            def stub_cli(argv, log_path):
                out_dir = argv[argv.index("--output") + 1]
                inp = argv[2]
                os.makedirs(os.path.join(out_dir, "src"), exist_ok=True)
                cap = cv2.VideoCapture(inp)
                k = 0
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    up = cv2.resize(fr, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                    up = np.clip(up * 1.1 + 15, 0, 255).astype(np.uint8)    # a diffusion-style colour drift
                    cv2.imwrite(os.path.join(out_dir, "src", f"src_{k:05d}.png"), up)
                    k += 1
                cap.release()

            out, fps, nf, first, info = r.stage1b_seedvr2_plate(
                src, os.path.join(td, "plate.mp4"), probe, 1.0, (1080, 1920), cli_runner=stub_cli, vram_gb=24)
            self.assertEqual(nf, n)
            self.assertEqual(info["mode"], "seedvr2")
            self.assertEqual(info["tier"], "3b_fp16")
            self.assertEqual(first.shape, (1920, 1080, 3))
            self.assertGreater(info["fidelity"]["mean_psnr_db"], 30.0)    # drift removed by anchoring
            cap = cv2.VideoCapture(out)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), n)
            cap.release()
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_stage1b_drops_cli_prepend_frames(self):
        # v4.17.1 regression (G01 on L40S: "SeedVR2 wrote 244 frames, expected 240"). The community CLI
        # only strips its --prepend_frames context in the multi-GPU path; single-GPU streaming writes
        # n + 4 PNGs, the first 4 being the prepended (reversed) context frames. The stage must drop
        # exactly those 4 from the front and keep the real frames in order.
        td = tempfile.mkdtemp()
        try:
            n, w, h = 9, 360, 640
            src = os.path.join(td, "src.mp4")
            vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
            frames = [_textured(h, w, s) for s in range(n)]
            for f in frames:
                vw.write(f)
            vw.release()
            probe = {"width": w, "height": h, "fps": 24.0, "frames": n}

            def stub_cli_with_prepend(argv, log_path):
                out_dir = argv[argv.index("--output") + 1]
                inp = argv[2]
                os.makedirs(os.path.join(out_dir, "src"), exist_ok=True)
                # 4 prepended context frames first (solid white markers, as the CLI would write them),
                # then the n real frames in order, 6-digit names like the real CLI.
                for k in range(sv.SEEDVR2_PREPEND_FRAMES):
                    cv2.imwrite(os.path.join(out_dir, "src", f"src_{k:06d}.png"),
                                np.full((h * 3, w * 3, 3), 255, np.uint8))
                cap = cv2.VideoCapture(inp)
                k = 0
                while True:
                    ok, fr = cap.read()
                    if not ok:
                        break
                    up = cv2.resize(fr, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                    up = np.clip(up * 1.1 + 15, 0, 255).astype(np.uint8)
                    cv2.imwrite(os.path.join(out_dir, "src", f"src_{sv.SEEDVR2_PREPEND_FRAMES + k:06d}.png"), up)
                    k += 1
                cap.release()

            out, fps, nf, first, info = r.stage1b_seedvr2_plate(
                src, os.path.join(td, "plate.mp4"), probe, 1.0, (1080, 1920),
                cli_runner=stub_cli_with_prepend, vram_gb=24)
            self.assertEqual(nf, n)
            self.assertEqual(info["mode"], "seedvr2")
            self.assertLess(float(first.mean()), 200.0)   # frame 0 is real, not a white prepend marker
            self.assertGreater(info["fidelity"]["mean_psnr_db"], 30.0)    # frames still in source order
            cap = cv2.VideoCapture(out)
            self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), n)
            cap.release()
        finally:
            shutil.rmtree(td, ignore_errors=True)

    def test_stage1b_still_rejects_other_frame_counts(self):
        # Only exactly n + PREPEND is tolerated; any other mismatch stays a hard error.
        td = tempfile.mkdtemp()
        try:
            n, w, h = 9, 360, 640
            src = os.path.join(td, "src.mp4")
            vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 24, (w, h))
            for s in range(n):
                vw.write(_textured(h, w, s))
            vw.release()
            probe = {"width": w, "height": h, "fps": 24.0, "frames": n}

            def stub_cli_wrong_count(argv, log_path):
                out_dir = argv[argv.index("--output") + 1]
                os.makedirs(os.path.join(out_dir, "src"), exist_ok=True)
                for k in range(n + 2):    # neither n nor n + PREPEND
                    cv2.imwrite(os.path.join(out_dir, "src", f"src_{k:06d}.png"),
                                np.zeros((h * 3, w * 3, 3), np.uint8))

            with self.assertRaises(RuntimeError):
                r.stage1b_seedvr2_plate(src, os.path.join(td, "plate.mp4"), probe, 1.0, (1080, 1920),
                                        cli_runner=stub_cli_wrong_count, vram_gb=24)
        finally:
            shutil.rmtree(td, ignore_errors=True)


class TestV416EdgeRefine(unittest.TestCase):
    def test_trimap(self):
        a = _disc(_W, _H, soft=3.0)
        tri = er.build_trimap(a, 8)
        self.assertTrue((tri[a > 0.999] != 0).all())
        self.assertTrue((tri[(a > 0.05) & (a < 0.95)] == 128).all())
        self.assertEqual(int(tri[0, 0]), 0)

    def test_refinement_moves_toward_model_inside_band_only(self):
        h, w = 1920, 1080
        gt = _disc(w, h, soft=0.6)                     # sharp truth
        up = cv2.GaussianBlur(gt, (0, 0), 4.0)         # soft upsampled matte
        img = _textured(h, w)
        calls = []

        def predict(rgb, tri):
            calls.append(tri.shape)
            return np.zeros(tri.shape, np.float32)     # replaced below via closure on coordinates

        # predictor that returns the truth for the tile it is given
        state = {}

        def predict_gt(rgb, tri):
            y0, x0 = state["pos"].pop(0)
            return gt[y0:y0 + tri.shape[0], x0:x0 + tri.shape[1]]

        tri = er.build_trimap(up, 10)
        th, tw = er.EDGE_TILE, er.EDGE_TILE
        state["pos"] = [(y0, x0) for y0 in er._tile_starts(h, th, er.EDGE_TILE_OVERLAP)
                        for x0 in er._tile_starts(w, tw, er.EDGE_TILE_OVERLAP)
                        if (tri[y0:y0 + th, x0:x0 + tw] == 128).any()]
        ref = er.EdgeRefiner(predict_gt, weight=1.0, temporal_weight=0.0)
        out = ref(img, up)
        band = tri == 128
        self.assertLess(np.abs(out - gt)[band].mean(), 0.25 * np.abs(up - gt)[band].mean())
        self.assertTrue(np.array_equal(out[tri == 0], up[tri == 0]))
        self.assertTrue(np.array_equal(out[tri == 255], up[tri == 255]))
        self.assertGreater(ref.stats["tiles"], 0)

    def test_temporal_stabilization_reduces_flicker(self):
        h, w = 480, 270                                 # one tile
        up = cv2.GaussianBlur(_disc(w, h, soft=0.6), (0, 0), 3.0)
        img = _textured(h, w)
        rng = np.random.default_rng(0)
        noisy = lambda rgb, tri: np.clip(cv2.GaussianBlur(up, (0, 0), 1.0) + rng.normal(0, 0.15, tri.shape)
                                         .astype(np.float32), 0, 1)[:tri.shape[0], :tri.shape[1]]
        outs = {}
        for tw_ in (0.0, 0.6):
            ref = er.EdgeRefiner(noisy, temporal_weight=tw_)
            seq = [ref(img, up) for _ in range(6)]
            outs[tw_] = np.mean([np.abs(seq[i] - seq[i - 1]).mean() for i in range(2, 6)])
        self.assertLess(outs[0.6], 0.7 * outs[0.0])


class TestV416Cues(unittest.TestCase):
    def setUp(self):
        self.a = _disc(_W, _H, cy_f=0.5)
        bg = np.zeros((_H, _W, 3), np.uint8)
        bg[:] = (40, 160, 60)
        bg[::40, :] = (240, 240, 240)                  # horizontal lines to see motion
        self.frame = np.where(self.a[..., None] > 0.5, np.uint8([30, 30, 220]), bg).astype(np.uint8)

    def test_clean_plate_has_no_subject_colour(self):
        clean = cues.fill_clean_plate(self.frame, self.a)
        inside = self.a > 0.99
        self.assertLess(float(clean[inside][:, 2].mean()), 120.0)        # red channel of the subject gone

    def test_parallax_moves_background_only(self):
        out = cues.parallax_background(self.frame, self.a, 1.0, (_W / 2, _H / 2))
        self.assertTrue(np.allclose(out[self.a >= 1.0], self.frame[self.a >= 1.0]))
        moved = np.abs(out - self.frame.astype(np.float32)).sum(axis=2)
        self.assertGreater(float(moved[:40].max()), 30.0)               # lines near the top shift
        same = cues.parallax_background(self.frame, self.a, 0.0, (_W / 2, _H / 2))
        self.assertTrue(np.array_equal(same, self.frame.astype(np.float32)))

    def test_depth_weighting(self):
        depth = np.tile(np.linspace(1.0, 0.0, 64, dtype=np.float32)[:, None], (1, 36))   # top near, bottom far
        s = cues.parallax_scale_field(_H, _W, 1.0, depth)
        self.assertLess(float(s[-5].mean()), float(s[5].mean()))       # far pixels recede more

    def test_light_wrap_edge_only(self):
        fg = np.full((_H, _W, 3), 50, np.float32)
        behind = np.full((_H, _W, 3), 250, np.float32)
        out = cues.light_wrap(fg, behind, self.a, 0.5, 10)
        self.assertTrue(np.allclose(out[_H // 2, _W // 2], 50, atol=0.5))   # interior untouched
        ring = (self.a > 0.3) & (self.a < 0.99)
        self.assertGreater(float(out[ring].mean()), 60.0)

    def test_motion_blur_alpha_direction(self):
        sq = np.zeros((200, 200), np.float32)
        sq[60:140, 60:140] = 1.0
        same = cues.motion_blur_alpha(sq, (0.0, 0.0))
        self.assertTrue(np.array_equal(same, sq))
        mb = cues.motion_blur_alpha(sq, (30.0, 0.0), shutter=0.5, intrinsic_px=0.0)
        self.assertGreater(float(mb[100, 52:68].std()), 0.1)            # left/right edges smeared
        self.assertTrue(np.allclose(mb[56:64, 100], sq[56:64, 100], atol=1e-3))   # top edge sharp

    def test_motion_track(self):
        cents = [(10.0 * i, 5.0) for i in range(10)] + [None]
        m = cues.motion_track_from_centroids(cents, smooth=1)
        self.assertAlmostEqual(float(m[5, 0]), 10.0, places=4)
        self.assertAlmostEqual(float(m[5, 1]), 0.0, places=4)

    def test_recoil_schedule_and_overlay(self):
        pop = np.r_[np.zeros(24), np.linspace(0, 1, 4), np.ones(40)].astype(np.float32)
        rs = cues.recoil_schedule(pop, 24.0)
        self.assertEqual(float(rs[:24].max()), 0.0)
        peak = int(np.argmax(rs))
        self.assertTrue(24 <= peak <= 32)
        self.assertLess(float(rs[-1]), 0.05)                             # settles back
        lay = ov.resolve_frame_layout("M1")
        o = ov.build_static_overlay("M1", size=(_W, _H), layout=lay)
        c = cues.frame_center(lay, _W, _H)
        o2 = cues.recoil_overlay(o, 0.97, c)
        x1, y1 = int(lay["window"][0] * _W / 1080) + 2, int(lay["window"][1] * _W / 1080) + 2
        self.assertLess(float(o["Fa"][y1, x1]), 0.5)
        self.assertGreater(float(o2["Fa"][y1, x1]), 0.5)                 # frame moved over the old window edge


class TestV416Compositor(unittest.TestCase):
    def test_all_cues_off_is_identical(self):
        frame = _textured(_H, _W)
        a = _disc(_W, _H, cy_f=0.8)
        for tech in ("A", "M1", "G1", "TP"):
            o = ov.build_static_overlay(tech, size=(_W, _H))
            ref = ov.composite_depth_3d(frame, a, None, tech, 0.5, obj_pop_weight=1.0, overlay=o,
                                        focus_pull=0.6, focus_weight=1.0)[0]
            off = ov.composite_depth_3d(frame, a, None, tech, 0.5, obj_pop_weight=1.0, overlay=o,
                                        focus_pull=0.6, focus_weight=1.0, parallax=0.0, light_wrap_strength=0.0,
                                        motion_px=None, recoil=0.0)[0]
            self.assertTrue(np.array_equal(ref, off), tech)

    def test_cues_on_change_output_and_report_mask(self):
        frame = _textured(_H, _W)
        a = _disc(_W, _H, cy_f=0.8)
        o = ov.build_static_overlay("A", size=(_W, _H), layout=ov.resolve_frame_layout("A", safe_zone="xiaohongshu"))
        info = {}
        base = ov.composite_depth_3d(frame, a, None, "A", 0.5, obj_pop_weight=1.0, overlay=o)[0]
        res = ov.composite_depth_3d(frame, a, None, "A", 0.5, obj_pop_weight=1.0, overlay=o,
                                    parallax=1.0, parallax_weight=1.0, light_wrap_strength=0.5,
                                    motion_px=(0.0, 40.0), recoil=1.0, info=info, return_background=True)
        self.assertFalse(np.array_equal(base, res[0]))
        self.assertLess(info["recoil_scale"], 1.0)
        self.assertGreater(int(info["border_mask"].sum()),
                           int(ov.get_frame_border_mask("A", size=(_W, _H), layout=o["layout"]).sum()))
        self.assertIsNotNone(res[-1])                                     # QC reference includes the parallax


    def test_light_wrap_leaves_no_seam_at_window_edge(self):
        frame = _textured(_H, _W)
        a = _disc(_W, _H, cy_f=0.8, r_f=0.3)
        o = ov.build_static_overlay("M1", size=(_W, _H))
        kw = dict(obj_pop_weight=1.0, overlay=o)
        plain = ov.composite_depth_3d(frame, a, None, "M1", 0.5, **kw)[0].astype(np.float32)
        wrap = ov.composite_depth_3d(frame, a, None, "M1", 0.5, light_wrap_strength=1.0, **kw)[0].astype(np.float32)
        interior = cv2.erode((a > 0.99).astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
        self.assertLess(float(np.abs(wrap - plain)[interior].max()), 1.0)


class TestV416ApproachAndSpec(unittest.TestCase):
    def test_approach_picks_the_surge_while_touching(self):
        fps, n = 24.0, 240
        z = np.r_[np.linspace(0.40, 0.55, 100), np.linspace(0.55, 0.60, 40), np.linspace(0.60, 0.85, 40),
                  np.full(60, 0.85)].astype(np.float32)
        overlap = np.r_[np.zeros(90), np.full(150, 6000)].astype(int)
        t = r.approach_target(overlap, r.smooth_depth_curve(z), fps, 0.5)
        start = int(np.argmax(t > 0)) + int(round(r.POP_RAMP_SEC * fps))
        self.assertGreaterEqual(start, 135)                                # waits for the surge (frames 140-180)
        bt = r.border_touch_target(overlap, r.smooth_depth_curve(z), fps, 0.5)
        self.assertLess(int(np.argmax(bt > 0)), int(np.argmax(t > 0)))
        self.assertIsNone(r.approach_target(np.zeros(n, int), z, fps, 0.5))

    def test_defaults(self):
        self.assertEqual(r.DEFAULT_POP_TRIGGER, "approach")
        self.assertEqual(r._validated_edge_refine(True, "ep"), "on")
        self.assertEqual(r._validated_edge_refine(None, "ep"), "auto")
        with self.assertRaises(ValueError):
            r._validated_edge_refine("max", "ep")


class TestV416ChannelPolicy(unittest.TestCase):
    """v4.16.3: Modal first, Colab second, Kaggle T4 only after the owner's approval (T4 switches models)."""

    def _plan(self, td, approved, colab=True, budget=0.80):  # v4.20: one episode ≈ $0.77
        import importlib.util
        spec = importlib.util.spec_from_file_location("sched416", os.path.join(_REPO_ROOT, "drivers", "scheduler.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in ("3D-08-a", "3D-09-a", "3D-10-a"):
            os.makedirs(os.path.join(td, name), exist_ok=True)
        return mod.build_dispatch_plan(["3D-08", "3D-09", "3D-10"], base_dir=td, colab_available=colab,
                                       colab_units_remaining=1.6, kaggle_slots_free=2,
                                       kaggle_weekly_hours_remaining=10.0, kaggle_t4_approved=approved,
                                       modal_available=True, modal_budget_usd=budget)

    def test_order_modal_then_colab_then_kaggle(self):
        with tempfile.TemporaryDirectory() as td:
            plan = self._plan(td, approved=True)
            got = {a["episode"]: a["channel"] for a in plan["assignments"]}
            self.assertEqual(got, {"3D-08": "modal", "3D-09": "colab", "3D-10": "kaggle"})
            k = [a for a in plan["assignments"] if a["channel"] == "kaggle"][0]
            self.assertTrue(k["approved_by_owner"])
            self.assertIn("3b_q8", k["model_switch"]["super_resolution"])
            self.assertIn("--allow-t4", k["run_flags"])

    def test_kaggle_t4_waits_for_approval(self):
        with tempfile.TemporaryDirectory() as td:
            plan = self._plan(td, approved=False, colab=False)
            self.assertEqual([a["channel"] for a in plan["assignments"]], ["modal"])
            waiting = {a["episode"] for a in plan["awaiting_approval"]}
            self.assertEqual(waiting, {"3D-09", "3D-10"})
            self.assertEqual(plan["awaiting_approval"][0]["reason"], "kaggle_t4_requires_owner_approval")
            self.assertNotIn("3D-09", plan["bgm_pending_episodes"])


class TestV416EndToEnd(unittest.TestCase):
    def test_cues_edge_refine_and_approach_in_manifest(self):
        saved = {k: getattr(r, k) for k in ("stage2_birefnet_first_mask", "stage3_temporal_matting",
                                            "stage4_video_depth_anything", "WORK_DIR", "EDGE_REFINE_PREDICTOR_FACTORY")}
        td = tempfile.mkdtemp()
        try:
            r.WORK_DIR = os.path.join(td, "work")
            base = os.path.join(td, "base")
            ep_dir = os.path.join(base, "3D-93-深度线索")
            os.makedirs(ep_dir)
            n, w, h = 24, r.WORK_W, r.WORK_H
            src = os.path.join(ep_dir, "3D-93-初版成片.mp4")
            alphas = []
            p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                  "-r", "24", "-i", "-", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                                  "-shortest", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", src],
                                 stdin=subprocess.PIPE)
            bgt = _textured(h, w, 7)
            for t in range(n):
                a = _disc(w, h, cy_f=0.50 + 0.14 * t / n, r_f=0.24 + 0.10 * t / n)
                alphas.append(a)
                fr = np.array([80, 150, 220], np.float32) * a[..., None] + bgt * (1 - a[..., None])
                p.stdin.write(np.clip(fr, 0, 255).astype(np.uint8).tobytes())
            p.stdin.close()
            p.wait()
            with open(os.path.join(ep_dir, "outframe_config.json"), "w", encoding="utf-8") as f:
                json.dump({"tech": "M1", "sr_strength": 0.0, "qc_min_pop_sec": 0.25}, f)

            def fake_mask(first_bgr, path):
                cv2.imwrite(path, (alphas[0] * 255).astype(np.uint8))
                return path, "stub"

            def fake_matting(video, mask_png, out_dir, n_frames, engine="matanyone2"):
                frames = np.stack([(a * 255 + 0.5).astype(np.uint8) for a in alphas[:n_frames]])
                return r.MatteCache(frames, "streaming_lossless"), {"engine": "stub", "mode": "stub"}

            def fake_depth(v, d):
                ramp = np.r_[np.linspace(0.3, 0.4, 10), np.linspace(0.4, 0.9, n - 10)].astype(np.float32)
                yy = np.linspace(1.0, 0.2, 96, dtype=np.float32)[:, None]
                return np.stack([np.tile(yy, (1, 54)) * 0.5 + ramp[i] * 0.5 for i in range(n)])

            r.stage2_birefnet_first_mask = fake_mask
            r.stage3_temporal_matting = fake_matting
            r.stage4_video_depth_anything = fake_depth
            r.EDGE_REFINE_PREDICTOR_FACTORY = lambda: (lambda rgb, tri: np.clip((tri.astype(np.float32) / 255.0), 0, 1))
            specs, fails = r.preflight_episodes(base, ["3D-93"])
            self.assertEqual(fails, {})
            self.assertEqual(specs[0]["pop_trigger"], "approach")
            m = r.process_episode(specs[0], None, None, "matanyone2", True, isolated_stages=False,
                                  cache_root=os.path.join(td, "cache"), profile="standard", birefnet_verify=False,
                                  optical_flow=True, auto_repair=True, max_repair_rounds=1, allow_gpu_repair=False)
            self.assertTrue(m["qc"]["passed"], m["qc"]["failures"])
            dc = m["depth_cues"]
            self.assertTrue(dc["parallax_depth_weighted"])
            self.assertFalse(dc["sound_effects"])
            self.assertGreater(dc["max_subject_speed_ref_px"], 0.0)
            self.assertTrue(m["edge_refine"]["active"])
            self.assertGreater(m["edge_refine"]["stats"]["frames"], 0)
            self.assertIn(m["pop"]["pop_mode"], ("approach", "median"))
            self.assertIn("approach", m["pop"]["candidates_start_sec"])
        finally:
            for k, v in saved.items():
                setattr(r, k, v)
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
