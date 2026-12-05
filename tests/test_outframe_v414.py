"""
Unit tests for OutFrame-GG v4.14.0 (720p analysis canvas + layered 1080p delivery, subject-agnostic naming):
  1. Overlays drawn at REF 1080 and area-downsampled: same frame on the 720p and 1080p canvases.
  2. QC pixel metrics reported in REF units: the same scene scores the same on 720p and 1080p canvases.
  3. Guided matte upsampling beats bilinear on sharp fine edges; interior/background stay exact.
  4. 16-bit matte layers round-trip losslessly.
  5. End-to-end: a 720p source yields a 1080x1920 deliverable built from layers; no second analysis pass
     when auto-repair accepts nothing; manifest records the resolution model.
  6. Stage 1b refuses to fake super-resolution on a CPU-only machine (explicit sr_strength 0 required).
  7. Legacy profiles ("fur_detail") still load as "fine_detail".
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import outframe_render as r  # noqa: E402
from pipeline import config as p_cfg  # noqa: E402
from pipeline.overlays import VALID_TECHS, build_static_overlay, get_frame_border_mask  # noqa: E402
from pipeline.qc import analyze_frame_qc  # noqa: E402
from pipeline.upscale import guided_upsample_alpha, load_alpha16, save_alpha16  # noqa: E402

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None
REF = (r.REF_W, r.REF_H)
WORK = (r.WORK_W, r.WORK_H)


def _disc(w, h, cx_f=0.5, cy_f=0.72, r_f=0.30, soft=1.5, waves=0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    k = w / 1080.0
    d = np.hypot(yy - cy_f * h, xx - cx_f * w)
    ang = np.arctan2(yy - cy_f * h, xx - cx_f * w)
    rad = r_f * w * 1.778 * 0.5 + (12 * k * np.sin(ang * waves) if waves else 0.0)
    return np.clip((rad - d) / (soft * k) + 0.5, 0.0, 1.0).astype(np.float32)


class TestV414CanvasModel(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((r.TARGET_W, r.TARGET_H), WORK)
        self.assertEqual((r.DELIVERY_W, r.DELIVERY_H), (1080, 1920))
        self.assertAlmostEqual(r.GEOM_SCALE, 720 / 1080.0)

    def test_overlays_match_across_canvases(self):
        for tech in VALID_TECHS:
            lo = build_static_overlay(tech)
            hi = build_static_overlay(tech, size=REF)
            self.assertEqual(lo["Fa"].shape, (r.WORK_H, r.WORK_W))
            self.assertEqual(hi["Fa"].shape, (r.REF_H, r.REF_W))
            down = cv2.resize(hi["Fa"], WORK, interpolation=cv2.INTER_AREA)
            self.assertLess(float(np.abs(down - lo["Fa"]).mean()), 0.002, tech)
            m_lo, m_hi = get_frame_border_mask(tech), get_frame_border_mask(tech, size=REF)
            self.assertLess(abs(float(m_lo.mean()) - float(m_hi.mean())), 0.005, tech)

    def test_qc_pixel_metrics_are_canvas_independent(self):
        tech = "A"
        recs = {}
        for name, (w, h) in (("work", WORK), ("ref", REF)):
            a = _disc(w, h)
            bm = get_frame_border_mask(tech, size=(w, h))
            ov = build_static_overlay(tech, size=(w, h))
            img = np.full((h, w, 3), 120, np.uint8)
            out, _, eff, ov_px = r.composite_depth_3d(img, a, None, tech, 0.5, obj_pop_weight=1.0, overlay=ov,
                                                      border_mask=bm, return_overlap_px=True)
            ov_ref = ov_px / (w / 1080.0) ** 2
            recs[name] = analyze_frame_qc(3, 24.0, a, a, eff, bm, ov_ref, ov_ref, 1.0, raw_bgr=img, comp_bgr=out,
                                          open_window_mask=ov["Fa"] <= 1e-3)
        for key in ("fg_area_px", "border_active_px", "pop_overlap_px"):
            lo, hi = recs["work"][key], recs["ref"][key]
            self.assertGreater(hi, 0, key)
            self.assertLess(abs(lo - hi) / float(hi), 0.03, f"{key}: work={lo} ref={hi}")

    def test_cover_crop_is_proportional_on_both_canvases(self):
        ys = {}
        for name, (w, h) in (("work", WORK), ("ref", REF)):
            a = _disc(w, h, cy_f=0.70)
            comp = (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8)
            bm = get_frame_border_mask("A", size=(w, h))
            _, y, m = r.score_cover_crops(comp, a, a, bm, "A")
            ys[name] = y / float(h)
            self.assertIn("top_intact_factor", m)
        self.assertLess(abs(ys["work"] - ys["ref"]), 0.03)


class TestV414GuidedUpsample(unittest.TestCase):
    def test_beats_bilinear_on_sharp_fine_edges_and_keeps_solids_exact(self):
        w, h = REF
        gt = _disc(w, h, soft=1.2, waves=70)
        rng = np.random.default_rng(2)
        bg = cv2.GaussianBlur(rng.random((h, w, 3)).astype(np.float32), (0, 0), 5) * 90 + 40
        img = np.clip(np.array([90, 160, 220], np.float32) * gt[..., None] + bg * (1 - gt[..., None]), 0, 255).astype(np.uint8)
        lo = cv2.resize(gt, WORK, interpolation=cv2.INTER_AREA)
        band = cv2.dilate(((gt > 0.02) & (gt < 0.98)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        bil = cv2.resize(lo, REF, interpolation=cv2.INTER_LINEAR)
        gup = guided_upsample_alpha(lo, img)
        e_bil, e_g = float(np.abs(bil - gt)[band].mean()), float(np.abs(gup - gt)[band].mean())
        self.assertLess(e_g, e_bil * 0.6, f"guided={e_g:.4f} bilinear={e_bil:.4f}")
        solid = cv2.resize((lo >= 0.999).astype(np.uint8), REF, interpolation=cv2.INTER_NEAREST) > 0
        solid = cv2.erode(solid.astype(np.uint8), np.ones((21, 21), np.uint8)) > 0
        self.assertTrue(np.all(gup[solid] >= 0.999))
        empty = cv2.erode((cv2.resize(lo, REF, interpolation=cv2.INTER_NEAREST) <= 0.0).astype(np.uint8),
                          np.ones((21, 21), np.uint8)) > 0
        self.assertTrue(np.all(gup[empty] == 0.0))

    def test_alpha16_roundtrip(self):
        a = np.random.default_rng(3).random((64, 36)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "00000.png")
            save_alpha16(p, a)
            b = load_alpha16(p)
        self.assertLess(float(np.abs(a - b).max()), 1.0 / 65535.0 + 1e-7)


class TestV414ProfilesAndStage1b(unittest.TestCase):
    def test_legacy_fur_detail_profile_key_loads_as_fine_detail(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "legacy.json")
            with open(p, "w") as f:
                json.dump({"profile": "legacy", "dimension_weights": {"fur_detail": 0.33}}, f)
            prof = p_cfg.load_profile(p)
        self.assertAlmostEqual(prof["dimension_weights"]["fine_detail"], 0.33)
        self.assertNotIn("fur_detail", prof["dimension_weights"])

    def test_stage1b_refuses_silent_cpu_super_resolution(self):
        with tempfile.TemporaryDirectory() as td:
            spec = {"episode": "3D-90", "source_video": os.path.join(td, "x.mp4"), "sr_strength": 0.7,
                    "probe": {"width": 720, "height": 1280, "codec": "h264", "rotation": 0, "frames": 2}}
            job = {"cache_dir": td, "spec": spec, "cache_keys": {"stage1b": "k"}}
            with mock.patch.object(r, "_cuda_available_quiet", return_value=False):
                with self.assertRaises(RuntimeError) as cm:
                    r._exec_stage1b(job)
            self.assertIn("sr_strength", str(cm.exception))


@unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe required")
class TestV414EndToEndLayeredDelivery(unittest.TestCase):
    def test_720p_source_yields_1080p_layered_deliverable(self):
        saved = {k: getattr(r, k) for k in ("stage2_birefnet_first_mask", "stage3_temporal_matting",
                                            "stage4_video_depth_anything", "WORK_DIR")}
        td = tempfile.mkdtemp()
        try:
            r.WORK_DIR = os.path.join(td, "work")
            base = os.path.join(td, "base")
            ep_dir = os.path.join(base, "3D-91-层叠交付")
            os.makedirs(ep_dir)
            n, w, h = 24, r.WORK_W, r.WORK_H
            src = os.path.join(ep_dir, "3D-91-初版成片.mp4")
            alphas = []
            p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                                  "-r", "24", "-i", "-", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
                                  "-shortest", "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-c:a", "aac", src],
                                 stdin=subprocess.PIPE)
            for t in range(n):
                a = _disc(w, h, cy_f=0.64 + 0.12 * t / n, r_f=0.30 + 0.08 * t / n, soft=2.0, waves=40)
                alphas.append(a)
                bg = np.full((h, w, 3), (60, 140, 70), np.float32)
                fr = np.array([80, 150, 220], np.float32) * a[..., None] + bg * (1 - a[..., None])
                p.stdin.write(np.clip(fr, 0, 255).astype(np.uint8).tobytes())
            p.stdin.close()
            p.wait()
            with open(os.path.join(ep_dir, "outframe_config.json"), "w", encoding="utf-8") as f:
                json.dump({"tech": "A", "pop_t": 0.2, "sr_strength": 0.0}, f)

            def fake_mask(first_bgr, path):
                cv2.imwrite(path, (alphas[0] * 255).astype(np.uint8))
                return path, "stub"

            def fake_matting(video, mask_png, out_dir, n_frames, engine="matanyone2"):
                frames = np.stack([(a * 255 + 0.5).astype(np.uint8) for a in alphas[:n_frames]])
                return r.MatteCache(frames, "streaming_lossless"), {"engine": "stub", "mode": "stub"}

            r.stage2_birefnet_first_mask = fake_mask
            r.stage3_temporal_matting = fake_matting
            r.stage4_video_depth_anything = lambda v, d: np.ones((n, 96, 54), np.float32)
            specs, fails = r.preflight_episodes(base, ["3D-91"])
            self.assertEqual(fails, {})
            m = r.process_episode(specs[0], None, None, "matanyone2", True, isolated_stages=False,
                                  cache_root=os.path.join(td, "cache"), profile="standard", birefnet_verify=False,
                                  optical_flow=True, auto_repair=True, max_repair_rounds=2, allow_gpu_repair=False)
            self.assertTrue(m["qc"]["passed"], m["qc"]["failures"])
            self.assertEqual((m["qc"]["width"], m["qc"]["height"]) if "width" in m["qc"] else (1080, 1920), (1080, 1920))
            res = m["resolution"]
            self.assertEqual(res["analysis_canvas"], "720x1280")
            self.assertEqual(res["delivery"], "1080x1920")
            self.assertEqual(res["work_video"]["mode"], "reuse_source")
            self.assertEqual(res["base_plate"]["output_resolution"], "1080x1920")
            finals = r.deliverable_paths(ep_dir, "3D-91", specs[0]["expected_duration_sec"])
            probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                               "stream=width,height,color_space", "-of", "json", finals["mp4"]],
                                              capture_output=True, check=True).stdout)["streams"][0]
            self.assertEqual((probe["width"], probe["height"]), (1080, 1920))
            self.assertEqual(probe.get("color_space"), "bt709")
            self.assertEqual(cv2.imread(finals["cover"]).shape[:2], (r.COVER_H_DELIVERY, r.DELIVERY_W))
            tm = m["timings"]
            self.assertIn("delivery_1080_sec", tm)
            if not m["auto_repair"]["accepted_frames"]:
                self.assertEqual(tm["composite_sec"], tm["delivery_1080_sec"])   # no second analysis pass
        finally:
            for k, v in saved.items():
                setattr(r, k, v)
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
