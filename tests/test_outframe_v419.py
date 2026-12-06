"""
v4.19.0: fixes from the v4.18.0 golden run (Modal L40S, 2026-12-06).
  - G02 frames 54-59: auto-repair repaired neighbouring frames with different recipes and the repaired frames
    skipped the border median, so the tail over the frame still blinked     -> post-repair border median,
                                                                               flicker guard on repair acceptance
  - the worst 1 s window could join frames across a gap                    -> contiguous runs only
  - the 12D audit never saw the delivered 1080p matte                      -> delivery QC
  - SeedVR2 "auto" picked 7b on some L40S hosts and 3b on others           -> 60 GB line, cache hit checks the tier
  - Hugging Face weights followed "main"                                   -> pinned SHAs
  - source clips that cannot give a good break-out reached the GPU         -> source preflight
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import cv2
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import golden_bench as gb  # noqa: E402
import outframe_render as r  # noqa: E402
from pipeline import config as cfg  # noqa: E402
from pipeline import qc  # noqa: E402
from pipeline import seedvr2 as sv  # noqa: E402
from pipeline import source_check as sc  # noqa: E402

H, W = 1280, 720


class TestRepairFlickerGuard(unittest.TestCase):
    def test_repair_that_shaves_the_tail_is_flagged(self):
        self.assertTrue(qc.repair_creates_pop_flicker(3300, 1300, 3100, 3500))     # G02 frame 55

    def test_frame_that_already_blinked_is_not_blamed(self):
        self.assertFalse(qc.repair_creates_pop_flicker(1200, 1100, 3100, 3500))

    def test_smooth_change_and_edges_pass(self):
        self.assertFalse(qc.repair_creates_pop_flicker(3300, 3000, 3100, 3500))
        self.assertFalse(qc.repair_creates_pop_flicker(3300, 100, None, 3500))
        self.assertTrue(qc.repair_creates_pop_flicker(3300, 9000, 3100, 3500))    # one-frame spike


class TestPostRepairMedian(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_overrides_pass_through_and_border_is_medianed(self):
        reg = np.ones((H, W), bool)
        reg[300:940] = False
        base = np.zeros((5, H, W), np.uint8)
        base[:, 500:930, 250:470] = 255
        base[:, 940:1100, 300:360] = 255                                  # tail over the frame in every frame
        cv2.imwrite(os.path.join(self.tmp, "00002.png"), np.where(
            np.arange(H)[:, None] >= 940, 0, base[2]).astype(np.uint8))  # repair shaved the tail on frame 2
        ov = r._OverlayMatteSource(r.MatteCache(base, "t"), self.tmp)
        wrapped = r.BorderTemporalMatteSource(ov, reg)
        self.assertTrue(wrapped.has_override(2))
        self.assertFalse(wrapped.has_override(1))
        self.assertEqual(float(ov.alpha(2)[1000, 330]), 0.0)
        self.assertGreater(float(wrapped.alpha(2)[1000, 330]), 0.99)
        self.assertGreater(float(wrapped.alpha(2)[700, 300]), 0.99)       # window untouched


class TestWorstWindowRuns(unittest.TestCase):
    def test_window_never_spans_a_gap(self):
        recs = []
        for i in list(range(0, 30)) + list(range(100, 130)):
            recs.append({"frame": i, "time_sec": i / 24.0, "pop_weight": 1.0, "score_12d": 9.5})
        for i in range(25, 30):
            recs[i]["score_12d"] = 5.0           # end of run 1
        for j in range(30, 35):
            recs[j]["score_12d"] = 5.0           # start of run 2
        ww = qc.worst_window_score(recs, window=24)
        self.assertTrue(ww["start_frame"] < 30 and ww["end_frame"] < 30 or ww["start_frame"] >= 100)
        self.assertGreater(ww["avg"], 8.0)        # 5 bad frames in one 24-frame window, not 10 joined across the gap


class TestDeliveryQc(unittest.TestCase):
    def test_stats_and_summary(self):
        reg = np.ones((1920, 1080), bool)
        reg[430:1410] = False
        stats = []
        for i in range(12):
            a = np.zeros((1920, 1080), np.float32)
            a[600:1400, 300:700] = 1.0
            if i != 6:
                a[1410:1500, 400:460] = 1.0      # paw over the frame, missing on frame 6 only
            stats.append(qc.delivery_frame_stats(i, 1.0, a, a, reg, 1.0))
        self.assertEqual(stats[0]["over_frame_px"], 90 * 60)
        prev = [{"frame": i, "pop_overlap_px": 0 if i == 6 else 5400} for i in range(12)]
        summ = qc.summarize_delivery_qc(stats, prev)
        self.assertEqual(summ["pop_flicker_frames"], [6])
        self.assertEqual(summ["frames_audited"], 12)
        self.assertEqual(summ["preview_vs_delivery_drift_p95"], 0.0)

    def test_gate_reads_delivery_flicker(self):
        recs = [{"frame": i, "grade": "S", "visible": True} for i in range(40)]
        fq = {"frames": recs, "grade_counts": {}, "active_pop_avg_score_12d": 9.6, "pop_flicker_frames": [],
              "worst_window": {"avg": 9.6}, "delivery_qc": {"pop_flicker_frames": [5, 9, 20]}}
        g = qc.evaluate_episode_quality_gate(fq)
        self.assertFalse(g["passed"])
        self.assertTrue(any(x.startswith("delivery_pop_flicker_frames") for x in g["reasons"]))


class TestLocks(unittest.TestCase):
    def test_seedvr2_same_model_on_every_l40s_host(self):
        self.assertEqual(sv.pick_seedvr2_tier(44.4), "3b_fp16")
        self.assertEqual(sv.pick_seedvr2_tier(47.4), "3b_fp16")
        self.assertEqual(sv.pick_seedvr2_tier(79.2), "7b_fp16")

    def test_cached_plate_from_another_tier_is_not_reused(self):
        tmp = tempfile.mkdtemp()
        try:
            vid = os.path.join(tmp, "b.mp4")
            open(vid, "wb").close()
            cached = {"base_video": vid, "base_info": {"tier": "7b_fp16"}}
            spec = {"episode": "3D-16", "sr_model": "auto"}
            orig_cuda, orig_vram = r._cuda_available_quiet, r._gpu_vram_gb
            try:
                r._cuda_available_quiet, r._gpu_vram_gb = (lambda: True), (lambda: 44.4)
                self.assertFalse(r.stage1b_cache_usable(cached, spec))
                cached["base_info"]["tier"] = "3b_fp16"
                self.assertTrue(r.stage1b_cache_usable(cached, spec))
                r._cuda_available_quiet = lambda: False                     # CPU patch run: reuse anything
                cached["base_info"]["tier"] = "7b_fp16"
                self.assertTrue(r.stage1b_cache_usable(cached, spec))
            finally:
                r._cuda_available_quiet, r._gpu_vram_gb = orig_cuda, orig_vram
            self.assertFalse(r.stage1b_cache_usable({"base_video": os.path.join(tmp, "missing.mp4")}, spec))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_weights_pinned_to_commits(self):
        lock = json.load(open(os.path.join(_REPO_ROOT, "models", "model_lock.json"), encoding="utf-8"))
        revs = [lock["matanyone2"]["weights_revision"], lock["matanyone1"]["weights_revision"],
                lock["birefnet"]["revision"], lock["sam2"]["revision"],
                lock["video_depth_anything"]["weights_revision"]]
        for rev in revs:
            self.assertNotEqual(rev, "main")
            self.assertEqual(len(rev), 40)
        self.assertEqual(len(lock["video_depth_anything"]["weights_sha256"]), 64)
        self.assertEqual(r.PINNED_DEPS["vda_sha256"], lock["video_depth_anything"]["weights_sha256"])
        self.assertEqual(cfg.load_model_lock()["matanyone2"]["weights_revision"],
                         "40c894a6f68d1f55c86ab0de838d89dc61587930")


def _clip(n=40, fps=4.0, open_over=False, occluder=False, big=False, break_at=5.0, shake=False):
    """Synthetic sampled clip: a body walking toward the lens; it reaches the lower frame edge at `break_at`."""
    bm = np.ones((H, W), bool)
    bm[290:940, 90:630] = False
    out = []
    for i in range(n):
        t = i / fps
        m = np.zeros((H, W), bool)
        grow = min(1.5, max(0.0, t / break_at))
        bottom = int(700 + 240 * grow)                      # reaches the lower frame edge (940) at break_at
        top = bottom - int(160 + 220 * grow)
        x0, x1 = 300 - int(60 * grow), 420 + int(60 * grow)
        if big and t > break_at:
            top, x0, x1 = 50, 20, 700
        if shake and t > break_at and i % 2:
            x0, x1 = x0 + 110, x1 + 110
        m[top:bottom, x0:x1] = True
        if open_over and t < 4.0:
            m[600:620, 30:x0] = True                         # a tail stretched over the left frame edge
        d = np.full((H, W), 1.0, np.float32)
        d[m] = 2.0
        if occluder:
            c = (x0 + x1) // 2
            d[top:bottom, c - 25:c + 25] = 4.0                # a stem nearer the lens across the subject
            m[top:bottom, c - 25:c + 25] = False
            d[1000:1280, :] = 3.0                             # and the floor in front of it, which is not an occluder
        out.append({"t": t, "mask": m, "depth": d, "luma": np.full((H, W), 120.0, np.float32)})
    return out, bm


class TestSourcePreflight(unittest.TestCase):
    def _lvl(self, rep, name):
        return next(c["level"] for c in rep["checks"] if c["check"] == name)

    def test_good_clip_passes(self):
        s, bm = _clip()
        rep = sc.evaluate_source(s, bm, 4.0)
        self.assertEqual(rep["verdict"], "PASS", rep["checks"])
        self.assertEqual(rep["score"], 10.0)

    def test_tail_over_the_frame_at_the_start_fails(self):
        s, bm = _clip(open_over=True)
        rep = sc.evaluate_source(s, bm, 4.0)
        self.assertEqual(self._lvl(rep, "opening_inside_window"), "fail")
        self.assertEqual(rep["verdict"], "FAIL")

    def test_late_touch_in_the_opening_only_warns(self):
        s, bm = _clip()
        for smp in s:
            if 2.5 <= smp["t"] < 4.0:
                smp["mask"] = smp["mask"].copy()
                smp["mask"][600:620, 60:300] = True     # tail over the side of the frame from 2.5 s (G02)
        rep = sc.evaluate_source(s, bm, 4.0)
        self.assertEqual(self._lvl(rep, "opening_inside_window"), "warn")

    def test_leaves_in_front_fail(self):
        s, bm = _clip(occluder=True)
        rep = sc.evaluate_source(s, bm, 4.0)
        self.assertEqual(self._lvl(rep, "foreground_occlusion"), "fail")

    def test_walking_into_the_lens_fails(self):
        s, bm = _clip(big=True)
        self.assertEqual(self._lvl(sc.evaluate_source(s, bm, 4.0), "frame_visible"), "fail")

    def test_break_timing(self):
        s, bm = _clip(break_at=1.5)
        self.assertEqual(self._lvl(sc.evaluate_source(s, bm, 4.0), "break_out_time"), "fail")
        s, bm = _clip(break_at=7.5)
        self.assertEqual(self._lvl(sc.evaluate_source(s, bm, 4.0), "break_out_time"), "warn")

    def test_fast_shake_after_break_warns(self):
        s, bm = _clip(shake=True, n=80, fps=8.0)
        self.assertEqual(self._lvl(sc.evaluate_source(s, bm, 8.0), "motion_after_break"), "warn")

    def test_occlusion_ratio(self):
        m = np.zeros((100, 100), bool)
        m[20:80, 20:80] = True
        d = np.ones((100, 100), np.float32)
        d[m] = 2.0
        self.assertEqual(sc.occlusion_ratio(m, d), 0.0)
        m2 = m.copy()
        m2[20:80, 40:60] = False                 # a stem across the middle
        d2 = d.copy()
        d2[20:80, 40:60] = 5.0
        self.assertGreater(sc.occlusion_ratio(m2, d2), 0.2)
        d3 = d.copy()
        d3[85:100, :] = 5.0                       # floor in front of the feet: nearer, but not covering the subject
        self.assertEqual(sc.occlusion_ratio(m, d3), 0.0)


class TestGoldenG02Window(unittest.TestCase):
    def test_measured_trigger_is_inside(self):
        m = gb.load_manifest()
        s = next(x for x in m["samples"] if x["id"] == "G02")
        self.assertEqual(s["expected_pop_window_sec"], [2.5, 6.5])
        res = {"id": "G02", "tier": "core", "status": "rendered", "total_frames": 240, "ghost_frames_after": 0,
               "pop_transitions": 1, "pop_start_sec": 2.042, "pop_trigger_sec": 3.042, "pop_guard_moved": True,
               "avg_score_12d": 9.8, "active_pop_avg_score_12d": 9.8, "visible_suspect_frames": 4,
               "worst_window_avg": 9.2, "pop_flicker_frames": 0}
        v, fails, _ = gb.evaluate_sample(res, s, m)
        self.assertEqual(v, "pass", fails)


if __name__ == "__main__":
    unittest.main()
