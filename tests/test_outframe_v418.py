"""
v4.18.0: fixes from the first golden-bench run (v4.17.1, Modal L40S, 2026-12-06).
  - S01: a leg seen under the frame while the body is hidden behind leaves floated on the canvas for 1.5 s, and the
    contact guard pulled the pop start from 6.1 s to 3.75 s because of it.        -> anchored out-of-frame gate
  - G03 frame 171: a grey half-transparent sheet beside a fast head shake.        -> out-of-frame haze fade
  - G02 frames 54-61: the tail over the frame blinked on / off / on / off.        -> border temporal median
  - QC counted invisible (pre-pop) frames and whiskers as suspects, averaged a 1.5 s break-down away, and only saw
    pop dips after >= 3000 px.                                                   -> visible suspects, worst 1 s window,
                                                                                    pop flicker, refined floating blobs
"""
import os
import sys
import unittest

import cv2
import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import golden_bench as gb  # noqa: E402
import outframe_render as r  # noqa: E402
from pipeline import overlays as ov  # noqa: E402
from pipeline import qc  # noqa: E402

FPS = 24.0
H, W = 1280, 720                     # analysis canvas
K = W / 1080.0


def _bars_region(top=300, bottom=940):
    """Frame area of a 'bars' layout: everything above `top` and below `bottom` (canvas rows)."""
    reg = np.ones((H, W), dtype=bool)
    reg[top:bottom, :] = False
    return reg


def _body_and_leg(gap):
    """Opaque body inside the window (rows 500-930) and a leg under the frame starting `gap` rows below the body."""
    a = np.zeros((H, W), np.float32)
    a[500:930, 250:470] = 1.0
    a[930 + gap:1100 + gap, 300:360] = 1.0
    return a


class TestAnchoredOutframeGate(unittest.TestCase):
    def test_leg_joined_to_body_is_kept(self):
        a = _body_and_leg(gap=0)
        keep = ov.anchored_outframe_keep(a, _bars_region(), K)
        self.assertTrue(keep[1000, 330])

    def test_leg_cut_off_from_body_is_dropped(self):
        a = _body_and_leg(gap=120)                        # body hidden behind leaves between them
        keep = ov.anchored_outframe_keep(a, _bars_region(), K)
        self.assertFalse(keep[1100, 330])
        self.assertTrue(keep[700, 300])                   # window pixels are never touched

    def test_whisker_close_to_face_is_kept(self):
        a = _body_and_leg(gap=0)
        a[950:952, 470:560] = 0.6                         # thin strand, a few px from the body, over the frame
        a[945:950, 470:475] = 0.0
        keep = ov.anchored_outframe_keep(a, _bars_region(), K)
        self.assertTrue(keep[951, 540])

    def test_nothing_in_window_drops_everything_over_frame(self):
        a = np.zeros((H, W), np.float32)
        a[1000:1100, 300:400] = 1.0
        keep = ov.anchored_outframe_keep(a, _bars_region(), K)
        self.assertFalse(keep[1050, 350])


class TestOutframeHaze(unittest.TestCase):
    def test_far_haze_fades_and_fur_fringe_stays(self):
        a = _body_and_leg(gap=0)
        a[930:960, 250:470] = 0.4                         # fur fringe right under the body
        a[1150:1250, 550:700] = 0.4                       # grey sheet far from any core
        w = ov.outframe_haze_weight(a, _bars_region(), K)
        self.assertEqual(float(w[945, 360]), 1.0)
        self.assertEqual(float(w[1200, 650]), 0.0)
        self.assertEqual(float(w[1000, 330]), 1.0)        # opaque leg is not haze

    def test_no_core_means_no_haze_rule(self):
        a = np.full((H, W), 0.4, np.float32)
        w = ov.outframe_haze_weight(a, _bars_region(), K)
        self.assertTrue((w == 1.0).all())


class TestCompositeGate(unittest.TestCase):
    def setUp(self):
        self.frame = np.full((H, W, 3), 120, np.uint8)

    def test_default_off_is_bit_identical(self):
        a = _body_and_leg(gap=120)
        base = ov.composite_depth_3d(self.frame, a, None, "A", 0.5, obj_pop_weight=1.0)
        same = ov.composite_depth_3d(self.frame, a, None, "A", 0.5, obj_pop_weight=1.0,
                                     outframe_anchor=False, outframe_haze=False)
        self.assertTrue(np.array_equal(base[0], same[0]))

    def test_floating_leg_removed_when_on(self):
        lay = ov.resolve_frame_layout("A")
        overlay = ov.build_static_overlay("A", layout=lay)
        region = overlay["Fa"] > 1e-3
        a = np.zeros((H, W), np.float32)
        rows = np.where(~region[:, W // 2])[0]
        top, bot = int(rows.min()), int(rows.max())
        a[top + 40:bot - 5, 250:470] = 1.0                 # body in the window
        a[bot + 60:bot + 200, 300:360] = 1.0               # leg below the frame, not joined
        info = {}
        _, _, eff = ov.composite_depth_3d(self.frame, a, None, "A", 0.5, obj_pop_weight=1.0, overlay=overlay,
                                          outframe_anchor=True, outframe_haze=True, info=info)
        self.assertEqual(float(eff[bot + 120, 330]), 0.0)
        self.assertGreater(info["outframe_gate"]["removed_px"], 0)
        _, _, eff_old = ov.composite_depth_3d(self.frame, a, None, "A", 0.5, obj_pop_weight=1.0, overlay=overlay)
        self.assertGreater(float(eff_old[bot + 120, 330]), 0.5)


class TestAnchoredOverlapAndPop(unittest.TestCase):
    def _matte(self, frames):
        return r.MatteCache(np.stack([(f * 255).astype(np.uint8) for f in frames]), "test")

    def test_detached_leg_no_longer_counts_as_contact(self):
        reg = _bars_region()
        m = self._matte([_body_and_leg(gap=120), _body_and_leg(gap=0)])
        old = r.subject_border_overlap(m, reg)
        new = r.subject_border_overlap(m, reg, anchored=True)
        self.assertGreater(old[0], 0)
        self.assertEqual(new[0], 0)
        self.assertGreater(new[1], 0)

    def test_s01_like_pop_is_not_pulled_forward_by_a_floating_leg(self):
        n = 200
        ov_old = np.zeros(n, np.int64)
        ov_old[90:] = 15000                                # legs under the frame from 3.75 s (body hidden)
        ov_new = ov_old.copy()
        ov_new[90:111] = 0                                 # anchored: not joined to anything until frame 111
        z = np.r_[np.full(140, 0.25), np.full(n - 140, 0.6)].astype(np.float32)
        _, _, i_old = r.build_pop_schedule(z, FPS, None, 0.35, True, trigger="approach", overlap_px=ov_old)
        _, _, i_new = r.build_pop_schedule(z, FPS, None, 0.35, True, trigger="approach", overlap_px=ov_new)
        self.assertLess(i_old["pop_start_sec"], 3.8)
        self.assertGreaterEqual(i_new["pop_start_sec"], 4.5)
        self.assertEqual(i_new["contact_guard"]["ghost_frames_after"], 0)


class TestBorderTemporalMedian(unittest.TestCase):
    def test_one_frame_dropout_over_frame_is_filled_window_untouched(self):
        reg = _bars_region()
        frames = [_body_and_leg(gap=0) for _ in range(5)]
        frames[2] = frames[2].copy()
        frames[2][940:1100, 300:360] = 0.0                 # tail vanishes for one frame (G02 frame 55)
        frames[2][600:610, 260:270] = 0.0                  # a hole inside the window stays as it is
        src = r.BorderTemporalMatteSource(r.MatteCache(np.stack([(f * 255).astype(np.uint8) for f in frames]), "t"),
                                          reg)
        a2 = src.alpha(2)
        self.assertGreater(a2[1000, 330], 0.99)
        self.assertEqual(a2[605, 265], 0.0)
        self.assertEqual(len(src), 5)
        self.assertTrue(src.info["border_temporal_median"])

    def test_one_frame_spike_over_frame_is_removed(self):
        reg = _bars_region()
        frames = [_body_and_leg(gap=0) for _ in range(3)]
        frames[1] = frames[1].copy()
        frames[1][1200:1240, 600:640] = 1.0
        src = r.BorderTemporalMatteSource(r.MatteCache(np.stack([(f * 255).astype(np.uint8) for f in frames]), "t"),
                                          reg)
        self.assertEqual(src.alpha(1)[1220, 620], 0.0)
        self.assertGreater(src.alpha(0)[1000, 330], 0.99)  # edge frames use their one neighbour


class TestQcV418(unittest.TestCase):
    def test_whisker_and_attached_pad_are_not_floating_blobs(self):
        reg = _bars_region()
        alpha = _body_and_leg(gap=0)
        eff = alpha.copy()
        eff[1150:1152, 300:380] = 0.6                      # whisker-like strand, detached
        eff[1103:1110, 300:312] = 0.9                      # toe pad right under the leg
        eff[1200:1210, 600:610] = 0.9                      # compact blob far from everything (~225 REF px)
        border_fg = (reg & (eff > 0.3)).astype(np.uint8)
        new, legacy = qc.measure_floating_blobs(border_fg, eff, alpha, reg, K)
        self.assertGreater(legacy, new)
        self.assertGreater(new, 0)
        eff[1200:1210, 600:610] = 0.0
        border_fg = (reg & (eff > 0.3)).astype(np.uint8)
        self.assertEqual(qc.measure_floating_blobs(border_fg, eff, alpha, reg, K)[0], 0)

    def _recs(self, n=60, pop_from=20):
        recs = []
        for i in range(n):
            recs.append({"frame": i, "time_sec": round(i / FPS, 3), "pop_weight": 1.0 if i >= pop_from else 0.0,
                         "pop_overlap_px": 4000 if i >= pop_from else 0, "score_12d": 9.6, "grade": "S",
                         "visible": i >= pop_from})
        return recs

    def test_pop_flicker_dip_and_spike(self):
        recs = self._recs()
        recs[30]["pop_overlap_px"] = 100                   # dip
        recs[40]["pop_overlap_px"] = 20000                 # spike
        fl = qc.detect_pop_flicker(recs)
        self.assertEqual(fl[30]["kind"], "dip")
        self.assertEqual(fl[40]["kind"], "spike")
        self.assertEqual(len(fl), 2)

    def test_g02_small_tail_dip_is_seen(self):
        recs = self._recs(80)
        for i, px in zip(range(53, 61), (300, 1000, 0, 900, 1300, 1500, 40, 1100)):
            recs[i]["pop_overlap_px"] = px
        fl = qc.detect_pop_flicker(recs)
        self.assertIn(55, fl)
        self.assertIn(59, fl)

    def test_worst_window_catches_a_short_breakdown(self):
        recs = self._recs(240, pop_from=0)
        for i in range(94, 130):
            recs[i]["score_12d"] = 4.5
        ww = qc.worst_window_score(recs, window=24)
        self.assertLess(ww["avg"], 5.0)
        self.assertTrue(94 <= ww["start_frame"] <= 106)
        self.assertGreater(float(np.mean([x["score_12d"] for x in recs])), 8.5)   # the mean hides it

    def test_gate_counts_only_visible_d_frames_and_checks_worst_window(self):
        recs = self._recs(60, pop_from=20)
        for i in range(5, 9):
            recs[i]["grade"] = "D"                         # bad matte before the pop: nobody sees it
        fq = {"frames": recs, "grade_counts": {"D": 4}, "active_pop_avg_score_12d": 9.6,
              "worst_window": {"avg": 9.6, "start_frame": 20, "end_frame": 43}, "pop_flicker_frames": []}
        g = qc.evaluate_episode_quality_gate(fq)
        self.assertTrue(g["passed"], g["reasons"])
        self.assertEqual(g["metrics"]["residual_d_frames_incl_invisible"], 4)
        fq["worst_window"] = {"avg": 6.0, "start_frame": 30, "end_frame": 53}
        g = qc.evaluate_episode_quality_gate(fq)
        self.assertFalse(g["passed"])
        self.assertTrue(any(x.startswith("worst_1s_window") for x in g["reasons"]))


class TestGoldenBenchV418(unittest.TestCase):
    def setUp(self):
        self.m = gb.load_manifest()
        self.s = next(x for x in self.m["samples"] if x["id"] == "G02")

    def _res(self, **kw):
        res = {"id": "G02", "episode": "3D-16", "tier": "core", "status": "rendered", "total_frames": 240,
               "ghost_frames_after": 0, "pop_transitions": 1, "pop_start_sec": 6.0, "avg_score_12d": 9.7,
               "active_pop_avg_score_12d": 9.7, "remaining_suspect_frames": 18, "visible_suspect_frames": 5,
               "worst_window_avg": 9.2, "pop_flicker_frames": 0}
        res.update(kw)
        return res

    def test_visible_suspects_decide_not_the_raw_count(self):
        v, fails, _ = gb.evaluate_sample(self._res(), self.s, self.m)
        self.assertEqual(v, "pass", fails)
        v, fails, _ = gb.evaluate_sample(self._res(visible_suspect_frames=13), self.s, self.m)
        self.assertEqual(v, "rerun")            # v4.20.0: within the noise margin -> render once more
        self.assertTrue(any(f.startswith("visible_suspects") for f in fails))
        v, fails, _ = gb.evaluate_sample(self._res(visible_suspect_frames=16), self.s, self.m)
        self.assertEqual(v, "fail")

    def test_old_results_without_visible_count_use_remaining(self):
        v, fails, _ = gb.evaluate_sample(self._res(visible_suspect_frames=None), self.s, self.m)
        self.assertTrue(any(f.startswith("remaining_suspects") for f in fails))

    def test_guard_moved_pop_is_judged_on_trigger(self):
        v, fails, warns = gb.evaluate_sample(
            self._res(pop_start_sec=2.167, pop_trigger_sec=6.0, pop_guard_moved=True), self.s, self.m)
        self.assertEqual(v, "pass", fails)
        self.assertTrue(any(w.startswith("pop_moved_by_contact_guard") for w in warns))
        v, fails, warns = gb.evaluate_sample(
            self._res(pop_start_sec=0.0, pop_trigger_sec=5.9, pop_guard_moved=True), self.s, self.m)
        self.assertTrue(any(w.startswith("no_build_up") for w in warns))

    def test_worst_window_and_flicker_fail(self):
        v, fails, _ = gb.evaluate_sample(self._res(worst_window_avg=6.5, pop_flicker_frames=4), self.s, self.m)
        self.assertEqual(v, "fail")
        self.assertTrue(any(f.startswith("worst_1s_window") for f in fails))
        self.assertTrue(any(f.startswith("pop_flicker_frames") for f in fails))


if __name__ == "__main__":
    unittest.main()
