"""
v4.16.4: contact-safe pop timing. The subject may only switch between behind / in front of the frame while it does
not cover the frame, so a paw never jumps through the frame or shows half-transparent ("ghost paw").
"""
import os
import sys
import unittest

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import outframe_render as r  # noqa: E402

FPS = 24.0


def _scene(contact_start=40, depth_cross=60, n=120, contact_end=None):
    """Paw reaches the frame at `contact_start`; the depth curve crosses the frame only at `depth_cross`."""
    ov = np.zeros(n, dtype=np.int64)
    ov[contact_start:contact_end] = np.linspace(400, 9000, len(ov[contact_start:contact_end])).astype(np.int64)
    z = np.r_[np.full(depth_cross, 0.30), np.full(n - depth_cross, 0.80)].astype(np.float32)
    return ov, z


class TestV4164ContactSafePop(unittest.TestCase):
    def test_late_depth_trigger_reproduces_and_fixes_ghost_paw(self):
        ov, z = _scene()
        late = np.r_[np.zeros(60), np.ones(60)].astype(np.int8)          # what a late median trigger produces
        raw = r.target_to_eased_pop(late, FPS)
        self.assertGreater(len(r.ghost_frames(raw, ov)), 0)               # the v4.12 artifact
        self.assertTrue((raw[40:58] == 0).all())                          # paw drawn behind the frame first
        fixed_t, rep = r.contact_safe_pop_target(late, ov, FPS)
        fixed = r.target_to_eased_pop(fixed_t, FPS)
        self.assertEqual(r.ghost_frames(fixed, ov), [])
        self.assertTrue((fixed[40:] >= 0.999).all())                       # in front from the first touch
        self.assertEqual(rep["moved_on"][0]["to"], 40 - r._ramp_frames(FPS, r.POP_RAMP_SEC))

    def test_build_pop_schedule_guards_every_trigger(self):
        ov, z = _scene()
        for kw in ({"trigger": "median"}, {"trigger": "approach"}, {"pop_t": 2.6}):
            pop, _, info = r.build_pop_schedule(z, FPS, None, 0.5, True, overlap_px=ov, **kw)
            self.assertEqual(r.ghost_frames(pop, ov), [], kw)
            self.assertTrue((pop[40:] >= 0.999).all(), kw)
            self.assertEqual(info["contact_guard"]["ghost_frames_after"], 0)

    def test_contact_from_first_frame_is_in_front_without_fade(self):
        ov, z = _scene(contact_start=0)
        pop, _, info = r.build_pop_schedule(z, FPS, None, 0.5, True, overlap_px=ov, pop_t=0.0)
        self.assertTrue((pop >= 0.999).all())
        self.assertEqual(r.ghost_frames(pop, ov), [])

    def test_retreat_waits_until_subject_has_left_the_frame(self):
        ov, _ = _scene(contact_start=40, contact_end=90)
        t = np.r_[np.zeros(35), np.ones(45), np.zeros(40)].astype(np.int8)  # off at 80 while still touching
        fixed_t, rep = r.contact_safe_pop_target(t, ov, FPS)
        self.assertTrue((fixed_t[40:90] == 1).all())
        self.assertTrue(rep["held_off"])
        pop = r.target_to_eased_pop(fixed_t, FPS)
        self.assertEqual(r.ghost_frames(pop, ov), [])

    def test_no_contact_leaves_timing_unchanged(self):
        t = np.r_[np.zeros(50), np.ones(70)].astype(np.int8)
        fixed_t, rep = r.contact_safe_pop_target(t, np.zeros(120, np.int64), FPS)
        self.assertTrue(np.array_equal(fixed_t, t))
        self.assertEqual((rep["moved_on"], rep["held_off"]), ([], []))


if __name__ == "__main__":
    unittest.main(verbosity=2)
