"""v4.20.0: every 3D rule value lives in pipeline/rules_3d.py."""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_rules_single_source():
    import pipeline.rules_3d as R
    import pipeline.source_check as S

    assert S.BREAK_WINDOW_SEC is R.BREAK_WINDOW_SEC
    assert S.PENALTY is R.PENALTY
    assert R.TIMECODES[1] == (2.8, 6.5)
    assert R.CENTRAL_ZONE == (0.20, 0.80, 0.30, 0.65)
    src = open(S.__file__, encoding="utf-8").read().splitlines()
    assert not [ln for ln in src if re.match(r"^[A-Z_]+ = [0-9({]", ln)]


def test_term_lists_are_regex():
    import pipeline.rules_3d as R

    for name in ("CLOSEST_REQUIRED", "CLOSEST_BANNED", "ENDING_BANNED", "FRAME_BANNED", "CAMERA_BANNED",
                 "LIGHT_RISK", "FOREGROUND_RISK", "NEGATORS"):
        re.compile(getattr(R, name))
    assert re.search(R.CLOSEST_BANNED, "in crisp macro close-up")
    assert re.search(R.ENDING_BANNED, "it shakes its head")
