"""v4.27.0: the 吸猫 ending (7.6–10.0 s) may fill the whole screen; the frame only has to read before 7.6 s."""
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline import source_check as sc  # noqa: E402
from pipeline.prompt_check import check_prompt  # noqa: E402
from pipeline.rules_3d import ENDING_START_SEC  # noqa: E402
from pipeline.gemini_import import parse_reply  # noqa: E402

H, W = 1280, 720


def _clip(full_screen_from):
    """A body walking toward the lens (break-out at 5 s) whose face fills the screen from `full_screen_from`."""
    bm = np.ones((H, W), bool)
    bm[290:940, 90:630] = False
    out = []
    for i in range(40):
        t = i / 4.0
        m = np.zeros((H, W), bool)
        grow = min(1.5, max(0.0, t / 5.0))
        bottom = int(700 + 240 * grow)
        top = bottom - int(160 + 220 * grow)
        x0, x1 = 300 - int(60 * grow), 420 + int(60 * grow)
        if t >= full_screen_from:
            top, bottom, x0, x1 = 0, H, 0, W                  # the face covers the whole picture
        m[top:bottom, x0:x1] = True
        d = np.full((H, W), 1.0, np.float32)
        d[m] = 2.0
        out.append({"t": t, "mask": m, "depth": d, "luma": np.full((H, W), 120.0, np.float32)})
    return out, bm


def _check(rep, name):
    return next(c for c in rep["checks"] if c["check"] == name)


def test_ending_start_is_the_fourth_timecode():
    assert ENDING_START_SEC == 7.6


def test_full_screen_ending_after_7_6_s_passes():
    s, bm = _clip(full_screen_from=7.75)
    c = _check(sc.evaluate_source(s, bm, 4.0), "frame_visible")
    assert c["level"] == "ok", c
    assert "before 7.6 s" in c["detail"]


def test_covering_the_frame_before_7_6_s_still_fails():
    s, bm = _clip(full_screen_from=5.5)
    c = _check(sc.evaluate_source(s, bm, 4.0), "frame_visible")
    assert c["level"] == "fail"
    assert "only the 吸猫 ending may fill the screen" in c["detail"]


def _brief_example():
    with open(os.path.join(ROOT, "docs", "gemini-裸眼3D生产任务书.md"), encoding="utf-8") as f:
        doc = f.read()
    block = re.search(r"```\n(=== 3D-04.*?=== END ===)\n```", doc, re.S).group(1)
    return parse_reply(block)[0]["prompt"]


def test_brief_example_asks_for_a_full_screen_ending_and_passes():
    p = _brief_example()
    assert "fills the whole screen" in p
    rep = check_prompt(p, "3D-04")
    assert rep["verdict"] == "PASS" and _check(rep, "closest")["level"] == "pass"


def test_fills_the_frame_is_fine_in_the_ending_but_not_before():
    p = _brief_example()
    ending = p.replace("until its face fills the whole screen edge to edge", "until its face fills the frame")
    assert _check(check_prompt(ending, "3D-04"), "closest")["level"] == "pass"
    early = p.replace("in sharp focus, the whole kitten in focus;", "in sharp focus, its face fills the frame;", 1)
    c = _check(check_prompt(early, "3D-04"), "closest")
    assert c["level"] == "warn" and "before 7.6 s" in c["detail"]


# v4.27.1: `modal volume ls --json` leaves non-ASCII names as literal \uXXXX escapes
class _LsRunner:
    def __init__(self, out):
        self.out = out

    def run(self, argv):
        return 0, self.out


def test_volume_has_decodes_literal_unicode_escapes():
    import json as _json
    from pipeline import batch_render as BR

    want = "3D-04-最终剪辑版-B块-Modal-L40S.mp4"
    literal = want.encode("ascii", "backslashreplace").decode("ascii")      # 3D-04-最终...
    assert "\\u6700" in literal
    rows = [{"Filename": "3D-04-三花猫/render-manifest.json", "Type": "file"},
            {"Filename": "3D-04-三花猫/" + literal, "Type": "file"}]
    out = _json.dumps(rows, ensure_ascii=False)                              # the escapes survive json.loads
    assert BR._volume_has(_LsRunner(out), "3D-04-三花猫", want)
    assert not BR._volume_has(_LsRunner(out), "3D-04-三花猫", "3D-04-最终剪辑版-A块-Modal-L40S.mp4")


def test_unescape_keeps_real_backslashes_and_normalises():
    import unicodedata
    from pipeline.batch_render import _unescape_name

    assert _unescape_name("a\\b.mp4") == "a\\b.mp4"
    assert _unescape_name("\\ud83d\\ude00.mp4") == "\U0001F600.mp4"
    assert _unescape_name(unicodedata.normalize("NFD", "三花猫-é.mp4")) == unicodedata.normalize("NFC", "三花猫-é.mp4")
