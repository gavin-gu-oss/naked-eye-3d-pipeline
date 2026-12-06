"""v4.20.0 Block A prompt checks."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.prompt_check import check_prompt, extract_block_a, parse_timecodes  # noqa: E402

FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "prompts")


def _read(name):
    with open(os.path.join(FIX, name), encoding="utf-8") as f:
        return f.read()


def _check(rep, name):
    return {c["check"]: c for c in rep["checks"]}[name]


def test_good_prompt_passes():
    rep = check_prompt(_read("good.md"), "3D-29")
    assert rep["verdict"] == "PASS", rep["checks"]


def test_3d19_old_prompt():
    rep = check_prompt(_read("3D-19-old.md"), "3D-19")
    assert rep["verdict"] == "FAIL"
    tc = _check(rep, "timecodes")
    assert tc["level"] == "fail" and "2.8–6.5" in tc["detail"]
    cl = _check(rep, "closest")
    assert cl["level"] == "warn" and "macro" in cl["detail"]


def test_parse_timecodes_keeps_inline_ranges():
    segs = parse_timecodes(_read("3D-19-old.md"))
    assert (0.0, 2.8) in [(a, b) for a, b, _ in segs]
    assert (8.0, 9.1) in [(a, b) for a, b, _ in segs]


def test_negated_terms_ignored():
    text = _read("good.md") + "\nSTRICTLY NO digital borders, NO black bars, NO cuts, NO camera zoom, NO human hands.\n"
    assert check_prompt(text, "3D-29")["verdict"] == "PASS"


def test_unnegated_zoom_fails():
    text = _read("good.md").replace("It stops about", "The camera slowly zooms in as it stops about")
    assert _check(check_prompt(text, "3D-29"), "camera_terms")["level"] == "fail"


def test_wrong_episode_frame_ref():
    assert _check(check_prompt(_read("good.md"), "3D-30"), "first_frame_ref")["level"] == "fail"


def test_shake_after_7_6():
    base = _read("good.md")
    late = base.replace("slowly tilts its head", "shakes its head")
    assert _check(check_prompt(late, "3D-29"), "ending")["level"] == "warn"
    early = base.replace("sniffs a fallen leaf", "shakes its head, sniffs a fallen leaf")
    assert _check(check_prompt(early, "3D-29"), "ending")["level"] == "pass"


def test_missing_no_music_fails():
    text = _read("good.md").replace("STRICTLY NO background music, NO vocals.", "")
    assert _check(check_prompt(text, "3D-29"), "audio")["level"] == "fail"


def test_light_warns_only_for_dark_subject():
    text = _read("good.md").replace("soft frontal light", "warm light rimming its tail")
    assert _check(check_prompt(text, "3D-29", {"subject_luma": 60}), "light")["level"] == "warn"
    assert _check(check_prompt(text, "3D-29", {"subject_luma": 150}), "light")["level"] == "pass"
    assert _check(check_prompt(text, "3D-29"), "light")["level"] == "pass"


def test_foreground_warns():
    text = _read("good.md").replace("sits in the mid-ground", "sits in the mid-ground, seen through the leaves")
    assert _check(check_prompt(text, "3D-29"), "foreground")["level"] == "warn"


def test_extract_block_a_from_combined_doc():
    doc = ("# 3D-29｜布偶\n\n## 一、基础\n- 锁定首帧\n\n## 二、A 块：提示词\n\nBLOCK-A-TEXT here.\n\n"
           "## 四、小红书发布文案\n标题：不要出现\n")
    a = extract_block_a(doc)
    assert "BLOCK-A-TEXT" in a and "小红书" not in a and "标题" not in a
    assert extract_block_a("plain text only") == "plain text only"


def test_quoted_sentence_is_whole_and_unique():
    rep = check_prompt(_read("3D-19-old.md"), "3D-19")
    det = _check(rep, "closest")["detail"]
    assert '"6s]' not in det and det.count("Arriving right in front") == 1


def test_quote_shows_the_matched_words():
    rep = check_prompt(_read("3D-19-old.md"), "3D-19", {"subject_luma": 60})
    assert "rimming" in _check(rep, "light")["detail"]


def test_avoid_line_counts_as_negation():
    """V5.1 总规范 ends Block A with `Avoid: text, watermark, human hands, ...` — that asks for none of them."""
    from pipeline.prompt_check import find_unnegated
    from pipeline import rules_3d as R
    text = "The kitten walks toward the lens.\nAvoid: text, watermark, human hands, collar, clothes, extra limbs"
    assert find_unnegated(R.FRAME_BANNED, text) == []
    assert find_unnegated(R.CAMERA_BANNED, text) == []
    # the Avoid line does not cancel a request made elsewhere
    assert find_unnegated(R.CAMERA_BANNED, "A human hand reaches in.\nAvoid: text") != []
