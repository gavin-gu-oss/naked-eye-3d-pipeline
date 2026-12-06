"""v4.20.0 batch state: episode discovery and status.json."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.batch_state import BatchState, discover_episodes  # noqa: E402


def _touch(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "wb").close()


def test_discover_picks_latest_versions(tmp_path):
    d = tmp_path / "3D-21-布偶"
    for n in ("3D-21-首帧.jpg", "3D-21-首帧-v3.jpg", "3D-21-首帧-v2.png", "3D-21-初版成片.mp4",
              "3D-21-初版成片-R2.mp4", "3D-21-视频提示词.md"):
        _touch(str(d / n))
    eps = discover_episodes(str(tmp_path))
    e = eps["3D-21"]
    assert e["frame"].endswith("3D-21-首帧-v3.jpg")
    assert e["clip"].endswith("3D-21-初版成片-R2.mp4")
    assert e["prompt"].endswith("3D-21-视频提示词.md")
    assert e["prompt_gdoc"] is False


def test_discover_gdoc_prompt(tmp_path):
    _touch(str(tmp_path / "3D-22" / "3D-22-视频提示词.md.gdoc"))
    e = discover_episodes(str(tmp_path))["3D-22"]
    assert e["prompt"] is None and e["prompt_gdoc"] is True


def test_discover_combined_doc_fallback(tmp_path):
    _touch(str(tmp_path / "3D-24-x" / "3D-24-提示词与小红书内容.md"))
    e = discover_episodes(str(tmp_path))["3D-24"]
    assert e["prompt"].endswith("3D-24-提示词与小红书内容.md")


def test_discover_chinese_folder_names(tmp_path):
    _touch(str(tmp_path / "3D-23-布偶 猫（午后）" / "3D-23-首帧.jpg"))
    os.makedirs(str(tmp_path / "_batch"))
    os.makedirs(str(tmp_path / "GX-01"))
    eps = discover_episodes(str(tmp_path))
    assert list(eps) == ["3D-23"]
    assert eps["3D-23"]["folder"].endswith("3D-23-布偶 猫（午后）")


def test_state_roundtrip_and_history(tmp_path):
    _touch(str(tmp_path / "3D-25" / "3D-25-首帧.jpg"))
    st = BatchState.load(str(tmp_path))
    st.advance("3D-25", "frame_checked")
    st.advance("3D-25", "prompt_checked", "ok")
    st.save()
    st2 = BatchState.load(str(tmp_path))
    ep = st2.get("3D-25")
    assert ep["stage"] == "prompt_checked"
    assert ep["history"][-1]["stage"] == "prompt_checked"
    assert ep["history"][-1]["note"] == "ok"
    assert os.path.isfile(tmp_path / "_batch" / "status.json")


def test_unknown_stage_rejected(tmp_path):
    st = BatchState.load(str(tmp_path))
    with pytest.raises(ValueError):
        st.advance("3D-25", "done")


def test_approve_fail_needs_override(tmp_path):
    st = BatchState.load(str(tmp_path))
    st.set_result("3D-26", "frame", {"verdict": "FAIL"})
    st.set_result("3D-26", "prompt", {"verdict": "PASS"})
    st.advance("3D-26", "prompt_checked")
    with pytest.raises(ValueError):
        st.approve("3D-26", None)
    assert st.get("3D-26")["stage"] != "approved"
    st.approve("3D-26", "Gavin Gu：这张可以")
    ep = st.get("3D-26")
    assert ep["stage"] == "approved" and ep["override"] == "Gavin Gu：这张可以"


# ---- v4.21: no human look at first frames — auto-approve what has no FAIL ----------------------------------------
def _checked(st, ep, frame, prompt):
    st.set_result(ep, "frame", {"verdict": frame, "input": f"{ep}-f"})
    st.set_result(ep, "prompt", {"verdict": prompt, "input": f"{ep}-p"})
    st.advance(ep, "prompt_checked")


def test_auto_approve_takes_pass_and_warn_only(tmp_path):
    st = BatchState.load(str(tmp_path))
    _checked(st, "3D-04", "PASS", "PASS")
    _checked(st, "3D-05", "WARN", "WARN")
    _checked(st, "3D-06", "FAIL", "PASS")
    st.set_result("3D-07", "frame", {"verdict": "PASS"})            # prompt not checked yet
    approved, regen = st.auto_approve()
    assert approved == ["3D-04", "3D-05"]
    assert [ep for ep, _ in regen] == ["3D-06"] and regen[0][1] == ["frame"]
    assert st.get("3D-04")["stage"] == "approved" and st.get("3D-04")["approved_by"] == "auto"
    assert st.get("3D-06")["stage"] != "approved"
    assert st.get("3D-07")["stage"] != "approved"


def test_auto_approve_skips_rejected_and_already_approved(tmp_path):
    st = BatchState.load(str(tmp_path))
    _checked(st, "3D-04", "PASS", "PASS")
    st.approve("3D-04", None)
    _checked(st, "3D-05", "PASS", "PASS")
    st.advance("3D-05", "rejected", "Gavin Gu dropped it")
    approved, regen = st.auto_approve()
    assert approved == [] and regen == []
    assert st.get("3D-05")["stage"] == "rejected"
