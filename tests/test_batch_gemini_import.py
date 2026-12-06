"""v4.21: Muse saves Gemini's whole reply as one text file; import-gemini splits it into episode folders."""
import os

import pytest

from pipeline.gemini_import import parse_reply, write_episodes

REPLY = """好的，下面是 3D-04 到 3D-05。

=== 3D-04 | 三花猫 | 雨后石板巷 ===
--- 视频提示词 ---
Start directly from the locked first frame 3D-04-首帧.jpg.
[0.0–2.8s] The cat sniffs a puddle.
--- 小红书发布文案 ---
标题：雨后的小巷
#裸眼3D

=== 3D-05 | 黑白奶牛猫 | 秋日木栈道 ===
--- 视频提示词 ---
Start directly from the locked first frame 3D-05-首帧.jpg.
--- 小红书发布文案 ---
标题：秋天来了
=== END ===
以上。
"""


def test_parse_reply_splits_episodes():
    items = parse_reply(REPLY)
    assert [i["ep"] for i in items] == ["3D-04", "3D-05"]
    a = items[0]
    assert a["subject"] == "三花猫" and a["scene"] == "雨后石板巷"
    assert a["prompt"].startswith("Start directly from the locked first frame 3D-04-首帧.jpg.")
    assert a["prompt"].rstrip().endswith("sniffs a puddle.")
    assert a["caption"].startswith("标题：雨后的小巷") and "以上" not in items[1]["caption"]


def test_parse_reply_rejects_missing_section():
    with pytest.raises(ValueError, match="3D-06"):
        parse_reply("=== 3D-06 | 猫 | 草地 ===\n--- 视频提示词 ---\nStart.\n")


def test_write_episodes_creates_folders_and_files(tmp_path):
    written = write_episodes(str(tmp_path), parse_reply(REPLY))
    d = tmp_path / "3D-04-三花猫"
    assert (d / "3D-04-视频提示词.md").read_text(encoding="utf-8").startswith("Start directly")
    assert (d / "3D-04-小红书发布文案.md").exists()
    assert sorted(written) == ["3D-04", "3D-05"]


def test_write_episodes_updates_existing_folder_for_regeneration(tmp_path):
    old = tmp_path / "3D-04-三花猫"
    old.mkdir()
    (old / "3D-04-视频提示词.md").write_text("old", encoding="utf-8")
    items = [i for i in parse_reply(REPLY) if i["ep"] == "3D-04"]
    write_episodes(str(tmp_path), items)
    assert sorted(os.listdir(tmp_path)) == ["3D-04-三花猫"]           # same episode, same folder
    assert (old / "3D-04-视频提示词.md").read_text(encoding="utf-8").startswith("Start directly")


def test_write_episodes_refuses_protected(tmp_path):
    items = parse_reply(REPLY.replace("3D-04", "3D-02"))
    with pytest.raises(ValueError, match="3D-02"):
        write_episodes(str(tmp_path), items)


def test_brief_example_passes_the_checker():
    """The worked example in the Gemini brief must parse and pass check-prompts, so the brief never drifts."""
    import re
    from pipeline.prompt_check import check_prompt
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "docs", "gemini-裸眼3D生产任务书.md"), encoding="utf-8") as f:
        doc = f.read()
    block = re.search(r"```\n(=== 3D-04.*?=== END ===)\n```", doc, re.S).group(1)
    items = parse_reply(block)
    assert [i["ep"] for i in items] == ["3D-04"]
    assert check_prompt(items[0]["prompt"], "3D-04")["verdict"] == "PASS"
    assert items[0]["subject"] == "三花猫"
    assert "leans in toward the lens" in items[0]["prompt"] and "purring" in items[0]["prompt"]   # 吸猫收尾
    # V5.1 style: no frame names anywhere in the example prompt
    import re as _re
    assert not _re.search(r"black bars?|polaroid|bezel|border", items[0]["prompt"], _re.I)
