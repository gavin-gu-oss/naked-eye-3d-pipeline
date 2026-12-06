"""
v4.21 no-look flow: Gemini (web, Neon, thinking High) answers the production brief with one block per episode;
Muse saves the whole reply as a text file and `scripts/batch.py import-gemini` writes the episode folders:

    === 3D-04 | 布偶猫 | 雨后石板巷 ===
    --- 视频提示词 ---
    <English Block A prompt>
    --- 小红书发布文案 ---
    <caption>
    ...
    === END ===

First frames are images, so Muse saves them into the folders itself (`3D-04-首帧.jpg`, then `-v2`, `-v3`).
"""
import os
import re

from pipeline.config import PROTECTED_EPISODES, series_cast

_HEAD = re.compile(r"^===\s*(3D-\d{2,3})\s*\|\s*([^|\n]+?)\s*\|\s*([^\n]+?)\s*===\s*$", re.M)
_END = re.compile(r"^===\s*END\s*===\s*$", re.M)
_PROMPT = "--- 视频提示词 ---"
_CAPTION = "--- 小红书发布文案 ---"
_BAD_NAME = re.compile(r'[\\/:*?"<>|\s]+')


def parse_reply(text):
    """[{ep, subject, scene, prompt, caption}] in reply order; ValueError naming the episode if a section is missing."""
    heads = list(_HEAD.finditer(text))
    end = _END.search(text)
    items = []
    for i, h in enumerate(heads):
        stop = heads[i + 1].start() if i + 1 < len(heads) else (end.start() if end and end.start() > h.end()
                                                              else len(text))
        body = text[h.end():stop]
        ep = h.group(1)
        if _PROMPT not in body or _CAPTION not in body:
            raise ValueError(f"{ep}: block needs both '{_PROMPT}' and '{_CAPTION}'")
        prompt = body.split(_PROMPT, 1)[1].split(_CAPTION, 1)[0].strip()
        caption = body.split(_CAPTION, 1)[1].strip()
        if not prompt:
            raise ValueError(f"{ep}: empty video prompt")
        items.append({"ep": ep, "subject": h.group(2).strip(), "scene": h.group(3).strip(),
                      "prompt": prompt, "caption": caption})
    return items


def write_episodes(batch_dir, items, check_cast=True):
    """
    Write `<ep>-视频提示词.md` / `<ep>-小红书发布文案.md` (plain text). A new episode gets folder `<ep>-<subject>`;
    an existing folder for the same episode is updated in place (regeneration). Protected episodes are refused, and
    with check_cast the block's breed must be the series cast for that episode (config.series_cast).
    """
    bad = [i["ep"] for i in items if i["ep"] in PROTECTED_EPISODES]
    if bad:
        raise ValueError(f"protected episodes cannot be (re)written: {bad}")
    if check_cast:
        wrong = [f"{i['ep']} 应为 {series_cast(i['ep'])}（Gemini 写的是 {i['subject']}）"
                 for i in items if i["subject"] != series_cast(i["ep"])]
        if wrong:
            raise ValueError("出场猫与系列排班不符：" + "；".join(wrong))
    os.makedirs(batch_dir, exist_ok=True)
    written = []
    for it in items:
        ep = it["ep"]
        existing = [d for d in sorted(os.listdir(batch_dir))
                    if os.path.isdir(os.path.join(batch_dir, d)) and (d == ep or d.startswith(ep + "-"))]
        folder = os.path.join(batch_dir, existing[0] if existing else f"{ep}-{_BAD_NAME.sub('', it['subject'])}")
        os.makedirs(folder, exist_ok=True)
        for name, content in ((f"{ep}-视频提示词.md", it["prompt"]), (f"{ep}-小红书发布文案.md", it["caption"])):
            with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
                f.write(content.rstrip() + "\n")
        written.append(ep)
    return written
