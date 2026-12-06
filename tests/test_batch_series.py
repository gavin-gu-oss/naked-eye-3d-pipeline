"""v4.23: 猫咪出圈 cast (Gavin Gu 2026-12-07, 方案③) — 三花 + 奶牛 leads (80%); guests 20%, 橘白虎斑 the main guest."""
from collections import Counter

import pytest

from pipeline.config import SERIES_GUESTS, SERIES_LEADS, series_cast, series_plan, series_tech
from pipeline.gemini_import import parse_reply, write_episodes


def test_cast_mix_per_ten_and_no_neighbours():
    cast = [series_cast(f"3D-{n:02d}") for n in range(10, 20)]
    c = Counter(cast)
    assert c["三花猫"] == 4 and c["黑白奶牛猫"] == 4
    assert sum(c[g] for g in SERIES_GUESTS) == 2
    cyc = cast + cast[:1]
    assert all(a != b for a, b in zip(cyc, cyc[1:]))


def test_cast_of_this_batch_matches_the_agreed_table():
    assert [series_cast(f"3D-{n:02d}") for n in range(4, 11)] == [
        "三花猫", "黑白奶牛猫", "三花猫", "橘白虎斑猫", "黑白奶牛猫", "三花猫", "黑白奶牛猫"]


def test_orange_tabby_is_the_main_guest():
    """Gavin Gu 00:10: 橘猫 joins the guests and becomes the main one (the No. 3 cat): every other guest slot."""
    guests = [series_cast(f"3D-{n:02d}") for n in (7, 12, 17, 22)]
    assert guests == ["橘白虎斑猫", "海豹双色布偶猫", "橘白虎斑猫", "英短金渐层"]
    c = Counter(series_cast(f"3D-{n:02d}") for n in range(10, 30))
    assert c["橘白虎斑猫"] == 2 and c["海豹双色布偶猫"] == 1 and c["英短金渐层"] == 1
    assert SERIES_LEADS == ("三花猫", "黑白奶牛猫") and SERIES_GUESTS[0] == "橘白虎斑猫"


def test_plan_lists_cast_and_frame():
    plan = series_plan("3D-04", "3D-06")
    assert plan == [("3D-04", "三花猫", series_tech("3D-04")), ("3D-05", "黑白奶牛猫", series_tech("3D-05")),
                    ("3D-06", "三花猫", series_tech("3D-06"))]
    with pytest.raises(ValueError):
        series_plan("3D-02", "3D-05")                  # protected episodes are never planned


REPLY = ("=== 3D-04 | 三花猫 | 巷子 ===\n--- 视频提示词 ---\nStart.\n--- 小红书发布文案 ---\n标题\n"
         "=== 3D-05 | 三花猫 | 公园 ===\n--- 视频提示词 ---\nStart.\n--- 小红书发布文案 ---\n标题\n=== END ===\n")


def test_import_refuses_wrong_cat(tmp_path):
    items = parse_reply(REPLY)
    with pytest.raises(ValueError, match="3D-05.*黑白奶牛猫"):
        write_episodes(str(tmp_path), items, check_cast=True)
    assert write_episodes(str(tmp_path), items[:1], check_cast=True) == ["3D-04"]
    assert write_episodes(str(tmp_path), items, check_cast=False) == ["3D-04", "3D-05"]   # Gavin Gu's explicit change
