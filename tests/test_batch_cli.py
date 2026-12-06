"""v4.20.0 batch CLI: preflight commands (fake models)."""
import os
import shutil
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline.batch_state import BatchState  # noqa: E402
from scripts import batch  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures", "prompts")


class FakeModels:
    device = "cpu"

    def __init__(self):
        self.calls = 0

    def mask(self, bgr):
        self.calls += 1
        h, w = bgr.shape[:2]
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (w // 2, int(0.47 * h)), (int(0.12 * h), int(0.15 * h)), 0, 0, 360, 1, -1)
        return m.astype(bool)

    def depth_map(self, bgr):
        return None


def _frame(bar=False):
    img = np.tile(np.linspace(70, 190, 1920, dtype=np.float32)[:, None], (1, 1080)).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    m = FakeModels().mask(img)
    img[m] = 180
    if bar:
        img[:60] = 0
    return img


def _batch(tmp_path):
    b = tmp_path / "裸眼3D大系列-第二批"
    good, bad, gd = b / "3D-29-布偶", b / "3D-19-缅因", b / "3D-31"
    for d in (good, bad, gd):
        d.mkdir(parents=True)
    cv2.imwrite(str(good / "3D-29-首帧.jpg"), _frame())
    cv2.imwrite(str(bad / "3D-19-首帧.jpg"), _frame(bar=True))
    shutil.copy(os.path.join(FIX, "good.md"), str(good / "3D-29-视频提示词.md"))
    shutil.copy(os.path.join(FIX, "3D-19-old.md"), str(bad / "3D-19-视频提示词.md"))
    (gd / "3D-31-视频提示词.md.gdoc").write_text("{}")
    return str(b)


def _install(models):
    batch.MODEL_FACTORY = lambda args: models


def test_check_frames_and_prompts_flow(tmp_path):
    b = _batch(tmp_path)
    _install(FakeModels())
    assert batch.main(["check-frames", b]) == 0
    assert batch.main(["check-prompts", b]) == 0
    st = BatchState.load(b)
    assert st.get("3D-29")["results"]["frame"]["verdict"] == "PASS"
    assert st.get("3D-19")["results"]["frame"]["verdict"] == "FAIL"
    assert st.get("3D-29")["results"]["prompt"]["verdict"] == "PASS"
    assert st.get("3D-19")["results"]["prompt"]["verdict"] == "FAIL"
    assert st.get("3D-29")["stage"] == "prompt_checked"
    assert os.path.isfile(os.path.join(b, "_batch", "首帧预检.jpg"))
    assert os.path.isfile(os.path.join(b, "_batch", "提示词检查.md"))


def test_rerun_skips_unchanged(tmp_path):
    b = _batch(tmp_path)
    m = FakeModels()
    _install(m)
    batch.main(["check-frames", b])
    first = m.calls
    batch.main(["check-frames", b])
    assert first > 0 and m.calls == first
    batch.main(["check-frames", b, "--force"])
    assert m.calls > first


def test_approve_refuses_fail_without_override(tmp_path):
    b = _batch(tmp_path)
    _install(FakeModels())
    batch.main(["check-frames", b])
    batch.main(["check-prompts", b])
    assert batch.main(["approve", b, "3D-19"]) == 1
    assert BatchState.load(b).get("3D-19")["stage"] == "prompt_checked"
    assert batch.main(["approve", b, "3D-19", "--override", "Gavin Gu：先试一条"]) == 0
    e = BatchState.load(b).get("3D-19")
    assert e["stage"] == "approved" and e["override"] == "Gavin Gu：先试一条"
    assert batch.main(["approve", b, "3D-29"]) == 0


def test_gdoc_prompt_reported(tmp_path):
    b = _batch(tmp_path)
    _install(FakeModels())
    batch.main(["check-prompts", b])
    rep = BatchState.load(b).get("3D-31")["results"]["prompt"]
    assert rep["verdict"] == "FAIL" and "Google Doc" in rep["checks"][0]["detail"]


def _install_modal(monkeypatch, b, models):
    from tests.fake_modal import LocalPreflightRunner
    monkeypatch.setattr(batch, "RUNNER_FACTORY", lambda args: LocalPreflightRunner(b, models))


def test_check_clips_only_approved(tmp_path, monkeypatch):
    b = _batch(tmp_path)
    _install(FakeModels())
    _install_modal(monkeypatch, b, FakeModels())
    clip = os.path.join(b, "3D-29-布偶", "3D-29-初版成片.mp4")
    vw = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), 24, (720, 1280))
    fr = cv2.resize(_frame(), (720, 1280))
    for _ in range(48):
        vw.write(fr)
    vw.release()
    batch.main(["check-frames", b])
    batch.main(["check-prompts", b])
    batch.main(["check-clips", b])
    assert "clip" not in BatchState.load(b).get("3D-29")["results"]
    batch.main(["approve", b, "3D-29"])
    batch.main(["check-clips", b])
    e = BatchState.load(b).get("3D-29")
    assert e["results"]["clip"]["verdict"] == "FAIL"        # 2 s clip: duration fails
    assert e["stage"] == "rejected"
    assert os.path.isfile(os.path.join(b, "_batch", "原片预检.md"))
    assert os.path.isfile(os.path.join(b, "_batch", "clips", "3D-29.jpg"))


def test_check_clips_uses_episode_tech(tmp_path, monkeypatch):
    import json as _json
    b = _batch(tmp_path)
    _install(FakeModels())
    _install_modal(monkeypatch, b, FakeModels())
    folder = os.path.join(b, "3D-29-布偶")
    clip = os.path.join(folder, "3D-29-初版成片.mp4")
    vw = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*"mp4v"), 24, (720, 1280))
    fr = cv2.resize(_frame(), (720, 1280))
    for _ in range(48):
        vw.write(fr)
    vw.release()
    with open(os.path.join(folder, "outframe_config.json"), "w", encoding="utf-8") as f:
        _json.dump({"tech": "M1"}, f)
    batch.main(["check-frames", b])
    batch.main(["check-prompts", b])
    batch.main(["approve", b, "3D-29"])
    batch.main(["check-clips", b])
    assert BatchState.load(b).get("3D-29")["results"]["clip"]["tech"] == "M1"


def test_approve_auto_cli(tmp_path, capsys):
    b = _batch(tmp_path)
    _install(FakeModels())
    batch.main(["check-frames", b])
    batch.main(["check-prompts", b])
    capsys.readouterr()
    rc = batch.main(["approve", b, "--auto"])
    out = capsys.readouterr().out
    assert rc == 0 and "3D-29: approved (auto)" in out
    assert BatchState.load(b).get("3D-29")["stage"] == "approved"


def test_approve_needs_episodes_or_auto(tmp_path):
    b = _batch(tmp_path)
    assert batch.main(["approve", b]) == 2


def test_import_gemini_cli(tmp_path, capsys):
    b = str(tmp_path / "batch2")
    os.makedirs(b)
    reply = tmp_path / "reply.md"
    reply.write_text("=== 3D-04 | 三花猫 | 雨后巷 ===\n--- 视频提示词 ---\nStart directly.\n"
                     "--- 小红书发布文案 ---\n标题\n", encoding="utf-8")
    assert batch.main(["import-gemini", b, str(reply)]) == 0
    assert os.path.isfile(os.path.join(b, "3D-04-三花猫", "3D-04-视频提示词.md"))
    assert "3D-04" in capsys.readouterr().out


def test_plan_cli(capsys):
    assert batch.main(["plan", "3D-04", "3D-10"]) == 0
    out = capsys.readouterr().out
    assert "3D-07 | 橘白虎斑猫 | TP" in out
    assert "出场猫依次为：三花猫、黑白奶牛猫、三花猫、橘白虎斑猫、黑白奶牛猫、三花猫、黑白奶牛猫" in out


def test_hook_cli_makes_release_cuts_for_rendered_episodes(tmp_path, capsys):
    import subprocess as _sp
    b = str(tmp_path / "batch")
    folder = os.path.join(b, "3D-04-三花猫")
    os.makedirs(folder)
    _sp.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=gray:s=108x192:r=24:d=10",
             "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=10", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
             os.path.join(folder, "3D-04-最终剪辑版-B块-Modal-L40S.mp4")], check=True)
    st = BatchState.load(b)
    st.set_result("3D-04", "frame", {"verdict": "PASS"})
    st.advance("3D-04", "rendered", "modal")
    st.save()
    assert batch.main(["hook", b]) == 0
    assert os.path.isfile(os.path.join(folder, "3D-04-发布版.mp4"))
    assert BatchState.load(b).get("3D-04")["results"]["release"]["window"] == [6.8, 8.8]
    assert "3D-04: 发布版" in capsys.readouterr().out
