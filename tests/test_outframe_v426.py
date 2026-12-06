"""v4.26.0: raw-clip preflight on a Modal T4 (fake runner), CPU fallback, per-episode checkpoint, spend kinds."""
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline import modal_app as MA  # noqa: E402
from pipeline.batch_state import BatchState  # noqa: E402
from pipeline.config import measured_cost_per_ep  # noqa: E402
from scripts import batch  # noqa: E402


class FakeModels:
    device = "cpu"

    def __init__(self, fail_on=None):
        self.calls, self.fail_on = 0, fail_on

    def mask(self, bgr):
        self.calls += 1
        if self.fail_on is not None and self.calls > self.fail_on:
            raise RuntimeError("machine restarted")
        h, w = bgr.shape[:2]
        m = np.zeros((h, w), np.uint8)
        cv2.ellipse(m, (w // 2, int(0.47 * h)), (int(0.12 * h), int(0.15 * h)), 0, 0, 360, 1, -1)
        return m.astype(bool)

    def depth_map(self, bgr):
        return None


class PreflightRunner:
    """Answers `modal volume put` and `modal run -w <path> ...::preflight_clips_modal_t4`."""

    def __init__(self, fail_run=False, verdict="PASS"):
        self.calls, self.fail_run, self.verdict = [], fail_run, verdict

    def run(self, argv):
        self.calls.append(list(argv))
        if argv[1:3] == ["volume", "put"]:
            return 0, ""
        if argv[1] == "run" and any(str(a).endswith("::preflight_clips_modal_t4") for a in argv):
            if self.fail_run:
                return 1, "Error: token missing"
            jobs = json.loads(argv[argv.index("--jobs-json") + 1])
            reports = {j["ep"]: {"verdict": self.verdict, "score": 9.0, "checks": [], "device": "cuda",
                                 "tech": j["tech"], "clip": j["clip"]} for j in jobs}
            out = json.dumps({"reports": reports, "gpu": "T4", "elapsed_sec": 95.0, "est_cost_usd": 0.0156})
            with open(argv[argv.index("-w") + 1], "w", encoding="utf-8") as f:
                f.write(out)
            return 0, "[PREFLIGHT] done\n"
        return 0, ""


def _frame():
    img = np.full((1280, 720, 3), 120, np.uint8)
    img[FakeModels().mask(img)] = 180
    return img


def _clip(path, frames=48):
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 24, (720, 1280))
    fr = _frame()
    for _ in range(frames):
        vw.write(fr)
    vw.release()


def _approved_batch(tmp_path, eps=("3D-04", "3D-05")):
    b = tmp_path / "猫咪出圈-第一批"
    for ep in eps:
        d = b / f"{ep}-三花猫"
        d.mkdir(parents=True)
        cv2.imwrite(str(d / f"{ep}-首帧.jpg"), _frame())
        _clip(str(d / f"{ep}-初版成片.mp4"))
    st = BatchState.load(str(b))
    for ep in eps:
        st.set_result(ep, "frame", {"verdict": "PASS", "score": 10.0, "checks": []})
        st.set_result(ep, "prompt", {"verdict": "PASS", "score": 10.0, "checks": []})
        st.advance(ep, "approved", "test")
    st.save()
    return str(b)


def _install(monkeypatch, models, runner):
    monkeypatch.setattr(batch, "MODEL_FACTORY", lambda args: models)
    monkeypatch.setattr(batch, "RUNNER_FACTORY", (lambda args: runner) if runner is not None else None)


def test_check_clips_runs_on_modal_t4(tmp_path, monkeypatch, capsys):
    b = _approved_batch(tmp_path)
    models, runner = FakeModels(), PreflightRunner()
    _install(monkeypatch, models, runner)
    assert batch.main(["check-clips", b]) == 0
    out = capsys.readouterr().out
    assert "on Modal T4" in out and "$0.016" in out
    assert models.calls == 0                                   # nothing ran on the local CPU
    st = BatchState.load(b)
    for ep in ("3D-04", "3D-05"):
        e = st.get(ep)
        assert e["stage"] == "clip_checked" and e["results"]["clip"]["device"] == "cuda"
        assert e["results"]["clip"]["input"][0] == f"{ep}-初版成片.mp4"
    puts = [c for c in runner.calls if c[1:3] == ["volume", "put"]]
    runs = [c for c in runner.calls if c[1] == "run"]
    assert len(puts) == 2 and len(runs) == 1                  # one T4 run for the whole batch
    jobs = json.loads(runs[0][runs[0].index("--jobs-json") + 1])
    assert [j["ep"] for j in jobs] == ["3D-04", "3D-05"]
    assert jobs[0]["folder"] == "3D-04-三花猫" and jobs[0]["frame"] == "3D-04-首帧.jpg"
    assert os.path.isfile(os.path.join(b, "_batch", "clips", "3D-04.jpg"))


def test_regenerated_clip_is_sent_and_unchanged_one_skipped(tmp_path, monkeypatch):
    b = _approved_batch(tmp_path)
    runner = PreflightRunner(verdict="FAIL")
    _install(monkeypatch, FakeModels(), runner)
    batch.main(["check-clips", b])
    assert BatchState.load(b).get("3D-04")["stage"] == "rejected"
    _clip(os.path.join(b, "3D-04-三花猫", "3D-04-初版成片-R2.mp4"))
    runner.verdict = "PASS"
    runner.calls.clear()
    batch.main(["check-clips", b])
    runs = [c for c in runner.calls if c[1] == "run"]
    jobs = json.loads(runs[0][runs[0].index("--jobs-json") + 1])
    assert [(j["ep"], j["clip"]) for j in jobs] == [("3D-04", "3D-04-初版成片-R2.mp4")]
    assert BatchState.load(b).get("3D-04")["stage"] == "clip_checked"


def test_auto_falls_back_to_cpu_when_modal_fails(tmp_path, monkeypatch, capsys):
    b = _approved_batch(tmp_path, eps=("3D-04",))
    models = FakeModels()
    _install(monkeypatch, models, PreflightRunner(fail_run=True))
    assert batch.main(["check-clips", b]) == 0
    out = capsys.readouterr().out
    assert "falling back to the local CPU" in out and "3D-04: frame" in out   # CPU progress lines
    assert models.calls > 0
    assert BatchState.load(b).get("3D-04")["results"]["clip"]["device"] == "cpu"


def test_where_modal_does_not_fall_back(tmp_path, monkeypatch):
    b = _approved_batch(tmp_path, eps=("3D-04",))
    models = FakeModels()
    _install(monkeypatch, models, PreflightRunner(fail_run=True))
    assert batch.main(["check-clips", b, "--where", "modal"]) == 1
    assert models.calls == 0
    assert "clip" not in BatchState.load(b).get("3D-04")["results"]


def test_where_local_never_calls_modal(tmp_path, monkeypatch):
    b = _approved_batch(tmp_path, eps=("3D-04",))
    runner = PreflightRunner()
    _install(monkeypatch, FakeModels(), runner)
    assert batch.main(["check-clips", b, "--where", "local"]) == 0
    assert runner.calls == []


def test_each_episode_is_saved_as_soon_as_it_is_checked(tmp_path, monkeypatch):
    b = _approved_batch(tmp_path)
    # 2 s clips at 4 samples/s = 8 masks per clip: the second clip dies midway (machine restart)
    _install(monkeypatch, FakeModels(fail_on=10), None)
    try:
        batch.main(["check-clips", b, "--where", "local"])
    except RuntimeError:
        pass
    st = BatchState.load(b)
    assert "clip" in st.get("3D-04")["results"]                # finished before the crash: kept
    assert "clip" not in st.get("3D-05")["results"]
    models = FakeModels()
    _install(monkeypatch, models, None)
    batch.main(["check-clips", b, "--where", "local"])
    assert models.calls == 8                                   # only 3D-05 is checked again


def test_run_jobs_keeps_going_after_a_broken_clip(tmp_path):
    b = _approved_batch(tmp_path)

    def fake_check(path, models, tech, fps, window, first_frame=None, progress=None):
        if "3D-04" in path:
            raise ValueError("moov atom not found")
        return {"verdict": "PASS", "score": 9.5, "checks": [], "tech": tech}

    jobs = [{"ep": ep, "folder": f"{ep}-三花猫", "clip": f"{ep}-初版成片.mp4", "frame": None, "tech": "A"}
            for ep in ("3D-04", "3D-05")]
    reps = MA.run_clip_preflight_jobs(jobs, b, None, fake_check)
    assert reps["3D-04"]["verdict"] == "FAIL" and reps["3D-04"]["checks"][0]["check"] == "clip_unreadable"
    assert reps["3D-05"]["verdict"] == "PASS" and reps["3D-05"]["tech"] == "A"


def test_parse_preflight_output():
    assert MA.parse_preflight_output("log\n" + MA.PREFLIGHT_JSON_MARK + '{"reports": {}}\n') == {"reports": {}}
    assert MA.parse_preflight_output("nothing here") is None


def test_preflight_spend_does_not_drag_the_per_episode_estimate(tmp_path):
    log = str(tmp_path / "modal_spend.json")
    MA.record_modal_spend(log, "3D-01", "L40S", 900)              # $0.49 render
    MA.record_modal_spend(log, "preflight:3D-04,3D-05", "T4", 120, kind="preflight")
    with open(log, encoding="utf-8") as f:
        runs = next(iter(json.load(f)["months"].values()))["runs"]
    assert [r["kind"] for r in runs] == ["render", "preflight"]
    assert measured_cost_per_ep(log) == runs[0]["est_cost_usd"]
