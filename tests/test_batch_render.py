"""v4.20.0 batch render: budget split, detached Modal submit with backoff, polling, collect (fake runner)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import batch_render as BR  # noqa: E402
from pipeline.batch_state import BatchState  # noqa: E402
from pipeline.config import channel_output_filename, measured_cost_per_ep  # noqa: E402


class FakeRunner:
    def __init__(self, script=None):
        self.calls, self.script = [], list(script or [])
        self.apps, self.volume = {}, {}
        self._n = 0
        self.detached_logs = []

    def run(self, argv):
        self.calls.append(list(argv))
        if argv[1:3] == ["run", "--detach"]:
            if self.script:
                return self.script.pop(0)
            self._n += 1
            app = f"ap-Fake{self._n:03d}"
            self.apps[app] = "ephemeral"
            # v4.28.1: `--spawn-only` prints the spawned call once it exists
            return 0, f"View run at https://modal.com/apps/me/main/{app}\n[SPAWNED] fc-Fake{self._n:03d} app={app}\n"
        if argv[1:3] == ["app", "list"]:
            return 0, json.dumps([{"App ID": a, "State": s} for a, s in self.apps.items()])
        if argv[1:3] == ["volume", "ls"]:
            name = argv[-2].strip("/")
            return 0, json.dumps([{"Filename": f"{name}/{f}", "Type": "file"} for f in self.volume.get(name, [])])
        return 0, ""

    def run_detached(self, argv, log_path, wait_for, timeout=180, exit_grace=0):
        self.detached_logs.append(log_path)
        return self.run(argv)


def _state(tmp_path, eps):
    b = tmp_path / "batch"
    for ep in eps:
        d = b / f"{ep}-x"
        d.mkdir(parents=True)
        (d / f"{ep}-初版成片.mp4").write_bytes(b"0")
    st = BatchState.load(str(b))
    for ep in eps:
        st.set_result(ep, "clip", {"verdict": "PASS"})
        st.advance(ep, "clip_checked")
    st.save()
    return st


def test_split_budget_exact_cap():
    eps = ["3D-1", "3D-2", "3D-3"]
    assert BR.split_budget(eps, 28.46, 30.0, 0.77) == (["3D-1", "3D-2"], ["3D-3"])
    assert BR.split_budget(eps, 28.47, 30.0, 0.77) == (["3D-1"], ["3D-2", "3D-3"])


def test_split_budget_new_month_no_log(tmp_path):
    assert BR.month_spent(str(tmp_path / "missing.json")) == 0.0


def test_measured_cost_default_and_mean(tmp_path):
    p = tmp_path / "spend.json"
    assert measured_cost_per_ep(str(p)) == pytest.approx(0.77)
    p.write_text(json.dumps({"months": {"2026-12": {"runs": [{"est_cost_usd": 0.7}, {"est_cost_usd": 0.9}]}}}))
    assert measured_cost_per_ep(str(p)) == pytest.approx(0.8)


def test_submit_parses_app_id():
    r = FakeRunner()
    assert BR.submit_modal("3D-40", "/b/3D-40-x", "L40S", r, sleep=lambda s: None) == "ap-Fake001"
    assert r.calls[0][:3] == ["modal", "volume", "put"]
    run = r.calls[1]
    assert run[:3] == ["modal", "run", "--detach"] and "--source-folder" in run and "3D-40-x" in run
    assert r.detached_logs and r.detached_logs[0].endswith("3D-40.log")


def test_submit_backoff_then_success():
    r = FakeRunner(script=[(1, "RESOURCE_EXHAUSTED: app creation"), (1, "RESOURCE_EXHAUSTED")])
    slept = []
    assert BR.submit_modal("3D-40", "/b/3D-40-x", "L40S", r, sleep=slept.append).startswith("ap-")
    assert slept == [120, 240]


def test_submit_gives_up_after_4():
    r = FakeRunner(script=[(1, "RESOURCE_EXHAUSTED")] * 5)
    with pytest.raises(BR.SubmitError):
        BR.submit_modal("3D-40", "/b/3D-40-x", "L40S", r, sleep=lambda s: None)


def test_render_never_double_submits(tmp_path):
    st = _state(tmp_path, ["3D-40", "3D-41"])
    r = FakeRunner()
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    runs = [c for c in r.calls if c[1:3] == ["run", "--detach"]]
    assert len(runs) == 2
    assert {st.get(e)["stage"] for e in ("3D-40", "3D-41")} == {"rendering"}


def test_render_respects_parallel(tmp_path):
    eps = [f"3D-4{i}" for i in range(6)]
    st = _state(tmp_path, eps)
    r = FakeRunner()
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), max_parallel=4, sleep=lambda s: None)
    assert sum(st.get(e)["stage"] == "rendering" for e in eps) == 4
    first = st.get("3D-40")["render"]["app_id"]
    r.apps[first] = "stopped"
    r.volume["3D-40-x"] = [channel_output_filename("3D-40", "modal", "L40S")]
    assert BR.poll(st, r)["3D-40"] == "done"
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), max_parallel=4, sleep=lambda s: None)
    runs = [c for c in r.calls if c[1:3] == ["run", "--detach"]]
    assert len(runs) == 5                                                  # 3D-40 finished, so one more starts


def test_budget_overflow_goes_to_colab(tmp_path):
    eps = ["3D-50", "3D-51", "3D-52"]
    st = _state(tmp_path, eps)
    res = BR.render_batch(st, runner=FakeRunner(), spend_log=str(tmp_path / "s.json"), spent_usd=28.5,
                          per_ep=0.77, sleep=lambda s: None)
    assert res["modal"] == ["3D-50"] and res["colab"] == ["3D-51", "3D-52"]
    assert res["colab_episodes_line"] == "3D-51 3D-52" and res["warn_80"] is True
    q = os.path.join(st.batch_dir, "_batch", "colab_queue.txt")
    assert open(q, encoding="utf-8").read().split() == ["3D-51", "3D-52"]
    assert st.get("3D-51")["render"]["channel"] == "colab"


def test_protected_never_submitted(tmp_path):
    st = _state(tmp_path, ["3D-02", "3D-60"])
    r = FakeRunner()
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    flat = " ".join(" ".join(c) for c in r.calls)
    assert "3D-02" not in flat and "3D-60" in flat


def test_argv_no_shell_with_chinese_names():
    r = FakeRunner()
    BR.submit_modal("3D-31", "/b/3D-31-布偶 猫", "L40S", r, sleep=lambda s: None)
    assert "/3D-31-布偶 猫" in r.calls[0] and "3D-31-布偶 猫" in r.calls[1]


def test_collect_modal_and_colab(tmp_path):
    st = _state(tmp_path, ["3D-70", "3D-71"])
    r = FakeRunner()
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), spent_usd=29.5, per_ep=0.77,
                    sleep=lambda s: None)
    assert st.get("3D-70")["render"]["channel"] == "colab"          # both overflow at 29.5
    st.get("3D-71")["render"] = {"channel": "modal", "app_id": "ap-X", "gpu": "L40S"}
    st.advance("3D-71", "rendering")
    r.apps["ap-X"] = "stopped"
    folder = os.path.join(st.batch_dir, "3D-71-x")
    r.volume["3D-71-x"] = [channel_output_filename("3D-71", "modal", "L40S")]

    def fake_get(argv):
        assert argv[-2:] == ["/3D-71-x", st.batch_dir]
        for n in (channel_output_filename("3D-71", "modal", "L40S"), "3D-71-quality-summary.json",
                  "3D-71-frame-qc-Modal-L40S.json", "3D-71-render-manifest-Modal-L40S.json"):
            with open(os.path.join(folder, n), "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"elapsed_sec": 1400.0}) if n.endswith("summary.json") else "x")
        return 0, ""
    r_run = r.run
    r.run = lambda argv: fake_get(argv) if argv[1:3] == ["volume", "get"] else r_run(argv)
    with open(os.path.join(st.batch_dir, "3D-70-x", channel_output_filename("3D-70", "colab")), "wb") as fh:
        fh.write(b"0")
    out = BR.collect(st, r, str(tmp_path / "s.json"))
    assert out["3D-71"] == "rendered" and out["3D-70"] == "rendered"
    assert st.get("3D-71")["render"]["usd"] == pytest.approx(0.7583, abs=1e-3)
    assert BR.month_spent(str(tmp_path / "s.json")) == pytest.approx(0.7583, abs=1e-3)


def test_cli_render_status_collect(tmp_path, capsys):
    from scripts import batch

    st = _state(tmp_path, ["3D-80", "3D-81"])
    r = FakeRunner()
    batch.RUNNER_FACTORY = lambda args: r
    assert batch.main(["render", st.batch_dir, "--spent-usd", "29.0"]) == 0
    out = capsys.readouterr().out
    assert "Colab" in out and "3D-81" in out
    assert batch.main(["status", st.batch_dir]) == 0
    assert "3D-80" in capsys.readouterr().out
    assert batch.main(["collect", st.batch_dir]) == 0
