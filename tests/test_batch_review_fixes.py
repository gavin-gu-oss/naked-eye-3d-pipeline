"""v4.20.0 final-review fixes: no double submits, approval rules, budget across batches, poll fallback, negation."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import batch_render as BR  # noqa: E402
from pipeline.batch_state import BatchState  # noqa: E402
from pipeline.config import channel_output_filename  # noqa: E402
from pipeline.prompt_check import find_unnegated  # noqa: E402
from pipeline import rules_3d as R  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_batch_render import FakeRunner, _state  # noqa: E402


class Boom(Exception):
    pass


# ---- Critical 1: an interrupted render keeps the ids it already got -------------------------------------------
def test_interrupted_render_keeps_submitted_ids(tmp_path):
    st = _state(tmp_path, ["3D-40", "3D-41", "3D-42"])
    r = FakeRunner()
    real = r.run_detached
    calls = {"n": 0}

    def flaky(argv, log_path, wait_for, timeout=180, exit_grace=0):
        calls["n"] += 1
        if calls["n"] == 3:
            raise Boom("Mac went to sleep")
        return real(argv, log_path, wait_for, timeout)
    r.run_detached = flaky
    with pytest.raises(Boom):
        BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    st2 = BatchState.load(st.batch_dir)
    assert st2.get("3D-40")["stage"] == "rendering" and st2.get("3D-41")["stage"] == "rendering"
    r.run_detached = real
    BR.render_batch(st2, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    runs = [c for c in r.calls if c[1:3] == ["run", "--detach"]]
    assert sorted(c[c.index("--episode") + 1] for c in runs) == ["3D-40", "3D-41", "3D-42"]


# ---- Critical 2: only the new part of the log counts; a timed-out submit is not repeated ----------------------
def test_run_detached_ignores_old_log_ids(tmp_path):
    log = tmp_path / "3D-40.log"
    log.write_text("View run at https://modal.com/apps/me/main/ap-STALE\n")
    r = BR.SubprocessRunner(modal_bin=sys.executable)
    rc, text = r.run_detached([sys.executable, "-c", "print('ap-NEW123')"], str(log), r"\bap-[A-Za-z0-9]+",
                              timeout=20)
    assert rc == 0 and "ap-STALE" not in text and "ap-NEW123" in text


def test_timed_out_submit_is_recovered_not_resubmitted(tmp_path):
    st = _state(tmp_path, ["3D-50"])
    r = FakeRunner()
    logs = {}

    def slow(argv, log_path, wait_for, timeout=180, exit_grace=0):
        logs["path"] = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write("starting...\n")
        return None, "starting...\n"                       # no id within the timeout, process still running
    r.run_detached = slow
    res = BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    assert "3D-50" in res["pending"]
    with open(logs["path"], "a", encoding="utf-8") as f:   # the id and (v4.28.1) the spawned call show up later
        f.write("View run at https://modal.com/apps/me/main/ap-LATE1\n[SPAWNED] fc-LATE1 app=ap-LATE1\n")
    r.run_detached = lambda *a, **k: pytest.fail("must not submit again")
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    e = st.get("3D-50")
    assert e["stage"] == "rendering" and e["render"]["app_id"] == "ap-LATE1"


# ---- Important 3: approve only checked episodes ----------------------------------------------------------------
def _checked(st, ep, frame="PASS", prompt="PASS"):
    st.set_result(ep, "frame", {"verdict": frame})
    st.set_result(ep, "prompt", {"verdict": prompt})
    st.advance(ep, "prompt_checked")


def test_approve_rules(tmp_path):
    st = BatchState.load(str(tmp_path))
    with pytest.raises(ValueError):
        st.approve("3D-99")                                 # unknown episode / typo
    st.get("3D-60")
    with pytest.raises(ValueError):
        st.approve("3D-60")                                 # not checked yet
    _checked(st, "3D-61")
    st.approve("3D-61")
    st.advance("3D-61", "clip_checked")
    st.advance("3D-61", "rendering")
    with pytest.raises(ValueError):
        st.approve("3D-61")                                 # already rendering
    _checked(st, "3D-62")
    st.advance("3D-62", "rejected", "clip FAIL")
    with pytest.raises(ValueError):
        st.approve("3D-62")
    st.approve("3D-62", "Gavin Gu：重做后再看")


# ---- Important 4: a frame or prompt changed after approval needs approval again --------------------------------
def test_changed_frame_after_approval_reopens(tmp_path):
    import cv2
    import numpy as np
    from scripts import batch
    from test_batch_cli import FakeModels, _frame

    b = tmp_path / "b"
    d = b / "3D-70-x"
    d.mkdir(parents=True)
    cv2.imwrite(str(d / "3D-70-首帧.jpg"), _frame())
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "prompts", "good.md"),
              encoding="utf-8") as f:
        (d / "3D-70-视频提示词.md").write_text(f.read().replace("3D-29", "3D-70"), encoding="utf-8")
    batch.MODEL_FACTORY = lambda args: FakeModels()
    batch.main(["check-frames", str(b)])
    batch.main(["check-prompts", str(b)])
    assert batch.main(["approve", str(b), "3D-70"]) == 0
    cv2.imwrite(str(d / "3D-70-首帧-v2.jpg"), _frame(bar=True))
    batch.main(["check-frames", str(b)])
    e = BatchState.load(str(b)).get("3D-70")
    assert e["stage"] == "prompt_checked" and "changed after approval" in e["history"][-1]["note"]
    assert np is not None


# ---- Important 5 + 6: one budget across batches; queued Modal episodes are re-checked each run ------------------
def test_volume_spend_counts(tmp_path):
    st = _state(tmp_path, ["3D-80", "3D-81"])
    r = FakeRunner()
    import datetime
    month = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    real_run = r.run

    def run(argv):
        if argv[1:3] == ["volume", "get"] and argv[-2] == "/_logs/modal_spend.json":
            with open(argv[-1], "w", encoding="utf-8") as f:
                json.dump({"months": {month: {"total_usd": 29.5, "runs": []}}}, f)
            return 0, ""
        return real_run(argv)
    r.run = run
    res = BR.render_batch(st, runner=r, spend_log=str(tmp_path / "local.json"), per_ep=0.77, sleep=lambda s: None)
    assert res["spent_usd"] == pytest.approx(29.5) and res["modal"] == [] and res["colab"] == ["3D-80", "3D-81"]


def test_queued_modal_rechecked_against_budget(tmp_path):
    eps = [f"3D-9{i}" for i in range(6)]
    st = _state(tmp_path, eps)
    r = FakeRunner()
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), per_ep=0.77, max_parallel=2,
                    sleep=lambda s: None)
    assert sum(st.get(e)["stage"] == "rendering" for e in eps) == 2
    res = BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), per_ep=0.77, max_parallel=6,
                          spent_usd=28.0, sleep=lambda s: None)
    # 28.0 + 2 rendering (1.54) = 29.54 committed: no room for another $0.77 -> the 4 queued go to Colab
    assert sum(st.get(e)["stage"] == "rendering" for e in eps) == 2
    assert sorted(res["colab_episodes_line"].split()) == sorted(eps[2:])


# ---- Important 7: an app that aged out of `app list` is still collected -------------------------------------
def test_poll_falls_back_to_volume(tmp_path):
    st = _state(tmp_path, ["3D-85"])
    r = FakeRunner()
    BR.render_batch(st, runner=r, spend_log=str(tmp_path / "s.json"), sleep=lambda s: None)
    r.apps.clear()                                          # aged out of the list
    r.volume["3D-85-x"] = [channel_output_filename("3D-85", "modal", "L40S")]
    assert BR.poll(st, r)["3D-85"] == "done"


# ---- Important 8: a negation does not reach across a clause -----------------------------------------------------
def test_negation_stops_at_clause():
    assert find_unnegated(R.CAMERA_BANNED, "STRICTLY NO background music, slow zoom in.")
    assert find_unnegated(R.FRAME_BANNED, "no blur and a logo in the corner.")
    assert not find_unnegated(R.FRAME_BANNED, "STRICTLY NO borders, NO black bars, NO text.")
    assert not find_unnegated(R.CAMERA_BANNED, "NO human hands, NO cuts, NO camera zoom.")
