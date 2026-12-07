"""v4.28.1: the Modal render no longer depends on a long-lived local client (3D-05 died twice on 2026-12-07)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import batch_render as BR  # noqa: E402
from pipeline import modal_app as MA  # noqa: E402
from pipeline.batch_state import BatchState  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPAWN_LINE = "[SPAWNED] fc-01ABCdef app=ap-Spawn001\n"


class SpawnRunner:
    """`modal run --detach ... --spawn-only` prints the app id early and the spawn line once the call exists."""

    def __init__(self, info=None, apps=None):
        self.calls, self.waits = [], []
        self.info = info or {}
        self.apps = apps or {}

    def run(self, argv):
        self.calls.append(list(argv))
        if argv[1:3] == ["app", "list"]:
            return 0, json.dumps([{"App ID": a, "State": s} for a, s in self.apps.items()])
        if argv[1:3] == ["app", "info"]:
            app = argv[3]
            return (0, json.dumps(self.info[app])) if app in self.info else (1, "No such app")
        if argv[1:3] == ["volume", "ls"]:
            return 0, "[]"
        return 0, ""

    def run_detached(self, argv, log_path, wait_for, timeout=180, exit_grace=0):
        self.calls.append(list(argv))
        self.waits.append(wait_for)
        return self.detached


def _detached(rc, text):
    r = SpawnRunner()
    r.detached = (rc, text)
    return r


# ---- A: submit spawns the call and waits for it, not for the app id ----

def test_submit_uses_spawn_only_and_returns_call_id():
    r = _detached(0, "View run at https://modal.com/apps/me/main/ap-Spawn001\n" + SPAWN_LINE)
    app = BR.submit_modal("3D-05", "/b/3D-05-黑白奶牛猫", "L40S", r, sleep=lambda s: None)
    assert app == "ap-Spawn001" and app.call_id == "fc-01ABCdef"
    run = [c for c in r.calls if c[1:3] == ["run", "--detach"]][0]
    assert "--spawn-only" in run


def test_submit_waits_for_spawn_line_not_app_id():
    r = _detached(0, SPAWN_LINE)
    BR.submit_modal("3D-05", "/b/3D-05-x", "L40S", r, sleep=lambda s: None)
    import re
    pat = re.compile(r.waits[0])
    assert pat.search(SPAWN_LINE)
    assert not pat.search("View run at https://modal.com/apps/me/main/ap-Spawn001\n")


def test_client_exit_before_spawn_is_an_error():
    # 3D-05 run 1: the app id was printed, the image was built, then the client was gone before `.remote()`.
    r = _detached(1, "View run at https://modal.com/apps/me/main/ap-19VCDN\nBuilt image im-X in 11.88s\n")
    try:
        BR.submit_modal("3D-05", "/b/3D-05-x", "L40S", r, sleep=lambda s: None)
    except BR.SubmitError as exc:
        assert "before the render was spawned" in str(exc)
    else:
        raise AssertionError("expected SubmitError")


def test_run_detached_returns_on_spawn_and_lets_client_exit(tmp_path):
    log = tmp_path / "3D-05.log"
    code = "import time; print('ap-NEW1', flush=True); time.sleep(0.5); print('[SPAWNED] fc-Z9 app=ap-NEW1', flush=True)"
    rc, text = BR.SubprocessRunner().run_detached([sys.executable, "-c", code], str(log), BR._SPAWN.pattern,
                                                  timeout=30, exit_grace=10)
    assert rc == 0 and "fc-Z9" in text


def _pending_state(tmp_path, log_text):
    b = tmp_path / "batch"
    (b / "3D-05-x").mkdir(parents=True)
    st = BatchState.load(str(b))
    st.set_result("3D-05", "clip", {"verdict": "PASS"})
    st.advance("3D-05", "clip_checked")
    log = tmp_path / "3D-05.log"
    log.write_text(log_text, encoding="utf-8")
    import time
    st.get("3D-05")["render"] = {"channel": "modal", "gpu": "L40S", "app_id": None,
                                 "pending": {"log": str(log), "offset": 0, "since": time.time()}}
    st.save()
    return st


def test_recover_pending_needs_the_spawn_line(tmp_path):
    st = _pending_state(tmp_path, "View run at https://modal.com/apps/me/main/ap-OnlyApp\n")
    BR._recover_pending(st, "3D-05")
    e = st.get("3D-05")
    assert e["stage"] == "clip_checked" and e["render"]["pending"]          # still waiting, not "rendering"


def test_recover_pending_takes_call_id(tmp_path):
    st = _pending_state(tmp_path, "View run at https://modal.com/apps/me/main/ap-Spawn001\n" + SPAWN_LINE)
    BR._recover_pending(st, "3D-05")
    e = st.get("3D-05")
    assert e["stage"] == "rendering" and e["render"]["app_id"] == "ap-Spawn001"
    assert e["render"]["call_id"] == "fc-01ABCdef"


def test_modal_entry_has_spawn_only():
    src = open(os.path.join(ROOT, "pipeline", "modal_app.py"), encoding="utf-8").read()
    assert "spawn_only: bool = False" in src and "fn.spawn(" in src and "SPAWN_MARK" in src
    assert MA.SPAWN_MARK == "[SPAWNED]"


# ---- B: a cancelled input is recorded ----

class InputCancellation(BaseException):
    pass


def test_interrupt_status_names_cancellation():
    assert MA.interrupt_status(InputCancellation("Input was cancelled by user")) == "cancelled"
    assert MA.interrupt_status(RuntimeError("boom")) == "failed"


def test_cancelled_run_is_recorded(tmp_path):
    log = tmp_path / "modal_spend.json"
    MA.record_interrupted_run(str(log), "3D-05", "L40S", 1200.0, InputCancellation("x"))
    runs = [r for m in json.load(open(log))["months"].values() for r in m["runs"]]
    assert runs and runs[-1]["status"] == "cancelled" and runs[-1]["episode"] == "3D-05"


def test_impl_catches_base_exceptions():
    src = open(os.path.join(ROOT, "pipeline", "modal_app.py"), encoding="utf-8").read()
    body = src.split("def _run_episode_modal_impl(", 1)[1].split("out_ep_dir = ", 1)[0]
    assert "except BaseException as exc:" in body and "record_interrupted_run(" in body


# ---- C: an app that left `modal app list` with no video is checked, not left as "rendering" ----

def _rendering_state(tmp_path, app_id):
    b = tmp_path / "batch"
    (b / "3D-05-x").mkdir(parents=True)
    st = BatchState.load(str(b))
    st.set_result("3D-05", "clip", {"verdict": "PASS"})
    st.advance("3D-05", "clip_checked")
    st.get("3D-05")["render"] = {"channel": "modal", "gpu": "L40S", "app_id": app_id, "folder": "3D-05-x"}
    st.advance("3D-05", "rendering", app_id)
    st.save()
    return st


def test_poll_unlisted_stopped_app_fails_with_stop_info(tmp_path):
    st = _rendering_state(tmp_path, "ap-Gone")
    r = SpawnRunner(info={"ap-Gone": {"lifecycle": {"state": "stopped", "stopped_at": "2026-12-07T14:13:54",
                                                     "stopped_by": None}}})
    assert BR.poll(st, r)["3D-05"] == "failed"
    assert st.get("3D-05")["render"]["stop_info"]["state"] == "stopped"


def test_poll_stopped_app_records_who_stopped_it(tmp_path):
    st = _rendering_state(tmp_path, "ap-Stop")
    r = SpawnRunner(apps={"ap-Stop": "stopped"},
                    info={"ap-Stop": {"lifecycle": {"state": "stopped", "stopped_by": "gavin"}}})
    assert BR.poll(st, r)["3D-05"] == "failed"
    assert st.get("3D-05")["render"]["stop_info"]["stopped_by"] == "gavin"


def test_poll_unlisted_app_without_info_stays_running(tmp_path):
    st = _rendering_state(tmp_path, "ap-Unknown")
    assert BR.poll(st, SpawnRunner())["3D-05"] == "running"
