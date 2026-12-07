"""
OutFrame-GG v4.20.0 — batch render dispatch for the 3D series.

Modal first (L40S, `modal run --detach`, at most `max_parallel` at once, monthly cap unchanged at $30); episodes the
remaining budget cannot cover go to the Colab L4 queue (`_batch/colab_queue.txt`, run by Muse in the official
notebook). Nothing is downgraded on failure. Every Modal call goes through a `runner` (argv list, never a shell
string), so dispatch, backoff and budget are tested without Modal.
"""
import json
import os
import re
import subprocess
import time

from pipeline.config import (
    MODAL_MONTHLY_BUDGET_USD,
    PROTECTED_EPISODES,
    channel_output_filename,
    measured_cost_per_ep,
)
from pipeline.modal_app import (
    VOL_OUTPUTS_NAME,
    VOL_SOURCES_NAME,
    estimate_modal_cost_usd,
    parse_preflight_output,
    SPAWN_MARK,
    record_modal_spend,
)

BACKOFF_SEC = (120, 240, 480, 960)
PENDING_GIVEUP_SEC = 900          # a pending submit with no id and no new log output after this may be resubmitted
WARN_FRACTION = 0.80
_APP = re.compile(r"\bap-[A-Za-z0-9]+")
# v4.28.1: the render is submitted with `--spawn-only`; this line means the call exists on Modal (see modal_app).
_SPAWN = re.compile(re.escape(SPAWN_MARK) + r" (fc-[A-Za-z0-9]+)(?: app=(ap-[A-Za-z0-9]+))?")
SUBMIT_WAIT_SEC = 900             # image build + repo mount upload come before the spawn line
CLIENT_EXIT_GRACE_SEC = 60


class Submitted(str):
    """The app id (a str, as before) with the spawned call id attached."""

    def __new__(cls, app_id, call_id=None):
        obj = super().__new__(cls, app_id)
        obj.call_id = call_id
        return obj
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SubmitError(RuntimeError):
    pass


class SubmitPending(RuntimeError):
    """The app id did not appear in time; the submit may still be starting (look in the log before resubmitting)."""


class SubprocessRunner:
    def __init__(self, modal_bin="modal"):
        self.modal_bin = modal_bin

    def run(self, argv):
        argv = [self.modal_bin] + list(argv[1:]) if argv and argv[0] == "modal" else list(argv)
        p = subprocess.run(argv, capture_output=True, text=True)
        return p.returncode, (p.stdout or "") + (p.stderr or "")

    def run_detached(self, argv, log_path, wait_for, timeout=180, exit_grace=0):
        """
        Start `modal run --detach` in its own session with output appended to `log_path` and return as soon as
        `wait_for` appears in the new output (rc 0, the process keeps running; the detached app survives it) or the
        process exits (its rc); (None, text) on timeout. v4.28.1: after a match, wait up to `exit_grace` s for the
        client to exit on its own (a `--spawn-only` client is done once the call is spawned). Only output written after this call is searched, so an id
        from an earlier run in the same log is never picked up. `modal run --detach` itself only returns when the
        remote render ends, so it must not be waited on.
        """
        argv = [self.modal_bin] + list(argv[1:]) if argv and argv[0] == "modal" else list(argv)
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        offset = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        with open(log_path, "ab") as log:
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        pat = re.compile(wait_for)
        t0 = time.time()
        text = ""
        while time.time() - t0 < timeout:
            text = read_log_since(log_path, offset)
            if pat.search(text):
                t1 = time.time()
                while exit_grace and proc.poll() is None and time.time() - t1 < exit_grace:
                    time.sleep(1)
                return 0, read_log_since(log_path, offset)
            if proc.poll() is not None:
                return proc.returncode, read_log_since(log_path, offset)
            time.sleep(2)
        return None, text


def read_log_since(log_path, offset):
    try:
        with open(log_path, "rb") as f:
            f.seek(int(offset))
            return f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def month_spent(spend_log_path):
    """This month's recorded Modal spend; a missing log or a new month counts as $0."""
    import datetime

    key = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m")
    try:
        with open(spend_log_path, "r", encoding="utf-8") as f:
            return float(json.load(f).get("months", {}).get(key, {}).get("total_usd", 0.0))
    except (OSError, ValueError):
        return 0.0


def split_budget(episodes, spent, cap, per_ep):
    """(modal, colab): as many episodes as fit with spent + k * per_ep <= cap go to Modal, in order."""
    k = 0
    while k < len(episodes) and round(spent + (k + 1) * per_ep, 4) <= round(cap, 4):
        k += 1
    return list(episodes[:k]), list(episodes[k:])


def _norm(d):
    return {re.sub(r"[\s_]", "", str(k)).lower(): v for k, v in d.items()}


def submit_modal(ep, folder, gpu, runner, sleep=time.sleep, log_dir=None, on_start=None):
    """
    Upload the episode folder and start a detached render (log in `_batch/logs/<ep>.log`); returns the app id.
    `on_start(log_path, offset)` runs right before each start, so the caller can save that a submit is in flight.
    Raises SubmitPending when no id appeared in time (the render may still start), SubmitError when it failed.
    """
    name = os.path.basename(os.path.normpath(folder))
    log_path = os.path.join(log_dir or os.path.join(os.path.dirname(os.path.normpath(folder)), "_batch", "logs"),
                            f"{ep}.log")
    rc, out = runner.run(["modal", "volume", "put", "--force", VOL_SOURCES_NAME, folder, f"/{name}"])
    if rc != 0:
        raise SubmitError(f"{ep}: volume upload failed (rc={rc}): {out[-300:]}")
    argv = ["modal", "run", "--detach", os.path.join(_REPO, "pipeline", "modal_app.py"), "--episode", ep,
            "--gpu", gpu, "--force", "--source-folder", name, "--spawn-only"]
    for attempt in range(len(BACKOFF_SEC) + 1):
        offset = os.path.getsize(log_path) if os.path.isfile(log_path) else 0
        if on_start:
            on_start(log_path, offset)
        rc, out = runner.run_detached(argv, log_path, _SPAWN.pattern, timeout=SUBMIT_WAIT_SEC,
                                      exit_grace=CLIENT_EXIT_GRACE_SEC)
        sp = _SPAWN.search(out or "")
        if rc == 0 and sp:
            app = sp.group(2) or (_APP.search(out or "") or [None])[0]
            if app:
                return Submitted(app, sp.group(1))
        if rc is None:
            raise SubmitPending(f"{ep}: the render was not spawned within {SUBMIT_WAIT_SEC} s; see {log_path}")
        if "RESOURCE_EXHAUSTED" in (out or "") and attempt < len(BACKOFF_SEC):
            sleep(BACKOFF_SEC[attempt])
            continue
        break
    if _APP.search(out or "") and not _SPAWN.search(out or ""):
        raise SubmitError(f"{ep}: the Modal client exited (rc={rc}) before the render was spawned; nothing is "
                          f"running, safe to resubmit: {(out or '')[-300:]}")
    raise SubmitError(f"{ep}: modal run failed (rc={rc}): {(out or '')[-300:]}")


def preflight_remote(jobs, folders, runner, scratch_dir, fps_sample=4.0):
    """
    v4.26: run the raw-clip preflight on a Modal T4. Uploads each episode folder to the sources volume (the same
    path the render uses), runs `preflight_clips_modal_t4` once for all jobs and returns its result dict
    ({"reports": {ep: report}, "elapsed_sec", "est_cost_usd", ...}). Raises SubmitError when anything fails, so the
    caller can fall back to the CPU path.
    """
    t0 = time.time()
    for folder in folders:
        name = os.path.basename(os.path.normpath(folder))
        t = time.time()
        rc, out = runner.run(["modal", "volume", "put", "--force", VOL_SOURCES_NAME, folder, f"/{name}"])
        if rc != 0:
            raise SubmitError(f"{name}: volume upload failed (rc={rc}): {(out or '')[-300:]}")
        print(f"check-clips: uploaded {name} in {time.time() - t:.0f} s", flush=True)
    upload_sec = time.time() - t0
    os.makedirs(scratch_dir, exist_ok=True)
    result_path = os.path.join(scratch_dir, "preflight-remote.json")
    if os.path.isfile(result_path):
        os.remove(result_path)
    argv = ["modal", "run", "-w", result_path,
            os.path.join(_REPO, "pipeline", "modal_app.py") + "::preflight_clips_modal_t4",
            "--jobs-json", json.dumps(jobs, ensure_ascii=False), "--fps-sample", str(float(fps_sample))]
    t1 = time.time()
    rc, out = runner.run(argv)
    run_sec = time.time() - t1
    res = None
    if os.path.isfile(result_path):
        with open(result_path, "r", encoding="utf-8") as f:
            res = _json(f.read())
    res = res or parse_preflight_output(out)
    if rc != 0 or not isinstance(res, dict) or not isinstance(res.get("reports"), dict):
        raise SubmitError(f"remote preflight failed (rc={rc}): {(out or '')[-300:]}")
    missing = [j["ep"] for j in jobs if j["ep"] not in res["reports"]]
    if missing:
        raise SubmitError(f"remote preflight returned no report for {missing}")
    res["upload_sec"], res["run_sec"] = round(upload_sec, 1), round(run_sec, 1)
    res["image_built"] = "Building image" in (out or "")
    return res


def volume_month_spent(runner, scratch_dir):
    """This month's spend from the renderer's own log on the outputs volume (all batches, all callers)."""
    os.makedirs(scratch_dir, exist_ok=True)
    tmp = os.path.join(scratch_dir, "modal_spend.volume.json")
    try:
        rc, _ = runner.run(["modal", "volume", "get", "--force", VOL_OUTPUTS_NAME, "/_logs/modal_spend.json", tmp])
    except Exception:
        return 0.0
    return month_spent(tmp) if rc == 0 and os.path.isfile(tmp) else 0.0


def _num(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    try:
        return float(str(v).replace("$", "").replace(",", "").strip())
    except (TypeError, ValueError):
        return None


def _row_cost(row):
    """Cost of one billing row: a numeric `cost`, else the sum of a per-resource `cost` mapping."""
    n = _norm(row) if isinstance(row, dict) else {}
    c = n.get("cost")
    if isinstance(c, dict):
        return sum(x for x in (_num(v) for v in c.values()) if x is not None)
    x = _num(c)
    return x if x is not None else 0.0


def billing_month_spent(runner):
    """
    v4.28: this month's real Modal spend from `modal billing report --for "this month" -r h --json` (hourly, so
    today counts up to the last full hour). None when the report cannot be read. The renderer's own log misses
    golden-bench runs and container overhead (2026-12-07: log $7.71, bill $13.12).
    """
    try:
        rc, out = runner.run(["modal", "billing", "report", "--for", "this month", "-r", "h", "--json"])
    except Exception:
        return None
    rows = _json(out) if rc == 0 else None
    if isinstance(rows, dict):
        rows = next((v for v in rows.values() if isinstance(v, list)), None)
    if not isinstance(rows, list):
        return None
    return round(sum(_row_cost(r) for r in rows), 4)


def _recover_pending(state, ep):
    """A submit that timed out: take its app id from the new log output, keep waiting, or allow a resubmit."""
    rd = state.get(ep).get("render") or {}
    pend = rd.get("pending")
    if not pend:
        return
    text = read_log_since(pend["log"], pend.get("offset", 0))
    sp = _SPAWN.search(text)
    app = (sp.group(2) or (_APP.search(text) or [None])[0]) if sp else None
    if app:
        # v4.28.1: only a spawned call counts; an app id alone may belong to a client that died before spawning
        rd.update({"app_id": app, "call_id": sp.group(1), "pending": None})
        state.advance(ep, "rendering", app + " (recovered from log)")
    elif not text.strip() or time.time() - float(pend.get("since", 0)) > PENDING_GIVEUP_SEC:
        rd["pending"] = None                         # nothing started (or gave up): may be submitted again


def render_batch(state, gpu="L40S", max_parallel=4, runner=None, spend_log=None, spent_usd=None, per_ep=None,
                 cap=MODAL_MONTHLY_BUDGET_USD, sleep=time.sleep):
    """
    Plan and submit `clip_checked` episodes (not protected). Every run re-splits the episodes not yet started
    between Modal and Colab against the current budget (Colab-queued ones stay on Colab: Muse may be running them),
    then submits Modal ones while fewer than `max_parallel` are rendering. State is saved before and after every
    submit, so an interrupted run never loses an app id and never starts an episode twice.
    """
    runner = runner or SubprocessRunner()
    spend_log = spend_log or os.path.join(state.batch_dir, "_logs", "modal_spend.json")
    scratch = os.path.join(state.batch_dir, "_batch")
    billed = billing_month_spent(runner)
    logged = max(month_spent(spend_log), volume_month_spent(runner, scratch))
    spent = max(logged, float(billed or 0.0), float(spent_usd or 0.0))
    per_ep = float(per_ep) if per_ep else measured_cost_per_ep(spend_log)

    for ep in state.episodes():
        _recover_pending(state, ep)
    state.save()

    def rd(ep):
        return state.get(ep).get("render") or {}

    in_flight = [ep for ep in state.episodes() if rd(ep).get("channel") == "modal" and (
        (state.get(ep)["stage"] == "rendering") or rd(ep).get("pending"))]
    fresh = [ep for ep in state.episodes()
             if state.get(ep)["stage"] == "clip_checked" and ep not in PROTECTED_EPISODES
             and rd(ep).get("channel") != "colab" and not rd(ep).get("pending")]
    committed = spent + per_ep * len(in_flight)
    to_modal, to_colab = split_budget(fresh, committed, cap, per_ep)
    for ep in to_modal:
        state.get(ep)["render"] = {"channel": "modal", "gpu": gpu, "app_id": None}
    for ep in to_colab:
        state.get(ep)["render"] = {"channel": "colab", "gpu": "L4"}

    colab_all = [ep for ep in state.episodes() if rd(ep).get("channel") == "colab"
                 and state.get(ep)["stage"] == "clip_checked"]
    os.makedirs(scratch, exist_ok=True)
    with open(os.path.join(scratch, "colab_queue.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(colab_all) + ("\n" if colab_all else ""))
    state.save()

    running = sum(1 for ep in in_flight if rd(ep).get("result") not in ("done", "failed"))
    submitted, errors, pending = [], {}, []
    for ep in to_modal:
        if running >= max_parallel:
            break
        folder = _folder_of(state, ep)

        def on_start(log_path, offset, ep=ep):
            rd(ep)["pending"] = {"log": log_path, "offset": int(offset), "since": time.time()}
            state.save()

        try:
            app = submit_modal(ep, folder, gpu, runner, sleep=sleep, on_start=on_start)
        except SubmitPending as exc:
            pending.append(ep)
            errors[ep] = str(exc)
            running += 1
            state.save()
            continue
        except SubmitError as exc:
            errors[ep] = str(exc)
            rd(ep).update({"error": str(exc), "pending": None})
            state.save()
            continue
        rd(ep).update({"app_id": str(app), "call_id": getattr(app, "call_id", None), "pending": None, "error": None,
                       "submitted_at": int(time.time()),
                       "folder": os.path.basename(folder)})
        state.advance(ep, "rendering", str(app))
        state.save()
        submitted.append(ep)
        running += 1
    state.save()
    projected = committed + per_ep * len(submitted)
    return {"modal": to_modal, "colab": to_colab, "submitted": submitted, "pending": pending, "errors": errors,
            "colab_episodes_line": " ".join(colab_all), "spent_usd": round(spent, 4), "per_ep_usd": per_ep,
            "billed_usd": billed, "logged_usd": round(logged, 4),
            "warn_80": projected >= WARN_FRACTION * cap}


def _folder_of(state, ep):
    for entry in sorted(os.listdir(state.batch_dir)):
        if entry == ep or entry.startswith(ep + "-"):
            full = os.path.join(state.batch_dir, entry)
            if os.path.isdir(full):
                return full
    raise SubmitError(f"{ep}: episode folder not found in {state.batch_dir}")


def _json(out):
    try:
        return json.loads(out)
    except (TypeError, ValueError):
        return None


_U_ESCAPES = re.compile(r"(?:\\u[0-9a-fA-F]{4})+")


def _unescape_name(name):
    """
    v4.27.1: `modal volume ls --json` returns non-ASCII names with literal `\\uXXXX` escapes still in the string
    (`3D-04-\\u6700\\u7ec8...mp4`). Decode those runs (surrogate pairs included) and NFC-normalise, so the name can
    be compared with ours; a backslash that is not part of a `\\uXXXX` run is left alone.
    """
    import unicodedata

    def dec(m):
        raw = m.group(0).encode("ascii").decode("unicode_escape")
        return raw.encode("utf-16", "surrogatepass").decode("utf-16")

    return unicodedata.normalize("NFC", _U_ESCAPES.sub(dec, str(name)))


def _volume_has(runner, folder_name, filename):
    import unicodedata

    rc, out = runner.run(["modal", "volume", "ls", VOL_OUTPUTS_NAME, f"/{folder_name}", "--json"])
    rows = _json(out) if rc == 0 else None
    if not isinstance(rows, list):
        return False
    want = unicodedata.normalize("NFC", filename)
    for r in rows:
        n = _norm(r) if isinstance(r, dict) else {"filename": r}
        if _unescape_name(os.path.basename(str(n.get("filename") or n.get("path") or ""))) == want:
            return True
    return False


def app_stop_info(runner, app_id):
    """v4.28.1: {"state", "stopped_at", "stopped_by"} from `modal app info <id> --json`, or None when unavailable."""
    if not app_id:
        return None
    try:
        rc, out = runner.run(["modal", "app", "info", str(app_id), "--json"])
    except Exception:
        return None
    data = _json(out) if rc == 0 else None
    life = data.get("lifecycle") if isinstance(data, dict) else None
    if not isinstance(life, dict):
        return None
    return {"state": str(life.get("state") or "").lower(), "stopped_at": life.get("stopped_at"),
            "stopped_by": life.get("stopped_by")}


def poll(state, runner):
    """{ep: running|done|failed} for Modal episodes that are rendering (app stopped + final mp4 on the volume)."""
    rc, out = runner.run(["modal", "app", "list", "--json"])
    rows = _json(out) if rc == 0 else None
    states = {}
    for r in rows if isinstance(rows, list) else []:
        n = _norm(r)
        states[str(n.get("appid") or "")] = str(n.get("state") or "").lower()
    res = {}
    for ep in state.episodes():
        e = state.get(ep)
        rd = e.get("render") or {}
        if e["stage"] != "rendering" or rd.get("channel") != "modal":
            continue
        s = states.get(rd.get("app_id"))
        if s is None or s.startswith("stop"):
            # stopped, or aged out of `modal app list` (it only lists recent apps): the volume decides
            ok = _volume_has(runner, rd.get("folder") or os.path.basename(_folder_of(state, ep)),
                             channel_output_filename(ep, "modal", rd.get("gpu", "L40S")))
            if not ok:
                # v4.28.1: ask Modal how the app ended (an unlisted app was left "rendering" forever before), and
                # keep who stopped it: a user name means `modal app stop` / the dashboard, none means it ended
                info = app_stop_info(runner, rd.get("app_id"))
                if info:
                    rd["stop_info"] = info
                    if s is None and info.get("state", "").startswith("stop"):
                        s = info["state"]
            res[ep] = "done" if ok else ("failed" if s is not None else "running")
            if res[ep] != "running":
                rd["result"] = res[ep]
        else:
            res[ep] = "running"
    state.save()
    return res


def collect(state, runner, spend_log=None):
    """Download finished Modal outputs, record their spend, and pick up Colab outputs; returns {ep: stage}."""
    spend_log = spend_log or os.path.join(state.batch_dir, "_logs", "modal_spend.json")
    poll(state, runner)
    out = {}
    for ep in state.episodes():
        e = state.get(ep)
        rd = e.get("render") or {}
        if rd.get("channel") == "modal" and e["stage"] == "rendering" and rd.get("result") == "done":
            folder = _folder_of(state, ep)
            rc, msg = runner.run(["modal", "volume", "get", "--force", VOL_OUTPUTS_NAME,
                                  f"/{os.path.basename(folder)}", state.batch_dir])
            gpu = rd.get("gpu", "L40S")
            need = [channel_output_filename(ep, "modal", gpu), f"{ep}-quality-summary.json",
                    f"{ep}-frame-qc-Modal-{gpu}.json", f"{ep}-render-manifest-Modal-{gpu}.json"]
            missing = [n for n in need if not os.path.isfile(os.path.join(folder, n))]
            if rc != 0 or missing:
                rd["error"] = f"download incomplete (rc={rc}): missing {missing}"
                out[ep] = e["stage"]
                continue
            with open(os.path.join(folder, f"{ep}-quality-summary.json"), "r", encoding="utf-8") as f:
                elapsed = float(json.load(f).get("elapsed_sec", 0.0))
            record_modal_spend(spend_log, ep, gpu, elapsed)
            rd["usd"] = estimate_modal_cost_usd(elapsed, gpu=gpu)
            rd["elapsed_sec"] = elapsed
            state.advance(ep, "rendered", "modal")
        elif rd.get("channel") == "modal" and e["stage"] == "rendering" and rd.get("result") == "failed":
            rd["error"] = "Modal app stopped without a finished video"
        elif rd.get("channel") == "colab" and e["stage"] == "clip_checked":
            if os.path.isfile(os.path.join(_folder_of(state, ep), channel_output_filename(ep, "colab"))):
                state.advance(ep, "rendered", "colab")
        out[ep] = e["stage"]
    state.save()
    return out
