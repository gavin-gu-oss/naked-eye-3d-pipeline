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
from pipeline.modal_app import VOL_OUTPUTS_NAME, VOL_SOURCES_NAME, estimate_modal_cost_usd, record_modal_spend

BACKOFF_SEC = (120, 240, 480, 960)
WARN_FRACTION = 0.80
_APP = re.compile(r"\bap-[A-Za-z0-9]+")
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class SubmitError(RuntimeError):
    pass


class SubprocessRunner:
    def __init__(self, modal_bin="modal"):
        self.modal_bin = modal_bin

    def run(self, argv):
        argv = [self.modal_bin] + list(argv[1:]) if argv and argv[0] == "modal" else list(argv)
        p = subprocess.run(argv, capture_output=True, text=True)
        return p.returncode, (p.stdout or "") + (p.stderr or "")

    def run_detached(self, argv, log_path, wait_for, timeout=180):
        """
        Start `modal run --detach` in its own session with output to `log_path` and return as soon as `wait_for`
        appears (rc 0, the process keeps running; the detached app survives it) or the process exits (its rc).
        `modal run --detach` itself only returns when the remote render ends, so it must not be waited on.
        """
        argv = [self.modal_bin] + list(argv[1:]) if argv and argv[0] == "modal" else list(argv)
        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
        log = open(log_path, "ab")
        proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        pat = re.compile(wait_for)
        t0 = time.time()
        text = ""
        while time.time() - t0 < timeout:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
            if pat.search(text):
                return 0, text
            if proc.poll() is not None:
                return proc.returncode, text
            time.sleep(2)
        return None, text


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


def submit_modal(ep, folder, gpu, runner, sleep=time.sleep, log_dir=None):
    """Upload the episode folder and start a detached render (log in `_batch/logs/<ep>.log`); returns the app id."""
    name = os.path.basename(os.path.normpath(folder))
    log_path = os.path.join(log_dir or os.path.join(os.path.dirname(os.path.normpath(folder)), "_batch", "logs"),
                            f"{ep}.log")
    rc, out = runner.run(["modal", "volume", "put", "--force", VOL_SOURCES_NAME, folder, f"/{name}"])
    if rc != 0:
        raise SubmitError(f"{ep}: volume upload failed (rc={rc}): {out[-300:]}")
    argv = ["modal", "run", "--detach", os.path.join(_REPO, "pipeline", "modal_app.py"), "--episode", ep,
            "--gpu", gpu, "--force", "--source-folder", name]
    for attempt in range(len(BACKOFF_SEC) + 1):
        rc, out = runner.run_detached(argv, log_path, _APP.pattern)
        m = _APP.search(out or "")
        if rc == 0 and m:
            return m.group(0)
        if "RESOURCE_EXHAUSTED" in (out or "") and attempt < len(BACKOFF_SEC):
            sleep(BACKOFF_SEC[attempt])
            continue
        break
    raise SubmitError(f"{ep}: modal run failed (rc={rc}): {(out or '')[-300:]}")


def render_batch(state, gpu="L40S", max_parallel=4, runner=None, spend_log=None, spent_usd=None, per_ep=None,
                 cap=MODAL_MONTHLY_BUDGET_USD, sleep=time.sleep):
    """
    Plan and submit: `clip_checked` episodes (not protected) not yet assigned are split between Modal and Colab by
    budget; Modal ones are submitted while fewer than `max_parallel` are rendering. Safe to call again.
    """
    runner = runner or SubprocessRunner()
    spend_log = spend_log or os.path.join(state.batch_dir, "_logs", "modal_spend.json")
    spent = max(month_spent(spend_log), float(spent_usd or 0.0))
    per_ep = float(per_ep) if per_ep else measured_cost_per_ep(spend_log)

    fresh = [ep for ep in state.episodes()
             if state.get(ep)["stage"] == "clip_checked" and ep not in PROTECTED_EPISODES
             and not state.get(ep).get("render")]
    queued_modal = [ep for ep in state.episodes() if (state.get(ep).get("render") or {}).get("channel") == "modal"
                    and state.get(ep)["stage"] == "clip_checked"]
    committed = spent + per_ep * (len(queued_modal) + sum(
        1 for ep in state.episodes() if state.get(ep)["stage"] == "rendering"
        and (state.get(ep).get("render") or {}).get("channel") == "modal"))
    to_modal, to_colab = split_budget(fresh, committed, cap, per_ep)
    for ep in to_modal:
        state.get(ep)["render"] = {"channel": "modal", "gpu": gpu, "app_id": None}
    for ep in to_colab:
        state.get(ep)["render"] = {"channel": "colab", "gpu": "L4"}

    colab_all = [ep for ep in state.episodes() if (state.get(ep).get("render") or {}).get("channel") == "colab"
                 and state.get(ep)["stage"] == "clip_checked"]
    qdir = os.path.join(state.batch_dir, "_batch")
    os.makedirs(qdir, exist_ok=True)
    with open(os.path.join(qdir, "colab_queue.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(colab_all) + ("\n" if colab_all else ""))

    running = sum(1 for ep in state.episodes() if state.get(ep)["stage"] == "rendering"
                  and (state.get(ep).get("render") or {}).get("result") not in ("done", "failed"))
    submitted, errors = [], {}
    for ep in [e for e in state.episodes() if (state.get(e).get("render") or {}).get("channel") == "modal"
               and state.get(e)["stage"] == "clip_checked"]:
        if running >= max_parallel:
            break
        folder = os.path.dirname(state.get(ep).get("clip_path") or "") or _folder_of(state, ep)
        try:
            app = submit_modal(ep, folder, gpu, runner, sleep=sleep)
        except SubmitError as exc:
            errors[ep] = str(exc)
            state.get(ep)["render"]["error"] = str(exc)
            continue
        state.get(ep)["render"].update({"app_id": app, "submitted_at": int(time.time()),
                                        "folder": os.path.basename(folder)})
        state.advance(ep, "rendering", app)
        submitted.append(ep)
        running += 1
    state.save()
    projected = spent + per_ep * len(to_modal)
    return {"modal": to_modal, "colab": to_colab, "submitted": submitted, "errors": errors,
            "colab_episodes_line": " ".join(colab_all), "spent_usd": round(spent, 4), "per_ep_usd": per_ep,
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


def _volume_has(runner, folder_name, filename):
    rc, out = runner.run(["modal", "volume", "ls", VOL_OUTPUTS_NAME, f"/{folder_name}", "--json"])
    rows = _json(out) if rc == 0 else None
    if not isinstance(rows, list):
        return False
    for r in rows:
        n = _norm(r) if isinstance(r, dict) else {"filename": r}
        if os.path.basename(str(n.get("filename") or n.get("path") or "")) == filename:
            return True
    return False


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
        s = states.get(rd.get("app_id"), "")
        if s.startswith("stop"):
            ok = _volume_has(runner, rd.get("folder") or os.path.basename(_folder_of(state, ep)),
                             channel_output_filename(ep, "modal", rd.get("gpu", "L40S")))
            res[ep] = "done" if ok else "failed"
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
