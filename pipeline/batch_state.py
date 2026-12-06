"""
OutFrame-GG v4.20.0 — batch state for 3D batch production.

One batch is one series folder (e.g. `裸眼3D大系列-第二批/`) with one sub-folder per episode. `discover_episodes`
finds each episode's newest first frame, plain-text prompt and newest raw clip; `BatchState` keeps every gate result
and the stage of each episode in `<batch>/_batch/status.json`, so every command can be re-run and resumes where the
last one stopped.
"""
import datetime
import json
import os
import re
import tempfile

STAGES = ("new", "frame_checked", "prompt_checked", "approved", "clip_checked", "rendering", "rendered",
          "delivered", "rejected")
STATE_DIR = "_batch"
STATE_FILE = "status.json"
_EP_DIR = re.compile(r"^(3D-\d+)(?:-|$)")


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _latest(files, pattern):
    """Newest versioned file: (name, version) with a missing version counting as `default`."""
    best, best_v = None, -1
    for fn in files:
        m = pattern.match(fn)
        if not m:
            continue
        v = int(m.group(1)) if m.group(1) else 0
        if v > best_v:
            best, best_v = fn, v
    return best


def discover_episodes(batch_dir):
    """{ep: {"folder", "frame", "prompt", "prompt_gdoc", "clip"}} for every `3D-XX[-...]` sub-folder."""
    out = {}
    for entry in sorted(os.listdir(batch_dir)):
        folder = os.path.join(batch_dir, entry)
        m = _EP_DIR.match(entry)
        if not m or not os.path.isdir(folder):
            continue
        ep = m.group(1)
        files = sorted(os.listdir(folder))
        e = re.escape(ep)
        frame = _latest(files, re.compile(rf"^{e}-首帧(?:-v(\d+))?\.(?:jpe?g|png)$", re.I))
        clip = _latest(files, re.compile(rf"^{e}-初版成片(?:-R(\d+))?\.mp4$", re.I))
        prompt, gdoc = None, False
        for name in (f"{ep}-视频提示词.md", f"{ep}-提示词与小红书内容.md"):
            if name in files:
                prompt = name
                break
            if name + ".gdoc" in files or name.replace(".md", ".gdoc") in files:
                gdoc = True
        out[ep] = {
            "folder": os.path.abspath(folder),
            "frame": os.path.join(folder, frame) if frame else None,
            "prompt": os.path.join(folder, prompt) if prompt else None,
            "prompt_gdoc": bool(gdoc and prompt is None),
            "clip": os.path.join(folder, clip) if clip else None,
        }
    return out


class BatchState:
    def __init__(self, batch_dir, data):
        self.batch_dir = os.path.abspath(batch_dir)
        self.data = data

    @property
    def path(self):
        return os.path.join(self.batch_dir, STATE_DIR, STATE_FILE)

    @classmethod
    def load(cls, batch_dir):
        p = os.path.join(batch_dir, STATE_DIR, STATE_FILE)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {"version": 1, "batch": os.path.abspath(batch_dir), "episodes": {}}
        return cls(batch_dir, data)

    def save(self):
        d = os.path.dirname(self.path)
        os.makedirs(d, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=d, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.path)

    def episodes(self):
        return sorted(self.data["episodes"])

    def get(self, ep):
        return self.data["episodes"].setdefault(ep, {"stage": "new", "history": [], "results": {},
                                                     "override": None})

    def set_result(self, ep, gate, report):
        self.get(ep)["results"][gate] = report

    def advance(self, ep, stage, note=""):
        if stage not in STAGES:
            raise ValueError(f"unknown stage '{stage}' (valid: {STAGES})")
        e = self.get(ep)
        e["stage"] = stage
        e["history"].append({"t": _now(), "stage": stage, "note": note})

    def failed_gates(self, ep):
        return [g for g, r in self.get(ep)["results"].items() if (r or {}).get("verdict") == "FAIL"]

    def approve(self, ep, override=None):
        """
        Approve an episode after Gavin Gu looked at it. Only checked episodes (frame and prompt results present, stage
        frame_checked / prompt_checked) can be approved; a FAIL or a rejected episode needs his own words as override.
        """
        if ep not in self.data["episodes"]:
            raise ValueError(f"{ep}: unknown episode (run check-frames / check-prompts first)")
        e = self.get(ep)
        missing = [g for g in ("frame", "prompt") if g not in e["results"]]
        if missing:
            raise ValueError(f"{ep}: not checked yet ({', '.join(missing)} missing)")
        if e["stage"] == "rejected":
            if not override:
                raise ValueError(f"{ep}: rejected ({e['history'][-1]['note'] if e['history'] else ''}); "
                                 "approving it again needs --override \"<Gavin Gu原话>\"")
        elif e["stage"] not in ("frame_checked", "prompt_checked"):
            raise ValueError(f"{ep}: stage '{e['stage']}' cannot be approved")
        failed = self.failed_gates(ep)
        if failed and not override:
            raise ValueError(f"{ep}: FAIL in {failed}; approving it needs --override \"<Gavin Gu原话>\"")
        if override:
            e["override"] = override
        e["approved_inputs"] = {g: (e["results"].get(g) or {}).get("input") for g in ("frame", "prompt")}
        self.advance(ep, "approved", f"override: {override}" if override else "")

    def auto_approve(self):
        """
        v4.21 no-look flow: approve every checked episode whose first frame and prompt have no FAIL (PASS or WARN).
        Returns (approved episodes, [(episode, failed gates)] to send back to Gemini). Rejected or already approved
        episodes are left alone; a FAIL is never auto-approved.
        """
        approved, regen = [], []
        for ep in sorted(self.data["episodes"]):
            e = self.get(ep)
            if e["stage"] not in ("frame_checked", "prompt_checked"):
                continue
            if any(g not in e["results"] for g in ("frame", "prompt")):
                continue
            failed = self.failed_gates(ep)
            if failed:
                regen.append((ep, failed))
                continue
            self.approve(ep, None)
            e["approved_by"] = "auto"
            approved.append(ep)
        return approved, regen

    def reopen_if_changed(self, ep, gate):
        """A first frame or prompt that changed after approval sends the episode back for approval (before render)."""
        e = self.get(ep)
        if e["stage"] not in ("approved", "clip_checked") or not e.get("approved_inputs"):
            return False
        now = (e["results"].get(gate) or {}).get("input")
        if now == e["approved_inputs"].get(gate):
            return False
        e.pop("approved_inputs", None)
        e["override"] = None
        e.pop("render", None)
        self.advance(ep, "prompt_checked", f"{gate} changed after approval — approve again")
        return True
