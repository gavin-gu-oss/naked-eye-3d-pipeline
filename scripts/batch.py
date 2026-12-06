#!/usr/bin/env python3
"""
OutFrame-GG v4.20.0 — 3D batch production.

One batch = one series folder with one sub-folder per episode (`3D-XX-...`). Run the commands in order; each one
reads and updates `<batch>/_batch/status.json`, skips work it has already done, and can be run again after an
interruption.

  python3 scripts/batch.py check-frames  <batch>          # Gemini's first frames -> _batch/首帧预检.jpg
  python3 scripts/batch.py check-prompts <batch>          # Block A rules         -> _batch/提示词检查.md
  python3 scripts/batch.py approve       <batch> 3D-26 3D-27 [--override "<Gavin Gu原话>"]
  #   Muse generates the raw clips (3D-XX-初版成片.mp4) from the approved first frames and prompts
  python3 scripts/batch.py check-clips   <batch>          #                       -> _batch/原片预检.md
  python3 scripts/batch.py render        <batch>          # Modal (up to the $30 cap), overflow -> Colab queue
  python3 scripts/batch.py status        <batch>
  python3 scripts/batch.py collect       <batch>
  python3 scripts/batch.py report        <batch>          #                       -> _batch/批次报告.md

First-frame preflight runs on CPU (BiRefNet + Depth Anything V2 Small, the pinned models of
scripts/source_preflight.py). v4.26: the raw-clip preflight runs the same models on a Modal T4 (`--where`).
"""
import argparse
import os
import subprocess
import sys

import cv2
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from pipeline.batch_state import STATE_DIR, BatchState, discover_episodes  # noqa: E402
from pipeline.frame_check import evaluate_first_frame, render_frame_sheet  # noqa: E402
from pipeline.prompt_check import check_prompt  # noqa: E402
from pipeline.rules_3d import BREAK_WINDOW_SEC  # noqa: E402

MODEL_FACTORY = None          # tests install a fake; None = the real pinned models
RUNNER_FACTORY = None         # tests install a fake Modal runner
_PRE_CLIP = ("new", "frame_checked", "prompt_checked")


def make_models(args):
    if MODEL_FACTORY is not None:
        return MODEL_FACTORY(args)
    from scripts.source_preflight import Models
    return Models(device=getattr(args, "device", None), biref_size=getattr(args, "biref_size", 1024))


def _sig(path):
    st = os.stat(path)
    return [os.path.basename(path), int(st.st_mtime), int(st.st_size)]


def _unchanged(entry, gate, path, force):
    old = entry["results"].get(gate)
    return (not force) and old is not None and path is not None and old.get("input") == _sig(path)


def _missing(name, detail):
    return {"verdict": "FAIL", "score": 0.0, "checks": [{"check": name, "level": "fail", "detail": detail,
                                                         "value": None}]}


def _selected(eps, args):
    want = set(getattr(args, "episodes", None) or [])
    return [ep for ep in sorted(eps) if not want or ep in want]


def _outdir(batch_dir, *parts):
    d = os.path.join(batch_dir, STATE_DIR, *parts)
    os.makedirs(d, exist_ok=True)
    return d


def _imread(path):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def _imwrite(path, img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(path)


def _print_report(ep, rep):
    print(f"{ep}: {rep['verdict']} ({rep['score']}/10)")
    for c in rep["checks"]:
        if c["level"] in ("fail", "warn"):
            print(f"   [{c['level'].upper()}] {c['check']}: {c['detail']}")


def cmd_check_frames(args):
    st = BatchState.load(args.batch_dir)
    eps = discover_episodes(args.batch_dir)
    models, items, masks = None, [], {}
    for ep in _selected(eps, args):
        e, f = st.get(ep), eps[ep]["frame"]
        if f is None:
            st.set_result(ep, "frame", _missing("frame_missing", f"no {ep}-首帧.jpg / .png in the folder"))
        elif not _unchanged(e, "frame", f, args.force):
            bgr = _imread(f)
            if bgr is None:
                st.set_result(ep, "frame", _missing("frame_unreadable", f"cannot read {os.path.basename(f)}"))
            else:
                models = models or make_models(args)
                mask = masks[ep] = models.mask(bgr)
                rep = evaluate_first_frame(bgr, mask, models.depth_map(bgr))
                rep["input"] = _sig(f)
                st.set_result(ep, "frame", rep)
                if st.reopen_if_changed(ep, "frame"):
                    print(f"{ep}: first frame changed after approval -> needs approval again")
        rep = e["results"]["frame"]
        if e["stage"] == "new":
            st.advance(ep, "frame_checked", rep["verdict"])
        _print_report(ep, rep)
        if f is not None and rep.get("input"):
            bgr = _imread(f)
            if bgr is not None:
                items.append((ep, bgr, masks[ep] if ep in masks else _bbox_mask(bgr, rep), rep))
    st.save()
    if items:
        out = os.path.join(_outdir(args.batch_dir), "首帧预检.jpg")
        render_frame_sheet(items, out + ".tmp.jpg")
        os.replace(out + ".tmp.jpg", out)
        print(f"-> {out}")
    return 0


def _bbox_mask(bgr, rep):
    """Sheet outline for a frame skipped as unchanged: its stored subject box (no model run)."""
    m = np.zeros(bgr.shape[:2], bool)
    if rep.get("bbox"):
        x0, y0, x1, y1 = rep["bbox"]
        m[y0:y1, x0:x1] = True
    return m


def cmd_check_prompts(args):
    st = BatchState.load(args.batch_dir)
    eps = discover_episodes(args.batch_dir)
    lines = ["# 提示词检查", "", "| 集 | 结果 | 分数 | 问题 |", "|---|---|---|---|"]
    for ep in _selected(eps, args):
        e, info = st.get(ep), eps[ep]
        p = info["prompt"]
        if p is None:
            why = (f"prompt_missing (Google Doc — save as {ep}-视频提示词.md)" if info["prompt_gdoc"]
                   else f"prompt_missing (no {ep}-视频提示词.md)")
            st.set_result(ep, "prompt", _missing("prompt_missing", why))
        elif not _unchanged(e, "prompt", p, args.force):
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
                rep = check_prompt(fh.read(), ep, e["results"].get("frame"))
            rep["input"] = _sig(p)
            st.set_result(ep, "prompt", rep)
            if st.reopen_if_changed(ep, "prompt"):
                print(f"{ep}: prompt changed after approval -> needs approval again")
        rep = e["results"]["prompt"]
        if e["stage"] in ("new", "frame_checked"):
            st.advance(ep, "prompt_checked", rep["verdict"])
        _print_report(ep, rep)
        issues = "<br>".join(f"{c['level'].upper()} {c['check']}: {c['detail']}" for c in rep["checks"]
                             if c["level"] in ("fail", "warn")) or "—"
        lines.append(f"| {ep} | {rep['verdict']} | {rep['score']} | {issues.replace('|', '/')} |")
    st.save()
    out = os.path.join(_outdir(args.batch_dir), "提示词检查.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


def cmd_hook(args):
    """v4.25: release cut per rendered episode — a 2 s hook from the break-out into the lean-in, then the film."""
    from pipeline.hook import make_release
    st = BatchState.load(args.batch_dir)
    rc = 0
    for ep in st.episodes():
        e = st.get(ep)
        if e["stage"] != "rendered":
            continue
        folder = _folder_for(args.batch_dir, ep)
        try:
            info = make_release(folder, ep)
        except (FileNotFoundError, subprocess.CalledProcessError) as exc:
            print(f"{ep}: no release cut — {exc}")
            rc = 1
            continue
        e["results"]["release"] = {"path": os.path.basename(info["path"]), "window": info["window"],
                                   "pop_start_sec": info["pop_start_sec"]}
        print(f"{ep}: 发布版 {os.path.basename(info['path'])} (hook {info['window'][0]}–{info['window'][1]} s)")
    st.save()
    return rc


def _folder_for(batch_dir, ep):
    for d in sorted(os.listdir(batch_dir)):
        p = os.path.join(batch_dir, d)
        if os.path.isdir(p) and (d == ep or d.startswith(ep + "-")):
            return p
    raise FileNotFoundError(f"{ep}: no episode folder in {batch_dir}")


def cmd_plan(args):
    from pipeline.config import SERIES_NAME, series_plan
    plan = series_plan(args.first, args.last)
    print(f"{SERIES_NAME} {args.first}..{args.last}: episode | cat | frame")
    for ep, cat, tech in plan:
        print(f"{ep} | {cat} | {tech}")
    print()
    print(f"本次：{args.first} 到 {args.last}，出场猫依次为：{'、'.join(c for _, c, _ in plan)}。按任务书生产。")
    return 0


def cmd_import_gemini(args):
    from pipeline.gemini_import import parse_reply, write_episodes
    with open(args.reply, "r", encoding="utf-8") as f:
        items = parse_reply(f.read())
    if not items:
        print("import-gemini: no '=== 3D-XX | subject | scene ===' blocks found")
        return 1
    try:
        written = write_episodes(args.batch_dir, items, check_cast=not args.any_cast)
    except ValueError as exc:
        print(f"import-gemini: REFUSED — {exc}. Ask Gemini to redo these episodes with the planned cat "
              f"(see `batch.py plan`), or pass --any-cast if Gavin Gu changed the cast himself.")
        return 1
    for ep in written:
        it = next(i for i in items if i["ep"] == ep)
        print(f"{ep}: {it['subject']} / {it['scene']} — prompt and caption written; save the first frame as "
              f"{ep}-首帧.jpg (or the next -vN)")
    return 0


def cmd_approve(args):
    st = BatchState.load(args.batch_dir)
    if args.auto:
        approved, regen = st.auto_approve()
        for ep in approved:
            print(f"{ep}: approved (auto)")
        for ep, gates in regen:
            print(f"{ep}: REGENERATE — FAIL in {gates}; ask Gemini for a new version (-v2/-v3), then check again")
        st.save()
        return 0
    if not args.ep:
        print("approve: name the episodes, or use --auto")
        return 2
    rc = 0
    for ep in args.ep:
        try:
            st.approve(ep, args.override)
            print(f"{ep}: approved" + (f" (override: {args.override})" if args.override else ""))
        except ValueError as exc:
            print(f"{ep}: REFUSED — {exc}")
            rc = 1
    st.save()
    return rc


def _episode_tech(folder, ep):
    """The frame the episode will be rendered with: outframe_config.json `tech`, else the series template."""
    import json

    from pipeline.config import series_tech
    for name in ("outframe_config.json", "planb_config.json"):
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    t = json.load(f).get("tech")
                if t:
                    return str(t).upper()
            except (OSError, ValueError):
                pass
    return series_tech(ep)


def _thumbs(clip, times=(1.0, 4.0, 6.0, 8.5), w=180):
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(max(0, n - 1), int(t * fps)))
        ok, fr = cap.read()
        if ok:
            h = int(round(fr.shape[0] * w / fr.shape[1]))
            tiles.append(cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA))
    cap.release()
    if not tiles:
        return None
    h = min(t.shape[0] for t in tiles)
    return np.hstack([t[:h] for t in tiles])


def _remote_preflight_ok(args):
    """v4.26: `--where auto` uses Modal when a runner is installed (tests) or the modal CLI is on PATH."""
    import shutil

    if RUNNER_FACTORY is not None:
        return True
    if MODEL_FACTORY is not None:                 # tests with fake local models and no fake runner
        return False
    return shutil.which(getattr(args, "modal_bin", "modal") or "modal") is not None


def _store_clip_result(st, ep, clip, rep, batch_dir):
    rep["input"] = _sig(clip)
    st.set_result(ep, "clip", rep)
    th = _thumbs(clip)
    if th is not None:
        _imwrite(os.path.join(_outdir(batch_dir, "clips"), f"{ep}.jpg"), th)
    if rep["verdict"] == "FAIL":
        st.advance(ep, "rejected", "clip FAIL: " + ", ".join(
            c["check"] for c in rep["checks"] if c["level"] == "fail"))
    else:
        st.advance(ep, "clip_checked", rep["verdict"])


def cmd_check_clips(args):
    """
    v4.26: clips that need a check go to one Modal T4 run (a few minutes for a batch; the CPU path took about an
    hour per clip). `--where local` keeps the CPU path; `--where auto` (default) falls back to it when Modal is not
    available. Every finished episode is saved at once, so a restart never repeats a finished check.
    """
    from scripts.source_preflight import check_clip

    st = BatchState.load(args.batch_dir)
    eps = discover_episodes(args.batch_dir)
    shown, todo = [], []
    for ep in _selected(eps, args):
        e, info = st.get(ep), eps[ep]
        if e["stage"] in _PRE_CLIP:
            continue                                   # not approved yet
        if e["stage"] not in ("approved", "clip_checked", "rejected"):
            continue                                   # already rendering or later
        if info["clip"] is None:
            print(f"{ep}: waiting for {ep}-初版成片.mp4")
            continue
        shown.append(ep)
        if not _unchanged(e, "clip", info["clip"], args.force):
            todo.append(ep)

    techs = {ep: args.tech or _episode_tech(eps[ep]["folder"], ep) for ep in todo}
    remote = {}
    if todo and args.where != "local":
        if _remote_preflight_ok(args):
            from pipeline.batch_render import preflight_remote
            from pipeline.modal_app import PREFLIGHT_GPU

            jobs = [{"ep": ep, "folder": os.path.basename(eps[ep]["folder"]),
                     "clip": os.path.relpath(eps[ep]["clip"], eps[ep]["folder"]),
                     "frame": os.path.relpath(eps[ep]["frame"], eps[ep]["folder"]) if eps[ep]["frame"] else None,
                     "tech": techs[ep]} for ep in todo]
            print(f"check-clips: {len(todo)} clip(s) on Modal {PREFLIGHT_GPU} ({', '.join(todo)}) ...", flush=True)
            try:
                res = preflight_remote(jobs, [eps[ep]["folder"] for ep in todo], _runner(args),
                                       _outdir(args.batch_dir), args.fps_sample)
                remote = res["reports"]
                print(f"check-clips: Modal {PREFLIGHT_GPU} done in {res.get('elapsed_sec', 0):.0f} s, "
                      f"about ${float(res.get('est_cost_usd') or 0):.3f}", flush=True)
            except Exception as exc:
                if args.where == "modal":
                    print(f"check-clips: Modal preflight FAILED — {exc}")
                    return 1
                print(f"check-clips: Modal preflight unavailable ({exc}); falling back to the local CPU (slow)")
        elif args.where == "modal":
            print("check-clips: --where modal, but the modal CLI is not available")
            return 1
        else:
            print("check-clips: modal CLI not found; checking on the local CPU (slow)")

    models = None
    for ep in todo:
        rep = remote.get(ep)
        if rep is None:
            models = models or make_models(args)
            rep = check_clip(eps[ep]["clip"], models, techs[ep], args.fps_sample, BREAK_WINDOW_SEC,
                             first_frame=eps[ep]["frame"], progress=ep)
        _store_clip_result(st, ep, eps[ep]["clip"], rep, args.batch_dir)
        st.save()                                      # checkpoint: a restart skips finished episodes

    lines = ["# 原片预检", "", "| 集 | 原片 | 结果 | 分数 | 问题 | 关键帧 |", "|---|---|---|---|---|---|"]
    for ep in shown:
        rep = st.get(ep)["results"]["clip"]
        _print_report(ep, rep)
        issues = "<br>".join(f"{c['level'].upper()} {c['check']}: {c['detail']}" for c in rep["checks"]
                             if c["level"] in ("fail", "warn")) or "—"
        lines.append(f"| {ep} | {os.path.basename(eps[ep]['clip'])} | {rep['verdict']} | {rep['score']} | "
                     f"{issues.replace('|', '/')} | ![](clips/{ep}.jpg) |")
    st.save()
    out = os.path.join(_outdir(args.batch_dir), "原片预检.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"-> {out}")
    return 0


def _runner(args):
    if RUNNER_FACTORY is not None:
        return RUNNER_FACTORY(args)
    from pipeline.batch_render import SubprocessRunner
    return SubprocessRunner(getattr(args, "modal_bin", "modal"))


def cmd_render(args):
    from pipeline.batch_render import render_batch

    st = BatchState.load(args.batch_dir)
    res = render_batch(st, gpu=args.gpu, max_parallel=args.max_parallel, runner=_runner(args),
                       spent_usd=args.spent_usd)
    print(f"Modal: this month ${res['spent_usd']:.2f} spent, about ${res['per_ep_usd']:.2f} per episode, "
          f"cap $30 — {len(res['modal'])} new to Modal, {len(res['colab'])} new to Colab")
    for ep in res["submitted"]:
        print(f"  submitted {ep}: {st.get(ep)['render']['app_id']}")
    for ep, err in res["errors"].items():
        print(f"  FAILED to submit {ep}: {err}")
    if res["warn_80"]:
        print("  WARNING: this month's Modal spend reaches 80% of the $30 cap")
    if res["colab_episodes_line"]:
        print("Colab L4 queue (paste into the notebook's EPISODES, BASE_DIR = this batch folder):")
        print(f"  {res['colab_episodes_line']}")
    return 1 if res["errors"] else 0


def cmd_status(args):
    from pipeline.batch_render import poll

    st = BatchState.load(args.batch_dir)
    try:
        live = poll(st, _runner(args))
    except Exception as exc:  # Modal unreachable: still show the stored state
        print(f"(Modal status unavailable: {exc})")
        live = {}
    for ep in st.episodes():
        e = st.get(ep)
        rd = e.get("render") or {}
        extra = f" {rd.get('channel', '')} {rd.get('app_id') or ''} {live.get(ep, '')}".rstrip()
        print(f"{ep:8s} {e['stage']:15s}{extra}")
    return 0


def cmd_collect(args):
    from pipeline.batch_render import collect

    st = BatchState.load(args.batch_dir)
    res = collect(st, _runner(args))
    for ep, stage in res.items():
        err = (st.get(ep).get("render") or {}).get("error")
        print(f"{ep}: {stage}" + (f" — {err}" if err else ""))
    return 0


def cmd_report(args):
    import json

    from pipeline.batch_report import build_report, render_report_md

    st = BatchState.load(args.batch_dir)
    rep = build_report(st)
    d = _outdir(args.batch_dir)
    with open(os.path.join(d, "批次报告.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, ensure_ascii=False, indent=1)
    md = render_report_md(rep)
    with open(os.path.join(d, "批次报告.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    return 0


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, models=False):
        p.add_argument("batch_dir")
        p.add_argument("--episodes", nargs="*", default=None, help="only these episodes (default: all)")
        p.add_argument("--force", action="store_true", help="check again even if the input file did not change")
        if models:
            p.add_argument("--device", default=None)
            p.add_argument("--biref-size", type=int, default=1024)

    common(sub.add_parser("check-frames", help="first-frame preflight"), models=True)
    common(sub.add_parser("check-prompts", help="Block A prompt checks"))
    p = sub.add_parser("hook", help="release cut (2 s hook + film) for every rendered episode -> <ep>-发布版.mp4")
    p.add_argument("batch_dir")
    p = sub.add_parser("plan", help="series cast and frame for a range of episodes, plus the sentence for Gemini")
    p.add_argument("first")
    p.add_argument("last")
    p = sub.add_parser("import-gemini", help="split Gemini's saved reply into episode folders (prompt + caption)")
    p.add_argument("batch_dir")
    p.add_argument("reply")
    p.add_argument("--any-cast", action="store_true", help="skip the series cast check (only when Gavin Gu changed it)")
    p = sub.add_parser("approve", help="approve episodes (named, or --auto: every episode with no FAIL)")
    p.add_argument("batch_dir")
    p.add_argument("ep", nargs="*")
    p.add_argument("--auto", action="store_true", help="v4.21 no-look flow: approve all PASS/WARN episodes, "
                   "list FAIL ones for regeneration")
    p.add_argument("--override", default=None, help="Gavin Gu's own words, required to approve a FAIL")
    p = sub.add_parser("check-clips", help="raw-clip preflight for approved episodes")
    common(p, models=True)
    p.add_argument("--tech", default=None, help="frame scheme for every episode (default: each episode's own "
                   "outframe_config.json tech, else the series template)")
    p.add_argument("--fps-sample", type=float, default=4.0)
    p.add_argument("--where", choices=("auto", "modal", "local"), default="auto",
                   help="v4.26: where to run the models — auto (default): Modal T4, else the local CPU; "
                   "modal: Modal only; local: CPU only (about an hour per clip on a small cloud machine)")
    p.add_argument("--modal-bin", default="modal")
    p = sub.add_parser("render", help="submit clip-checked episodes: Modal up to the $30 cap, overflow to Colab")
    p.add_argument("batch_dir")
    p.add_argument("--gpu", default="L40S")
    p.add_argument("--max-parallel", type=int, default=4)
    p.add_argument("--spent-usd", type=float, default=None,
                   help="this month's Modal spend from the Modal dashboard, if higher than the local spend log")
    p.add_argument("--modal-bin", default="modal")
    for name, h in (("status", "show each episode's stage and live Modal state"),
                    ("collect", "download finished renders and pick up Colab outputs")):
        p = sub.add_parser(name, help=h)
        p.add_argument("batch_dir")
        p.add_argument("--modal-bin", default="modal")
    p = sub.add_parser("report", help="write _batch/批次报告.md and .json")
    p.add_argument("batch_dir")
    return ap


COMMANDS = {
    "check-frames": cmd_check_frames,
    "check-prompts": cmd_check_prompts,
    "plan": cmd_plan,
    "hook": cmd_hook,
    "import-gemini": cmd_import_gemini,
    "approve": cmd_approve,
    "check-clips": cmd_check_clips,
    "render": cmd_render,
    "status": cmd_status,
    "collect": cmd_collect,
    "report": cmd_report,
}


def main(argv=None):
    args = build_parser().parse_args(argv)
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
