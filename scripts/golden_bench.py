#!/usr/bin/env python3
"""
OutFrame-GG golden-sample regression bench (v4.17.0, rules revised in v4.18.0).

The golden set is a fixed list of real source clips (golden/golden_samples.json). Videos live on Google Drive and in the
Modal volume, never in git. This script does four things and never spends GPU money on its own:

  verify  --src DIR                     check every golden file in DIR (searched recursively) against size + sha256
  stage   --src DIR --out DIR           copy the sources into the volume layout (one folder per sample), print upload cmds
  plan    [--gpu L40S] [--tier core]    print the render commands; channel order Modal -> Colab, Kaggle T4 only with
                                        --approve-kaggle-t4 (T4 switches models, so its numbers are not comparable)
  check   --outputs DIR [--baseline F]  read the renders, apply the acceptance rules + baseline comparison, write a
                                        report; exit code 1 when a core sample fails or regresses
  freeze  --results F                   turn a passing results file into the new golden/baseline.json

Typical loop:
  python3 scripts/golden_bench.py verify --src ~/Downloads/黄金样片
  python3 scripts/golden_bench.py stage --src ~/Downloads/黄金样片 --out ./golden_stage   (prints the upload lines:
  modal volume put outframe-sources <folder> /_golden/<folder>, once per sample)
  python3 scripts/golden_bench.py plan                         (copy-paste the modal run lines)
  modal volume get outframe-outputs /<folder> ./golden_out/    (after the runs)
  python3 scripts/golden_bench.py check --outputs ./golden_out --gpu L40S
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

GOLDEN_MANIFEST = os.path.join(_REPO_ROOT, "golden", "golden_samples.json")
GOLDEN_BASELINE = os.path.join(_REPO_ROOT, "golden", "baseline.json")
VOLUME_SUBDIR = "_golden"            # golden folders sit under /_golden/ in the Modal sources volume (never top-level)
RESULTS_SCHEMA = "outframe-golden-results/1"
DIMENSIONS = (
    "subject_completeness", "background_false_positive", "subject_miss", "edge_precision", "fine_detail",
    "temporal_consistency", "popout_accuracy", "spatial_occlusion", "source_fidelity", "lighting_shadow",
    "sharpness", "composite_naturalness",
)


# ----------------------------------------------------------------------------------------------------------- manifest
def load_manifest(path=GOLDEN_MANIFEST):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    validate_manifest(m)
    return m


def validate_manifest(m):
    """Raise ValueError on anything that would make a bench run ambiguous."""
    if m.get("schema") != "outframe-golden/1":
        raise ValueError(f"unknown golden schema {m.get('schema')!r}")
    ids, folders = set(), set()
    for s in m.get("samples", []):
        for key in ("id", "episode", "tier", "drive_folder", "files", "expected_pop_window_sec"):
            if key not in s:
                raise ValueError(f"sample {s.get('id')} misses '{key}'")
        if s["id"] in ids:
            raise ValueError(f"duplicate sample id {s['id']}")
        if s["drive_folder"] in folders:
            raise ValueError(f"duplicate folder {s['drive_folder']}")
        if not s["drive_folder"].startswith(f"{s['episode']}-"):
            raise ValueError(f"{s['id']}: folder must start with '{s['episode']}-' so the pipeline maps it to the preset")
        if s["tier"] not in ("core", "stress"):
            raise ValueError(f"{s['id']}: tier must be core|stress")
        src = s["files"].get("source") or {}
        if src.get("name") != f"{s['episode']}-初版成片.mp4":
            raise ValueError(f"{s['id']}: source must be named '{s['episode']}-初版成片.mp4' (pipeline raw-clip rule)")
        for fk in ("source", "first_frame"):
            sha = (s["files"].get(fk) or {}).get("sha256", "")
            if len(sha) != 64:
                raise ValueError(f"{s['id']}: {fk} sha256 missing")
        lo, hi = s["expected_pop_window_sec"]
        if not 0 <= lo < hi:
            raise ValueError(f"{s['id']}: bad expected_pop_window_sec")
        ids.add(s["id"])
        folders.add(s["drive_folder"])
    if not ids:
        raise ValueError("golden manifest has no samples")
    return True


def select_samples(m, tier="all", ids=None):
    out = []
    for s in m["samples"]:
        if ids and s["id"] not in ids:
            continue
        if tier != "all" and s["tier"] != tier:
            continue
        out.append(s)
    return out


# ------------------------------------------------------------------------------------------------------------ files
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _index_dir(root):
    idx = {}
    for dp, _dn, fns in os.walk(root):
        for fn in fns:
            idx.setdefault(fn, []).append(os.path.join(dp, fn))
    return idx


def verify_files(m, src_dir, samples=None):
    """Return list of {id, kind, name, status, path} with status ok|missing|size_mismatch|sha_mismatch."""
    idx = _index_dir(src_dir)
    rows = []
    for s in samples or m["samples"]:
        for kind in ("source", "first_frame"):
            meta = s["files"][kind]
            cands = idx.get(meta["name"], [])
            # prefer the copy inside the sample's own folder when several samples share a file name
            cands.sort(key=lambda p: (s["drive_folder"] not in p, p))
            row = {"id": s["id"], "kind": kind, "name": meta["name"], "path": cands[0] if cands else None}
            if not cands:
                row["status"] = "missing"
            elif meta.get("bytes") and os.path.getsize(cands[0]) != meta["bytes"]:
                row["status"] = "size_mismatch"
            elif sha256_file(cands[0]) != meta["sha256"]:
                row["status"] = "sha_mismatch"
            else:
                row["status"] = "ok"
            rows.append(row)
    return rows


def stage_files(m, src_dir, out_dir, samples=None):
    rows = verify_files(m, src_dir, samples)
    bad = [r for r in rows if r["status"] != "ok"]
    if bad:
        raise RuntimeError(f"refusing to stage, files not verified: {bad}")
    by_id = {s["id"]: s for s in (samples or m["samples"])}
    staged = []
    for r in rows:
        folder = os.path.join(out_dir, by_id[r["id"]]["drive_folder"])
        os.makedirs(folder, exist_ok=True)
        dst = os.path.join(folder, r["name"])
        if not os.path.exists(dst) or sha256_file(dst) != by_id[r["id"]]["files"][r["kind"]]["sha256"]:
            shutil.copy2(r["path"], dst)
        staged.append(dst)
    return staged


# ------------------------------------------------------------------------------------------------------------- plan
def build_plan(samples, channel="modal", gpu="L40S", approve_kaggle_t4=False):
    """Render commands for the golden set. Kaggle T4 needs explicit approval (different matting model on T4)."""
    channel = channel.lower()
    cmds = []
    if channel == "kaggle" and not approve_kaggle_t4:
        raise PermissionError("Kaggle T4 renders switch models; pass --approve-kaggle-t4 after the owner agreed")
    for s in samples:
        if channel == "modal":
            cmds.append(f"modal run pipeline/modal_app.py --episode {s['episode']} --gpu {gpu} --force "
                        f"--source-folder '{VOLUME_SUBDIR}/{s['drive_folder']}'")
        elif channel == "colab":
            cmds.append(f"python3 scripts/outframe_render.py --episodes {s['episode']} "
                        f"--base-dir '<golden_root>' --bgm-dir '<_BGM库>' --force   # base-dir holds only {s['drive_folder']}")
        elif channel == "kaggle":
            cmds.append(f"python3 scripts/outframe_render.py --episodes {s['episode']} --base-dir '<golden_root>' "
                        f"--bgm-dir '<_BGM库>' --force --allow-t4   # T4: results stored apart, never vs L40S baseline")
        else:
            raise ValueError(f"unknown channel {channel}")
    return cmds


# ------------------------------------------------------------------------------------------------------------ check
def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _find(folder, names):
    for n in names:
        p = os.path.join(folder, n)
        if os.path.isfile(p):
            return p
    return None


def collect_sample(sample, outputs_dir, channel="modal", gpu="L40S"):
    """Read one sample's render outputs and flatten the numbers the bench cares about."""
    from pipeline.config import channel_output_filename

    ep = sample["episode"]
    folder = os.path.join(outputs_dir, sample["drive_folder"])
    if not os.path.isdir(folder):                      # also accept a flat download of the folder contents
        folder = outputs_dir
    man_p = _find(folder, [channel_output_filename(ep, channel, gpu, "manifest"), f"{ep}-render-manifest.json"])
    qs_p = _find(folder, [f"{ep}-quality-summary.json"])
    failed_p = _find(folder, [f"{ep}-render-manifest-FAILED.json"])
    res = {"id": sample["id"], "episode": ep, "tier": sample["tier"], "folder": sample["drive_folder"]}
    if not man_p or not qs_p:
        res["status"] = "hard_qc_failed" if failed_p else "missing_outputs"
        return res
    man, qs = _load_json(man_p), _load_json(qs_p)
    pop = man.get("pop") or {}
    guard = pop.get("contact_guard") or {}
    fs = qs.get("final_score") or {}
    gate = (qs.get("quality_gate") or {}).get("metrics") or {}
    res.update({
        "status": "rendered",
        "pipeline_version": qs.get("pipeline_version"),
        "pipeline_git_sha": qs.get("pipeline_git_sha"),
        "source_sha256": qs.get("source_sha256"),
        "output_sha256": (man.get("outputs") or {}).get("output_sha256"),
        "total_frames": qs.get("total_frames"),
        "overall_grade": fs.get("overall_grade"),
        "avg_score_12d": fs.get("avg_score_12d"),
        "min_score_12d": fs.get("min_score_12d"),
        "active_pop_avg_score_12d": gate.get("active_pop_avg_score_12d"),
        "quality_gate": (qs.get("quality_gate") or {}).get("status"),
        "dimension_averages": qs.get("dimension_averages") or {},
        "initial_suspect_frames": qs.get("initial_suspect_frames"),
        "remaining_suspect_frames": qs.get("remaining_suspect_frames"),
        "visible_suspect_frames": qs.get("visible_suspect_frames"),
        "pop_flicker_frames": (max(len(qs.get("pop_flicker_frames") or []),
                                   len((qs.get("delivery_qc") or {}).get("pop_flicker_frames") or []))
                               if qs.get("pop_flicker_frames") is not None else None),
        "delivery_pop_flicker_frames": len((qs.get("delivery_qc") or {}).get("pop_flicker_frames") or [])
                                       if qs.get("delivery_qc") else None,
        "worst_window_avg": (qs.get("worst_window") or {}).get("avg"),
        "worst_window": qs.get("worst_window"),
        "pop_mode": pop.get("pop_mode"),
        "pop_start_sec": pop.get("pop_start_sec"),
        "pop_trigger_sec": (pop.get("candidates_start_sec") or {}).get(pop.get("pop_mode")),
        "pop_guard_moved": bool(guard.get("moved_on")),
        "pop_transitions": pop.get("pop_transitions"),
        "ghost_frames_before": guard.get("ghost_frames_before"),
        "ghost_frames_after": guard.get("ghost_frames_after"),
        "elapsed_sec": qs.get("elapsed_sec"),
    })
    return res


# v4.20.0: two identical runs can land a few suspects or a few tenths apart (v4.19 G01: 13 vs 3 visible suspects).
# A sample that fails only by this much is re-rendered once instead of failing the bench.
GREY_MARGIN = {"visible_suspects": 3, "worst_window": 0.3}


def evaluate_sample(res, sample, manifest, baseline=None):
    """
    Return (verdict, failures, warnings). verdict: pass | fail | rerun | report (stress / report_only samples never
    fail). `rerun` (v4.20): every failure is within GREY_MARGIN of its threshold, so render it once more.
    """
    acc = manifest["global_acceptance"]
    tol = manifest["regression_tolerance"]
    fails, warns, grey = [], [], []
    if res.get("status") != "rendered":
        fails.append(f"status:{res.get('status')}")
    else:
        src_sha = sample["files"]["source"]["sha256"]
        if res.get("source_sha256") and res["source_sha256"] != src_sha:
            fails.append("source_sha256_mismatch")
        if res.get("total_frames") not in (None, manifest["delivery_spec"]["frames"]):
            fails.append(f"total_frames:{res.get('total_frames')}")
        g = res.get("ghost_frames_after")
        if g is None:
            warns.append("ghost_frames_after_unreported")
        elif g > acc["ghost_frames_after_max"]:
            fails.append(f"ghost_frames_after:{g}")
        t = res.get("pop_transitions")
        if t is not None and t > acc["pop_transitions_max"]:
            fails.append(f"pop_transitions:{t}")
        ps = res.get("pop_start_sec")
        lo, hi = sample["expected_pop_window_sec"]
        # v4.18.0: the window is about the chosen break-out moment. When the contact guard moved the start earlier
        # (the subject already touched the frame), judge the trigger time and report the move as a warning.
        judged = res.get("pop_trigger_sec") if res.get("pop_guard_moved") and res.get("pop_trigger_sec") is not None else ps
        if judged is None or not (lo <= judged <= hi):
            fails.append(f"pop_start_sec:{judged} not in [{lo},{hi}]")
        elif judged != ps:
            warns.append(f"pop_moved_by_contact_guard:{res.get('pop_trigger_sec')}s->{ps}s")
        lead = acc.get("min_pop_lead_sec")
        if ps is not None and lead is not None and ps < lead:
            warns.append(f"no_build_up:pop starts at {ps}s (<{lead}s), subject already over the frame")
        avg = res.get("avg_score_12d")
        if avg is None or avg < acc["min_avg_score_12d"]:
            fails.append(f"avg_score_12d:{avg}<{acc['min_avg_score_12d']}")
        ap = res.get("active_pop_avg_score_12d")
        if ap is not None and ap < acc["min_active_pop_avg_score_12d"]:
            fails.append(f"active_pop_avg:{ap}<{acc['min_active_pop_avg_score_12d']}")
        # v4.18.0: only suspects in frames where the matte is drawn over the frame can be seen; v4.17 counted
        # pre-pop frames (G03: 15 of 21) and whiskers cut off by the threshold (G01 / G02: 12-13 each).
        vs = res.get("visible_suspect_frames")
        rs = vs if vs is not None else res.get("remaining_suspect_frames")
        cap = acc.get("visible_suspect_frames_max", acc.get("remaining_suspect_frames_max"))
        if rs is not None and cap is not None and rs > cap:
            fails.append(f"visible_suspects:{rs}>{cap}" if vs is not None else f"remaining_suspects:{rs}>{cap}")
            if rs <= cap + GREY_MARGIN["visible_suspects"]:
                grey.append(fails[-1])
        ww = res.get("worst_window_avg")
        if ww is not None and acc.get("min_worst_1s_avg") is not None and ww < acc["min_worst_1s_avg"]:
            w = res.get("worst_window") or {}
            fails.append(f"worst_1s_window:{ww}<{acc['min_worst_1s_avg']}@{w.get('start_frame')}-{w.get('end_frame')}")
            if ww >= acc["min_worst_1s_avg"] - GREY_MARGIN["worst_window"] - 1e-9:
                grey.append(fails[-1])
        pf = res.get("pop_flicker_frames")
        if pf is not None and acc.get("pop_flicker_frames_max") is not None and pf > acc["pop_flicker_frames_max"]:
            fails.append(f"pop_flicker_frames:{pf}>{acc['pop_flicker_frames_max']}")

        base = (baseline or {}).get("samples", {}).get(res["id"]) if baseline else None
        if base and base.get("status") == "rendered":
            def _drop(key):
                a, b = res.get(key), base.get(key)
                return (b - a) if (a is not None and b is not None) else None
            d = _drop("avg_score_12d")
            if d is not None and d > tol["avg_score_12d_drop_fail"]:
                fails.append(f"regress:avg_score_12d -{d:.2f}")
            d = _drop("active_pop_avg_score_12d")
            if d is not None and d > tol["active_pop_avg_drop_fail"]:
                fails.append(f"regress:active_pop_avg -{d:.2f}")
            for k in DIMENSIONS:
                a, b = (res.get("dimension_averages") or {}).get(k), (base.get("dimension_averages") or {}).get(k)
                if a is not None and b is not None and b - a > tol["dimension_drop_warn"]:
                    warns.append(f"regress:{k} -{b - a:.2f}")
            key = "visible_suspect_frames" if (res.get("visible_suspect_frames") is not None and
                                               base.get("visible_suspect_frames") is not None) else "remaining_suspect_frames"
            a, b = res.get(key), base.get(key)
            if a is not None and b is not None and a - b > tol["remaining_suspects_increase_fail"]:
                label = "visible_suspects" if key == "visible_suspect_frames" else "remaining_suspects"
                fails.append(f"regress:{label} +{a - b}")
            a, b = res.get("pop_start_sec"), base.get("pop_start_sec")
            if a is not None and b is not None and abs(a - b) > tol["pop_start_shift_warn_sec"]:
                warns.append(f"pop_start_shift:{a - b:+.2f}s")
            a, b = res.get("elapsed_sec"), base.get("elapsed_sec")
            if a and b and (a - b) / b > tol["elapsed_increase_warn_ratio"]:
                warns.append(f"slower:{(a - b) / b:+.0%}")
        elif baseline is not None:
            warns.append("no_baseline_for_sample")

    report_only = sample.get("report_only") or sample["tier"] == "stress"
    if report_only:
        return "report", fails, warns
    if fails and len(grey) == len(fails):
        return "rerun", fails, warns
    return ("fail" if fails else "pass"), fails, warns


def run_check(manifest, outputs_dir, channel="modal", gpu="L40S", baseline=None, samples=None):
    rows = []
    for s in samples or manifest["samples"]:
        res = collect_sample(s, outputs_dir, channel, gpu)
        verdict, fails, warns = evaluate_sample(res, s, manifest, baseline)
        res.update({"verdict": verdict, "failures": fails, "warnings": warns})
        rows.append(res)
    core = [r for r in rows if r["tier"] == "core"]
    if core and all(r["verdict"] == "pass" for r in core):
        overall = "pass"
    elif core and all(r["verdict"] in ("pass", "rerun") for r in core):
        overall = "rerun"
    else:
        overall = "fail"
    by_id = {s["id"]: s for s in (samples or manifest["samples"])}
    reruns = [r["id"] for r in rows if r["verdict"] == "rerun"]
    rerun_commands = [c.replace("modal run ", "modal run --detach ", 1)
                      for c in build_plan([by_id[i] for i in reruns], channel=channel, gpu=gpu)] if (
        reruns and channel == "modal") else []
    return {
        "schema": RESULTS_SCHEMA,
        "set_version": manifest["set_version"],
        "channel": channel,
        "gpu": gpu,
        "baseline_used": bool(baseline),
        "overall": overall,
        "rerun_commands": rerun_commands,
        "samples": {r["id"]: r for r in rows},
    }


def render_markdown(results):
    lines = [f"# Golden bench · set {results['set_version']} · {results['channel']}/{results['gpu']} · "
             f"**{results['overall'].upper()}**", "",
             "| id | ep | tier | verdict | 12D avg | pop avg | worst 1s | visible suspects (all) | pop flicker | pop start | "
             "ghost before→after | notes |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results["samples"].values():
        notes = "; ".join(r.get("failures", []) + [f"(w) {w}" for w in r.get("warnings", [])]) or "—"
        lines.append(f"| {r['id']} | {r['episode']} | {r['tier']} | {r['verdict']} | {r.get('avg_score_12d', '—')} | "
                     f"{r.get('active_pop_avg_score_12d', '—')} | {r.get('worst_window_avg', '—')} | "
                     f"{r.get('visible_suspect_frames', '—')} ({r.get('remaining_suspect_frames', '—')}) | "
                     f"{r.get('pop_flicker_frames', '—')} | "
                     f"{r.get('pop_start_sec', '—')} | {r.get('ghost_frames_before', '—')}→{r.get('ghost_frames_after', '—')} | "
                     f"{notes} |")
    return "\n".join(lines) + "\n"


def freeze_baseline(results, channel_gpu_note=None):
    if results.get("overall") != "pass":
        raise ValueError("only a passing run can become the baseline")
    keep = ("status", "pipeline_version", "pipeline_git_sha", "output_sha256", "avg_score_12d", "min_score_12d",
            "active_pop_avg_score_12d", "dimension_averages", "remaining_suspect_frames", "visible_suspect_frames",
            "worst_window_avg", "pop_flicker_frames", "pop_start_sec",
            "pop_transitions", "ghost_frames_after", "elapsed_sec")
    return {
        "schema": "outframe-golden-baseline/1",
        "set_version": results["set_version"],
        "channel": results["channel"],
        "gpu": results["gpu"],
        "note": channel_gpu_note or "compare only against runs on the same channel and GPU class",
        "samples": {k: {f: v.get(f) for f in keep} for k, v in results["samples"].items() if v.get("status") == "rendered"},
    }


# -------------------------------------------------------------------------------------------------------------- cli
def main(argv=None):
    ap = argparse.ArgumentParser(description="OutFrame-GG golden-sample regression bench")
    ap.add_argument("--manifest", default=GOLDEN_MANIFEST)
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("verify"); v.add_argument("--src", required=True)
    st = sub.add_parser("stage"); st.add_argument("--src", required=True); st.add_argument("--out", required=True)
    for p in (v, st):
        p.add_argument("--tier", default="all", choices=["all", "core", "stress"])
    pl = sub.add_parser("plan")
    pl.add_argument("--channel", default="modal", choices=["modal", "colab", "kaggle"])
    pl.add_argument("--gpu", default="L40S")
    pl.add_argument("--tier", default="core", choices=["all", "core", "stress"])
    pl.add_argument("--approve-kaggle-t4", action="store_true")
    ck = sub.add_parser("check")
    ck.add_argument("--outputs", required=True)
    ck.add_argument("--channel", default="modal")
    ck.add_argument("--gpu", default="L40S")
    ck.add_argument("--baseline", default=None, help=f"default: {GOLDEN_BASELINE} when it exists")
    ck.add_argument("--no-baseline", action="store_true")
    ck.add_argument("--save-results", default="golden_results.json")
    ck.add_argument("--report", default="golden_report.md")
    fz = sub.add_parser("freeze")
    fz.add_argument("--results", required=True)
    fz.add_argument("--out", default=GOLDEN_BASELINE)
    a = ap.parse_args(argv)
    m = load_manifest(a.manifest)

    if a.cmd == "verify":
        rows = verify_files(m, a.src, select_samples(m, a.tier))
        for r in rows:
            print(f"{r['status']:>13}  {r['id']}  {r['kind']:<11} {r['name']}")
        return 0 if all(r["status"] == "ok" for r in rows) else 1
    if a.cmd == "stage":
        staged = stage_files(m, a.src, a.out, select_samples(m, a.tier))
        folders = sorted({os.path.dirname(p) for p in staged})
        print(f"staged {len(staged)} files into {len(folders)} folders. Upload (only these, no _参考 renders):")
        for f in folders:
            print(f"  modal volume put outframe-sources '{f}' '/{VOLUME_SUBDIR}/{os.path.basename(f)}'")
        return 0
    if a.cmd == "plan":
        try:
            cmds = build_plan(select_samples(m, a.tier), a.channel, a.gpu, a.approve_kaggle_t4)
        except PermissionError as e:
            print(f"[STOP] {e}", file=sys.stderr)
            return 3
        for c in cmds:
            print(c)
        return 0
    if a.cmd == "check":
        base = None
        if not a.no_baseline:
            bp = a.baseline or (GOLDEN_BASELINE if os.path.isfile(GOLDEN_BASELINE) else None)
            if bp:
                base = _load_json(bp)
                if (base.get("channel"), str(base.get("gpu")).upper()) != (a.channel, a.gpu.upper()):
                    print(f"[WARN] baseline is {base.get('channel')}/{base.get('gpu')}, run is {a.channel}/{a.gpu}: "
                          f"skipping baseline comparison", file=sys.stderr)
                    base = None
        res = run_check(m, a.outputs, a.channel, a.gpu, base)
        with open(a.save_results, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
        md = render_markdown(res)
        with open(a.report, "w", encoding="utf-8") as f:
            f.write(md)
        print(md)
        if res.get("rerun_commands"):
            print("Within the noise margin — render these once more, then run check again:")
            for c in res["rerun_commands"]:
                print(f"  {c}")
        return 0 if res["overall"] == "pass" else 1
    if a.cmd == "freeze":
        out = freeze_baseline(_load_json(a.results))
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"baseline written: {a.out} ({len(out['samples'])} samples)")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
