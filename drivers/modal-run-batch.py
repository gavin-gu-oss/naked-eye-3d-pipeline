#!/usr/bin/env python3
"""
OutFrame-GG v4.10.0 — Modal Batch Render Driver (drivers/modal-run-batch.py).

Submits one or more episodes to Modal Serverless (pipeline/modal_app.py), enforces the $30/month
hard spend cap before dispatch, downloads finished -Modal-<GPU>.mp4 + covers + QC/manifest files
back into the local/Drive episode folders, and writes a structured summary log into _logs/.

Constraints:
  - Never touches the kept episodes (pipeline.config.PROTECTED_EPISODES: 3D-01/02/03) unless --force.
  - Never deletes any existing files in Drive or local folders.
  - Enforces $30/month budget gate (zero extra spend).

Usage:
  python3 drivers/modal-run-batch.py --episodes 3D-08 3D-09 --base-dir "/path/to/第一批25条" --bgm-dir "/path/to/_BGM库"
  python3 drivers/modal-run-batch.py --episodes 3D-08 --dry-run
"""
import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.config import (  # noqa: E402
    MODAL_EST_COST_PER_EP_USD,
    MODAL_MONTHLY_BUDGET_USD,
    MODAL_SUPPORTED_GPUS,
    PIPELINE_VERSION,
    PROTECTED_EPISODES,
    channel_output_filename,
)
from pipeline.modal_app import (  # noqa: E402
    VOL_BGM_NAME,
    VOL_OUTPUTS_NAME,
    VOL_SOURCES_NAME,
    check_modal_budget,
)


def _find_episode_dir(base_dir, ep):
    exact = os.path.join(base_dir, ep)
    if os.path.isdir(exact):
        return exact
    if os.path.isdir(base_dir):
        for entry in sorted(os.listdir(base_dir)):
            full = os.path.join(base_dir, entry)
            if os.path.isdir(full) and entry.startswith(f"{ep}-"):
                return full
    return None


def _run(cmd, dry_run=False):
    print(f"[MODAL-DRIVER][CMD] {' '.join(cmd)}", flush=True)
    if dry_run:
        return 0
    res = subprocess.run(cmd, check=False)
    return res.returncode


def plan_modal_batch(episodes, base_dir, gpu="L40S", spend_log_path=None, budget_usd=MODAL_MONTHLY_BUDGET_USD, force=False):
    """
    Pure planning helper (unit-tested):
      - Filters protected episodes unless force=True.
      - Skips episodes that already have a Modal deliverable unless force=True.
      - Enforces the $30/month budget cap based on estimated per-episode cost.
    Returns dict {runnable, skipped, budget_blocked, month_spent_usd, remaining_usd}.
    """
    allowed_any, spent, remaining = check_modal_budget(
        spend_log_path, planned_cost_usd=0.0, budget_usd=budget_usd
    )
    runnable, skipped, budget_blocked = [], [], []
    projected = spent
    for ep in episodes:
        if ep in PROTECTED_EPISODES and not force:
            skipped.append({"episode": ep, "reason": "protected_existing_deliverable"})
            continue
        ep_dir = _find_episode_dir(base_dir, ep) if base_dir else None
        if ep_dir and not force:
            existing_modal = os.path.join(ep_dir, channel_output_filename(ep, "modal", gpu, "mp4"))
            if os.path.isfile(existing_modal):
                skipped.append({"episode": ep, "reason": "modal_deliverable_exists"})
                continue
        if (projected + MODAL_EST_COST_PER_EP_USD) > float(budget_usd):
            budget_blocked.append({
                "episode": ep,
                "reason": f"budget_cap_exceeded(projected=${projected + MODAL_EST_COST_PER_EP_USD:.2f}>${budget_usd:.2f})",
            })
            continue
        projected = round(projected + MODAL_EST_COST_PER_EP_USD, 4)
        runnable.append(ep)
    return {
        "runnable": runnable,
        "skipped": skipped,
        "budget_blocked": budget_blocked,
        "month_spent_usd": spent,
        "remaining_usd": remaining,
        "projected_total_usd": projected,
    }


def main():
    parser = argparse.ArgumentParser(description=f"OutFrame-GG v{PIPELINE_VERSION} Modal Batch Render Driver")
    parser.add_argument("--episodes", nargs="+", required=True, help="Episode IDs (e.g. 3D-08 3D-09)")
    parser.add_argument("--base-dir", required=True, help="Local/Drive series root containing 3D-XX folders")
    parser.add_argument("--bgm-dir", default=None, help="Optional BGM folder to sync to outframe-bgm Volume")
    parser.add_argument("--gpu", default="L40S", choices=list(MODAL_SUPPORTED_GPUS),
                        help="Modal GPU tier: L40S (primary) / L4 (secondary) / A100 / A10 / H100 (approval backups) / T4")
    parser.add_argument("--profile", default="standard", choices=["standard", "premium"])
    parser.add_argument("--export-review-sheets", action="store_true", default=False)
    parser.add_argument("--export-review-cache", action="store_true", default=False,
                        help="Persist _review_cache for future fast --patch-frames")
    parser.add_argument("--frame-fixes", default=None,
                        help="Optional path to frame_fixes.json (uploaded with source if external)")
    parser.add_argument("--patch-frames", action="store_true", default=False,
                        help="Fast frame-indexed repair mode using cached mattes")
    parser.add_argument("--no-reanchor-tail", action="store_true", default=False,
                        help="Disable MatAnyone close-up tail re-anchor fusion")
    parser.add_argument("--auto-repair", dest="auto_repair", action="store_true", default=True)
    parser.add_argument("--no-auto-repair", dest="auto_repair", action="store_false")
    parser.add_argument("--force", action="store_true", default=False)
    parser.add_argument("--skip-upload", action="store_true", help="Skip uploading sources/BGM to Modal Volumes")
    parser.add_argument("--dry-run", action="store_true", help="Print planned commands without calling Modal")
    args = parser.parse_args()

    logs_dir = os.path.join(args.base_dir, "_logs")
    os.makedirs(logs_dir, exist_ok=True)
    spend_log = os.path.join(logs_dir, "modal_spend.json")

    plan = plan_modal_batch(
        args.episodes, args.base_dir, gpu=args.gpu, spend_log_path=spend_log, force=args.force
    )
    print(f"[MODAL-DRIVER] v{PIPELINE_VERSION} | GPU={args.gpu} | spent=${plan['month_spent_usd']:.2f} "
          f"remaining=${plan['remaining_usd']:.2f}/${MODAL_MONTHLY_BUDGET_USD:.2f}", flush=True)
    if plan["skipped"]:
        print(f"[MODAL-DRIVER] Skipped: {plan['skipped']}", flush=True)
    if plan["budget_blocked"]:
        print(f"[MODAL-DRIVER] Budget-blocked: {plan['budget_blocked']}", flush=True)
    if not plan["runnable"]:
        print("[MODAL-DRIVER] Nothing to submit.", flush=True)
        return 0

    modal_bin = shutil.which("modal") or "modal"

    # Optional BGM upload once
    if args.bgm_dir and os.path.isdir(args.bgm_dir) and not args.skip_upload:
        _run([modal_bin, "volume", "put", VOL_BGM_NAME, args.bgm_dir, "/"], dry_run=args.dry_run)

    run_records = []
    for ep in plan["runnable"]:
        ep_dir = _find_episode_dir(args.base_dir, ep)
        if not ep_dir:
            run_records.append({"episode": ep, "status": "failed", "error": f"folder_not_found:{ep}"})
            continue
        folder_name = os.path.basename(ep_dir)
        if not args.skip_upload:
            rc_up = _run([modal_bin, "volume", "put", VOL_SOURCES_NAME, ep_dir, f"/{folder_name}"], dry_run=args.dry_run)
            if rc_up != 0:
                run_records.append({"episode": ep, "status": "failed", "error": f"volume_upload_failed(rc={rc_up})"})
                continue

        if args.frame_fixes and os.path.isfile(args.frame_fixes) and not args.skip_upload:
            _run([modal_bin, "volume", "put", VOL_SOURCES_NAME, args.frame_fixes,
                  f"/{folder_name}/{os.path.basename(args.frame_fixes)}"], dry_run=args.dry_run)

        run_cmd = [
            modal_bin, "run", os.path.join(_REPO_ROOT, "pipeline", "modal_app.py"),
            "--episode", ep,
            "--gpu", args.gpu,
            "--profile", args.profile,
        ]
        if args.export_review_sheets:
            run_cmd.append("--export-review-sheets")
        if args.export_review_cache:
            run_cmd.append("--export-review-cache")
        if args.frame_fixes:
            run_cmd += ["--frame-fixes", os.path.basename(args.frame_fixes)]
        if args.patch_frames:
            run_cmd.append("--patch-frames")
        if args.no_reanchor_tail:
            run_cmd.append("--no-reanchor-tail")
        if not args.auto_repair:
            run_cmd.append("--no-auto-repair")
        if args.force:
            run_cmd.append("--force")

        rc_run = _run(run_cmd, dry_run=args.dry_run)
        if rc_run != 0:
            run_records.append({"episode": ep, "status": "failed", "error": f"modal_run_failed(rc={rc_run})"})
            continue

        # Download outputs from outframe-outputs Volume back into ep_dir (never deleting existing files)
        rc_dl = _run([modal_bin, "volume", "get", VOL_OUTPUTS_NAME, f"/{folder_name}", args.base_dir], dry_run=args.dry_run)
        run_records.append({
            "episode": ep,
            "channel": "modal",
            "gpu": args.gpu,
            "status": "passed" if rc_dl == 0 else "download_failed",
            "expected_output": channel_output_filename(ep, "modal", args.gpu, "mp4"),
        })

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary_path = os.path.join(logs_dir, f"modal_batch_{ts}.json")
    summary = {
        "pipeline_version": PIPELINE_VERSION,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu": args.gpu,
        "dry_run": args.dry_run,
        "plan": plan,
        "results": run_records,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[MODAL-DRIVER] Summary written -> {summary_path}", flush=True)
    n_fail = sum(1 for r in run_records if r["status"] != "passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
