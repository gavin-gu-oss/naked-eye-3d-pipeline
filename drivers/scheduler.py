#!/usr/bin/env python3
"""
OutFrame-GG — Unified Three-Platform Render Scheduler (drivers/scheduler.py).

Routing Strategy (owner decision, v4.12.0+; Kaggle approval gate v4.16.3):
  1. Modal (Primary)      -> L40S first, L4 second ($30/month free credit cap, -Modal-<GPU>.mp4, with BGM)
  2. Colab (Secondary)    -> L4 first, A100 second (3D-XX-最终剪辑版-B块.mp4, with BGM)
  3. Kaggle T4 (Approval) -> only with --approve-kaggle-t4 after the owner agreed, because a T4 run switches models
                             (see pipeline.config.T4_MODEL_SWITCH); -Kaggle-T4.mp4, BGM待补

Hard Guardrails:
  - Pre-checks Drive / base_dir before dispatch to skip episodes that already have a passed deliverable.
  - Strictly protects existing approved episodes (3D-01/02/03/04/05/06/07/13) unless --force.
  - Maintains per-episode lock file (_logs/scheduler_locks.json) preventing duplicate concurrent generation
    across Colab, Kaggle, and Modal.
  - Multi-channel coexistence: when Colab and another channel both exist, Colab's file (no suffix) is canonical;
    other channel files are NEVER deleted.
  - Zero-extra-spend cost gate across all 3 platforms (Modal $30/mo hard cap, Kaggle 2-concurrent & 30h/wk,
    Colab AI Pro balance check).

Usage:
  python3 drivers/scheduler.py --episodes 3D-08 3D-09 3D-10 --base-dir "/path/to/第一批25条" --plan-only
"""
import argparse
import datetime
import json
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from pipeline.config import (  # noqa: E402
    CHANNELS,
    CHANNEL_SPECS,
    MODAL_EST_COST_PER_EP_USD,
    MODAL_MONTHLY_BUDGET_USD,
    PIPELINE_VERSION,
    PROTECTED_EPISODES,
    T4_MODEL_SWITCH,
    channel_output_filename,
)
from pipeline.modal_app import check_modal_budget  # noqa: E402

LOCK_FILENAME = "scheduler_locks.json"


def _find_episode_dir(base_dir, ep):
    if not base_dir or not os.path.isdir(base_dir):
        return None
    exact = os.path.join(base_dir, ep)
    if os.path.isdir(exact):
        return exact
    for entry in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, entry)
        if os.path.isdir(full) and entry.startswith(f"{ep}-"):
            return full
    return None


def inspect_episode_deliverables(base_dir, ep):
    """
    Scan an episode folder for deliverables across all 3 channels (Colab, Kaggle, Modal).
    Returns dict with found files, canonical channel (Colab > Modal > Kaggle), and bgm_pending flag.
    """
    ep_dir = _find_episode_dir(base_dir, ep)
    found = {"colab": None, "kaggle": None, "modal": None}
    if ep_dir and os.path.isdir(ep_dir):
        colab_p = os.path.join(ep_dir, channel_output_filename(ep, "colab", kind="mp4"))
        if os.path.isfile(colab_p):
            found["colab"] = os.path.basename(colab_p)
        for fn in sorted(os.listdir(ep_dir)):
            if not fn.endswith(".mp4") or not fn.startswith(f"{ep}-最终剪辑版-B块"):
                continue
            if "-Kaggle-" in fn and found["kaggle"] is None:
                found["kaggle"] = fn
            elif "-Modal-" in fn and found["modal"] is None:
                found["modal"] = fn

    canonical = None
    if found["colab"]:
        canonical = "colab"
    elif found["modal"]:
        canonical = "modal"
    elif found["kaggle"]:
        canonical = "kaggle"

    bgm_pending = bool(canonical == "kaggle" and not found["colab"] and not found["modal"])
    return {
        "episode": ep,
        "folder": ep_dir,
        "found": found,
        "has_any": canonical is not None,
        "canonical_channel": canonical,
        "bgm_pending": bgm_pending,
        "protected": ep in PROTECTED_EPISODES,
    }


def load_locks(lock_path):
    if lock_path and os.path.isfile(lock_path):
        try:
            with open(lock_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"locks": {}}


def save_locks(lock_path, data):
    os.makedirs(os.path.dirname(os.path.abspath(lock_path)), exist_ok=True)
    tmp = f"{lock_path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, lock_path)


def acquire_episode_lock(lock_path, ep, channel, stale_sec=7200):
    """
    Acquire per-episode lock preventing duplicate dispatch across channels.
    Returns (acquired: bool, existing_holder: dict | None).
    """
    data = load_locks(lock_path)
    locks = data.setdefault("locks", {})
    now = datetime.datetime.now(datetime.timezone.utc)
    existing = locks.get(ep)
    if existing:
        try:
            ts = datetime.datetime.fromisoformat(existing["locked_utc"])
            if (now - ts).total_seconds() < stale_sec:
                return False, existing
        except Exception:
            pass
    locks[ep] = {
        "channel": channel,
        "locked_utc": now.isoformat(),
        "pid": os.getpid(),
    }
    save_locks(lock_path, data)
    return True, None


def release_episode_lock(lock_path, ep):
    data = load_locks(lock_path)
    if ep in data.get("locks", {}):
        data["locks"].pop(ep, None)
        save_locks(lock_path, data)


def build_dispatch_plan(
    episodes,
    base_dir,
    colab_available=True,
    colab_units_remaining=100.0,
    kaggle_slots_free=0,
    kaggle_weekly_hours_remaining=20.0,
    modal_available=True,
    modal_gpu="L40S",
    modal_spend_log=None,
    modal_budget_usd=MODAL_MONTHLY_BUDGET_USD,
    lock_path=None,
    force=False,
    kaggle_t4_approved=False,
):
    """
    Pure unified 3-channel routing engine (v4.12.0):
      Priority: Modal (L40S -> L4) -> Colab (L4 -> A100) -> Kaggle T4.
      Kaggle T4 needs kaggle_slots_free > 0 AND kaggle_t4_approved (owner approval, v4.16.3): a T4 run switches
      models (T4_MODEL_SWITCH). Without approval such episodes are listed under "awaiting_approval", not dispatched.
      Backup GPUs (Modal A100/A10/H100; Colab H100/G4) require explicit user approval before switching.
    """
    locks_data = load_locks(lock_path) if lock_path else {"locks": {}}
    active_locks = locks_data.get("locks", {})
    _, modal_spent, modal_rem = check_modal_budget(modal_spend_log, planned_cost_usd=0.0, budget_usd=modal_budget_usd)

    assignments = []
    skipped = []
    deferred = []
    awaiting_approval = []
    bgm_pending_eps = []

    colab_units = float(colab_units_remaining)
    kaggle_slots = max(0, int(kaggle_slots_free))
    kaggle_hrs = float(kaggle_weekly_hours_remaining)
    modal_proj = float(modal_spent)
    m_gpu = str(modal_gpu or "L40S").strip().upper()

    for ep in episodes:
        inv = inspect_episode_deliverables(base_dir, ep)
        if inv["bgm_pending"]:
            bgm_pending_eps.append(ep)
        if inv["protected"] and not force:
            skipped.append({"episode": ep, "reason": "protected_existing_deliverable", "canonical": inv["canonical_channel"]})
            continue
        if inv["has_any"] and not force:
            skipped.append({"episode": ep, "reason": f"already_delivered({inv['canonical_channel']})", "found": inv["found"]})
            continue
        if ep in active_locks and not force:
            skipped.append({"episode": ep, "reason": f"locked_by_{active_locks[ep].get('channel')}"})
            continue

        # Route 1: Modal primary (L40S -> L4, $30/month cap)
        if modal_available and (modal_proj + MODAL_EST_COST_PER_EP_USD) <= float(modal_budget_usd):
            assignments.append({
                "episode": ep,
                "channel": "modal",
                "gpu": m_gpu,
                "output_filename": channel_output_filename(ep, "modal", m_gpu, "mp4"),
                "bgm_included": True,
                "est_quota": f"~${MODAL_EST_COST_PER_EP_USD:.2f} Modal credit",
            })
            modal_proj = round(modal_proj + MODAL_EST_COST_PER_EP_USD, 4)
            continue

        # Route 2: Colab secondary (L4 -> A100)
        if colab_available and colab_units >= 1.5:
            assignments.append({
                "episode": ep,
                "channel": "colab",
                "gpu": "L4",
                "output_filename": channel_output_filename(ep, "colab", "L4", "mp4"),
                "bgm_included": True,
                "est_quota": "~1.0 Colab unit",
            })
            colab_units -= 1.0
            continue

        # Route 3: Kaggle T4 — only after explicit owner approval (T4 switches models)
        if kaggle_slots > 0 and kaggle_hrs >= 0.5 and not kaggle_t4_approved:
            awaiting_approval.append({"episode": ep, "channel": "kaggle", "gpu": "T4",
                                      "reason": "kaggle_t4_requires_owner_approval",
                                      "model_switch": dict(T4_MODEL_SWITCH)})
            continue
        if kaggle_slots > 0 and kaggle_hrs >= 0.5:
            assignments.append({
                "episode": ep,
                "channel": "kaggle",
                "gpu": "T4",
                "output_filename": channel_output_filename(ep, "kaggle", "T4", "mp4"),
                "bgm_included": False,
                "note": "BGM待补",
                "approved_by_owner": True,
                "model_switch": dict(T4_MODEL_SWITCH),
                "run_flags": ["--allow-t4"],
                "est_quota": "~0.32 Kaggle GPU hr",
            })
            kaggle_slots -= 1
            kaggle_hrs -= 0.35
            bgm_pending_eps.append(ep)
            continue

        deferred.append({"episode": ep, "reason": "all_channels_exhausted_or_capped"})

    return {
        "pipeline_version": PIPELINE_VERSION,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "channels_priority": list(CHANNELS),
        "assignments": assignments,
        "skipped": skipped,
        "deferred": deferred,
        "awaiting_approval": awaiting_approval,
        "bgm_pending_episodes": sorted(set(bgm_pending_eps)),
        "quota_snapshot": {
            "colab_units_remaining_after": round(colab_units, 2),
            "kaggle_slots_free_after": kaggle_slots,
            "kaggle_weekly_hours_remaining_after": round(kaggle_hrs, 2),
            "modal_month_spent_usd": modal_spent,
            "modal_projected_usd": modal_proj,
            "modal_budget_usd": float(modal_budget_usd),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=f"OutFrame-GG v{PIPELINE_VERSION} Unified 3-Channel Scheduler")
    parser.add_argument("--episodes", nargs="+", required=True, help="Target episodes (e.g. 3D-08 3D-09 3D-10)")
    parser.add_argument("--base-dir", required=True, help="Series root folder containing 3D-XX subfolders")
    parser.add_argument("--colab-unavailable", action="store_true", help="Mark Colab L4 as currently unavailable")
    parser.add_argument("--colab-units", type=float, default=114.41, help="Remaining Colab compute units")
    parser.add_argument("--kaggle-slots", type=int, default=0, help="Kaggle T4 concurrent slots (default 0; pass 1-2 when Kaggle is available)")
    parser.add_argument("--approve-kaggle-t4", action="store_true",
                        help="Owner has approved Kaggle T4 for these episodes (T4 switches models, see T4_MODEL_SWITCH). "
                             "Without it, T4-eligible episodes are listed under awaiting_approval.")
    parser.add_argument("--kaggle-hours", type=float, default=20.0, help="Remaining Kaggle weekly GPU hours")
    parser.add_argument("--modal-unavailable", action="store_true", help="Disable Modal fallback")
    parser.add_argument("--force", action="store_true", help="Ignore existing deliverables & protected list")
    parser.add_argument("--plan-only", action="store_true", help="Output JSON dispatch plan without acquiring locks")
    args = parser.parse_args()

    logs_dir = os.path.join(args.base_dir, "_logs")
    os.makedirs(logs_dir, exist_ok=True)
    lock_path = os.path.join(logs_dir, LOCK_FILENAME)
    spend_log = os.path.join(logs_dir, "modal_spend.json")

    plan = build_dispatch_plan(
        episodes=args.episodes,
        base_dir=args.base_dir,
        colab_available=not args.colab_unavailable,
        colab_units_remaining=args.colab_units,
        kaggle_slots_free=args.kaggle_slots,
        kaggle_weekly_hours_remaining=args.kaggle_hours,
        modal_available=not args.modal_unavailable,
        modal_spend_log=spend_log,
        lock_path=lock_path,
        force=args.force,
        kaggle_t4_approved=args.approve_kaggle_t4,
    )

    if not args.plan_only:
        for item in plan["assignments"]:
            acquire_episode_lock(lock_path, item["episode"], item["channel"])

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = os.path.join(logs_dir, f"scheduler_plan_{ts}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)

    print(json.dumps(plan, ensure_ascii=False, indent=2))
    if plan["awaiting_approval"]:
        eps = ", ".join(a["episode"] for a in plan["awaiting_approval"])
        print(f"[APPROVAL] Kaggle T4 needs the owner's approval for: {eps}. A T4 run switches models "
              f"({T4_MODEL_SWITCH['super_resolution']}). Re-run with --approve-kaggle-t4 once approved.",
              file=sys.stderr, flush=True)
    print(f"\n[SCHEDULER] Report saved -> {report_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
