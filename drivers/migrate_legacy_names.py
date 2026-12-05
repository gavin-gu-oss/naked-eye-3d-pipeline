#!/usr/bin/env python3
"""
OutFrame-GG one-off migration from the pre-rename "Plan B" names (v4.13.0).

What it renames under --base-dir (dry run by default, --apply to execute):
  - every `planb_config.json`            -> `outframe_config.json`   (skipped if the new file already exists)
  - every `_planb_batch_state.json`      -> `_outframe_batch_state.json`

It never deletes or overwrites anything. Old files keep working without migration (the renderer still reads them
and prints a warning), so this is only for tidiness.

Modal Volumes are renamed with the official CLI (data stays in place); the commands are printed at the end:
  modal volume rename planb-sources outframe-sources
  modal volume rename planb-outputs outframe-outputs
  modal volume rename planb-bgm     outframe-bgm
then redeploy: `modal deploy pipeline/modal_app.py` (the app is now named `outframe-gg`; stop the old
`planb-naked-eye-3d` app in the Modal dashboard if it is still deployed).
"""
import argparse
import os

RENAMES = {
    "planb_config.json": "outframe_config.json",
    "_planb_batch_state.json": "_outframe_batch_state.json",
}
MODAL_VOLUMES = [("planb-sources", "outframe-sources"), ("planb-outputs", "outframe-outputs"), ("planb-bgm", "outframe-bgm")]


def plan_renames(base_dir):
    """Pure-ish: returns list of (old_path, new_path, action) where action is 'rename' or 'skip_exists'."""
    out = []
    for root, _dirs, files in os.walk(base_dir):
        for name in files:
            if name in RENAMES:
                old = os.path.join(root, name)
                new = os.path.join(root, RENAMES[name])
                out.append((old, new, "skip_exists" if os.path.exists(new) else "rename"))
    return sorted(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="OutFrame-GG: migrate legacy Plan B file names (dry run by default)")
    ap.add_argument("--base-dir", required=True, help="Folder that contains the episode folders (e.g. the Drive series folder)")
    ap.add_argument("--apply", action="store_true", help="Actually rename (default: only print the plan)")
    args = ap.parse_args(argv)

    plan = plan_renames(args.base_dir)
    n_done = 0
    for old, new, action in plan:
        if action == "skip_exists":
            print(f"[SKIP] {new} already exists; left {old} untouched")
            continue
        if args.apply:
            os.rename(old, new)
            n_done += 1
            print(f"[RENAMED] {old} -> {new}")
        else:
            print(f"[DRY-RUN] {old} -> {new}")
    print(f"\n{len(plan)} legacy file(s) found, {n_done} renamed{'' if args.apply else ' (dry run; add --apply)'}.")
    print("\nModal Volumes (run once, data is kept):")
    for old, new in MODAL_VOLUMES:
        print(f"  modal volume rename {old} {new}")
    print("  modal deploy pipeline/modal_app.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
