"""Test helper: a fake `modal` runner that runs the T4 preflight function's body locally (v4.26)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.modal_app import run_clip_preflight_jobs  # noqa: E402


class LocalPreflightRunner:
    """
    `modal volume put` succeeds; `modal run -w <out> ...::preflight_clips_modal_t4 --jobs-json ...` runs
    run_clip_preflight_jobs on the local batch folder (the "volume") with the given models and writes the result.
    """

    def __init__(self, batch_dir, models, fail_run=False):
        self.batch_dir, self.models, self.fail_run = batch_dir, models, fail_run
        self.calls = []

    def run(self, argv):
        from scripts.source_preflight import check_clip

        self.calls.append(list(argv))
        if argv[1:3] == ["volume", "put"]:
            return 0, ""
        if argv[1] == "run" and any(str(a).endswith("::preflight_clips_modal_t4") for a in argv):
            if self.fail_run:
                return 1, "Error: token missing"
            jobs = json.loads(argv[argv.index("--jobs-json") + 1])
            fps = float(argv[argv.index("--fps-sample") + 1])
            reports = run_clip_preflight_jobs(jobs, self.batch_dir, self.models, check_clip, fps_sample=fps)
            out = json.dumps({"reports": reports, "gpu": "T4", "elapsed_sec": 95.0, "est_cost_usd": 0.0156})
            with open(argv[argv.index("-w") + 1], "w", encoding="utf-8") as f:
                f.write(out)
            return 0, ""
        return 0, ""
