"""v4.28.0: budget from the real Modal bill, repo mounted at container start, series frames keep their native tone."""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from pipeline import batch_render as BR  # noqa: E402
from pipeline import config as cfg  # noqa: E402


class BillRunner:
    def __init__(self, out, rc=0):
        self.out, self.rc, self.calls = out, rc, []

    def run(self, argv):
        self.calls.append(list(argv))
        if argv[1:3] == ["billing", "report"]:
            return self.rc, self.out
        return 0, ""


def test_billing_report_is_summed_hourly_for_this_month():
    rows = [{"Object ID": "ap-1", "Interval Start": "2026-12-05T10:00:00Z", "Cost": "4.87"},
            {"Object ID": "ap-2", "Interval Start": "2026-12-06T03:00:00Z", "Cost": 8.10},
            {"Object ID": "ap-3", "Interval Start": "2026-12-07T01:00:00Z", "Cost": {"CPU": "0.05", "GPU L40S": 0.10}}]
    r = BillRunner(json.dumps(rows))
    assert BR.billing_month_spent(r) == 13.12
    argv = r.calls[0]
    assert argv[argv.index("--for") + 1] == "this month" and argv[argv.index("-r") + 1] == "h" and "--json" in argv


def test_unreadable_bill_is_none():
    assert BR.billing_month_spent(BillRunner("not json")) is None
    assert BR.billing_month_spent(BillRunner("[]", rc=1)) is None


def test_render_budget_uses_the_bill_when_it_is_higher(tmp_path):
    from pipeline.batch_state import BatchState

    st = BatchState.load(str(tmp_path))
    res = BR.render_batch(st, runner=BillRunner(json.dumps([{"cost": 13.12}])), spend_log=str(tmp_path / "s.json"),
                          per_ep=0.77, sleep=lambda s: None)
    assert res["spent_usd"] == 13.12 and res["billed_usd"] == 13.12 and res["logged_usd"] == 0.0


def test_repo_is_mounted_not_copied():
    src = open(os.path.join(ROOT, "pipeline", "modal_app.py"), encoding="utf-8").read()
    chain = src[src.index("image = ("):src.index("_COMMON_VOLUMES = {")]
    assert "copy=True" not in chain
    assert chain.index("DEPS_IMPORT_CHECK_CODE") < chain.index("add_local_dir")      # no build step after the mount
    assert "run_commands" not in chain[chain.index("add_local_dir"):]
    from pipeline import modal_app as MA
    assert "import pipeline" not in MA.DEPS_IMPORT_CHECK_CODE and "VideoDepthAnything" in MA.DEPS_IMPORT_CHECK_CODE
    assert ".git" in MA.REPO_MOUNT_IGNORE


def test_series_episodes_keep_the_native_dark_frame(tmp_path):
    assert cfg.episode_frame_tone(str(tmp_path / "3D-05-黑白奶牛猫")) == "native"
    golden = sorted(cfg.golden_folder_names())
    if golden:
        assert cfg.episode_frame_tone(str(tmp_path / golden[0])) == "auto"


def test_render_spec_defaults_to_native_for_series(tmp_path):
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    src = open(os.path.join(ROOT, "scripts", "outframe_render.py"), encoding="utf-8").read()
    assert re.search(r'cfg\.get\("frame_tone", episode_frame_tone\(fdir\)\)', src)
