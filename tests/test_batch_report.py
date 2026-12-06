"""v4.20.0 batch report."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline.batch_report import build_report, render_report_md  # noqa: E402
from pipeline.batch_state import BatchState  # noqa: E402

P = {"verdict": "PASS", "score": 10.0, "checks": []}
W = {"verdict": "WARN", "score": 9.0, "checks": [{"check": "first_frame_match", "level": "warn", "detail": "x"}]}
F = {"verdict": "FAIL", "score": 7.0, "checks": [{"check": "duration", "level": "fail", "detail": "8.0s"}]}


def _batch(tmp_path):
    b = tmp_path / "b"
    for ep in ("3D-90", "3D-91", "3D-92"):
        (b / f"{ep}-x").mkdir(parents=True)
    qs = {"elapsed_sec": 1380.0, "visible_suspect_frames": 3, "quality_gate": {"status": "PASS"},
          "delivery_qc": {"pop_flicker_frames": [], "floating_blob_frames": []}}
    (b / "3D-90-x" / "3D-90-quality-summary.json").write_text(json.dumps(qs))
    st = BatchState.load(str(b))
    for ep, clip in (("3D-90", P), ("3D-91", W), ("3D-92", F)):
        st.set_result(ep, "frame", P)
        st.set_result(ep, "prompt", P)
        st.set_result(ep, "clip", clip)
        st.advance(ep, "approved")
    st.advance("3D-90", "clip_checked")
    st.get("3D-90")["render"] = {"channel": "modal", "usd": 0.75, "elapsed_sec": 1380.0}
    st.advance("3D-90", "rendering")
    st.advance("3D-90", "rendered")
    st.advance("3D-91", "clip_checked")
    st.advance("3D-92", "rejected", "clip FAIL: duration")
    st.save()
    return st


def test_report_counts(tmp_path):
    rep = build_report(_batch(tmp_path))
    s = rep["summary"]
    assert s["episodes"] == 3 and s["rendered"] == 1
    assert abs(s["first_pass_rate"] - 1 / 3) < 1e-6
    assert abs(s["modal_usd"] - 0.75) < 1e-6
    review = {r["ep"]: r["reasons"] for r in s["needs_review"]}
    assert "3D-91" in review and "3D-90" not in review
    row = {r["ep"]: r for r in rep["rows"]}["3D-90"]
    assert row["gate"] == "PASS" and row["visible_suspects"] == 3 and row["channel"] == "modal"


def test_report_md_has_sections(tmp_path):
    md = render_report_md(build_report(_batch(tmp_path)))
    assert "需要人看" in md and "3D-90" in md and "3D-92" in md
    assert md.index("需要人看") < md.index("| 3D-90")


def test_cli_report_writes_files(tmp_path):
    from scripts import batch

    st = _batch(tmp_path)
    assert batch.main(["report", st.batch_dir]) == 0
    d = os.path.join(st.batch_dir, "_batch")
    assert os.path.isfile(os.path.join(d, "批次报告.md")) and os.path.isfile(os.path.join(d, "批次报告.json"))
