"""
OutFrame-GG v4.20.0 — batch report: one row per episode, a summary on top and the list of episodes a person should
look at (any gate WARN/FAIL, a quality gate that is not PASS, an override, or a render error).
"""
import json
import os

_GATES = ("frame", "prompt", "clip")


def _folder(batch_dir, ep):
    for entry in sorted(os.listdir(batch_dir)):
        full = os.path.join(batch_dir, entry)
        if os.path.isdir(full) and (entry == ep or entry.startswith(ep + "-")):
            return full
    return None


def _quality(batch_dir, ep):
    f = _folder(batch_dir, ep)
    p = os.path.join(f, f"{ep}-quality-summary.json") if f else None
    if not p or not os.path.isfile(p):
        return {}
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def build_report(state):
    rows, review = [], []
    for ep in state.episodes():
        e = state.get(ep)
        res, rd = e.get("results", {}), e.get("render") or {}
        q = _quality(state.batch_dir, ep)
        dq = q.get("delivery_qc") or {}
        gate = (q.get("quality_gate") or {}).get("status")
        vis = q.get("visible_suspect_frames")
        row = {"ep": ep, "stage": e["stage"], "channel": rd.get("channel"),
               "gate": gate, "visible_suspects": vis if isinstance(vis, int) else (len(vis) if vis else None),
               "delivery_pop_flicker": len(dq.get("pop_flicker_frames") or []),
               "floating_blob_frames": len(dq.get("floating_blob_frames") or []),
               "elapsed_min": round(float(rd.get("elapsed_sec") or q.get("elapsed_sec") or 0) / 60.0, 1) or None,
               "usd": rd.get("usd"), "override": e.get("override")}
        reasons = []
        for g in _GATES:
            v = (res.get(g) or {}).get("verdict")
            row[g] = v
            if v in ("WARN", "FAIL"):
                bad = [c["check"] for c in res[g].get("checks", []) if c.get("level") in ("warn", "fail")]
                reasons.append(f"{g} {v}: {', '.join(bad)}")
        if e["stage"] == "rendered" and gate and gate != "PASS":
            reasons.append(f"quality gate {gate}")
        if e.get("override"):
            reasons.append(f"approved with override: {e['override']}")
        if rd.get("error"):
            reasons.append(f"render: {rd['error']}")
        row["needs_review"], row["reasons"] = bool(reasons), reasons
        if reasons:
            review.append({"ep": ep, "reasons": reasons})
        rows.append(row)

    n = len(rows)
    rendered = [r for r in rows if r["stage"] in ("rendered", "delivered")]
    first = [r for r in rendered
             if not any(h["stage"] == "rejected" for h in state.get(r["ep"])["history"]) and not r["override"]]
    summary = {
        "episodes": n,
        "rendered": len(rendered),
        "pass_rate": (sum(1 for r in rendered if r["gate"] == "PASS") / len(rendered)) if rendered else 0.0,
        "first_pass_rate": (len(first) / n) if n else 0.0,
        "modal_usd": round(sum(float(r["usd"] or 0) for r in rows if r["channel"] == "modal"), 4),
        "colab_episodes": sum(1 for r in rows if r["channel"] == "colab"),
        "needs_review": review,
    }
    return {"batch": state.batch_dir, "summary": summary, "rows": rows}


def _v(x):
    return "—" if x in (None, "") else str(x)


def render_report_md(rep):
    s = rep["summary"]
    out = ["# 批次报告", "", f"批次：`{os.path.basename(rep['batch'])}`", "",
           "| 集数 | 已出成片 | 质量门通过率 | 一次通过率 | Modal 费用 | 走 Colab |", "|---|---|---|---|---|---|",
           f"| {s['episodes']} | {s['rendered']} | {s['pass_rate']:.0%} | {s['first_pass_rate']:.0%} | "
           f"${s['modal_usd']:.2f} | {s['colab_episodes']} 集 |", "", "## 需要人看", ""]
    out += [f"- **{r['ep']}**：{'；'.join(r['reasons'])}" for r in s["needs_review"]] or ["- 无"]
    out += ["", "## 每集明细", "",
            "| 集 | 阶段 | 首帧 | 提示词 | 原片 | 渠道 | 质量门 | 可见疑帧 | 交付闪烁 | 框外噪点帧 | 耗时(分) | 费用 |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        usd = f"${r['usd']:.2f}" if r["usd"] else "—"
        out.append(f"| {r['ep']} | {r['stage']} | {_v(r['frame'])} | {_v(r['prompt'])} | {_v(r['clip'])} | "
                   f"{_v(r['channel'])} | {_v(r['gate'])} | {_v(r['visible_suspects'])} | "
                   f"{r['delivery_pop_flicker']} | {r['floating_blob_frames']} | {_v(r['elapsed_min'])} | {usd} |")
    return "\n".join(out) + "\n"
