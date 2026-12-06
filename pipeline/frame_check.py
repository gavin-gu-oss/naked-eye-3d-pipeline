"""
OutFrame-GG v4.20.0 — first-frame preflight for the 3D series.

Gemini's locked first frame decides most of what the raw clip can do: a subject that starts outside the central zone
breaks the frame at 0 s (G01), leaves in front of it float over the frame (S01). Each check mirrors a SKILL.md Step 1
rule; thresholds live in pipeline/rules_3d.py. Pure numpy / OpenCV: the subject mask and depth map come from the
caller (scripts/batch.py runs BiRefNet and Depth Anything V2 Small, the same models as the clip preflight).
"""
import cv2
import numpy as np

from pipeline import rules_3d as R
from pipeline.source_check import occlusion_ratio

_SIDES = ("top", "bottom", "left", "right")


def detect_baked_border(gray):
    """
    Sides with a bar baked into the image: a flat near-black / near-white run of lines from the edge, at least
    BAKED_BORDER_FRAC thick, ending in a hard step (> BAKED_BORDER_EDGE) to the picture. Blown-out sky or a black
    night also starts flat at the edge but runs on into the picture without a step (G03 source), so it is not a bar.
    """
    g = gray.astype(np.float32)
    h, w = g.shape[:2]
    views = {"top": g, "bottom": g[::-1], "left": g.T, "right": g.T[::-1]}
    out = []
    for side in _SIDES:
        v = views[side]
        n = v.shape[0]
        need = max(2, int(round(R.BAKED_BORDER_FRAC * n)))
        m0 = float(v[0].mean())
        if not (m0 < 20.0 or m0 > 235.0):
            continue
        run = 0
        while run < n // 4 and float(v[run].std()) < R.BAKED_BORDER_STD and abs(float(v[run].mean()) - m0) < 3.0:
            run += 1
        if run < need:
            continue
        after = float(v[run:run + need].mean())
        if abs(after - m0) > R.BAKED_BORDER_EDGE:
            out.append(side)
    return out


def main_subject(mask):
    """The largest part of the mask plus parts within SUBJECT_LINK of it; a cup or a bowl apart from it is dropped."""
    m8 = mask.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m8, connectivity=8)
    if n <= 2:
        return mask.astype(bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    r = max(1, int(R.SUBJECT_LINK * mask.shape[1]))
    near = cv2.dilate((lab == big).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    keep = np.unique(lab[(near > 0) & (lab > 0)])
    return np.isin(lab, keep)


def finish_report(checks, extra=None):
    pen = sum(R.PENALTY.get(c["level"], 0.0) for c in checks)
    levels = {c["level"] for c in checks}
    verdict = "FAIL" if "fail" in levels else ("WARN" if "warn" in levels else "PASS")
    rep = {"verdict": verdict, "score": round(max(0.0, 10.0 - pen), 1), "checks": checks}
    rep.update(extra or {})
    return rep


def evaluate_first_frame(bgr, mask, depth):
    """
    bgr: HxWx3 uint8 first frame; mask: bool HxW subject; depth: float HxW relative inverse depth (nearer = larger)
    or None (depth checks skipped). Returns {"verdict", "score", "checks": [...], "subject_luma", "bbox"}.
    """
    h, w = mask.shape
    checks = []

    def add(name, level, detail, value=None):
        checks.append({"check": name, "level": level, "detail": detail, "value": value})

    ratio = w / float(h)
    if abs(ratio - R.ASPECT) / R.ASPECT > R.ASPECT_TOL or min(h, w) < R.MIN_SHORT_SIDE:
        add("aspect", "fail", f"{w}x{h}: need 9:16 with the short side >= {R.MIN_SHORT_SIDE}", round(ratio, 4))
    else:
        add("aspect", "pass", f"{w}x{h}", round(ratio, 4))

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sides = detect_baked_border(gray)
    add("baked_border", "fail" if sides else "pass",
        f"flat strip on {', '.join(sides)} (bars / bezel baked into the image)" if sides else "none", sides)

    if not mask.any():
        add("subject", "fail", "no subject found")
        return finish_report(checks, {"subject_luma": None, "bbox": None})
    mask = main_subject(mask)

    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    cut = [s for s, hit in (("top", mask[0].any()), ("bottom", mask[-1].any()),
                            ("left", mask[:, 0].any()), ("right", mask[:, -1].any())) if hit]
    add("subject_cut", "fail" if cut else "pass",
        f"subject touches the image {', '.join(cut)} edge (cropped)" if cut else "whole subject in the image", cut)

    zx0, zx1, zy0, zy1 = R.CENTRAL_ZONE
    zone = np.zeros_like(mask)
    zone[int(zy0 * h):int(zy1 * h), int(zx0 * w):int(zx1 * w)] = True
    outside = float((mask & ~zone).sum()) / float(mask.sum())
    lvl = "fail" if outside > R.OUTSIDE_FAIL else ("warn" if outside > R.OUTSIDE_WARN else "pass")
    add("central_zone", lvl, f"{outside:.0%} of the subject outside x 20-80% / y 30-65%", round(outside, 3))

    hf = (y1 - y0) / float(h)
    lo, hi = R.SUBJECT_H_WARN
    lvl = "fail" if hf > R.SUBJECT_H_FAIL else ("warn" if not (lo <= hf <= hi) else "pass")
    add("subject_height", lvl, f"subject is {hf:.0%} of the frame height (aim 25-35%)", round(hf, 3))

    if depth is not None:
        d = depth.astype(np.float32)
        occ = occlusion_ratio(mask, d)
        lvl = "fail" if occ >= R.OCCLUSION_FAIL else ("warn" if occ >= R.OCCLUSION_WARN else "pass")
        add("occlusion", lvl, f"{occ:.0%} of the subject hidden by something nearer the lens", round(occ, 3))

        span = float(np.percentile(d, 98) - np.percentile(d, 2)) or 1.0
        wy = int(R.WINDOW_BOTTOM_Y * h)
        region = np.zeros_like(mask)
        if wy > y1:
            region[y1:wy, x0:x1] = True
        region &= ~mask
        # the ground in front of the subject is nearer than the subject by nature; an obstacle is nearer than the
        # rest of its own row (row median outside the subject), like a leaf or a pot standing on that ground
        dm = np.where(mask, np.nan, d)
        row_med = np.nanmedian(dm, axis=1)
        row_med = np.where(np.isnan(row_med), np.nanmedian(dm), row_med)[:, None]
        blocked_px = region & (d > row_med + R.NEARER_MARGIN * span)
        blocked = float(blocked_px.sum()) / float(region.sum()) if region.any() else 0.0
        # v4.20 calibration (3D-13..23): raised curbs and wall faces beside a far background read as "nearer than
        # the row" too, so this is reported for a person to look at, not judged
        add("path_clear", "info" if blocked > R.PATH_NEAR_FRAC else "pass",
            f"{blocked:.0%} of the forward path covered by something nearer than the subject", round(blocked, 3))

        bg = d[~mask]
        rel = float(np.percentile(bg, 95) - np.percentile(bg, 5)) / span if bg.size else 0.0
        add("depth_range", "warn" if rel < R.FLAT_DEPTH_SPAN else "pass",
            "background looks flat (a wall right behind the subject)" if rel < R.FLAT_DEPTH_SPAN
            else "background has depth", round(rel, 3))

    subj = float(np.median(gray[mask]))
    bgl = float(np.median(gray[~mask])) if (~mask).any() else subj
    m8 = mask.astype(np.uint8)
    inner = cv2.erode(m8, np.ones((9, 9), np.uint8)) > 0
    ring = mask & ~inner
    rim = (float(np.median(gray[ring])) - float(np.median(gray[inner]))) if inner.any() and ring.any() else 0.0
    dark = subj < R.DARK_SUBJECT_LUMA
    reasons = []
    if dark and bgl - subj > R.BACKLIGHT_DELTA:
        reasons.append("dark subject against a much brighter background (backlight)")
    if dark and rim > R.RIM_DELTA:
        reasons.append("bright rim light around a dark subject")
    add("light", "warn" if reasons else "pass", "; ".join(reasons) or "ok",
        {"subject": round(subj, 1), "background": round(bgl, 1), "rim": round(rim, 1)})

    top, bot = int(R.UI_TOP * h), int(h - R.UI_BOTTOM * h)
    in_ui = bool(mask[:top].any() or mask[bot:].any())
    add("ui_zone", "warn" if in_ui else "pass",
        "part of the subject sits in the app UI bands (top 13% / bottom 17%)" if in_ui else "clear", in_ui)

    return finish_report(checks, {"subject_luma": round(subj, 1), "bbox": [x0, y0, x1, y1]})


def sheet_label(ep, rep):
    """`<ep> <verdict> <first failing check, else first warning>` for the contact sheet header."""
    checks = rep.get("checks", [])
    first = next((c["check"] for c in checks if c["level"] == "fail"), None) or \
        next((c["check"] for c in checks if c["level"] == "warn"), "")
    return f"{ep} {rep.get('verdict', '?')} {first}".rstrip()


_COLORS = {"PASS": (90, 170, 60), "WARN": (30, 160, 230), "FAIL": (50, 50, 220)}


def render_frame_sheet(items, out_path, cols=5, tile_w=240):
    """items: [(ep, bgr, mask, report)] -> one JPEG grid with mask outline, central zone and verdict per tile."""
    tile_h = int(round(tile_w * 16 / 9))
    head = 30
    rows = max(1, (len(items) + cols - 1) // cols)
    sheet = np.full((rows * (tile_h + head), cols * tile_w, 3), 40, np.uint8)
    for i, (ep, bgr, mask, rep) in enumerate(items):
        r, c = divmod(i, cols)
        t = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask.astype(np.uint8), (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(t, cnts, -1, (0, 255, 0), 1)
        zx0, zx1, zy0, zy1 = R.CENTRAL_ZONE
        cv2.rectangle(t, (int(zx0 * tile_w), int(zy0 * tile_h)), (int(zx1 * tile_w), int(zy1 * tile_h)),
                      (255, 255, 255), 1)
        y, x = r * (tile_h + head), c * tile_w
        verdict = rep.get("verdict", "?")
        cv2.rectangle(sheet, (x, y), (x + tile_w - 1, y + head - 1), _COLORS.get(verdict, (90, 90, 90)), -1)
        cv2.putText(sheet, sheet_label(ep, rep)[:30], (x + 4, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)
        sheet[y + head:y + head + tile_h, x:x + tile_w] = t
    if not cv2.imwrite(out_path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise IOError(f"cannot write {out_path}")
