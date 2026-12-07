"""
v4.19.0 source-clip preflight: score a raw borderless clip before any GPU render.

The first two golden runs showed that the worst defects come from the clip itself, and post-production cannot undo
them: the subject already over the frame in the first frame (G01), leaves between the subject and the lens (S01), a
close-up so near that the frame disappears (G01), a fast head shake right after the break-out (G03). Each check below
mirrors one Block A rule in SKILL.md, so a clip that follows the prompt rules passes and one that does not is sent
back for regeneration.

Everything here is pure (numpy / OpenCV): masks and depth maps come from the caller (scripts/source_preflight.py runs
BiRefNet and a depth model on sampled frames). Coordinates are on the 720x1280 analysis canvas; pixel thresholds are
in REF px (1080-wide), like the rest of the pipeline.
"""
import numpy as np

from pipeline.rules_3d import (  # noqa: E402,F401  thresholds: one place for every 3D rule (v4.20)
    ASPECT,
    ASPECT_TOL,
    CLIP_DURATION,
    CLIP_FPS,
    FIRST_FRAME_SSIM_WARN,
    BREAK_PX,
    BREAK_TOO_EARLY_SEC,
    BREAK_WINDOW_SEC,
    CONTACT_PX,
    LUMA_RANGE,
    MIN_SUBJECT_FRAC,
    MOTION_IOU_WARN,
    NEARER_MARGIN,
    OCCLUSION_FAIL,
    OCCLUSION_WARN,
    OPENING_FAIL_SEC,
    OPENING_SEC,
    ENDING_START_SEC,
    OUTLINE_FAIL_P10,
    OUTLINE_RING_PX,
    OUTLINE_WARN_MIN,
    PENALTY,
    REF_W,
    SIZE_WARN_H,
)


def _ref_px(px, width):
    k = width / float(REF_W)
    return float(px) / (k * k)


def subject_bbox(mask):
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def occlusion_ratio(mask, depth, margin=NEARER_MARGIN, ring=0.03, near_pct=90.0):
    """
    Share of the subject's silhouette covered by something nearer the camera. `depth` is relative inverse depth
    (larger is nearer, as Depth Anything returns it). The search zone is the convex hull of the visible subject: a leaf
    or a stem across the subject splits it, and the hull spans the gap. A thin `ring` at the mask edge is skipped
    (depth maps are smooth there). Occluders are non-subject pixels in the hull that are nearer than almost all of the
    subject (its `near_pct` percentile) by `margin` of the frame's depth range.
    Not the subject's surroundings: the floor in front of the feet and a lamp beside the cat are nearer too, but do
    not cover it (G01, where a wider zone read 39 % "occlusion").
    """
    import cv2

    if not mask.any():
        return 0.0
    m8 = mask.astype(np.uint8)
    pts = cv2.findNonZero(m8)
    hull = np.zeros_like(m8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pts), 1)
    box = subject_bbox(mask)
    r = max(1, int(ring * max(box[2] - box[0], box[3] - box[1])))
    edge = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    zone = (hull > 0) & ~edge
    d = depth.astype(np.float32)
    subj = float(np.percentile(d[mask], near_pct))
    span = float(np.percentile(d, 98) - np.percentile(d, 2)) or 1.0
    nearer = zone & (d > subj + margin * span)
    return float(nearer.sum()) / float(mask.sum() + nearer.sum())


def track_subject(masks, link=0.02):
    """
    Keep one subject across sampled frames. A saliency model can switch to another object in a cluttered frame
    (S01: a sunflower head); each frame keeps the connected parts that overlap the previous subject (grown by `link`
    x frame width), and the first frame keeps its largest part and any part at least a quarter of its size.
    """
    import cv2

    out, prev = [], None
    for m in masks:
        m8 = m.astype(np.uint8)
        n, lab = cv2.connectedComponents(m8, connectivity=8)
        if n <= 1:
            out.append(m.copy())
            continue
        if prev is None or not prev.any():
            sizes = np.bincount(lab.ravel())
            sizes[0] = 0
            # a stem in front can split the subject in two: keep every part at least a quarter of the largest
            keep = np.isin(lab, np.nonzero(sizes >= 0.25 * sizes.max())[0])
        else:
            r = max(1, int(link * m.shape[1]))
            grown = cv2.dilate(prev.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)) > 0
            ids = np.unique(lab[grown & m])
            ids = ids[ids > 0]
            keep = np.isin(lab, ids) if ids.size else m.copy()
        out.append(keep)
        prev = keep
    return out


def mask_iou(a, b):
    inter = float((a & b).sum())
    union = float((a | b).sum())
    return inter / union if union else 1.0


def evaluate_source(samples, border_mask, fps_sample, break_window=BREAK_WINDOW_SEC):
    """
    samples: list of {"t": seconds, "mask": bool HxW, "depth": float HxW or None, "luma": float HxW (0..255) or None},
    sorted by time, sampled every 1/fps_sample s. border_mask: bool HxW, True over the frame (outside the window).
    Returns {"verdict": PASS|WARN|FAIL, "score": 0..10, "checks": [...], "series": {...}}.
    """
    if not samples:
        raise ValueError("no sampled frames")
    h, w = border_mask.shape
    checks = []
    tracked = track_subject([s["mask"] for s in samples])
    samples = [dict(s, mask=m) for s, m in zip(samples, tracked)]

    def add(name, level, detail, value=None):
        checks.append({"check": name, "level": level, "detail": detail, "value": value})

    over = [_ref_px(np.sum(s["mask"] & border_mask), w) for s in samples]
    times = [float(s["t"]) for s in samples]
    frac = [float(s["mask"].mean()) for s in samples]

    # 1. subject present and inside the window during the opening
    if frac[0] < MIN_SUBJECT_FRAC:
        add("subject_present", "fail", f"subject covers {frac[0]:.1%} of the first frame (< {MIN_SUBJECT_FRAC:.0%})",
            round(frac[0], 4))
    else:
        add("subject_present", "ok", f"subject covers {frac[0]:.1%} of the first frame", round(frac[0], 4))
    early = [(t, o) for t, o in zip(times, over) if t < OPENING_SEC and o > CONTACT_PX]
    if early:
        t0, o0 = early[0]
        add("opening_inside_window", "fail" if t0 < OPENING_FAIL_SEC else "warn",
            f"subject already over the frame at {t0:.2f}s ({int(o0)} REF px); keep it, tail and ears included, "
            f"inside the window until {OPENING_SEC:.1f}s", round(t0, 3))
    else:
        add("opening_inside_window", "ok", f"inside the window until {OPENING_SEC:.1f}s", None)

    # 2. nothing between the subject and the lens
    # occluders matter while the subject is in the scene; in a close-up the subject fills the frame and its own
    # nearest parts would read as "something in front"
    occ = []
    for s in samples:
        b = subject_bbox(s["mask"])
        if s.get("depth") is None or b is None or (b[3] - b[1]) / float(h) > SIZE_WARN_H:
            continue
        occ.append(occlusion_ratio(s["mask"], s["depth"]))
    if occ:
        peak = max(occ)
        lvl = "fail" if peak > OCCLUSION_FAIL else ("warn" if peak > OCCLUSION_WARN else "ok")
        add("foreground_occlusion", lvl, f"up to {peak:.0%} of the subject hidden by something nearer the lens",
            round(peak, 3))
    else:
        add("foreground_occlusion", "skip", "no depth maps", None)

    # 3. break-out time
    brk = next((t for t, o in zip(times, over) if o >= BREAK_PX), None)
    lo, hi = break_window
    if brk is None:
        add("break_out_time", "fail", "the subject never breaks out (no approach toward the lens)", None)
    elif brk < BREAK_TOO_EARLY_SEC:
        add("break_out_time", "fail", f"breaks out at {brk:.2f}s, before {BREAK_TOO_EARLY_SEC:.1f}s: no build-up",
            round(brk, 3))
    elif not (lo <= brk <= hi):
        add("break_out_time", "warn", f"breaks out at {brk:.2f}s, outside the planned {lo}-{hi}s", round(brk, 3))
    else:
        add("break_out_time", "ok", f"breaks out at {brk:.2f}s", round(brk, 3))

    # 4. the frame stays visible until the 吸猫 ending (v4.27: from ENDING_START_SEC the face may fill the screen)
    import cv2
    win = (~border_mask).astype(np.uint8)
    ring = (cv2.dilate(win, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * OUTLINE_RING_PX + 1,) * 2)) > 0) & border_mask
    judged = [s for s in samples if s["t"] < ENDING_START_SEC] or samples[:1]
    if ring.any():
        vis = [1.0 - float((s["mask"] & ring).sum()) / float(ring.sum()) for s in judged]
        p10, vmin = float(np.percentile(vis, 10)), min(vis)
        hs = [(b[3] - b[1]) / float(h) for b in (subject_bbox(s["mask"]) for s in judged) if b]
        size_txt = f"; before {ENDING_START_SEC:g} s the subject reaches {max(hs):.0%} of the height" if hs else ""
        lvl = "fail" if p10 < OUTLINE_FAIL_P10 else ("warn" if vmin < OUTLINE_WARN_MIN else "ok")
        add("frame_visible", lvl,
            f"frame outline visible before {ENDING_START_SEC:g} s: lowest {vmin:.0%}, 10th percentile {p10:.0%}"
            f"{size_txt}"
            + (f" (the subject covers the frame too early: until {ENDING_START_SEC:g} s it stops about one body "
               "length from the lens; only the 吸猫 ending may fill the screen)" if lvl != "ok" else ""),
            round(p10, 3))

    # 5. calm after the break-out
    if brk is not None:
        step = max(1, int(round(fps_sample / 8.0)))
        post = [s for s in samples if s["t"] >= brk]
        ious = [mask_iou(post[i]["mask"], post[i + step]["mask"]) for i in range(0, len(post) - step)]
        if ious:
            mn = min(ious)
            add("motion_after_break", "warn" if mn < MOTION_IOU_WARN else "ok",
                f"lowest mask overlap between samples after the break-out is {mn:.2f}"
                + (" (a fast whip or shake; ask for a slow action instead)" if mn < MOTION_IOU_WARN else ""),
                round(mn, 3))

    # 6. exposure of the subject
    s0 = samples[0]
    if s0.get("luma") is not None and s0["mask"].any():
        lm = float(np.mean(s0["luma"][s0["mask"]]))
        lvl = "ok" if LUMA_RANGE[0] <= lm <= LUMA_RANGE[1] else "warn"
        add("subject_exposure", lvl, f"mean subject luma {lm:.0f}", round(lm, 1))

    score = 10.0 - sum(PENALTY.get(c["level"], 0.0) for c in checks)
    levels = {c["level"] for c in checks}
    verdict = "FAIL" if "fail" in levels else ("WARN" if "warn" in levels else "PASS")
    return {"verdict": verdict, "score": round(max(0.0, score), 1), "checks": checks,
            "series": {"t": [round(t, 3) for t in times], "over_frame_ref_px": [int(o) for o in over],
                       "subject_frac": [round(f, 4) for f in frac]}}


def clip_spec_checks(duration_s, fps, width, height):
    """v4.20: container checks for a raw clip (10 s, 24 fps, 9:16)."""
    out = []
    lo, hi = CLIP_DURATION
    ok = lo <= float(duration_s) <= hi
    out.append({"check": "duration", "level": "ok" if ok else "fail",
                "detail": f"{duration_s:.2f}s" + ("" if ok else f" (need {lo:g}-{hi:g}s)"), "value": round(duration_s, 3)})
    ok = abs(float(fps) - CLIP_FPS) <= 0.01
    out.append({"check": "fps", "level": "ok" if ok else "fail",
                "detail": f"{fps:.3f} fps" + ("" if ok else f" (need {CLIP_FPS:g})"), "value": round(fps, 3)})
    r = width / float(height) if height else 0.0
    ok = abs(r - ASPECT) / ASPECT <= ASPECT_TOL
    out.append({"check": "aspect", "level": "ok" if ok else "fail",
                "detail": f"{width}x{height}" + ("" if ok else " (need 9:16)"), "value": round(r, 4)})
    return out


def first_frame_match(frame0_bgr, still_bgr, size=(256, 456)):
    """v4.20: SSIM (grayscale, Gaussian window) between the clip's frame 0 and the locked first-frame still."""
    import cv2

    a = cv2.resize(cv2.cvtColor(frame0_bgr, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float64)
    b = cv2.resize(cv2.cvtColor(still_bgr, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA).astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (11, 11), 1.5)  # noqa: E731
    mu_a, mu_b = blur(a), blur(b)
    va, vb, cov = blur(a * a) - mu_a ** 2, blur(b * b) - mu_b ** 2, blur(a * b) - mu_a * mu_b
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return float(ssim.mean())
