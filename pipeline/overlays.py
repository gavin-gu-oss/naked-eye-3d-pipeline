"""
OutFrame-GG v4.10.0 3-Layer RGBA Overlay & Dual-Layer Physical Shadow Compositing Engine.

8 Consolidated Overlay Schemes:
  - A:  Cinema pure-black letterbox bars (configurable bar_ratio, default 21.8% top/bottom)
  - F1: Centered inset rounded smartphone bezel over dark charcoal canvas (no notch/text)
  - F2: Tightened high-contrast camera viewfinder (50% dim + subtle blur + bold 9px white L-brackets)
  - G1: Adaptive frosted glass frame (dynamic outer Gaussian blur + ~20% dim + 3px white glass hairline)
  - M1: Museum warm oat-gray matte paper (#EAE6DF) + thin inner bevel double-line
  - FL: Full-wrap text-free 35mm cinema filmstrip (left/right sprocket rails + top/bottom 360px dividers)
  - TP: 6-degree tilted floating white-bordered photo card over blurred darkened backdrop
  - B2: Bold 26px dual white vertical bars at x=25% and x=75% (auto-defaults pop_trigger='border_touch')

Layer math:
  M = (1 - Fa) * B + Fa * O'
  R = (1 - eff_a) * M + eff_a * F
  where Fa == 0 (open window): R == B bit-identically (zero background degradation, never darkened by shadow).

Dual-layer physical shadow (all non-A schemes):
  - Layer 1 Contact Shadow: tight offset (2px, 4px), sigma=3.5 -> grounds subject right on frame edge
  - Layer 2 Drop Shadow:    depth-scaled offset (8..18px, 12..26px), sigma=14..22 -> conveys floating height
  - Material-tuned opacity strength & configurable shadow_dir ('bottom_right' | 'bottom_left' | 'bottom').
"""
import cv2
import numpy as np

from .config import (
    DEFAULT_BAR_RATIO,
    DEFAULT_SHADOW_DIR,
    PIPELINE_VERSION,
    REF_H,
    REF_W,
    TARGET_H,
    TARGET_W,
    VALID_POP_REGIONS,
    VALID_SHADOW_DIRS,
    VALID_TECHS,
)

# Geometry constants, authored in REF units (1080x1920); every canvas size is derived from them (v4.14.0)
F1_SCREEN = (130, 290, 950, 1630, 68)       # (x1, y1, x2, y2, radius) centered inset phone screen
F2_WINDOW = (155, 420, 925, 1480)           # (x1, y1, x2, y2) tightened high-contrast viewfinder
G1_WINDOW = (130, 380, 950, 1500)           # (x1, y1, x2, y2) adaptive frosted glass sharp inner window
M1_WINDOW = (120, 390, 960, 1490)           # (x1, y1, x2, y2) museum warm oat-gray matte inner window
FL_WINDOW = (110, 360, 970, 1560)           # (x1, y1, x2, y2) full-wrap 35mm filmstrip open frame
TP_WINDOW = (140, 420, 940, 1480)           # (x1, y1, x2, y2) unrotated inner photo rect before -6 deg tilt
TP_ANGLE_DEG = -6.0
TP_BORDER_PX = 28
B2_BAR_XS = (270, 810)                      # x=25%, x=75% of 1080px
B2_BAR_W = 26

# Material-tuned dual-layer shadow strengths: (contact_k, drop_k)
_SHADOW_STRENGTH = {
    "M1": (0.36, 0.30),
    "B2": (0.36, 0.30),
    "TP": (0.36, 0.30),
    "G1": (0.26, 0.22),
    "F2": (0.26, 0.22),
    "F1": (0.18, 0.16),
    "FL": (0.18, 0.16),
    "A": (0.30, 0.24),           # light-tone bars only (v4.15.0)
}

_SHADOW_DIR_SIGN = {
    "bottom_right": (1.0, 1.0),
    "bottom_left": (-1.0, 1.0),
    "bottom": (0.0, 1.0),
}


def _canvas(size=None):
    """(W, H, scale) for a canvas; default = analysis canvas (TARGET)."""
    w, h = (TARGET_W, TARGET_H) if size is None else (int(size[0]), int(size[1]))
    return w, h, w / float(REF_W)


def _bar_rows(bar_ratio=None, height=None):
    ratio = DEFAULT_BAR_RATIO if bar_ratio is None else float(bar_ratio)
    ratio = max(0.05, min(0.40, ratio))
    return int(round((TARGET_H if height is None else height) * ratio))


def _fill_rounded_rect(m, xa, ya, xb, yb, rad, color=255, line_type=cv2.LINE_8):
    cv2.rectangle(m, (xa + rad, ya), (xb - rad, yb), color, -1)
    cv2.rectangle(m, (xa, ya + rad), (xb, yb - rad), color, -1)
    for cx, cy in [(xa + rad, ya + rad), (xb - rad, ya + rad), (xa + rad, yb - rad), (xb - rad, yb - rad)]:
        cv2.circle(m, (cx, cy), rad, color, -1, lineType=line_type)


def _aa_rounded_mask(xa, ya, xb, yb, rad, ss=4, w=REF_W, h=REF_H):
    """Anti-aliased rounded-rectangle coverage (supersampled), float32 0..1 (REF canvas by default)."""
    m = np.zeros((h * ss, w * ss), dtype=np.uint8)
    _fill_rounded_rect(m, xa * ss, ya * ss, xb * ss + ss - 1, yb * ss + ss - 1, rad * ss)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _rotated_rect_mask(x1, y1, x2, y2, angle_deg, ss=2, w=REF_W, h=REF_H):
    """Anti-aliased rotated rectangle mask (float32 0..1) centered on the rectangle midpoint (REF canvas by default)."""
    H, W = h * ss, w * ss
    cx = 0.5 * (x1 + x2) * ss
    cy = 0.5 * (y1 + y2) * ss
    rw = (x2 - x1) * ss
    rh = (y2 - y1) * ss
    box = cv2.boxPoints(((cx, cy), (rw, rh), float(angle_deg)))
    pts = np.round(box).astype(np.int32)
    m = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(m, pts, 255, lineType=cv2.LINE_AA)
    return cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def build_pop_region_mask(pop_region="all", target_h=TARGET_H, target_w=TARGET_W, feather_px=None):
    """
    v4.7.0+ Mode D localized pop-out spatial mask (float32 HxW in [0, 1]):
      - 'all':         full frame (1.0 everywhere)
      - 'top_only':    upper half pops out over top border (e.g. head / top of an object), lower half stays behind bottom bar
      - 'bottom_only': lower half pops out over bottom border (e.g. feet / base of an object), upper half stays behind top bar
    """
    reg = str(pop_region or "all").strip().lower()
    if reg not in VALID_POP_REGIONS:
        raise ValueError(f"Unsupported pop_region '{reg}' (valid: {VALID_POP_REGIONS})")
    if reg == "all":
        return None
    mid = target_h // 2
    y = np.arange(target_h, dtype=np.float32)
    if feather_px is None:
        feather_px = 24.0 * target_w / float(REF_W)
    half_f = max(1.0, float(feather_px))
    if reg == "top_only":
        ramp = np.clip((mid + half_f - y) / (2.0 * half_f), 0.0, 1.0)
    else:  # bottom_only
        ramp = np.clip((y - (mid - half_f)) / (2.0 * half_f), 0.0, 1.0)
    return np.repeat(ramp[:, None], target_w, axis=1).astype(np.float32)


# =========================================================================================================
# v4.15.0 parametric frame engine
#   One preset table + one layout resolver drive every frame type. A layout (REF 1080x1920 units) carries the
#   window / bar geometry, tone and edge line. With safe_zone="none", the native tone and no edge line, every preset
#   renders pixel-identically to v4.14 (verified against golden arrays in tests/test_outframe_v415.py).
# =========================================================================================================
FRAME_PRESETS = {
    "A":  {"family": "bars",       "tier": "core",     "native_tone": "dark",  "label": "Window bars"},
    "M1": {"family": "matte",      "tier": "core",     "native_tone": "light", "label": "Matte",
           "window": M1_WINDOW},
    "G1": {"family": "glass",      "tier": "core",     "label": "Frosted glass", "window": G1_WINDOW},
    "TP": {"family": "card",       "tier": "core",     "label": "Tilted photo card", "window": TP_WINDOW,
           "angle": TP_ANGLE_DEG},
    "F1": {"family": "bezel",      "tier": "optional", "native_tone": "dark",  "label": "Phone bezel",
           "window": F1_SCREEN[:4], "radius": F1_SCREEN[4]},
    "FL": {"family": "film",       "tier": "optional", "label": "Filmstrip", "window": FL_WINDOW},
    "F2": {"family": "viewfinder", "tier": "optional", "label": "Viewfinder", "window": F2_WINDOW},
    "B2": {"family": "split_bars", "tier": "special",  "label": "Vertical split bars (side-crossing shots)"},
}
CORE_TECHS = tuple(t for t, p in FRAME_PRESETS.items() if p["tier"] == "core")
OPTIONAL_TECHS = tuple(t for t, p in FRAME_PRESETS.items() if p["tier"] == "optional")
SPECIAL_TECHS = tuple(t for t, p in FRAME_PRESETS.items() if p["tier"] == "special")

# Platform UI bands that cover the video, in REF px. Xiaohongshu values measured on 2026-12-05 from iPhone and
# Android screenshots of the full-screen video page: top icon row ~205-250 px, bottom author row + caption
# (+ quoted note) ~180-330 px, and tall screens crop ~58-67 px per side to fill.
PLATFORM_SAFE_ZONES = {
    "none": None,
    "xiaohongshu": {"top": 250, "bottom": 330, "side": 60},
}
DEFAULT_SAFE_ZONE = "xiaohongshu"
DEFAULT_POP_BAND_PX = 180          # REF px of frame kept visible between a window edge and a UI band
MIN_WINDOW_H = 700                 # REF px: never shrink a window below this height
FRAME_TONES = ("auto", "native", "dark", "light")
TONE_FAMILIES = ("bars", "matte", "bezel")
TONE_LUMA = {"dark": 12.0, "light": 230.0}
TONE_SWITCH_MARGIN = 25.0          # switch away from the native tone only when contrast improves by this much

_TONE_COLORS = {
    "bars":  {"dark":  {"base": (0, 0, 0), "edge": (88, 88, 90)},
              "light": {"base": (226, 230, 234), "edge": (150, 154, 158)}},
    "matte": {"light": {"base": (223, 230, 234), "bevel_outer": (194, 200, 204), "bevel_inner": (164, 170, 174)},
              "dark":  {"base": (40, 42, 44), "bevel_outer": (72, 74, 76), "bevel_inner": (98, 100, 102)}},
    "bezel": {"dark":  {"canvas": (28, 26, 25), "metal": (62, 60, 58), "body": (14, 14, 15)},
              "light": {"canvas": (228, 230, 232), "metal": (188, 190, 194), "body": (246, 246, 248)}},
}


def pick_frame_tone(subject_luma, native):
    """Pure: choose 'dark' or 'light' for a frame so the subject edge contrasts most; native wins near ties."""
    if subject_luma is None or native is None:
        return native
    other = "light" if native == "dark" else "dark"
    d_native = abs(float(subject_luma) - TONE_LUMA[native])
    d_other = abs(float(subject_luma) - TONE_LUMA[other])
    return other if d_other > d_native + TONE_SWITCH_MARGIN else native


def resolve_frame_layout(tech, bar_ratio=None, safe_zone="none", pop_band_px=None, tone=None, edge_line=False,
                         subject_luma=None):
    """
    Resolve a preset into a concrete layout (REF units). Defaults reproduce the v4.14 frames exactly.
      safe_zone:   "none" | "xiaohongshu" | {"top", "bottom", "side"} — window/bar edges keep `pop_band_px` of frame
                   visible outside the platform UI bands, so the break-out is not hidden under captions.
      tone:        None / "native" | "auto" (from subject_luma) | "dark" | "light" — bars / matte / bezel families.
      edge_line:   thin contrasting line on the inner edge of the bars (family "bars").
    """
    if tech not in FRAME_PRESETS:
        raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")
    preset = FRAME_PRESETS[tech]
    fam = preset["family"]
    if isinstance(safe_zone, dict) or safe_zone is None:
        sz, sz_name = safe_zone, ("custom" if safe_zone else "none")
    else:
        key = str(safe_zone).strip().lower()
        if key not in PLATFORM_SAFE_ZONES:
            raise ValueError(f"Unknown safe_zone '{safe_zone}' (valid: {tuple(PLATFORM_SAFE_ZONES)} or a dict)")
        sz, sz_name = PLATFORM_SAFE_ZONES[key], key
    band = DEFAULT_POP_BAND_PX if pop_band_px is None else int(pop_band_px)
    lay = {"tech": tech, "family": fam, "tier": preset["tier"], "safe_zone": sz_name,
           "safe_zone_px": dict(sz) if sz else None, "pop_band_px": band if sz else 0}
    if fam == "bars":
        rows = _bar_rows(bar_ratio, height=REF_H)
        top = bot = rows
        if sz:
            top, bot = max(rows, sz["top"] + band), max(rows, sz["bottom"] + band)
            if REF_H - top - bot < MIN_WINDOW_H:
                spare = max(0, REF_H - MIN_WINDOW_H)
                scale = spare / float(top + bot)
                top, bot = int(top * scale), int(bot * scale)
        lay.update({"bar_ratio": bar_ratio, "bar_rows_native": rows, "bar_top": int(top), "bar_bottom": int(bot)})
    elif "window" in preset:
        x1, y1, x2, y2 = preset["window"]
        if sz:
            ny1, ny2 = max(y1, sz["top"] + band), min(y2, REF_H - sz["bottom"] - band)
            if ny2 - ny1 < MIN_WINDOW_H:
                mid = 0.5 * (ny1 + ny2)
                ny1, ny2 = int(mid - MIN_WINDOW_H / 2), int(mid + MIN_WINDOW_H / 2)
            y1, y2 = int(ny1), int(ny2)
        lay["window"] = (int(x1), int(y1), int(x2), int(y2))
        for k in ("radius", "angle"):
            if k in preset:
                lay[k] = preset[k]
    native = preset.get("native_tone")
    if fam in TONE_FAMILIES:
        req = "native" if tone is None else str(tone).strip().lower()
        if req not in FRAME_TONES:
            raise ValueError(f"Unknown frame tone '{tone}' (valid: {FRAME_TONES})")
        req = native if req == "native" else req
        lay["tone"] = pick_frame_tone(subject_luma, native) if req == "auto" else req
    else:
        lay["tone"] = None
    lay["edge_line"] = bool(edge_line) and fam == "bars"
    lay["subject_luma"] = None if subject_luma is None else round(float(subject_luma), 1)
    return lay


def _layout_or_legacy(tech, bar_ratio, layout):
    return layout if layout is not None else resolve_frame_layout(tech, bar_ratio=bar_ratio)


def _draw_bars(h, w, top, bot, tone, edge_line, k):
    O = np.zeros((h, w, 3), dtype=np.float32)
    Fa = np.zeros((h, w), dtype=np.float32)
    Fa[:top, :] = 1.0
    Fa[h - bot:, :] = 1.0
    col = _TONE_COLORS["bars"][tone or "dark"]
    if tone == "light":
        O[:top, :] = col["base"]
        O[h - bot:, :] = col["base"]
    if edge_line:
        t = max(2, int(round(3 * k)))
        O[max(0, top - t):top, :] = col["edge"]
        O[h - bot:min(h, h - bot + t), :] = col["edge"]
    return O, Fa


_OVERLAY_ARRAY_KEYS = ("O", "Fa", "outer_mask", "bracket_alpha", "hairline_alpha",
                       "card_border_alpha", "backdrop_mask", "inner_mask")


def build_static_overlay(tech, window_rgba=None, bar_ratio=None, size=None, layout=None):
    """
    Build the overlay descriptor of any preset on a canvas of `size` (W, H); default = analysis canvas.
    Designs are drawn at REF 1080x1920 and area-downsampled to smaller canvases (bars are drawn exactly per canvas).
    `layout` (from resolve_frame_layout) adds safe-zone geometry, tone and edge line; None = v4.14 frame.
    Returns dict {O, Fa, dynamic, scale, tone, layout, ...}.
    """
    lay = _layout_or_legacy(tech, bar_ratio, layout)
    w, h, sc = _canvas(size)
    ref = _build_overlay_ref(lay)
    ref.update({"scale": sc, "tone": lay.get("tone"), "layout": lay})
    if (w, h) == (REF_W, REF_H):
        return ref
    out = dict(ref)
    for k in _OVERLAY_ARRAY_KEYS:
        if k in ref and isinstance(ref[k], np.ndarray):
            out[k] = cv2.resize(ref[k], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if lay["family"] == "bars":                         # bars stay pixel-exact on every canvas
        if lay["bar_top"] == lay["bar_rows_native"] and lay["bar_bottom"] == lay["bar_rows_native"]:
            top = bot = _bar_rows(lay.get("bar_ratio"), height=h)
        else:
            top = int(round(lay["bar_top"] * h / float(REF_H)))
            bot = int(round(lay["bar_bottom"] * h / float(REF_H)))
        out["O"], out["Fa"] = _draw_bars(h, w, top, bot, lay.get("tone"), lay.get("edge_line"), sc)
        out["bar_rows"], out["bar_top"], out["bar_bottom"] = top, top, bot
    if "blur_sigma" in out:
        out["blur_sigma"] = float(ref["blur_sigma"]) * sc
    return out


def _build_overlay_ref(lay):
    """Overlay drawn at REF resolution (1080x1920) from a resolved layout."""
    H, W = REF_H, REF_W
    tech, fam, tone = lay["tech"], lay["family"], lay.get("tone")
    O = np.zeros((H, W, 3), dtype=np.float32)
    Fa = np.zeros((H, W), dtype=np.float32)

    if fam == "bars":
        top, bot = lay["bar_top"], lay["bar_bottom"]
        O, Fa = _draw_bars(H, W, top, bot, tone, lay.get("edge_line"), 1.0)
        return {"O": O, "Fa": Fa, "dynamic": False, "bar_rows": top, "bar_top": top, "bar_bottom": bot}

    if fam == "bezel":
        x1, y1, x2, y2 = lay["window"]
        r = lay["radius"]
        screen = _aa_rounded_mask(x1, y1, x2, y2, r)
        bezel = _aa_rounded_mask(x1 - 20, y1 - 20, x2 + 20, y2 + 20, r + 14)
        rim = _aa_rounded_mask(x1 - 24, y1 - 24, x2 + 24, y2 + 24, r + 16)
        cols = _TONE_COLORS["bezel"][tone or "dark"]
        canvas = np.array(cols["canvas"], dtype=np.float32)
        metal = np.array(cols["metal"], dtype=np.float32)
        body = np.array(cols["body"], dtype=np.float32)
        O[:] = (
            canvas * (1.0 - rim[:, :, None])
            + metal * (rim - bezel)[:, :, None]
            + body * bezel[:, :, None]
        )
        Fa = 1.0 - screen
        return {"O": O, "Fa": Fa, "dynamic": False}

    if fam == "viewfinder":
        x1, y1, x2, y2 = lay["window"]
        outer = np.ones((H, W), dtype=np.float32)
        outer[y1:y2, x1:x2] = 0.0
        br = np.zeros((H, W), dtype=np.uint8)
        L, t = 84, 9
        for (cx, cy, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(br, (cx, cy), (cx + dx * L, cy), 255, t, cv2.LINE_AA)
            cv2.line(br, (cx, cy), (cx, cy + dy * L), 255, t, cv2.LINE_AA)
        ab = br.astype(np.float32) / 255.0
        dim = 0.50 * outer
        Fa_static = ab + dim * (1.0 - ab)
        O_static = (255.0 * ab / np.maximum(Fa_static, 1e-6))[:, :, None].repeat(3, axis=2)
        return {
            "O": O_static,
            "Fa": np.clip(outer + ab, 0.0, 1.0),
            "dynamic": True,
            "outer_mask": outer,
            "bracket_alpha": ab,
            "dim_factor": 0.50,
            "blur_sigma": 6.0,
        }

    if fam == "glass":
        x1, y1, x2, y2 = lay["window"]
        outer = np.ones((H, W), dtype=np.float32)
        outer[y1:y2, x1:x2] = 0.0
        line = np.zeros((H, W), dtype=np.uint8)
        cv2.rectangle(line, (x1, y1), (x2 - 1, y2 - 1), 255, 3, cv2.LINE_AA)
        hl = (line.astype(np.float32) / 255.0) * 0.72
        Fa = np.clip(outer + hl, 0.0, 1.0)
        O[:] = np.array([210, 210, 210], dtype=np.float32)
        return {
            "O": O,
            "Fa": Fa,
            "dynamic": True,
            "outer_mask": outer,
            "hairline_alpha": hl,
            "dim_factor": 0.80,
            "blur_sigma": 22.0,
        }

    if fam == "matte":
        x1, y1, x2, y2 = lay["window"]
        Fa[:, :] = 1.0
        Fa[y1:y2, x1:x2] = 0.0
        cols = _TONE_COLORS["matte"][tone or "light"]
        O[:] = np.array(cols["base"], dtype=np.float32)
        bevel_outer = np.array(cols["bevel_outer"], dtype=np.float32)
        bevel_inner = np.array(cols["bevel_inner"], dtype=np.float32)
        O_u8 = np.clip(O, 0, 255).astype(np.uint8)
        cv2.rectangle(O_u8, (x1 - 10, y1 - 10), (x2 + 10, y2 + 10), tuple(int(c) for c in bevel_outer), 2, cv2.LINE_AA)
        cv2.rectangle(O_u8, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), tuple(int(c) for c in bevel_inner), 3, cv2.LINE_AA)
        O = O_u8.astype(np.float32)
        return {"O": O, "Fa": Fa, "dynamic": False}

    if fam == "film":
        x1, y1, x2, y2 = lay["window"]
        Fa[:, :] = 1.0
        Fa[y1:y2, x1:x2] = 0.0
        O[:] = np.array([22, 22, 24], dtype=np.float32)
        O_u8 = O.astype(np.uint8)
        cv2.line(O_u8, (x1, y1 - 2), (x2, y1 - 2), (48, 48, 52), 3)
        cv2.line(O_u8, (x1, y2 + 2), (x2, y2 + 2), (48, 48, 52), 3)
        hole_w, hole_h, pitch = 44, 62, 118
        left_x0 = (x1 - hole_w) // 2
        right_x0 = x2 + (W - x2 - hole_w) // 2
        for y0 in range(36, H - hole_h - 10, pitch):
            for hx0 in (left_x0, right_x0):
                _fill_rounded_rect(O_u8, hx0, y0, hx0 + hole_w, y0 + hole_h, 10, color=(205, 205, 208), line_type=cv2.LINE_AA)
        O = O_u8.astype(np.float32)
        return {"O": O, "Fa": Fa, "dynamic": False}

    if fam == "card":
        x1, y1, x2, y2 = lay["window"]
        ang = lay.get("angle", TP_ANGLE_DEG)
        inner = _rotated_rect_mask(x1, y1, x2, y2, ang)
        card = _rotated_rect_mask(
            x1 - TP_BORDER_PX, y1 - TP_BORDER_PX,
            x2 + TP_BORDER_PX, y2 + TP_BORDER_PX + 54,  # slightly thicker bottom photo chin
            ang,
        )
        border_w = np.clip(card - inner, 0.0, 1.0)
        backdrop_mask = np.clip(1.0 - card, 0.0, 1.0)
        Fa = np.clip(1.0 - inner, 0.0, 1.0)
        O[:] = np.array([248, 248, 248], dtype=np.float32) * border_w[:, :, None] + np.array([28, 28, 30], dtype=np.float32) * backdrop_mask[:, :, None]
        return {
            "O": O,
            "Fa": Fa,
            "dynamic": True,
            "card_border_alpha": border_w,
            "backdrop_mask": backdrop_mask,
            "inner_mask": inner,
            "dim_factor": 0.42,
            "blur_sigma": 20.0,
        }

    if fam == "split_bars":
        half_w = B2_BAR_W // 2
        for cx in B2_BAR_XS:
            xa, xb = max(0, cx - half_w), min(W, cx + half_w)
            Fa[:, xa:xb] = 1.0
            O[:, xa:xb] = np.array([255, 255, 255], dtype=np.float32)
        return {"O": O, "Fa": Fa, "dynamic": False}

    raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")


def overlay_for_frame(tech, frame_bgr, overlay):
    """Return (O, Fa) for the given frame. Synthesizes dynamic blurred outer canvas for F2 / G1 / TP."""
    if not overlay.get("dynamic"):
        return overlay["O"], overlay["Fa"]

    scene = frame_bgr.astype(np.float32)
    fh, fw = scene.shape[:2]
    sigma = float(overlay.get("blur_sigma", 16.0))
    # Downscale-blur-upscale for a fast smooth Gaussian blur on any canvas size
    s = 4 if sigma >= 14.0 * fw / float(REF_W) else 2
    small = cv2.resize(scene, (fw // s, fh // s), interpolation=cv2.INTER_AREA)
    blurred_s = cv2.GaussianBlur(small, (0, 0), sigma / float(s))
    blurred = cv2.resize(blurred_s, (fw, fh), interpolation=cv2.INTER_LINEAR)

    if tech == "F2":
        dim_f = float(overlay.get("dim_factor", 0.50))
        ab = overlay["bracket_alpha"][:, :, None]
        outer_col = blurred * dim_f
        O = outer_col * (1.0 - ab) + 255.0 * ab
        return O, overlay["Fa"]

    if tech == "G1":
        dim_f = float(overlay.get("dim_factor", 0.80))
        hl = overlay["hairline_alpha"][:, :, None]
        # Subtle milky frosted glass tint + 20% dim
        frosted = blurred * dim_f + 22.0
        O = np.clip(frosted * (1.0 - hl) + 255.0 * hl, 0.0, 255.0)
        return O, overlay["Fa"]

    if tech == "TP":
        dim_f = float(overlay.get("dim_factor", 0.42))
        bw = overlay["card_border_alpha"][:, :, None]
        bd = overlay["backdrop_mask"][:, :, None]
        backdrop_col = blurred * dim_f
        denom = np.maximum(bw + bd, 1e-6)
        O = (np.array([250, 250, 250], dtype=np.float32) * bw + backdrop_col * bd) / denom
        return np.clip(O, 0.0, 255.0), overlay["Fa"]

    return overlay["O"], overlay["Fa"]


def make_phone_bezel_overlay(frame_bgr, bg_bgr=(28, 26, 25)):
    ov = build_static_overlay("F1")
    fa = ov["Fa"][:, :, None]
    return np.clip(frame_bgr.astype(np.float32) * (1 - fa) + ov["O"] * fa + 0.5, 0, 255).astype(np.uint8)


def make_viewfinder_overlay(frame_bgr):
    ov = build_static_overlay("F2")
    O, Fa = overlay_for_frame("F2", frame_bgr, ov)
    fa = Fa[:, :, None]
    return np.clip(frame_bgr.astype(np.float32) * (1 - fa) + O * fa + 0.5, 0, 255).astype(np.uint8)


def get_frame_border_mask(tech, window_rgba=None, bar_ratio=None, size=None, layout=None):
    """Boolean mask of virtual frame / border pixels (pop-out is measured only here) on a canvas of `size`."""
    lay = _layout_or_legacy(tech, bar_ratio, layout)
    w, h, _ = _canvas(size)
    if lay["family"] == "bars":
        ov = build_static_overlay(tech, bar_ratio=bar_ratio, size=(w, h), layout=lay)
        return ov["Fa"] > 0.5
    ref = _border_mask_ref(lay)
    if (w, h) == (REF_W, REF_H):
        return ref
    return cv2.resize(ref.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5


def _border_mask_ref(lay):
    H, W = REF_H, REF_W
    fam = lay["family"]
    mask = np.zeros((H, W), dtype=bool)
    if fam == "bezel":
        x1, y1, x2, y2 = lay["window"]
        inner = np.zeros((H, W), dtype=np.uint8)
        _fill_rounded_rect(inner, x1, y1, x2, y2, lay["radius"])
        return inner == 0
    if fam in ("viewfinder", "glass", "matte", "film"):
        x1, y1, x2, y2 = lay["window"]
        mask[:, :] = True
        mask[y1:y2, x1:x2] = False
        return mask
    if fam == "card":
        x1, y1, x2, y2 = lay["window"]
        inner = _rotated_rect_mask(x1, y1, x2, y2, lay.get("angle", TP_ANGLE_DEG))
        return inner < 0.5
    if fam == "split_bars":
        half_w = B2_BAR_W // 2
        for cx in B2_BAR_XS:
            mask[:, max(0, cx - half_w):min(W, cx + half_w)] = True
        return mask
    raise ValueError(f"Unsupported frame family '{fam}'")


def _blur_fusion_step(image, F, B, alpha, r):
    a3 = alpha[:, :, None]
    blurred_alpha = cv2.blur(alpha, (r, r))[:, :, None]
    blurred_F = cv2.blur(F * a3, (r, r)) / (blurred_alpha + 1e-5)
    blurred_B = cv2.blur(B * (1.0 - a3), (r, r)) / ((1.0 - blurred_alpha) + 1e-5)
    F = blurred_F + a3 * (image - a3 * blurred_F - (1.0 - a3) * blurred_B)
    return np.clip(F, 0.0, 1.0), blurred_B


def estimate_foreground(image_bgr_u8, alpha, scale=None):
    """Forte & Pitie (2021) approximate fast foreground colour estimation (two-pass blur fusion). Float 0..255."""
    img = image_bgr_u8.astype(np.float32) / 255.0
    a = alpha.astype(np.float32)
    k = float(scale) if scale is not None else 1.0
    F, B = _blur_fusion_step(img, img, img, a, max(3, int(round(90 * k))))
    F, _ = _blur_fusion_step(img, F, B, a, max(2, int(round(6 * k))))
    return F * 255.0


def _to_linear(x):
    x = np.clip(x / 255.0, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055) * 255.0


def apply_dual_layer_shadow(O, eff_a, tech, pop_drive, shadow_dir=DEFAULT_SHADOW_DIR, tone=None):
    """
    v4.10.0 Dual-layer physical shadow projected onto overlay layer O (never affects open window where Fa == 0):
      - Layer 1 Contact Shadow: tight offset (dx=2, dy=4), sigma=3.5
      - Layer 2 Drop Shadow:    depth-scaled offset (dx=8..18, dy=12..26), sigma=14..22
    """
    if (tech == "A" and tone != "light") or not np.any(eff_a > 0.002):   # shadows vanish on black bars
        return O
    sdir = str(shadow_dir or DEFAULT_SHADOW_DIR).strip().lower()
    if sdir not in VALID_SHADOW_DIRS:
        raise ValueError(f"Unsupported shadow_dir '{sdir}' (valid: {VALID_SHADOW_DIRS})")
    sx, sy = _SHADOW_DIR_SIGN[sdir]
    contact_k, drop_k = _SHADOW_STRENGTH.get(tech, (0.24, 0.20))
    h, w = eff_a.shape[:2]
    k = w / float(REF_W)                               # offsets/blur authored in REF px

    # Layer 1: tight contact shadow
    M_contact = np.float32([[1.0, 0.0, sx * 2.0 * k], [0.0, 1.0, sy * 4.0 * k]])
    sh_contact = cv2.GaussianBlur(
        cv2.warpAffine(eff_a, M_contact, (w, h)), (0, 0), 3.5 * k
    )

    # Layer 2: dynamic floating drop shadow scaling with pop_drive
    dx_drop = sx * (8.0 + 10.0 * pop_drive) * k
    dy_drop = sy * (12.0 + 14.0 * pop_drive) * k
    sigma_drop = (14.0 + 8.0 * pop_drive) * k
    M_drop = np.float32([[1.0, 0.0, dx_drop], [0.0, 1.0, dy_drop]])
    sh_drop = cv2.GaussianBlur(
        cv2.warpAffine(eff_a, M_drop, (w, h)), (0, 0), sigma_drop
    )

    atten = np.clip(sh_contact * contact_k + sh_drop * drop_k, 0.0, 0.55)
    return O * (1.0 - atten)[:, :, None]


def clean_border_alpha(eff_a, region, low=0.12, high=0.28):
    """
    Border Alpha Clean Gate (Fix #1):
      - Inside the frame/black-bar region (Fa > 1e-3), snaps low semi-transparent haze (<= low) to 0.0
        and smoothly ramps (low..high) so thin background slits and mottled soft-edge halos never bleed into
        pure black bars while preserving crisp soft edges above `high`.
      - Open-window pixels (~region) remain bit-identically untouched.
    """
    low = float(max(0.0, min(0.5, low)))
    high = float(max(low + 1e-4, min(0.95, high)))
    if not np.any(region):
        return eff_a
    out = eff_a.copy()
    sub = out[region]
    ramp = np.clip((sub - low) / (high - low), 0.0, 1.0) * high
    out[region] = np.where(sub <= low, 0.0, np.where(sub < high, ramp, sub))
    return out.astype(np.float32)


OUTFRAME_ANCHOR_PX = 1500         # REF px of opaque subject inside the window that anchors an out-of-frame piece
OUTFRAME_LINK_PX = 24             # REF px gap still counted as "attached" (whiskers, fur strands, a toe pad)
OUTFRAME_HAZE_MAX_ALPHA = 0.6     # alpha below this, far from the opaque core, is treated as haze
OUTFRAME_HAZE_R0_PX = 36          # REF px from the core where haze starts to fade
OUTFRAME_HAZE_R1_PX = 72          # REF px from the core where haze is gone
OUTFRAME_HAZE_MIN_CORE_PX = 800   # skip the haze rule when the subject has (almost) no opaque core


def _ellipse(r):
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def anchored_outframe_keep(alpha_f32, region, k, anchor_px=OUTFRAME_ANCHOR_PX, link_px=OUTFRAME_LINK_PX, thr=0.3):
    """
    v4.18.0 (pure): bool map of subject pieces that may be drawn over the frame.
    A piece is kept only when it is joined (allowing a `link_px` gap) to at least `anchor_px` REF px of opaque subject
    inside the open window. A leg seen under the frame while the body above it is hidden behind leaves (S01), or a
    stray patch the matting model left on the background, is not joined to anything in the window and is dropped:
    drawn over the frame it would float on the canvas with no body. Pixels inside the window are always kept.
    """
    m = (alpha_f32 > thr).astype(np.uint8)
    if not m.any():
        return np.ones(alpha_f32.shape, dtype=bool)
    md = cv2.dilate(m, _ellipse(round(link_px * k))) if link_px > 0 else m
    n, lab = cv2.connectedComponents(md, connectivity=8)
    inwin = (~region) & (alpha_f32 > 0.5)
    cnt = np.bincount(lab[inwin], minlength=n)
    ok = cnt >= anchor_px * k * k
    ok[0] = False
    return ok[lab] | ~region


def outframe_haze_weight(alpha_f32, region, k, max_alpha=OUTFRAME_HAZE_MAX_ALPHA, r0=OUTFRAME_HAZE_R0_PX,
                         r1=OUTFRAME_HAZE_R1_PX, min_core_px=OUTFRAME_HAZE_MIN_CORE_PX, core_thr=0.85):
    """
    v4.18.0 (pure): 0..1 weight that fades semi-transparent matte far from the opaque subject core, over the frame only.
    Fur and whisker fringes sit within a few dozen px of the core and keep weight 1; a grey half-transparent sheet the
    matting model smeared beside a fast head shake (G03 frame 171) lies further out and fades to 0.
    """
    w = np.ones(alpha_f32.shape, dtype=np.float32)
    core = (alpha_f32 >= core_thr).astype(np.uint8)
    if core.sum() < min_core_px * k * k:
        return w
    dist = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    r0p, r1p = r0 * k, max(r0 * k + 1.0, r1 * k)
    fade = np.clip((r1p - dist) / (r1p - r0p), 0.0, 1.0).astype(np.float32)
    haze = region & (alpha_f32 < max_alpha)
    w[haze] = fade[haze]
    return w


def outframe_gate(alpha_f32, region, k, haze=True, **kw):
    """v4.18.0 (pure): combined out-of-frame gate (anchor x haze), float32 0..1; 1 everywhere inside the window."""
    g = anchored_outframe_keep(alpha_f32, region, k, **kw).astype(np.float32)
    if haze:
        g *= outframe_haze_weight(alpha_f32, region, k)
    return g


FOCUS_PULL_DEFAULT = 0.6          # [focus_pull] 0 = off, 1 = strongest; scaled by the eased pop weight per frame
FOCUS_PULL_SIGMA_MAX = 5.0        # REF px (1080-wide) when focus_pull * pop == 1; scaled to the canvas
FOCUS_PULL_DIM_MAX = 0.10         # background brightness reduction when focus_pull * pop == 1


def focus_pull_schedule(pop_weights, fps, ramp_sec=0.4):
    """
    Smooth per-frame focus-pull weights from the (fast, 0.12 s) pop schedule: a centered raised-cosine moving
    average, so the background starts softening slightly before the break-out and never snaps between frames.
    Pure function; returns float32 array in [0, 1] of the same length.
    """
    p = np.clip(np.asarray(pop_weights, dtype=np.float32), 0.0, 1.0)
    n = int(round(max(0.0, float(ramp_sec)) * float(fps or 24.0)))
    if n < 2 or p.size < 2:
        return p
    k = np.hanning(n + 2)[1:-1].astype(np.float32)
    k /= k.sum()
    pad = len(k) // 2
    padded = np.pad(p, (pad, len(k) - 1 - pad), mode="edge")
    return np.clip(np.convolve(padded, k, mode="valid"), 0.0, 1.0).astype(np.float32)


def focus_pull_background(frame_bgr, alpha_f32, amount, sigma_max=FOCUS_PULL_SIGMA_MAX, dim_max=FOCUS_PULL_DIM_MAX):
    """
    v4.13.0 pop-moment focus pull: defocus and slightly dim everything that is NOT the subject, so the subject reads as
    being in front of the frame (depth-of-field + brightness separation cues).
      - Subject-excluded normalized convolution: blur(scene * (1-a)) / blur(1-a), so subject colour never bleeds into the
        blurred background (no halo around thin parts or fine strands).
      - Computed at half resolution (the result is a blur anyway).
      - Returns float32 BGR; pixels with alpha == 1 are returned unchanged.
    """
    amt = float(np.clip(amount, 0.0, 1.0))
    scene = frame_bgr.astype(np.float32)
    if amt <= 0.01:
        return scene
    h, w = alpha_f32.shape
    sigma_max = sigma_max * w / float(REF_W)            # authored in REF px
    a = np.clip(alpha_f32.astype(np.float32), 0.0, 1.0)
    wbg = 1.0 - a
    hw, hh = w // 2, h // 2
    s_half = cv2.resize(scene * wbg[:, :, None], (hw, hh), interpolation=cv2.INTER_AREA)
    w_half = cv2.resize(wbg, (hw, hh), interpolation=cv2.INTER_AREA)
    sig = max(0.3, sigma_max * amt / 2.0)
    num = cv2.GaussianBlur(s_half, (0, 0), sig)
    den = cv2.GaussianBlur(w_half, (0, 0), sig)[:, :, None]
    blurred_half = num / np.maximum(den, 1e-3)
    blurred = cv2.resize(blurred_half, (w, h), interpolation=cv2.INTER_LINEAR)
    # Where there is no background support at all (deep inside the subject) fall back to the original pixel.
    support = cv2.resize(np.clip(den[:, :, 0] * 8.0, 0.0, 1.0), (w, h), interpolation=cv2.INTER_LINEAR)[:, :, None]
    blurred = blurred * support + scene * (1.0 - support)
    target = blurred * (1.0 - dim_max * amt)
    mix = (amt * wbg)[:, :, None]
    return scene + mix * (target - scene)


def composite_depth_3d(frame_bgr, alpha_f32, depth_f32, tech, z_thresh, window_rgba=None, border_mask=None,
                       obj_pop_weight=None, decontaminate=True, overlay=None, linear=False,
                       return_overlap_px=False, pop_region_mask=None,
                       shadow_dir=DEFAULT_SHADOW_DIR, bar_ratio=None,
                       border_alpha_gate=True, border_alpha_low=0.12, border_alpha_high=0.28,
                       decontam_min_alpha=0.25, focus_pull=0.0, focus_weight=None,
                       return_background=False, parallax=0.0, parallax_weight=None, depth_map=None,
                       light_wrap_strength=0.0, motion_px=None, shutter=None, recoil=0.0, info=None,
                       outframe_anchor=False, outframe_haze=False, clean_floating=False):
    """
    3-layer RGBA compositing with v4.10.0 8-scheme overlays, dual-layer physical shadow,
    border alpha clean gate (prevents hazy leaks in black bars), and optional localized pop_region_mask.
    v4.16.0 depth cues (all off by default, so older callers render exactly as before):
      parallax (x parallax_weight, default focus weight): background recedes about the window centre;
      light_wrap_strength: light of the layer behind the subject bleeds into its edge over the frame;
      motion_px (dx, dy REF px/frame) + shutter: matte over the frame blurred along the motion like the colours;
      recoil (0..1 of the recoil response): the frame is pushed back about the window centre.
    `info` (dict) receives the effective border mask and recoil scale.
    Returns (out_bgr, border_overlap_ratio, eff_a[, overlap_px][, background]).
    """
    from pipeline import cues as _cues
    assert frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3, f"Unexpected frame shape: {frame_bgr.shape}"
    CH, CW = frame_bgr.shape[:2]                        # canvas: 720x1280 analysis or 1080x1920 delivery
    k = CW / float(REF_W)
    if tech not in VALID_TECHS:
        raise ValueError(f"Unsupported tech '{tech}' in v{PIPELINE_VERSION} (valid: {VALID_TECHS})")
    if alpha_f32.shape != (CH, CW):
        alpha_f32 = cv2.resize(alpha_f32.astype(np.float32), (CW, CH), interpolation=cv2.INTER_LINEAR)
    if overlay is None:
        overlay = build_static_overlay(tech, bar_ratio=bar_ratio, size=(CW, CH))
    assert overlay["Fa"].shape == (CH, CW), f"Overlay canvas {overlay['Fa'].shape} != frame canvas {(CH, CW)}"
    center = _cues.frame_center(overlay.get("layout"), CW, CH, REF_W, REF_H)
    if border_mask is None:
        border_mask = get_frame_border_mask(tech, bar_ratio=bar_ratio, size=(CW, CH), layout=overlay.get("layout"))
    recoil_scale = 1.0 - float(np.clip(recoil, 0.0, 1.0)) * _cues.FRAME_RECOIL_MAX_SCALE
    if recoil_scale < 1.0 - 1e-4:
        overlay = _cues.recoil_overlay(overlay, recoil_scale, center)
        border_mask = _cues.recoil_mask(border_mask, recoil_scale, center)
    O, Fa = overlay_for_frame(tech, frame_bgr, overlay)

    alpha_cov = alpha_f32
    if motion_px is not None:
        sh = _cues.MOTION_SHUTTER_DEFAULT if shutter is None else float(shutter)
        alpha_cov = _cues.motion_blur_alpha(alpha_f32, (motion_px[0] * k, motion_px[1] * k), sh,
                                            _cues.MATTE_INTRINSIC_SOFTNESS_REF * k)
    if obj_pop_weight is not None:
        eff_a = np.clip(alpha_cov * float(obj_pop_weight), 0.0, 1.0).astype(np.float32)
    else:
        depth_c = cv2.resize(depth_f32, (CW, CH), interpolation=cv2.INTER_LINEAR)
        eff_a = np.clip(alpha_cov * np.clip((depth_c - (z_thresh - 0.04)) / 0.08, 0.0, 1.0), 0.0, 1.0).astype(np.float32)

    if pop_region_mask is not None:
        eff_a = np.clip(eff_a * pop_region_mask, 0.0, 1.0).astype(np.float32)

    region = Fa > 1e-3
    gate_info = None
    if outframe_anchor or outframe_haze:
        # v4.18.0: drop pieces over the frame that are not joined to the subject in the window, fade far haze.
        # The gate comes from the sharp matte and is motion-blurred like the matte, so blurred paws keep their streak.
        if outframe_anchor:
            gate = outframe_gate(alpha_f32, region, k, haze=outframe_haze)
        else:
            gate = outframe_haze_weight(alpha_f32, region, k)
        if motion_px is not None:
            sh = _cues.MOTION_SHUTTER_DEFAULT if shutter is None else float(shutter)
            gate = np.maximum(gate, _cues.motion_blur_alpha(gate, (motion_px[0] * k, motion_px[1] * k), sh,
                                                             _cues.MATTE_INTRINSIC_SOFTNESS_REF * k))
        before = eff_a
        eff_a = (eff_a * np.where(region, gate, 1.0)).astype(np.float32)
        gate_info = {"removed_px": int(round(float(np.sum((before > 0.5) & (eff_a <= 0.5) & region)) / (k * k)))}
    if clean_floating:
        # v4.20.0: drop floating specks over the frame (delivery pass), same rule the delivery QC measures
        from .qc import remove_floating_outframe_blobs
        eff_a, removed = remove_floating_outframe_blobs(eff_a, region, k)
        if info is not None:
            info["floating_removed_px"] = removed
    if border_alpha_gate:
        eff_a = clean_border_alpha(eff_a, region, low=border_alpha_low, high=border_alpha_high)

    overlap_px = int(np.sum((eff_a > 0.5) & border_mask))
    border_px = int(border_mask.sum())
    border_overlap_ratio = overlap_px / float(border_px) if border_px else 0.0

    scene = frame_bgr.astype(np.float32)
    fw_src = focus_weight if focus_weight is not None else obj_pop_weight
    fp_amt = float(focus_pull) * (float(fw_src) if fw_src is not None else 0.0)
    pw_src = parallax_weight if parallax_weight is not None else fw_src
    px_amt = float(parallax) * (float(pw_src) if pw_src is not None else 0.0)
    base_scene = scene
    if px_amt > 0.005:
        base_scene = _cues.parallax_background(frame_bgr, alpha_f32, px_amt, center, depth=depth_map)
    bg_scene = focus_pull_background(base_scene, alpha_f32, fp_amt) if fp_amt > 0.01 else base_scene
    pop_drive = min(1.0, border_overlap_ratio * 5.0)
    O = apply_dual_layer_shadow(O, eff_a, tech, pop_drive, shadow_dir=shadow_dir, tone=overlay.get("tone"))

    fg = scene
    min_a = float(max(0.002, decontam_min_alpha))
    hit = (eff_a > min_a) & region
    if decontaminate and np.any(hit):
        fg = scene.copy()
        ys, xs = np.where(hit)
        pad = int(round(120 * k))
        y0, y1 = max(0, ys.min() - pad), min(CH, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(CW, xs.max() + pad + 1)
        est_fg = estimate_foreground(frame_bgr[y0:y1, x0:x1], alpha_f32[y0:y1, x0:x1], scale=k)
        use_est = (eff_a[y0:y1, x0:x1] > min_a)[:, :, None]
        fg[y0:y1, x0:x1] = np.where(use_est, est_fg, scene[y0:y1, x0:x1])
    if light_wrap_strength > 0.005 and np.any(hit):
        behind = bg_scene * (1.0 - Fa[:, :, None]) + O * Fa[:, :, None]
        fg = _cues.light_wrap(fg, behind, alpha_cov, light_wrap_strength, _cues.LIGHT_WRAP_RADIUS_REF * k,
                              apply_mask=region)

    fa3, ea3 = Fa[:, :, None], eff_a[:, :, None]
    if linear:
        s_l, o_l, f_l = _to_linear(scene), _to_linear(O), _to_linear(fg)
        s_l = _to_linear(bg_scene) if bg_scene is not scene else s_l
        mixed = _to_srgb(f_l * ea3 + (1.0 - ea3) * (s_l * (1.0 - fa3) + o_l * fa3))
    else:
        mixed = fg * ea3 + (1.0 - ea3) * (bg_scene * (1.0 - fa3) + O * fa3)
    out = np.where(region[:, :, None], mixed, bg_scene)
    out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    if info is not None:
        info["border_mask"] = border_mask
        info["recoil_scale"] = round(recoil_scale, 5)
        info["parallax_amount"] = round(px_amt, 4)
        info["outframe_gate"] = gate_info
    res = (out, border_overlap_ratio, eff_a)
    if return_overlap_px:
        res = res + (overlap_px,)
    if return_background:
        # None when focus pull was inactive: QC then compares against the raw frame exactly as before v4.13.
        res = res + ((np.clip(bg_scene + 0.5, 0, 255).astype(np.uint8) if bg_scene is not scene else None),)
    return res
