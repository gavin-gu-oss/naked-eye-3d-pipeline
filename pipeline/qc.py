"""
OutFrame-GG v4.7.6 Full-Frame 100% QC Engine:
  - Optical-Flow Motion-Compensated Temporal Audit:
      * GPU: torchvision native `raft_small` (FP32, 0 extra pip dependencies!)
      * CPU fallback (e.g. offline tests / CPU --patch-frames): OpenCV DISOpticalFlow
      * On-demand forward-backward flow consistency & scene-cut detection to prevent false alarms on fast
        subject motion, occlusions, or subject entry/exit without doubling normal-frame compute!
      * Flow-guided alpha interpolation for contiguous anomaly span motion compensation.
  - 12-Dimension Interpretable Quality Scorecard (S / A / B / C / D + non-blocking Veto flags)
  - 4 explicit coverage metrics (decode / programmatic QC / independent BiRefNet / human-or-VLM review)
  - 100% All-Frame Numbered Review Contact Sheets (#000..#N-1) & Full-Res Suspect Triptychs
"""
import os

import cv2
import numpy as np

from .config import (
    DEFAULT_DIMENSION_WEIGHTS,
    DEFAULT_GRADE_THRESHOLDS,
    DEFAULT_QUALITY_GATE_THRESHOLDS,
    DEFAULT_VETO_THRESHOLDS,
    REF_W,
    TARGET_H,
    TARGET_W,
)

DIMENSION_LABELS_ZH = {
    "subject_completeness": "主体完整度",
    "background_false_positive": "背景防误抠",
    "subject_miss": "主体防漏抠",
    "edge_precision": "边缘精度",
    "fine_detail": "细节保留",
    "temporal_consistency": "时序稳定性",
    "popout_accuracy": "破框准确度",
    "spatial_occlusion": "空间遮挡",
    "source_fidelity": "原画保真度",
    "lighting_shadow": "光影阴影",
    "sharpness": "画面清晰度",
    "composite_naturalness": "合成自然度",
}

FRAME_QC_THRESHOLDS = {
    "min_alpha_iou": 0.88,
    "max_fg_area_jump": 0.18,
    "max_border_semi_alpha_ratio": 0.35,
    "min_border_active_px": 400,
    "max_floating_blob_px": 120,
    "max_pop_drop_ratio": 0.35,
    "min_pop_prev_px": 3000,
    "max_flow_warp_mae": 0.12,
    "min_birefnet_recall": 0.80,
    "max_birefnet_fp_ratio": 0.22,
    "max_border_hard_cut_px": 45,
    "max_pop_flicker_ratio": 0.6,
    "min_pop_flicker_px": 300,
}

REVIEW_SHEET_COLS = 8
REVIEW_SHEET_ROWS = 5
REVIEW_THUMB_W = 216
REVIEW_THUMB_H = 384
MAX_SUSPECT_TRIPTYCHS = 30
FLOW_W, FLOW_H = 272, 480  # divisible by 8 for torchvision raft_small


class OpticalFlowEngine:
    """
    Zero-extra-dependency optical flow engine:
      - Uses torchvision native `raft_small` (FP32) on CUDA GPU when prefer_raft=True & CUDA available
      - Cleanly uses OpenCV DISOpticalFlow on CPU (fast, deterministic, 100% offline testable)
    """

    def __init__(self, prefer_raft=True):
        self.prefer_raft = bool(prefer_raft)
        self.backend = "uninitialized"
        self.weights_info = None
        self._raft = None
        self._device = None
        self._dis = None

    def _init(self):
        if self.backend != "uninitialized":
            return
        if self.prefer_raft:
            try:
                import torch
                if torch.cuda.is_available():
                    import torchvision
                    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
                    self._device = torch.device("cuda")
                    # Keep raft_small in native FP32: torchvision RAFT constructs FP32 sampling grids internally,
                    # so .half() triggers cuDNN grid_sample dtype mismatch (Half vs Float) on CUDA GPUs.
                    self._raft = raft_small(weights=Raft_Small_Weights.DEFAULT, progress=False).to(self._device).eval()
                    self.backend = "torchvision_raft_small_fp32"
                    self.weights_info = f"Raft_Small_Weights.DEFAULT(torchvision={getattr(torchvision, '__version__', 'unknown')})"
                    print(f"[PROOF][FLOW] Loaded torchvision native raft_small FP32 ({self.weights_info}).", flush=True)
                    return
            except Exception as e:
                print(f"[WARN][FLOW] torchvision raft_small unavailable ({e}); using OpenCV DISOpticalFlow.", flush=True)
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.backend = "opencv_dis_cpu"
        self.weights_info = f"opencv_dis_fast(cv2={cv2.__version__})"

    def compute_flow(self, prev_bgr, cur_bgr):
        """Returns dense optical flow (FLOW_H, FLOW_W, 2) float32 mapping prev -> cur."""
        self._init()
        p_sm = cv2.resize(prev_bgr, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        c_sm = cv2.resize(cur_bgr, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        if self._raft is not None:
            import torch
            p_rgb = cv2.cvtColor(p_sm, cv2.COLOR_BGR2RGB)
            c_rgb = cv2.cvtColor(c_sm, cv2.COLOR_BGR2RGB)
            t1 = (torch.from_numpy(p_rgb).permute(2, 0, 1).unsqueeze(0).to(self._device).float() / 127.5) - 1.0
            t2 = (torch.from_numpy(c_rgb).permute(2, 0, 1).unsqueeze(0).to(self._device).float() / 127.5) - 1.0
            with torch.no_grad():
                flow = self._raft(t1, t2)[-1][0].permute(1, 2, 0).float().cpu().numpy()
            return flow
        g1 = cv2.cvtColor(p_sm, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(c_sm, cv2.COLOR_BGR2GRAY)
        return self._dis.calc(g1, g2, None).astype(np.float32)

    @staticmethod
    def _is_scene_cut(prev_bgr, cur_bgr):
        p_g = cv2.cvtColor(cv2.resize(prev_bgr, (136, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        c_g = cv2.cvtColor(cv2.resize(cur_bgr, (136, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mad = float(np.mean(np.abs(p_g.astype(np.float32) - c_g.astype(np.float32))))
        h1 = cv2.calcHist([p_g], [0], None, [32], [0, 256])
        h2 = cv2.calcHist([c_g], [0], None, [32], [0, 256])
        corr = float(cv2.compareHist(h1, h2, cv2.HISTCMP_CORREL))
        return (mad > 55.0 and corr < 0.55) or corr < 0.35

    def warp_alpha_error_detailed(self, prev_bgr, cur_bgr, prev_alpha_f32, cur_alpha_f32, fb_check_threshold=0.08):
        """
        v4.7.5 Motion-compensated temporal alpha consistency with on-demand forward-backward occlusion &
        scene-cut detection:
          - Normal frames compute only 1 backward flow (0 extra cost).
          - Suspect frames (raw_mae >= fb_check_threshold) trigger on-demand forward flow to exclude
            occlusions / subject entry-exit regions before flagging flicker.
        Returns dict: {mae, raw_mae, flow_reliable, reliable_ratio, scene_cut}.
        """
        if self._is_scene_cut(prev_bgr, cur_bgr):
            return {"mae": 0.0, "raw_mae": 0.0, "flow_reliable": False, "reliable_ratio": 0.0, "scene_cut": True}

        flow_bwd = self.compute_flow(cur_bgr, prev_bgr)
        pa = cv2.resize(prev_alpha_f32, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        ca = cv2.resize(cur_alpha_f32, (FLOW_W, FLOW_H), interpolation=cv2.INTER_AREA)
        grid_x, grid_y = np.meshgrid(np.arange(FLOW_W, dtype=np.float32), np.arange(FLOW_H, dtype=np.float32))
        map_x = (grid_x + flow_bwd[:, :, 0]).astype(np.float32)
        map_y = (grid_y + flow_bwd[:, :, 1]).astype(np.float32)
        warped = cv2.remap(pa, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        active = (ca > 0.05) | (warped > 0.05)
        if not active.any():
            return {"mae": 0.0, "raw_mae": 0.0, "flow_reliable": True, "reliable_ratio": 1.0, "scene_cut": False}

        diff = np.abs(ca - warped)
        raw_mae = float(np.mean(diff[active]))
        if raw_mae < fb_check_threshold:
            return {"mae": raw_mae, "raw_mae": raw_mae, "flow_reliable": True, "reliable_ratio": 1.0, "scene_cut": False}

        # On-demand forward-backward consistency check for suspect frames only
        flow_fwd = self.compute_flow(prev_bgr, cur_bgr)
        fwd_x = cv2.remap(flow_fwd[:, :, 0], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fwd_y = cv2.remap(flow_fwd[:, :, 1], map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.hypot(flow_bwd[:, :, 0] + fwd_x, flow_bwd[:, :, 1] + fwd_y)
        in_bounds = (map_x >= 1.0) & (map_x <= FLOW_W - 2.0) & (map_y >= 1.0) & (map_y <= FLOW_H - 2.0)
        consistent = (fb_err <= 3.5) & in_bounds
        rel_active = active & consistent
        rel_ratio = float(rel_active.sum()) / float(max(1, active.sum()))
        if rel_ratio < 0.35:
            return {"mae": raw_mae, "raw_mae": raw_mae, "flow_reliable": False,
                    "reliable_ratio": round(rel_ratio, 4), "scene_cut": False}
        rel_mae = float(np.mean(diff[rel_active]))
        return {"mae": rel_mae, "raw_mae": raw_mae, "flow_reliable": True,
                "reliable_ratio": round(rel_ratio, 4), "scene_cut": False}

    def warp_alpha_error(self, prev_bgr, cur_bgr, prev_alpha_f32, cur_alpha_f32):
        """Backward-compatible scalar wrapper returning motion-compensated MAE."""
        return float(self.warp_alpha_error_detailed(prev_bgr, cur_bgr, prev_alpha_f32, cur_alpha_f32)["mae"])

    def flow_guided_interpolate(self, prev_bgr, cur_bgr, next_bgr, prev_alpha_f32, next_alpha_f32, weight=0.5):
        """
        Motion-compensated alpha interpolation for contiguous anomaly spans:
        Warps prev_alpha -> cur via backward flow(cur->prev) and next_alpha -> cur via flow(cur->next),
        then blends at `weight` in [0, 1] (0=prev, 1=next).
        """
        w = float(np.clip(weight, 0.0, 1.0))
        h, w_img = prev_alpha_f32.shape[:2]
        sx, sy = w_img / float(FLOW_W), h / float(FLOW_H)
        gx, gy = np.meshgrid(np.arange(w_img, dtype=np.float32), np.arange(h, dtype=np.float32))

        def _warp_from(ref_bgr, ref_alpha):
            fl = self.compute_flow(cur_bgr, ref_bgr)
            dx = cv2.resize(fl[:, :, 0], (w_img, h), interpolation=cv2.INTER_LINEAR) * sx
            dy = cv2.resize(fl[:, :, 1], (w_img, h), interpolation=cv2.INTER_LINEAR) * sy
            return cv2.remap(ref_alpha.astype(np.float32), (gx + dx).astype(np.float32),
                             (gy + dy).astype(np.float32), interpolation=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)

        wp = _warp_from(prev_bgr, prev_alpha_f32)
        wn = _warp_from(next_bgr, next_alpha_f32)
        return np.clip(wp * (1.0 - w) + wn * w, 0.0, 1.0).astype(np.float32)

    def close(self):
        if self._raft is not None:
            del self._raft
            self._raft = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def detect_border_hard_cut_run(alpha_f32, border_mask, inner_thresh=0.65, outer_thresh=0.08, band_px=3):
    """
    Detect unnatural straight horizontal cut-offs right along the open-window / black-bar seam (Fix #4):
      - Locates horizontal transitions between open window (~border_mask) and border (border_mask).
      - Flags columns where strong foreground exists immediately inside the open window (>= inner_thresh)
        yet abruptly drops to <= outer_thresh immediately across the border line.
      - Returns the longest contiguous horizontal run length in pixels.
    """
    if border_mask is None or alpha_f32.shape != border_mask.shape:
        return 0
    h, w = border_mask.shape
    bm = border_mask.astype(bool)
    max_run = 0
    transitions = np.where(bm[:-1, :].any(axis=1) != bm[1:, :].any(axis=1))[0]
    for y in transitions:
        for is_top in (True, False):
            if is_top:
                seam_cols = bm[y, :] & (~bm[y + 1, :])
                if not seam_cols.any():
                    continue
                out_slice = alpha_f32[max(0, y - band_px + 1):y + 1, :]
                in_slice = alpha_f32[y + 1:min(h, y + 1 + band_px), :]
            else:
                seam_cols = (~bm[y, :]) & bm[y + 1, :]
                if not seam_cols.any():
                    continue
                in_slice = alpha_f32[max(0, y - band_px + 1):y + 1, :]
                out_slice = alpha_f32[y + 1:min(h, y + 1 + band_px), :]
            if in_slice.size == 0 or out_slice.size == 0:
                continue
            cliff = seam_cols & (in_slice.max(axis=0) >= inner_thresh) & (out_slice.max(axis=0) <= outer_thresh)
            if not cliff.any():
                continue
            padded = np.concatenate(([False], cliff, [False]))
            diff = np.diff(padded.astype(np.int8))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]
            if len(starts):
                max_run = max(max_run, int((ends - starts).max()))
    return int(max_run)


VISIBLE_POP_WEIGHT = 0.02       # v4.18.0: below this the matte is not drawn over the frame, so its errors cannot be seen
BLOB_LINK_PX = 12               # REF px: a piece this close to the subject counts as attached, not floating
BLOB_THIN_RADIUS_PX = 2.0       # REF px: pieces no thicker than this are strands (whiskers, hairs), not blobs


def measure_floating_blobs(border_fg, eff_a, alpha_f32, border_mask, k):
    """
    v4.18.0 (pure). Returns (floating_blob_px, legacy_v417_px) in REF px.
    v4.17 counted every small component over the frame, so whiskers and toe pads, which a 0.3 threshold cuts off
    from the face or the paw, were reported as "floating blobs" (G01 frames 198 / 226, G02 frame 206). Now a small
    component counts only when it is (a) not within BLOB_LINK_PX of the subject and (b) thicker than a strand.
    """
    a2 = k * k
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(border_fg, connectivity=8)
    if n_cc <= 1:
        return 0, 0
    cc_areas = stats[1:, cv2.CC_STAT_AREA]
    small = np.nonzero(cc_areas < 400 * a2)[0] + 1
    legacy = int(round(cc_areas[cc_areas < 400 * a2].sum() / a2))
    if small.size == 0:
        return 0, legacy
    big = np.zeros(border_fg.shape, dtype=bool)
    big_ids = np.nonzero(cc_areas >= 400 * a2)[0] + 1
    if big_ids.size:
        big = np.isin(labels, big_ids)
    body = big | ((~border_mask) & (alpha_f32 > 0.5))
    near = cv2.dilate(body.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * max(1, int(round(BLOB_LINK_PX * k))) + 1,) * 2)) > 0
    thick = cv2.distanceTransform(border_fg, cv2.DIST_L2, 3)
    floating = 0
    for cid in small:
        comp = labels == cid
        if (comp & near).any():
            continue
        if float(thick[comp].max()) <= BLOB_THIN_RADIUS_PX * k:
            continue
        floating += int(stats[cid, cv2.CC_STAT_AREA])
    return int(round(floating / a2)), legacy


def remove_floating_outframe_blobs(alpha_hi, region_hi, k, thr=0.30):
    """
    v4.20.0 (pure). Zero the floating specks over the frame in the delivered matte: components over the frame
    (alpha > thr) smaller than 400 REF px, not within BLOB_LINK_PX of the subject and thicker than a strand — the same
    rule `measure_floating_blobs` counts, so a cleaned frame measures 0. Returns (alpha, removed REF px).
    """
    a = alpha_hi.astype(np.float32, copy=True)
    fg = (region_hi & (a > thr)).astype(np.uint8)
    if not fg.any():
        return a, 0
    a2 = k * k
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    small = np.nonzero(areas < 400 * a2)[0] + 1
    if small.size == 0:
        return a, 0
    big_ids = np.nonzero(areas >= 400 * a2)[0] + 1
    body = (np.isin(labels, big_ids) if big_ids.size else np.zeros(fg.shape, bool)) | ((~region_hi) & (a > 0.5))
    near = cv2.dilate(body.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * max(1, int(round(BLOB_LINK_PX * k))) + 1,) * 2)) > 0
    thick = cv2.distanceTransform(fg, cv2.DIST_L2, 3)
    kill = np.zeros(fg.shape, bool)
    removed = 0
    for cid in small:
        comp = labels == cid
        if (comp & near).any() or float(thick[comp].max()) <= BLOB_THIN_RADIUS_PX * k:
            continue
        kill |= comp
        removed += int(stats[cid, cv2.CC_STAT_AREA])
    if removed:
        kill = (cv2.dilate(kill.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & region_hi
        a[kill] = 0.0
    return a, int(round(removed / a2))


def analyze_frame_qc(idx, fps, alpha_f32, prev_alpha_f32, eff_a, border_mask, ov_px, prev_ov_px, obj_pop_w,
                     raw_bgr=None, comp_bgr=None, flow_warp_mae=None, birefnet_metrics=None,
                     open_window_mask=None, flow_reliable=True, scene_cut=False, focus_ref_bgr=None):
    """
    Compute comprehensive deterministic per-frame QC metrics for frame `idx` (0..N-1).
    v4.14.0: every pixel metric is reported in REF units (as if measured on a 1080x1920 canvas): areas are divided
    by k^2 and lengths by k, k = canvas_width / 1080. `ov_px` / `prev_ov_px` must already be in REF units.
    All thresholds and profiles therefore keep their meaning on the 720p analysis canvas.
    """
    k = alpha_f32.shape[1] / float(REF_W)
    a2 = k * k
    cur_bin = alpha_f32 > 0.5
    fg_area = int(round(cur_bin.sum() / a2))
    iou_prev = 1.0
    area_jump = 0.0
    if prev_alpha_f32 is not None:
        prev_bin = prev_alpha_f32 > 0.5
        prev_area = int(round(prev_bin.sum() / a2))
        if fg_area >= 500 or prev_area >= 500:
            inter = int((cur_bin & prev_bin).sum())
            union = int((cur_bin | prev_bin).sum())
            iou_prev = inter / float(max(1, union))
        if prev_area >= 500:
            area_jump = abs(fg_area - prev_area) / float(prev_area)

    border_active = border_mask & (eff_a > 0.05)
    border_active_px = int(round(border_active.sum() / a2))
    if border_active_px >= 200:
        semi = border_mask & (eff_a > 0.15) & (eff_a < 0.85)
        border_semi_ratio = float(semi.sum()) / float(max(1, int(border_active.sum())))
    else:
        border_semi_ratio = 0.0

    floating_blob_px = floating_blob_px_v417 = 0
    border_fg = (border_mask & (eff_a > 0.30)).astype(np.uint8)
    if border_fg.any():
        floating_blob_px, floating_blob_px_v417 = measure_floating_blobs(border_fg, eff_a, alpha_f32, border_mask, k)

    pop_drop = 0.0
    if obj_pop_w > 0.9 and prev_ov_px is not None and prev_ov_px >= FRAME_QC_THRESHOLDS["min_pop_prev_px"]:
        pop_drop = max(0.0, (prev_ov_px - ov_px) / float(prev_ov_px))

    border_hard_cut_px = (int(round(detect_border_hard_cut_run(eff_a, border_mask, band_px=max(2, int(round(3 * k)))) / k))
                          if obj_pop_w > 0.5 else 0)

    # v4.13.0: when the pop-moment focus pull softened the background on purpose, fidelity is measured against that
    # intended background and sharpness on the composite with the focus pull undone (same semantics as pre-v4.13).
    fid_ref = focus_ref_bgr if focus_ref_bgr is not None else raw_bgr
    open_window_mae = 0.0
    if fid_ref is not None and comp_bgr is not None and open_window_mask is not None and open_window_mask.any():
        open_window_mae = float(np.mean(np.abs(comp_bgr[open_window_mask].astype(np.float32) -
                                               fid_ref[open_window_mask].astype(np.float32))))

    sharpness_var = 120.0
    if comp_bgr is not None:
        sharp_src = comp_bgr
        if focus_ref_bgr is not None and raw_bgr is not None:
            undo = np.clip(comp_bgr.astype(np.int16) + raw_bgr.astype(np.int16) - focus_ref_bgr.astype(np.int16),
                           0, 255).astype(np.uint8)
            if open_window_mask is not None:
                sharp_src = comp_bgr.copy()
                sharp_src[open_window_mask] = undo[open_window_mask]
            else:
                sharp_src = undo
        sm = cv2.cvtColor(cv2.resize(sharp_src, (270, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        sharpness_var = float(cv2.Laplacian(sm, cv2.CV_64F).var())

    edge_band = (alpha_f32 > 0.05) & (alpha_f32 < 0.95)
    soft_edge_px = int(round(edge_band.sum() / a2))

    rec = {
        "frame": int(idx),
        "time_sec": round(idx / float(fps), 3),
        "fg_area_px": fg_area,
        "alpha_iou_prev": round(float(iou_prev), 4),
        "fg_area_jump": round(float(area_jump), 4),
        "flow_warp_mae": round(float(flow_warp_mae), 4) if flow_warp_mae is not None else None,
        "flow_reliable": bool(flow_reliable),
        "scene_cut": bool(scene_cut),
        "border_active_px": border_active_px,
        "border_semi_alpha_ratio": round(float(border_semi_ratio), 4),
        "border_hard_cut_px": int(border_hard_cut_px),
        "floating_blob_px": floating_blob_px,
        "floating_blob_px_v417": floating_blob_px_v417,
        "visible": bool(obj_pop_w > VISIBLE_POP_WEIGHT),
        "pop_overlap_px": int(ov_px),
        "pop_drop_ratio": round(float(pop_drop), 4),
        "pop_weight": round(float(obj_pop_w), 4),
        "open_window_mae": round(float(open_window_mae), 4),
        "sharpness_var": round(float(sharpness_var), 2),
        "focus_pull_active": bool(focus_ref_bgr is not None),
        "soft_edge_px": soft_edge_px,
    }
    if birefnet_metrics:
        rec.update(birefnet_metrics)
    return rec


def _flow_confirms_smooth_motion(rec, max_flow_mae):
    """True when reliable optical flow confirms smooth motion despite fast-motion raw IoU displacement."""
    f_mae = rec.get("flow_warp_mae")
    if f_mae is None or not rec.get("flow_reliable", True):
        return False
    return float(f_mae) <= float(max_flow_mae) * 0.65


def score_frame_12d(rec, profile=None):
    """
    v4.7.5 12-dimension interpretable scorecard (0.0-10.0) + non-blocking severity Veto flags.
    Visual grades & vetoes guide repair priority and human review — they NEVER block final MP4 delivery.
    When reliable optical flow is available, motion-compensated `flow_warp_mae` is the primary temporal
    signal so fast subject movement is NOT misclassified as matting flicker.
    """
    weights = (profile or {}).get("dimension_weights") or DEFAULT_DIMENSION_WEIGHTS
    g_th = (profile or {}).get("grade_thresholds") or DEFAULT_GRADE_THRESHOLDS
    v_th = (profile or {}).get("veto_thresholds") or DEFAULT_VETO_THRESHOLDS

    def _clip10(x):
        return round(float(np.clip(x, 0.0, 10.0)), 2)

    b_rec = rec.get("birefnet_recall")
    b_up = rec.get("birefnet_upper_recall")
    b_fp = rec.get("birefnet_fp_ratio")
    b_iou = rec.get("birefnet_core_iou")

    # 1. subject_completeness (15%)
    if b_rec is not None:
        comp_base = 0.6 * b_rec + 0.4 * (b_up if b_up is not None else b_rec)
        d_completeness = _clip10(10.0 * min(1.0, comp_base / 0.94))
    else:
        d_completeness = _clip10(9.2 if rec["fg_area_px"] >= 500 else 5.0)

    # 2. background_false_positive (10%)
    fp_pen = (b_fp * 18.0) if b_fp is not None else 0.0
    blob_pen = min(4.0, rec["floating_blob_px"] / 150.0)
    d_bg_fp = _clip10(10.0 - fp_pen - blob_pen)

    # 3. subject_miss (10%)
    miss_pen = max(0.0, (0.95 - b_rec) * 20.0) if b_rec is not None else 0.0
    jump_pen = 0.0 if rec.get("scene_cut") else max(0.0, (rec["fg_area_jump"] - 0.08) * 15.0)
    d_miss = _clip10(10.0 - miss_pen - jump_pen)

    # 4. edge_precision (10%)
    ghost_pen = max(0.0, (rec["border_semi_alpha_ratio"] - 0.15) * 14.0) if rec["border_active_px"] >= 200 else 0.0
    hard_cut_px = int(rec.get("border_hard_cut_px", 0) or 0)
    hard_cut_pen = max(0.0, (hard_cut_px - 20) / 15.0) if hard_cut_px >= 25 else 0.0
    d_edge = _clip10(10.0 - ghost_pen - hard_cut_pen)

    # 5. fine_detail (10%): soft-edge detail (hair, fur, feathers, fabric fringes, thin parts)
    d_fine = _clip10(9.4 - min(2.0, ghost_pen * 0.4)) if rec["soft_edge_px"] > 50 else _clip10(8.2)

    # 6. temporal_consistency (15%): optical-flow primary when reliable, raw IoU auxiliary
    flow_mae = rec.get("flow_warp_mae")
    flow_rel = rec.get("flow_reliable", True)
    scene_cut = rec.get("scene_cut", False)
    if rec["frame"] == 0 or scene_cut:
        d_temporal = 10.0
    else:
        iou_pen = max(0.0, (0.95 - rec["alpha_iou_prev"]) * 28.0)
        if flow_mae is not None and flow_rel:
            flow_pen = max(0.0, (flow_mae - 0.03) * 35.0)
            # Optical-flow compensated error dominates (85%) so fast smooth motion isn't penalized as flicker
            d_temporal = _clip10(10.0 - (0.85 * flow_pen + 0.15 * min(iou_pen, 3.0)))
        else:
            d_temporal = _clip10(10.0 - iou_pen)

    # 7. popout_accuracy (10%)
    drop_pen = 0.0 if scene_cut else max(0.0, (rec["pop_drop_ratio"] - 0.10) * 14.0)
    b_border_pen = max(0.0, (0.85 - rec.get("birefnet_border_iou", 1.0)) * 12.0)
    d_popout = _clip10(10.0 - drop_pen - b_border_pen - min(4.0, hard_cut_pen))

    # 8. spatial_occlusion (5%)
    d_occlusion = _clip10(9.5 - drop_pen * 0.8)

    # 9. source_fidelity (5%)
    d_fidelity = _clip10(10.0 - rec.get("open_window_mae", 0.0) * 5.0)

    # 10. lighting_shadow (3%)
    d_shadow = _clip10(9.4 - min(2.5, ghost_pen * 0.5))

    # 11. sharpness (4%)
    sv = rec.get("sharpness_var", 120.0)
    d_sharp = _clip10(6.5 + 3.3 * min(1.0, sv / 180.0))

    # 12. composite_naturalness (3%)
    iou_bonus = (b_iou if b_iou is not None else 0.92)
    d_natural = _clip10(10.0 * min(1.0, iou_bonus / 0.94) - min(2.5, ghost_pen * 0.5))

    dims = {
        "subject_completeness": d_completeness,
        "background_false_positive": d_bg_fp,
        "subject_miss": d_miss,
        "edge_precision": d_edge,
        "fine_detail": d_fine,
        "temporal_consistency": d_temporal,
        "popout_accuracy": d_popout,
        "spatial_occlusion": d_occlusion,
        "source_fidelity": d_fidelity,
        "lighting_shadow": d_shadow,
        "sharpness": d_sharp,
        "composite_naturalness": d_natural,
    }
    w_sum = sum(weights.values()) or 1.0
    total = round(sum(dims[k] * weights.get(k, 0.0) for k in dims) / w_sum, 2)

    # Severity flags (force grade D for repair priority; NEVER block MP4 delivery)
    vetoes = []
    if b_rec is not None and b_rec < v_th["min_birefnet_recall"]:
        vetoes.append(f"veto_birefnet_miss:{b_rec:.2f}<{v_th['min_birefnet_recall']}")
    if b_fp is not None and b_fp > v_th["max_birefnet_fp_ratio"]:
        vetoes.append(f"veto_birefnet_fp:{b_fp:.2f}>{v_th['max_birefnet_fp_ratio']}")
    if rec["frame"] > 0 and not scene_cut:
        smooth_motion = _flow_confirms_smooth_motion(rec, v_th["max_flow_warp_mae"])
        if flow_mae is not None and flow_rel:
            if flow_mae > v_th["max_flow_warp_mae"]:
                vetoes.append(f"veto_flow_flicker:{flow_mae:.3f}>{v_th['max_flow_warp_mae']}")
        elif not smooth_motion and rec["alpha_iou_prev"] < v_th["min_alpha_iou"]:
            vetoes.append(f"veto_alpha_flicker:{rec['alpha_iou_prev']:.2f}<{v_th['min_alpha_iou']}")
    if rec["border_active_px"] >= FRAME_QC_THRESHOLDS["min_border_active_px"] and \
            rec["border_semi_alpha_ratio"] > v_th["max_border_semi_alpha_ratio"]:
        vetoes.append(f"veto_border_ghosting:{rec['border_semi_alpha_ratio']:.2f}>{v_th['max_border_semi_alpha_ratio']}")
    max_hc_px = int(v_th.get("max_border_hard_cut_px", 45))
    if hard_cut_px >= max_hc_px:
        vetoes.append(f"veto_border_hard_cut:{hard_cut_px}px>={max_hc_px}px")
    max_pd = float(v_th.get("max_pop_drop_ratio", 0.45))
    if not scene_cut and rec.get("pop_drop_ratio", 0.0) > max_pd:
        vetoes.append(f"veto_pop_flicker_drop:{rec['pop_drop_ratio']:.2f}>{max_pd:.2f}")

    if vetoes:
        grade = "D"
        qc_status = "FAIL"
    elif total >= g_th["S"]:
        grade, qc_status = "S", "PASS"
    elif total >= g_th["A"]:
        grade, qc_status = "A", "PASS"
    elif total >= g_th["B"]:
        grade, qc_status = "B", "PASS"
    elif total >= g_th["C"]:
        grade, qc_status = "C", "NEEDS_REPAIR"
    else:
        grade, qc_status = "D", "FAIL"

    return {
        "score": total,
        "grade": grade,
        "qc_status": qc_status,
        "vetoes": vetoes,
        "needs_repair": grade in ("C", "D"),
        "dimensions": dims,
    }


def detect_pop_flicker(frame_records, ratio=0.6, min_px=300):
    """
    v4.18.0 (pure). Frames where the part over the frame blinks: its area falls below `ratio` x both neighbours (a
    dip, the G02 tail at frames 55 / 59) or rises above both by the same factor (a one-frame spike). Only popped
    frames count. pop_drop (v4.12) saw dips only when the previous frame had >= 3000 px and missed one-frame spikes.
    Returns {frame: {"kind": "dip"|"spike", "px": int, "neighbours": [a, b], "depth": 0..1}}.
    """
    out = {}
    n = len(frame_records)
    for j in range(1, n - 1):
        r = frame_records[j]
        if r.get("pop_weight", 0.0) <= 0.9 or r.get("scene_cut"):
            continue
        a = int(frame_records[j - 1].get("pop_overlap_px", 0) or 0)
        b = int(frame_records[j + 1].get("pop_overlap_px", 0) or 0)
        c = int(r.get("pop_overlap_px", 0) or 0)
        lo, hi = min(a, b), max(a, b)
        if lo >= min_px and c < ratio * lo:
            out[int(r["frame"])] = {"kind": "dip", "px": c, "neighbours": [a, b], "depth": round(1.0 - c / float(lo), 3)}
        elif c >= min_px and c * ratio > hi and c - hi >= min_px:
            out[int(r["frame"])] = {"kind": "spike", "px": c, "neighbours": [a, b],
                                    "depth": round(1.0 - hi / float(max(1, c)), 3)}
    return out


def repair_creates_pop_flicker(before_px, cand_px, prev_px, next_px, ratio=0.6, min_px=300):
    """
    v4.19.0 (pure). True when a repaired frame would make the part over the frame blink against its neighbours
    (a dip below `ratio` x both, or a spike above both by 1/`ratio`) and the frame did not already blink before the
    repair. G02 v4.18: edge tightening shaved the soft tail off frames 55 and 59 only, and both repairs were kept
    because each frame's own score went up.
    """
    if prev_px is None or next_px is None:
        return False

    def _blinks(c):
        lo, hi = min(prev_px, next_px), max(prev_px, next_px)
        if lo >= min_px and c < ratio * lo:
            return True
        return c >= min_px and c * ratio > hi and c - hi >= min_px

    return _blinks(int(cand_px)) and not _blinks(int(before_px or 0))


def delivery_frame_stats(idx, pop_w, eff_a_hi, alpha_hi, region_hi, k_hi):
    """
    v4.19.0 (pure). Per-frame audit of the delivered 1080p matte. The 12D QC runs on the 720p preview pass; the
    deliverable is upsampled and edge-refined (ViTMatte) afterwards, which can bring back or remove pieces over the
    frame that the audit never saw. Returns REF-px numbers comparable with the preview records.
    """
    a2 = k_hi * k_hi
    over = region_hi & (eff_a_hi > 0.5)
    rec = {"frame": int(idx), "pop_weight": round(float(pop_w), 4),
           "over_frame_px": int(round(float(over.sum()) / a2)),
           "over_frame_semi_px": int(round(float((region_hi & (eff_a_hi > 0.05) & (eff_a_hi < 0.5)).sum()) / a2)),
           "floating_blob_px": 0}
    fg = (region_hi & (eff_a_hi > 0.30)).astype(np.uint8)
    if pop_w > VISIBLE_POP_WEIGHT and fg.any():
        rec["floating_blob_px"] = measure_floating_blobs(fg, eff_a_hi, alpha_hi, region_hi, k_hi)[0]
    return rec


def summarize_delivery_qc(delivery_stats, preview_records=None, ratio=0.6, min_px=300, blob_px=120):
    """
    v4.19.0 (pure). Episode summary of the delivered matte: one-frame blinks of the part over the frame, floating
    blobs, and how far the delivered over-frame area drifts from what the 720p audit measured.
    """
    recs = [{"frame": d["frame"], "pop_weight": d["pop_weight"], "pop_overlap_px": d["over_frame_px"]}
            for d in delivery_stats]
    flicker = detect_pop_flicker(recs, ratio=ratio, min_px=min_px)
    blobs = [d["frame"] for d in delivery_stats if d["floating_blob_px"] > blob_px]
    drift = []
    if preview_records:
        prev = {int(r["frame"]): r for r in preview_records}
        for d in delivery_stats:
            p = prev.get(d["frame"])
            if p is None or d["pop_weight"] <= 0.9:
                continue
            a, b = float(p.get("pop_overlap_px", 0) or 0), float(d["over_frame_px"])
            if max(a, b) >= 2000:
                drift.append(abs(a - b) / max(a, b))
    return {
        "frames_audited": len(delivery_stats),
        "pop_flicker_frames": sorted(flicker),
        "floating_blob_frames": blobs,
        "preview_vs_delivery_drift_p95": round(float(np.percentile(drift, 95)), 3) if drift else None,
        "frames": delivery_stats,
    }


def worst_window_score(frame_records, window=24):
    """
    v4.18.0 (pure). Lowest mean 12D score over any `window` consecutive frames in which the subject is drawn over the
    frame. A 240-frame mean hides a 1.5 s break-down (S01: mean 9.15, yet frames 94-129 are unwatchable); the worst
    one-second window does not. Falls back to all frames when nothing is popped.
    Returns {"avg": float, "start_frame": int, "end_frame": int, "window": int} or None.
    """
    scored = [r for r in frame_records if r.get("score_12d") is not None]
    vis = [r for r in scored if r.get("pop_weight", 0.0) > VISIBLE_POP_WEIGHT]
    pool = vis if vis else scored
    if not pool:
        return None
    # v4.19.0: windows never span a gap. v4.18 packed the popped frames together first, so with two pop segments a
    # "1 s" window could join frames seconds apart. Split into runs of consecutive frame numbers and slide in each;
    # a run shorter than the window counts as one shorter window.
    runs, cur = [], [pool[0]]
    for r in pool[1:]:
        if int(r["frame"]) == int(cur[-1]["frame"]) + 1:
            cur.append(r)
        else:
            runs.append(cur)
            cur = [r]
    runs.append(cur)
    best = None
    for run in runs:
        scores = np.array([float(r["score_12d"]) for r in run], dtype=np.float64)
        w = int(max(1, min(window, len(scores))))
        sums = np.convolve(scores, np.ones(w), mode="valid") / w
        i = int(np.argmin(sums))
        cand = {"avg": round(float(sums[i]), 2), "start_frame": int(run[i]["frame"]),
                "end_frame": int(run[i + w - 1]["frame"]), "window": w}
        if best is None or cand["avg"] < best["avg"]:
            best = cand
    return best


def summarize_frame_qc(ep, frame_records, thresholds=None, profile=None, expected_frames=None):
    """
    Flag all suspect frames across 0..N-1 AND attach full 12-dimension S/A/B/C/D scorecard summary
    plus 4 explicit coverage metrics (decode / programmatic / independent BiRefNet / human-or-VLM).
    """
    th = dict(FRAME_QC_THRESHOLDS)
    if thresholds:
        th.update(thresholds)
    suspects = []
    grade_counts = {"S": 0, "A": 0, "B": 0, "C": 0, "D": 0}
    all_scores = []
    biref_verified_count = 0
    flicker = detect_pop_flicker(frame_records, ratio=th.get("max_pop_flicker_ratio", 0.6),
                                 min_px=th.get("min_pop_flicker_px", 300))

    for rec in frame_records:
        if rec.get("birefnet_recall") is not None:
            biref_verified_count += 1
        sc_card = score_frame_12d(rec, profile=profile)
        rec["score_12d"] = sc_card["score"]
        rec["grade"] = sc_card["grade"]
        rec["qc_status"] = sc_card["qc_status"]
        rec["vetoes"] = sc_card["vetoes"]
        rec["dimensions"] = sc_card["dimensions"]
        grade_counts[sc_card["grade"]] += 1
        all_scores.append(sc_card["score"])

        reasons = []
        sev = 0.0
        scene_cut = rec.get("scene_cut", False)
        smooth_motion = _flow_confirms_smooth_motion(rec, th["max_flow_warp_mae"])

        if rec["frame"] > 0 and not scene_cut:
            if rec.get("flow_warp_mae") is not None and rec.get("flow_reliable", True):
                if rec["flow_warp_mae"] > th["max_flow_warp_mae"]:
                    reasons.append("flow_flicker")
                    sev += (rec["flow_warp_mae"] - th["max_flow_warp_mae"]) * 3.0
            elif rec["alpha_iou_prev"] < th["min_alpha_iou"]:
                reasons.append("alpha_flicker")
                sev += (th["min_alpha_iou"] - rec["alpha_iou_prev"]) * 2.0
            # Raw IoU stays auxiliary only if flow is unavailable OR flow did not confirm smooth motion
            if not smooth_motion and "alpha_flicker" not in reasons and rec["alpha_iou_prev"] < th["min_alpha_iou"]:
                reasons.append("alpha_flicker")
                sev += (th["min_alpha_iou"] - rec["alpha_iou_prev"]) * 1.5
            if rec["fg_area_jump"] > th["max_fg_area_jump"]:
                reasons.append("fg_area_jump")
                sev += rec["fg_area_jump"] - th["max_fg_area_jump"]

        if rec.get("birefnet_recall") is not None and rec["birefnet_recall"] < th["min_birefnet_recall"]:
            reasons.append("birefnet_miss")
            sev += (th["min_birefnet_recall"] - rec["birefnet_recall"]) * 2.5
        if rec.get("birefnet_fp_ratio") is not None and rec["birefnet_fp_ratio"] > th["max_birefnet_fp_ratio"]:
            reasons.append("birefnet_fp")
            sev += (rec["birefnet_fp_ratio"] - th["max_birefnet_fp_ratio"]) * 2.0
        if rec["border_active_px"] >= th["min_border_active_px"] and rec["border_semi_alpha_ratio"] > th["max_border_semi_alpha_ratio"]:
            reasons.append("border_ghosting")
            sev += (rec["border_semi_alpha_ratio"] - th["max_border_semi_alpha_ratio"]) * 1.5
        if rec.get("border_hard_cut_px", 0) >= th.get("max_border_hard_cut_px", 45):
            reasons.append("border_hard_cut")
            sev += min(2.0, rec["border_hard_cut_px"] / 60.0)
        if rec["floating_blob_px"] >= th["max_floating_blob_px"]:
            reasons.append("floating_blob")
            sev += min(1.0, rec["floating_blob_px"] / 1000.0)
        if not scene_cut and rec["pop_drop_ratio"] > th["max_pop_drop_ratio"]:
            reasons.append("pop_drop")
            sev += rec["pop_drop_ratio"] - th["max_pop_drop_ratio"]
        fl = flicker.get(rec["frame"])
        if fl and not scene_cut:
            reasons.append("pop_flicker")
            sev += 0.5 + fl["depth"]
            rec["pop_flicker"] = fl
        if sc_card["vetoes"]:
            sev += 1.0 * len(sc_card["vetoes"])

        if reasons or sc_card["needs_repair"]:
            suspects.append({
                "frame": rec["frame"],
                "time_sec": rec["time_sec"],
                "visible": bool(rec.get("visible", rec.get("pop_weight", 0.0) > VISIBLE_POP_WEIGHT)),
                "grade": sc_card["grade"],
                "score_12d": sc_card["score"],
                "reasons": reasons or ["low_12d_score"],
                "vetoes": sc_card["vetoes"],
                "severity": round(float(sev), 4),
                "metrics": rec,
            })

    suspects_sorted = sorted(suspects, key=lambda x: (-x["severity"], x["frame"]))
    avg_score = round(float(np.mean(all_scores)), 2) if all_scores else 0.0
    min_score = round(float(np.min(all_scores)), 2) if all_scores else 0.0
    active_pop_scores = [
        r["score_12d"] for r in frame_records
        if r.get("pop_weight", 0.0) > 0.5 and r.get("pop_overlap_px", 0) >= th["min_border_active_px"]
    ]
    active_pop_avg = round(float(np.mean(active_pop_scores)), 2) if active_pop_scores else avg_score
    active_pop_min = round(float(np.min(active_pop_scores)), 2) if active_pop_scores else min_score
    g_th = (profile or {}).get("grade_thresholds") or DEFAULT_GRADE_THRESHOLDS
    target_avg = float((profile or {}).get("target_average_score", 9.0))
    target_frm = float((profile or {}).get("target_frame_score", 8.5))
    if grade_counts["D"] > 0:
        overall_grade = "D"
    elif avg_score >= g_th["S"] and min_score >= g_th["A"]:
        overall_grade = "S"
    elif avg_score >= g_th["A"] and min_score >= g_th["B"]:
        overall_grade = "A"
    elif avg_score >= g_th["B"]:
        overall_grade = "B"
    elif avg_score >= g_th["C"]:
        overall_grade = "C"
    else:
        overall_grade = "D"

    denom = int(expected_frames) if expected_frames else max(1, len(frame_records))
    coverage = {
        "decode_coverage": round(len(frame_records) / float(denom), 4),
        "programmatic_qc_coverage": round(len(all_scores) / float(denom), 4),
        "independent_model_verify_coverage": round(biref_verified_count / float(denom), 4),
        "human_or_vlm_review_coverage": 0.0,
    }

    visible_suspects = sorted(s_["frame"] for s_ in suspects if s_["visible"])
    fps_est = 24
    if len(frame_records) > 1 and frame_records[1].get("time_sec"):
        fps_est = max(1, int(round(frame_records[1]["frame"] / float(frame_records[1]["time_sec"]))))
    worst_window = worst_window_score(frame_records, window=fps_est)

    dim_averages = {}
    for dim_key in DEFAULT_DIMENSION_WEIGHTS:
        vals = [float(r["dimensions"][dim_key]) for r in frame_records if r.get("dimensions") and dim_key in r["dimensions"]]
        dim_averages[dim_key] = round(float(np.mean(vals)), 2) if vals else 0.0

    return {
        "episode": ep,
        "total_frames": len(frame_records),
        "overall_grade": overall_grade,
        "avg_score_12d": avg_score,
        "min_score_12d": min_score,
        "dimension_averages": dim_averages,
        "active_pop_frame_count": len(active_pop_scores),
        "active_pop_avg_score_12d": active_pop_avg,
        "active_pop_min_score_12d": active_pop_min,
        "target_average_score": target_avg,
        "target_frame_score": target_frm,
        "target_average_score_met": bool(avg_score >= target_avg),
        "target_frame_score_met": bool(min_score >= target_frm),
        "visual_score_blocks_delivery": False,
        "coverage": coverage,
        "grade_counts": grade_counts,
        "veto_frame_count": sum(1 for r in frame_records if r.get("vetoes")),
        "suspect_count": len(suspects),
        "suspect_frames": sorted(s["frame"] for s in suspects),
        "visible_suspect_count": len(visible_suspects),
        "visible_suspect_frames": visible_suspects,
        "pop_flicker_frames": sorted(flicker),
        "worst_window": worst_window,
        "suspect_details": suspects_sorted,
        "thresholds": th,
        "frames": frame_records,
    }


def evaluate_episode_quality_gate(frame_qc, thresholds=None):
    """
    v4.12.0 OutFrame-GG+ episode-level quality gate (non-blocking delivery; triggers review sheet + cache export on NEEDS_REVIEW):
      - residual D-grade frames <= 2 (user-confirmed tolerance)
      - active_pop_avg_score_12d >= 8.5
      - longest contiguous C/D bad run <= 4 frames
      - tail 30% BiRefNet recall drift vs front 30% <= 0.12
    """
    th = dict(DEFAULT_QUALITY_GATE_THRESHOLDS)
    if thresholds:
        th.update(thresholds)

    records = frame_qc.get("frames") or []
    grade_counts = frame_qc.get("grade_counts") or {}
    residual_d_all = int(grade_counts.get("D", 0))
    # v4.18.0: frames whose matte is not drawn over the frame cannot show a matting error, so D / bad runs count only
    # frames marked visible (records written before v4.18 carry no flag and all count, as before).
    if records:
        residual_d = sum(1 for r in records if r.get("grade") == "D" and r.get("visible", True))
    else:
        residual_d = residual_d_all
    active_pop_avg = float(frame_qc.get("active_pop_avg_score_12d", frame_qc.get("avg_score_12d", 0.0)))

    max_bad_run = cur_run = 0
    for r in records:
        if r.get("grade") in ("C", "D") and r.get("visible", True):
            cur_run += 1
            if cur_run > max_bad_run:
                max_bad_run = cur_run
        else:
            cur_run = 0

    tail_drift = None
    if len(records) >= 10:
        k = max(3, int(len(records) * 0.30))
        front_rec = [float(r["birefnet_recall"]) for r in records[:k] if r.get("birefnet_recall") is not None]
        tail_rec = [float(r["birefnet_recall"]) for r in records[-k:] if r.get("birefnet_recall") is not None]
        if front_rec and tail_rec:
            tail_drift = round(max(0.0, float(np.mean(front_rec)) - float(np.mean(tail_rec))), 4)

    worst = frame_qc.get("worst_window") or {}
    worst_avg = worst.get("avg")
    flicker_n = len(frame_qc.get("pop_flicker_frames") or [])
    dq = frame_qc.get("delivery_qc") or {}
    d_flicker_n = len(dq.get("pop_flicker_frames") or [])

    reasons = []
    if worst_avg is not None and "min_worst_window_avg" in th and worst_avg < float(th["min_worst_window_avg"]):
        reasons.append(f"worst_1s_window:{worst_avg:.2f}<{float(th['min_worst_window_avg']):.2f}"
                       f"@{worst.get('start_frame')}-{worst.get('end_frame')}")
    if "max_pop_flicker_frames" in th and flicker_n > int(th["max_pop_flicker_frames"]):
        reasons.append(f"pop_flicker_frames:{flicker_n}>{int(th['max_pop_flicker_frames'])}")
    if dq and "max_pop_flicker_frames" in th and d_flicker_n > int(th["max_pop_flicker_frames"]):
        reasons.append(f"delivery_pop_flicker_frames:{d_flicker_n}>{int(th['max_pop_flicker_frames'])}")
    d_blob_n = len(dq.get("floating_blob_frames") or [])
    if dq and d_blob_n > 0:
        # v4.20.0: specks are removed at delivery; any still measured afterwards need a look
        reasons.append(f"delivery_floating_blob_frames:{d_blob_n}>0")
    if residual_d > int(th["max_residual_d_frames"]):
        reasons.append(f"residual_d_frames:{residual_d}>{int(th['max_residual_d_frames'])}")
    if active_pop_avg < float(th["min_active_pop_avg"]):
        reasons.append(f"active_pop_avg_low:{active_pop_avg:.2f}<{float(th['min_active_pop_avg']):.2f}")
    if max_bad_run > int(th["max_contiguous_bad_run"]):
        reasons.append(f"contiguous_bad_run:{max_bad_run}>{int(th['max_contiguous_bad_run'])}")
    if tail_drift is not None and tail_drift > float(th["max_tail_recall_drift"]):
        reasons.append(f"tail_recall_drift:{tail_drift:.3f}>{float(th['max_tail_recall_drift']):.3f}")

    status = "PASS" if not reasons else "NEEDS_REVIEW"
    return {
        "status": status,
        "passed": status == "PASS",
        "reasons": reasons,
        "metrics": {
            "residual_d_frames": residual_d,
            "active_pop_avg_score_12d": round(active_pop_avg, 2),
            "max_contiguous_bad_run": int(max_bad_run),
            "tail_recall_drift": tail_drift,
            "residual_d_frames_incl_invisible": residual_d_all,
            "worst_1s_window": worst or None,
            "pop_flicker_frames": flicker_n,
            "delivery_pop_flicker_frames": d_flicker_n if dq else None,
        },
        "thresholds": th,
    }


def _load_cjk_font(size):
    """Load a clean CJK font via Pillow on macOS or Linux (Modal/Colab), falling back cleanly if unavailable."""
    from PIL import ImageFont

    candidates = (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size), ("DejaVu" not in p)
            except Exception:
                continue
    return ImageFont.load_default(), False


def render_qc_summary_card(
    ep,
    frame_qc,
    auto_repair_summary,
    quality_gate,
    out_path,
    keyframes=None,
    tech=None,
    gpu_name=None,
):
    """
    v4.12.0 Final QC Result Card ({ep}-质检结果图.jpg):
      Compact, scannable visual report showing:
        1. Final result badge (PASS / NEEDS_REVIEW), overall grade & 12D average score
        2. Issue & repair summary (initial suspects -> repaired -> residual D/suspects)
        3. All 12D per-dimension scores with color-coded progress bars
        4. Whole-clip quality gate metrics & optional 4-keyframe strip
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    dim_avgs = frame_qc.get("dimension_averages") or {}
    if not dim_avgs and frame_qc.get("frames"):
        for k in DEFAULT_DIMENSION_WEIGHTS:
            vals = [float(r["dimensions"][k]) for r in frame_qc["frames"] if r.get("dimensions") and k in r["dimensions"]]
            dim_avgs[k] = round(float(np.mean(vals)), 2) if vals else 0.0

    init_sus = int((auto_repair_summary or {}).get("initial_suspect_count", frame_qc.get("suspect_count", 0)))
    repaired_n = len((auto_repair_summary or {}).get("accepted_frames") or ())
    final_sus = int(frame_qc.get("suspect_count", 0))
    residual_d = int((frame_qc.get("grade_counts") or {}).get("D", 0))
    gate_status = (quality_gate or {}).get("status", "PASS")
    gate_passed = gate_status == "PASS"
    avg_12d = float(frame_qc.get("avg_score_12d", 0.0))
    pop_avg = float(frame_qc.get("active_pop_avg_score_12d", avg_12d))
    overall_grade = str(frame_qc.get("overall_grade", "?"))
    total_frames = int(frame_qc.get("total_frames", 0))
    max_d_allowed = int(((quality_gate or {}).get("thresholds") or {}).get("max_residual_d_frames", 2))

    if init_sus == 0:
        repair_verdict_zh, repair_verdict_en = "初检全过，无需修复", "Clean on first pass"
    elif final_sus == 0:
        repair_verdict_zh, repair_verdict_en = f"发现 {init_sus} 帧问题，已全部修好", f"All {init_sus} issues repaired"
    elif gate_passed:
        repair_verdict_zh = f"发现 {init_sus} 帧，已修 {repaired_n} 帧（残留 D 级 {residual_d} 帧 <= {max_d_allowed}，达标）"
        repair_verdict_en = f"Found {init_sus}, fixed {repaired_n}, residual D={residual_d}<={max_d_allowed} (PASS)"
    else:
        repair_verdict_zh = f"发现 {init_sus} 帧，已修 {repaired_n} 帧，仍残留 D 级 {residual_d} 帧（建议复核）"
        repair_verdict_en = f"Found {init_sus}, fixed {repaired_n}, residual D={residual_d} (NEEDS REVIEW)"

    try:
        from PIL import Image, ImageDraw

        has_kf = bool(keyframes)
        W = 1200
        H = 1480 if has_kf else 1040
        img = Image.new("RGB", (W, H), (18, 22, 30))
        draw = ImageDraw.Draw(img)
        f_title, has_cjk = _load_cjk_font(34)
        f_h2, _ = _load_cjk_font(24)
        f_body, _ = _load_cjk_font(20)
        f_small, _ = _load_cjk_font(17)

        def _txt(zh, en):
            return zh if has_cjk else en

        # Header card
        draw.rounded_rectangle((32, 28, W - 32, 168), radius=16, fill=(28, 34, 46), outline=(54, 64, 84), width=2)
        title_str = _txt(f"{ep}  最终质检结果报告", f"{ep}  Final QC Result")
        draw.text((56, 46), title_str, fill=(242, 246, 255), font=f_title)
        sub_parts = [f"Frames: {total_frames}"]
        if tech:
            sub_parts.append(f"Tech: {tech}")
        if gpu_name:
            sub_parts.append(f"GPU: {gpu_name}")
        draw.text((58, 102), "  |  ".join(sub_parts), fill=(156, 168, 192), font=f_body)

        # Status badge (PASS green / NEEDS_REVIEW amber-red)
        badge_bg = (22, 138, 78) if gate_passed else (204, 82, 38)
        badge_label = _txt("PASS · 通过" if gate_passed else "NEEDS REVIEW · 需复核", gate_status)
        draw.rounded_rectangle((W - 360, 44, W - 56, 152), radius=14, fill=badge_bg)
        draw.text((W - 336, 56), badge_label, fill=(255, 255, 255), font=f_h2)
        draw.text((W - 336, 98), f"12D: {avg_12d:.2f} / 10   ({overall_grade})", fill=(240, 255, 245), font=f_body)

        # Process & Repair summary card
        draw.rounded_rectangle((32, 188, W - 32, 336), radius=16, fill=(25, 31, 42), outline=(48, 58, 76), width=1)
        draw.text((56, 204), _txt("质检与修复过程", "QC & Auto-Repair Summary"), fill=(180, 198, 226), font=f_h2)
        draw.text((56, 244), _txt(repair_verdict_zh, repair_verdict_en), fill=(240, 245, 255), font=f_body)
        gate_m = (quality_gate or {}).get("metrics") or {}
        meta_line = _txt(
            f"破框段均分: {pop_avg:.2f}   |   最长连续异常: {gate_m.get('max_contiguous_bad_run', 0)} 帧   |   "
            f"初检疑点: {init_sus} 帧 -> 修好: {repaired_n} 帧 -> 最终疑点: {final_sus} 帧 (D级: {residual_d})",
            f"Pop Avg: {pop_avg:.2f} | Max Bad Run: {gate_m.get('max_contiguous_bad_run', 0)} | "
            f"Init: {init_sus} -> Fixed: {repaired_n} -> Final: {final_sus} (D={residual_d})",
        )
        draw.text((56, 286), meta_line, fill=(166, 180, 204), font=f_small)

        # 12D Dimension scorecard (2 columns x 6 rows)
        draw.rounded_rectangle((32, 356, W - 32, 916), radius=16, fill=(25, 31, 42), outline=(48, 58, 76), width=1)
        draw.text((56, 374), _txt("12 维质检各项得分（全片均值）", "12D Per-Dimension Average Scores"), fill=(180, 198, 226), font=f_h2)
        dim_keys = list(DEFAULT_DIMENSION_WEIGHTS.keys())
        col_x = [56, 618]
        bar_w = 240
        for i, dk in enumerate(dim_keys):
            col = i // 6
            row = i % 6
            x0 = col_x[col]
            y0 = 426 + row * 78
            sc = float(dim_avgs.get(dk, 0.0))
            lbl = _txt(DIMENSION_LABELS_ZH.get(dk, dk), dk.replace("_", " ").title())
            draw.text((x0, y0), lbl, fill=(228, 234, 246), font=f_body)
            bx = x0 + 188
            by = y0 + 6
            draw.rounded_rectangle((bx, by, bx + bar_w, by + 18), radius=9, fill=(44, 52, 68))
            fill_w = max(8, int(round(bar_w * min(1.0, max(0.0, sc / 10.0)))))
            bar_col = (46, 196, 114) if sc >= 9.0 else ((238, 180, 42) if sc >= 8.0 else (232, 76, 61))
            draw.rounded_rectangle((bx, by, bx + fill_w, by + 18), radius=9, fill=bar_col)
            draw.text((bx + bar_w + 16, y0 - 1), f"{sc:.2f}", fill=bar_col, font=f_body)

        # Final conclusion bar
        draw.rounded_rectangle((32, 934, W - 32, 1016), radius=14, fill=(28, 35, 48), outline=badge_bg, width=2)
        reasons_list = (quality_gate or {}).get("reasons") or []
        reason_txt = ", ".join(reasons_list) if reasons_list else _txt("全部指标达标，可直接交付", "All gate checks passed")
        draw.text(
            (56, 958),
            _txt(f"最终结论：{gate_status}  —  {reason_txt}", f"Final Verdict: {gate_status} - {reason_txt}"),
            fill=(242, 246, 255),
            font=f_body,
        )

        # Optional 4-keyframe strip for whole-clip visual check
        if has_kf:
            draw.rounded_rectangle((32, 1036, W - 32, H - 28), radius=16, fill=(25, 31, 42), outline=(48, 58, 76), width=1)
            draw.text((56, 1052), _txt("整片关键瞬间抽览（开场 / 破框 / 峰值 / 收尾）", "Whole-Clip Keyframes"), fill=(180, 198, 226), font=f_h2)
            kf_list = list(keyframes)[:4]
            tile_w, tile_h = 250, 330
            gap = 28
            start_x = 56
            for idx_k, (kf_label, bgr) in enumerate(kf_list):
                if bgr is None:
                    continue
                rgb = bgr[:, :, ::-1] if bgr.ndim == 3 else np.stack([bgr] * 3, axis=-1)
                pil_kf = Image.fromarray(rgb.astype(np.uint8)).resize((tile_w, tile_h))
                px = start_x + idx_k * (tile_w + gap)
                py = 1096
                img.paste(pil_kf, (px, py))
                draw.rectangle((px, py, px + tile_w, py + 30), fill=(16, 20, 28))
                draw.text((px + 10, py + 5), str(kf_label), fill=(235, 240, 250), font=f_small)

        img.save(out_path, format="JPEG", quality=92)
        return out_path
    except Exception:
        # Pure OpenCV fallback when Pillow is unavailable
        canvas = np.full((920, 1100, 3), (30, 22, 18), dtype=np.uint8)
        color = (78, 180, 46) if gate_passed else (38, 82, 204)
        cv2.putText(canvas, f"{ep} Final QC: {gate_status} | 12D={avg_12d:.2f} ({overall_grade})", (32, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        cv2.putText(canvas, repair_verdict_en, (32, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 240, 248), 2, cv2.LINE_AA)
        for i, dk in enumerate(DEFAULT_DIMENSION_WEIGHTS.keys()):
            y = 165 + i * 56
            sc = float(dim_avgs.get(dk, 0.0))
            cv2.putText(canvas, f"{dk}: {sc:.2f}", (40, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 228, 240), 1, cv2.LINE_AA)
        cv2.imwrite(out_path, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return out_path


def build_all_frame_review_sheets(thumbs_bgr, out_dir, suspect_set=None, fixed_set=None,
                                  cols=REVIEW_SHEET_COLS, rows=REVIEW_SHEET_ROWS, frame_grades=None):
    """Render 100% of frames (0..N-1) into numbered 8x5 contact sheets with optional S/A/B/C/D grade badges."""
    os.makedirs(out_dir, exist_ok=True)
    suspect_set = set(suspect_set or ())
    fixed_set = set(fixed_set or ())
    frame_grades = frame_grades or {}
    per_sheet = cols * rows
    n = len(thumbs_bgr)
    sheet_paths = []
    if n == 0:
        return sheet_paths
    th, tw = thumbs_bgr[0].shape[:2]
    for s_idx, start in enumerate(range(0, n, per_sheet), 1):
        end = min(n, start + per_sheet)
        canvas = np.full((rows * th, cols * tw, 3), (18, 18, 20), dtype=np.uint8)
        for offset, f_idx in enumerate(range(start, end)):
            rr, cc = divmod(offset, cols)
            tile = thumbs_bgr[f_idx].copy()
            is_sus = f_idx in suspect_set
            is_fix = f_idx in fixed_set
            grade = frame_grades.get(f_idx, "")
            badge_bg = (20, 20, 210) if is_sus else ((20, 150, 40) if is_fix else (20, 20, 24))
            label = f"#{f_idx:03d}" + (f" {grade}" if grade else "") + (" !" if is_sus else (" *FIX" if is_fix else ""))
            cv2.rectangle(tile, (4, 4), (min(tw - 4, 4 + len(label) * 13 + 10), 32), badge_bg, -1)
            cv2.putText(tile, label, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
            if is_sus:
                cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), (30, 30, 240), 3)
            elif is_fix:
                cv2.rectangle(tile, (1, 1), (tw - 2, th - 2), (40, 210, 60), 2)
            canvas[rr * th:(rr + 1) * th, cc * tw:(cc + 1) * tw] = tile
        p = os.path.join(out_dir, f"sheet_{s_idx:02d}_f{start:03d}-{end - 1:03d}.jpg")
        cv2.imwrite(p, canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        sheet_paths.append(p)
    return sheet_paths


def export_suspect_triptych(frame_idx, raw_bgr, alpha_f32, comp_bgr, reasons, out_dir):
    """Export a side-by-side [Raw | Alpha | Composited] high-res diagnostic image for one suspect frame."""
    os.makedirs(out_dir, exist_ok=True)
    pw, ph = 540, 960
    p_raw = cv2.resize(raw_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    a_u8 = np.clip(alpha_f32 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    p_alp = cv2.cvtColor(cv2.resize(a_u8, (pw, ph), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    p_cmp = cv2.resize(comp_bgr, (pw, ph), interpolation=cv2.INTER_AREA)
    banner = np.full((52, pw * 3, 3), (24, 24, 28), dtype=np.uint8)
    hdr = f"Frame #{frame_idx:03d} | Suspect: {', '.join(reasons)}   [Left: Raw | Center: Alpha | Right: Composited]"
    cv2.putText(banner, hdr, (16, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    tri = np.vstack([banner, np.hstack([p_raw, p_alp, p_cmp])])
    p = os.path.join(out_dir, f"suspect_{frame_idx:04d}.jpg")
    cv2.imwrite(p, tri, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return p
