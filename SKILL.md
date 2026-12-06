---
name: outframe-gg
description: End-to-end production pipeline for naked-eye 3D "out-of-frame" short videos of any subject — animals, people-free scenes or objects (OutFrame-GG v4.16.0: 720p analysis + SeedVR2 base plate + 1080p edge refinement + depth cues + platform safe-zone frames). Use when planning or revising Naked-Eye 3D episodes, generating borderless 9:16 first-frame images, writing 10-second or 20-second clean Block A video prompts, running three-platform batch rendering (Colab L4 primary -> Kaggle T4 overflow -> Modal L4 3rd channel with $30/mo hard cap via drivers/scheduler.py & pipeline/modal_app.py; parametric frame engine with 8 presets A/M1/G1/TP core, F1/FL/F2 optional, B2 special + Xiaohongshu safe zone + adaptive frame tone + dual-layer physical shadow; direct formal finished-video output with on-demand full-frame review sheets via --export-review-sheets; MatAnyone 2 + BiRefNet + RAFT FP32 + 12D scorecard + --auto-repair + -16 LUFS loudnorm), running on-demand 11-item visual QC, or designing high-CTR 3:4 covers.
---
# OutFrame-GG (naked-eye-3d-pipeline)

Formal production standard for naked-eye 3D "out-of-frame" short videos using the **OutFrame-GG v4.16.0** architecture. The pipeline is subject-agnostic: anything that can be matted (an animal, a toy, a product, a vehicle) can break out of the frame. Clean borderless AI video generation (Block A) is paired with three-platform GPU post-production (**Colab L4 primary -> Kaggle T4 overflow -> Modal L4 fill-in**), 8 consolidated overlay schemes with dual-layer physical shadows, direct finished-video delivery (`--no-export-review-sheets` by default), and exception-triggered full-frame review (`--export-review-sheets` only when a finished video fails inspection).

## When to Use

Trigger this skill whenever the user asks to:

- Plan, rewrite, or batch-produce naked-eye 3D episodes for any subject (first-frame images, prompts, and post copy).
- Run, schedule, repair, or extend the OutFrame-GG v4.16.0 GPU/CPU post-production pipeline (`notebooks/OutFrame_GG_Colab_Runner.ipynb`, `scripts/outframe_render.py`, `pipeline/*.py`, `drivers/scheduler.py`, `drivers/modal-run-batch.py`, `profiles/*.json`, `models/model_lock.json`).
- Perform on-demand full-frame visual QC (`{ep}-全帧复核/`) and 11-item visual review when a finished video fails inspection.
- Author `frame_fixes.json` targeted patches or run `--auto-repair` / `--patch-frames`.
- Design high-CTR 3:4 finished covers with a strong visual hook and unmistakable 3D pop-out depth.

## Division of Labor

Keep responsibilities strictly separated to avoid duplicate GPU/credit spend:

- **Planner & Creative Lead (Gemini)**: Own episode planning, locked borderless 9:16 first frames, verbatim Block A English prompts, OutFrame-GG rendering code & `docs/UPDATE_LOG.md` audit trail, 11-item visual QC, and high-CTR 3:4 finished covers.
- **Generator & Batch Runner (Muse)**: Generate clean raw clips (`*-初版成片.mp4` or revisioned `*-初版成片-R*.mp4`, native 24fps, zero borders, zero BGM) strictly using the locked first frame and verbatim Block A prompt. On user command, execute on-demand batch rendering via official Google Colab Web Notebook (`notebooks/OutFrame_GG_Colab_Runner.ipynb`), upload finished clips back to Drive, release the GPU runtime immediately, and report `ffprobe` proof, `render-manifest.json` & `quality-summary.json` summary, `resource_monitor.txt` peaks, and actual credit consumption.
- **Credit Reporting Rule**: Only report Flow or Colab credit consumption and remaining balance on turns that actually generated video or consumed GPU compute units.
- **GitHub Update Audit Rule**: Every push to `gavin-gu-oss/naked-eye-3d-pipeline` MUST bump semantic version and prepend an entry to `docs/UPDATE_LOG.md` (timestamp, author, version/commit, changes, reason, files, rollback point, verification status).

## Batch Production (v4.20, 3D series)

One batch is one series folder with one sub-folder per episode (`3D-XX-...`). Each episode folder holds `3D-XX-首帧.jpg` (newest `-vN` wins), **`3D-XX-视频提示词.md` saved as a plain-text file — never a Google Doc, which the tools cannot read** — and later `3D-XX-初版成片.mp4` (newest `-RN` wins). Run in this order; every command re-runs safely and resumes (`<batch>/_batch/status.json`):

1. Gemini delivers first frames and prompts -> Muse runs `python3 scripts/batch.py check-frames <batch>` and `check-prompts <batch>`.
2. Gavin Gu looks at `_batch/首帧预检.jpg` and `_batch/提示词检查.md`; FAIL goes back to Gemini. He tells Muse which episodes to approve -> `batch.py approve <batch> 3D-26 3D-27 ...` (a FAIL can only be approved with `--override "<Gavin Gu原话>"`).
3. Muse generates the raw clips in Flow from the approved first frames and prompts -> `batch.py check-clips <batch>`; FAIL is regenerated (`-R2`), WARN is looked at in `_batch/原片预检.md`.
4. `batch.py render <batch>`: Modal L40S, 4 at a time, monthly cap $30 unchanged (`--spent-usd` = this month's figure from the Modal dashboard when it is higher than the local log). Episodes the budget cannot cover are printed as one line for the Colab notebook's `EPISODES` (Colab L4 only, never T4).
5. `batch.py status <batch>` any time; `batch.py collect <batch>` when renders finish; `batch.py report <batch>` -> `_batch/批次报告.md` (upload it to Drive with the outputs). Gavin Gu only reviews the episodes listed under 需要人看.

All thresholds live in `pipeline/rules_3d.py`. The timecode standard is the one in Step 2 (v4.19); the 总规范 V2.0 text `2.8–5.6 / 5.6–7.6` is outdated and must not be used.

## Step 1: Naming, Subject Lock, and Borderless 9:16 First Frame

Enforce these visual and naming rules on every episode, whatever the subject is:

- **Public Naming**: Keep internal codenames out of titles, copy, filenames, and Drive folder names; use the public-facing name of the subject (a species or breed for animals, a product or object name otherwise).
- **Subject Lock**: Keep the subject's identity consistent across episodes (same proportions, colours, markings or materials) and keep the frame free of text, watermarks, and props that would be cut by the matte.
- **Strictly Borderless 9:16 Full-Bleed Frame**: Never bake black bars, phone bezels, or viewfinder brackets into the first frame. All 3D framing is composited losslessly in Block B.
- **Composition Runway**: Place the subject in the mid-ground (25%–35% frame height) with generous headroom above its top (nothing cropped) and a clear forward path toward the camera.
- **Whole Subject Inside the Window (v4.19)**: In the first frame and for the first 4 s, the whole subject — tail, ears, whiskers and any held object included — stays inside the central zone (x 20%–80%, y 30%–65% of the frame). Prefer a frontal or three-quarter pose; avoid a side-on pose with a long tail stretched sideways (G01: the tail was over the frame at 0.0 s, so there was no break-out moment).
- **Nothing Between Subject and Lens (v4.19)**: No leaves, grass, flowers, bars, glass or other objects between the subject and the camera, at any time. Foreground elements may sit behind or beside the subject, never across its path (S01: sunflower leaves in front left a floating leg over the frame).
- **Light (v4.19)**: Soft frontal or side light on the subject. For dark-coated or dark subjects, avoid strong backlight and sunset rim light: the coloured rim reads as an outline against the light canvas around the frame.
- **Break-Out Edge (v4.15+ safe zone)**: With the default Xiaohongshu frame the open window runs from about y=22% to y=73% of the frame height. Plan the approach so the subject's leading part (head, paws, front of the object) crosses the lower window edge (or the upper one for a jump) inside the middle 80% of the width, never in the top 13% or bottom 17% where the app UI sits.
- **Depth-Friendly Background**: Prefer a background with visible depth (a floor or path receding, objects at several distances) and no large flat wall right behind the subject: v4.16 parallax and focus pull read best when the background has distance in it.
- **Inline Visual Review**: Always inspect every generated first frame and display all locked images inline for user review before handing off to video generation.

## Step 2: Block A Clean Video Prompt (10s Standard / 20s Extend)

Write Block A in English as a single unbroken live-action continuous shot with explicit timecodes:

- `0.0–2.8s`: Grounded opening action in the mid-ground (a small interaction with the scene, or crossing a threshold).
- `2.8–6.5s`: Continuous movement straight toward the static low-angle camera with natural weight and zero cuts or zooms, accelerating into the last steps. **The break-out happens at 4.5–6.5 s and is led by the head or front paws** (the front of an object); the tail and fur tips must not reach the frame edge earlier (v4.19; the golden bench window uses the same numbers).
- **Motion Blur**: Ask for natural motion blur on movement ("natural 180-degree shutter motion blur"); the v4.16 matte is matched to it over the frame. Keep it light after the break-out by keeping that action slow (see below).
- `6.5–7.6s`: Arrival in a crisp foreground close-up. **Closest distance cap (v4.19)**: stop about one body length from the lens, in sharp focus ("focus stays on the face, the whole subject in focus"); the head is at most about one third of the frame width. **The frame must stay visible around the subject**: at least half of the frame outline, its top edge included, is never covered (G01: the cat walked into the lens, filled the screen out of focus and hid the frame; G02 is large at its closest too, but the frame stays visible above it, and it reads well).
- `7.6–10.0s`: A slow, small self-initiated ending action near the lens (no retreat): a blink, a slow head tilt, a sniff, a yawn (G02's yawn is the reference). **No head shakes, whips, pounces or fast paw swipes after the break-out** (G03: a fast head shake smeared a ghost over the frame). Avoid human hands entering the shot.
- **Preflight (v4.20)**: The prompt is checked by `batch.py check-prompts` against these exact timecodes and rules; the raw clip by `batch.py check-clips` (Batch Production above). FAIL means regenerate; WARN means look first.
- **Audio Lock**: Authentic quiet real-world ambient sound and the subject's own natural sounds only. Strictly prohibit background music and vocals in Block A.

## Step 3: Block B OutFrame-GG v4.16.0 Three-Platform GPU Post-Production (Zero-Downgrade)

Route batches across **Colab L4 (Primary)** -> **Kaggle T4 (Overflow, BGM pending)** -> **Modal Serverless L4 (3rd Channel, `$30/mo` hard cap)** via `drivers/scheduler.py` (`_logs/scheduler_locks.json` dedup, Drive pre-check, protected episodes `01/02/03/04/05/06/07/13` untouched, multi-channel coexistence with Colab canonical). Never silently downgrade to CPU, lower resolution, Lanczos upscaling, `u2net`, `mp4v`, or 30fps frame duplication.

- **Three-Platform GPU & Cost Policy**:
  - **Colab (Primary)**: **L4 24GB** minimum (**Colab T4 banned**; A100 only after verifying L4 is unavailable twice). Outputs have no suffix (`3D-XX-最终剪辑版-B块.mp4`).
  - **Kaggle (Overflow)**: Tesla T4 15GB, max 2 concurrent GPU jobs, 30h/wk shared pool, outputs tagged `-Kaggle-T4` (BGM pending).
  - **Modal (3rd Channel)**: Serverless L4 24GB (`$0.80/hr`, `pipeline/modal_app.py` + `drivers/modal-run-batch.py`), `$30/month` hard spend cap tracked in `_logs/modal_spend.json`, outputs tagged `-Modal-L4` (includes BGM).
  - Pure CPU `--patch-frames` (`cpu_patch` mode) requires 0 GPU and strictly blocks GPU model invocation unless `--gpu-patch` or a GPU action is requested.
- **Unified Model Lock (`models/model_lock.json`) & Dual Quality Profiles (`profiles/*.json`)**:
  - `models/model_lock.json` centralizes pinned commits/revisions for MatAnyone2 (`0079197`), MatAnyone1 (`e5ddc53`), BiRefNet, SAM2.1, Video-Depth-Anything (`v1.3.1`), RAFT Small (`Raft_Small_Weights.DEFAULT`), Real-ESRGAN (with optional SHA256 check), the SeedVR2 CLI (`f736211`, upstream `e4de8c2`) and ViTMatte (`bf486d0`).
  - `profiles/standard.json` (10s batch, max 3 repair rounds) and `profiles/premium.json` (20s premium, max 5 rounds, lazy SAM2). Both set `visual_score_blocks_delivery: false`.
- **Stage-Isolated Subprocesses + O(1)-RAM Disk Cache + On-Demand Depth**:
  - Stages 1, 1b, 2, 3, 3.5, 4, and 5 each run in an isolated child subprocess (`--run-stage`), reclaiming 100% RAM/VRAM between stages.
  - **v4.14.0 resolution model**: every analysis stage (matting, verification, depth, compositing, 12D QC, auto-repair) runs on a **720x1280** canvas; only the deliverable is **1080x1920**. Geometry and QC thresholds are authored in 1080 reference units and scaled automatically.
  - Stage 1: 720x1280 working video (720p sources reused as-is, larger sources area-downscaled; never super-resolved).
  - Stage 1b: 1080x1920 base plate for delivery — native 1080p sources reused, smaller sources restored by SeedVR2 (default, low-frequency anchored to the source) or `RealESRGAN_x2plus` (fast engine), both with temporal detail stabilization. Changing `sr_engine` / `sr_strength` re-runs Stage 1b only, never the matting.
  - Stage 2: `BiRefNet` `1024x1024` FP16 first-frame anchor.
  - Stage 3 (Production): `MatAnyone2` streaming alpha-only lossless PNGs to `pha/00000.png..` (`DiskMatteSource`, O(1) RAM).
  - Stage 3.5 (Independent Verification): `BiRefNet` FP16 batched full-frame cross-check (`--birefnet-verify`) catching persistently missing thin parts and background false positives.
  - Stage 4 (On-Demand Depth): `Video-Depth-Anything-Small` (`max_res=960`) automatically skipped when `pop_t`, `pop_frame_start`, or `pop_trigger="border_touch"` is configured.
- **Stage 5: 720p Audit + Layered 1080p Delivery**: the 720p composite is scored and repaired; the deliverable is then rebuilt once at 1080x1920 from three separately upscaled layers — the Stage 1b base plate, the final matte guided-upsampled against that base plate (`pipeline/upscale.py`), and the overlay drawn natively at 1080 — and encoded once. When auto-repair accepts no change, the audited layers are used directly (no second analysis pass).
- **Stage 5 details: 8-Scheme Overlays, Dual-Layer Physical Shadow, Native FP32 RAFT Flow, 12D Scorecard**:
  - **Parametric Frame Engine (v4.15.0, 8 presets)**: tiers core `A` `M1` `G1` `TP`, optional `F1` `FL` `F2`, special `B2`; Xiaohongshu safe zone and adaptive tone by default (see v4.15.0 Frame Defaults). Native looks: `A` (configurable `bar_ratio`, default `0.218`), `F1` (centered inset rounded phone bezel), `F2` (tightened 50%-dimmed/blurred 9px viewfinder), `G1` (adaptive frosted glass), `M1` (museum warm oat-gray matte `#EAE6DF`), `FL` (full-wrap text-free 35mm filmstrip), `TP` (6° tilted floating photo card), and `B2` (26px dual white vertical bars, auto-default `pop_trigger="border_touch"`). 25-episode `KNOWN_PRESETS` preserved unchanged. Supports `pop_region` (`all` | `top_only` | `bottom_only`) and `shadow_dir` (`bottom_right` | `bottom_left` | `bottom`).
  - **Dual-Layer Physical Shadow**: All non-`A` schemes cast contact shadow + depth-scaled drop shadow strictly onto the overlay layer `O` (open window `Fa == 0` stays bit-identical).
  - **Optical-Flow Temporal Audit**: `torchvision.models.optical_flow.raft_small` in **native FP32** (`torchvision_raft_small_fp32`, CPU fallback OpenCV `DISOpticalFlow`) with on-demand forward-backward occlusion & scene-cut check.
  - **12D Scorecard, Auto-Repair & Atomic Delivery**: Scores 100% of frames, `-16 LUFS` loudnorm + `-3 dB` hard limiter (`True Peak <= -1.0 dBTP` after AAC), 3:4 cover scoring, hard machine QC, and atomic promotion.

## Step 4: Formal Direct-Delivery & On-Demand Full-Frame Visual QC (2026-11-30 Policy)

OutFrame-GG v4.16.0 continues the formal direct-delivery policy established in v4.9.0:

- **Direct Finished-Video Delivery (Default)**: Routine batches run with `--no-export-review-sheets` (`EXPORT_REVIEW_SHEETS = False`) to directly output finished MP4 deliverables with BGM, covers, and machine QC (`{ep}-quality-summary.json`, `{ep}-frame-qc.json`), without running mandatory full-frame sheet inspection.
- **Exception-Triggered Full-Frame QC**: Only when a finished video fails visual review or exhibits obvious defects, re-run with `--export-review-sheets` to generate the 6 numbered full-frame review sheets (`{ep}-全帧复核/sheet_01–06.jpg`, `f000`–`f239`) and suspect triptychs for diagnosis and `--patch-frames` repair.
- **11-Item Visual QC Criteria (2026-11-30 Revision)**:
  - Inherent **source-video defects** are listed separately and do not serve as sole veto items.
  - **Item 10** (close-up face width `>=40%` and dual top/bottom pop-out) is downgraded to a **reference metric** (record actual face width + pop-out status: dual / single / none); final PASS/FAIL is governed by the remaining 10 items.
- **High-CTR 3:4 Cover (`1080x1440`)**: Cut from the 1080p deliverable at the best peak pop-out candidate, with an unmistakable 3D overhang shadow and 4–8 character hook text that never covers the subject's key features.

## v4.16.0 Effect Defaults (no sound effects at the break-out, by decision)

- **Base plate**: `sr_engine` `seedvr2` (default) restores sub-1080p sources with SeedVR2 (Apache-2.0) through the pinned CLI in `models/model_lock.json`; the tier follows GPU memory (`3b_fp16` on L4, `3b_q8` on T4, `7b_fp16` on 45 GB+; `sr_model` overrides). The plate is low-frequency anchored to the source, so structure, exposure and hue never drift; `stage1b` logs a fidelity PSNR. `"sr_engine": "realesrgan"` is the fast engine.
- **Edge refinement**: `edge_refine` `auto` re-estimates the matte edge band at 1080p with ViTMatte on GPU runs (recorded as skipped on CPU runs); `on` requires a GPU, `off` disables.
- **Depth cues** (`parallax` 0.5, `light_wrap` 0.3, `motion_matte` true with `shutter` 0.5, `frame_recoil` 0.5): background recedes during the pop (depth-weighted when Stage 4 ran), frame light wraps the subject edge, the matte over the frame follows the subject's motion blur, and the frame recoils about 1% at the break-out.
- **Pop timing**: `pop_trigger` defaults to `approach`; it falls back to `median` when the subject never touches the frame. Since v4.16.4 every trigger is contact-safe: the subject is already in front of the frame when it first touches it, and never fades in half-transparent over the frame.

## v4.15.0 Frame Defaults

- Prefer the core frames `A`, `M1`, `G1`, `TP`; use `F1`, `FL`, `F2` only when an episode needs that look, and `B2` only for subjects crossing from the side.
- `safe_zone` defaults to `xiaohongshu` (UI bands top 250 / bottom 330 / sides 60 REF px; `pop_band_px` 180 of frame kept visible). For other platforms pass a `{"top", "bottom", "side"}` dict, or `"none"` for the native v4.14 geometry.
- With the safe zone the window starts at y≈430 and ends at y≈1410 (REF px): compose first frames so the break-out happens through those edges, not through the top 250 / bottom 330 px.
- `frame_tone` `auto` picks light bars for dark subjects and a dark matte for bright subjects; check `[PROOF][FRAME]` in the log or the `frame` block of the manifest.

## v4.13.0 Quality & Stability Defaults

- Final MP4 uses the BT.709 matrix with explicit colour tags (fixes phone colour shift of v4.12 and earlier).
- `temporal_alpha_flow` (default on, weight `0.5`) smooths the soft edge band (hair, fur, feathers, fabric) with object-motion flow; `sr_temporal` (default on) stabilizes Real-ESRGAN detail of the Stage 1b base plate.
- `focus_pull` (default `0.6`) softly defocuses and dims the in-window background during pop-out; set `0` per episode in `outframe_config.json` to disable.

## v4.17.0 Golden Samples (regression gate)

- Before merging anything that touches matting, pop timing, frames or delivery, re-render the core golden set (G01 3D-25, G02 3D-16, G03 3D-20) on Modal and run `python3 scripts/golden_bench.py check --outputs <dir> --gpu L40S`. Exit code 1 means a core sample failed or regressed against `golden/baseline.json`; S01 (3D-10, foreground occlusion) is report-only.
- Golden source clips live on Drive (`小红书视频工作流/黄金样片｜OutFrame-GG 回归基准 v1`) and in the Modal volume under `/_golden/`; render with `--source-folder '_golden/<folder>'`. Never overwrite a file of an existing set — a new or replaced clip means a new `set_version` and a new baseline.
- Freeze a baseline only after a passing run has also been looked at by a person; pop windows and score floors are first estimates until then.

## Gotchas

- **Avoid Third-Party CLI WebSockets**: Never rely on `google-colab-cli exec` for long GPU runs. Use the official Google Colab Web Notebook.
- **Release Runtime Immediately**: Always disconnect and delete the Colab runtime as soon as the batch finishes uploading to Drive.
- **Never `.half()` on torchvision RAFT**: `raft_small` builds FP32 coordinate grids internally; always keep it in native FP32 (`torchvision_raft_small_fp32`).
