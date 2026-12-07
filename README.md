# OutFrame-GG

> Repository: `naked-eye-3d-pipeline` · formerly known as "Plan B" (renamed in v4.13.0)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gavin-gu-oss/naked-eye-3d-pipeline/blob/main/notebooks/OutFrame_GG_Colab_Runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **naked-eye 3D "out-of-frame"** short-video production skill and GPU post-production pipeline (**OutFrame-GG v4.20 — batch production with first-frame, prompt and raw-clip preflight, one-command Modal/Colab batch rendering and a batch report; v4.19 repair without flicker and 1080p delivery QC; v4.18 out-of-frame anchor gate and viewer-visible QC, golden-sample regression bench, 720p analysis, SeedVR2 base plate, 1080p edge refinement, break-out depth cues, parametric frame engine with platform safe zones, three-platform render channels**). It is subject-agnostic: any animal or object that can be matted can break out of the frame. See [CHANGELOG.md](CHANGELOG.md) for release notes and [docs/UPDATE_LOG.md](docs/UPDATE_LOG.md) for per-push audit records.

## What's New in OutFrame-GG v4.20.0 (2026-12-06)

- **Batch production for the 3D series** (`scripts/batch.py`): three automatic gates before any GPU time is spent — the first frame (framing, cropping, occlusion, light), the Block A prompt (timecodes, break-out timing, banned words) and the raw clip — then one command renders a batch on Modal (4 in parallel, $30 monthly cap kept, overflow queued for Colab), collects the outputs and writes a batch report that lists only the episodes a person needs to look at.
- **Reproducible renders**: seeded, deterministic mode and per-stage fingerprints in the render manifest, so two runs of the same episode can be compared stage by stage.
- **Floating specks over the frame are removed at delivery**, and the golden bench re-renders a sample that misses a threshold only by run-to-run noise instead of failing it.

## What's New in OutFrame-GG v4.19.0 (2026-12-06)

- **Auto-repair no longer makes the frame blink**. Repaired frames now get the same border temporal median as the rest. A repair that would make the part over the frame dip or spike against its neighbours is rolled back. This fixes the G02 tail blinking at frames 54, 55 and 59.
- **The delivered 1080p matte is audited**. QC now checks the matte after upsampling and ViTMatte, not only the 720p preview. Flicker in the deliverable fails the quality gate.
- **Source preflight** (`scripts/source_preflight.py`) scores a raw clip before any GPU render. It checks that:
  - the subject is inside the window for the first 4 s;
  - nothing is between the subject and the lens;
  - the break-out happens at 4.5–6.5 s;
  - the frame stays visible when the subject is at its closest;
  - the motion after the break-out is calm;
  - the subject is properly exposed.
  
  The Block A prompt rules in `SKILL.md` were rewritten to match these checks.
- **Reproducible runs**: every Hugging Face weight is pinned to a commit. SeedVR2 now uses the same model on every 48 GB-class GPU, and a cached base plate made by a different tier is re-made instead of reused.

## What's New in OutFrame-GG v4.18.0 (2026-12-06)

- **Nothing floats over the frame any more**: a piece of the subject is drawn over the frame only when it is joined to the subject inside the window. The gate allows a 24 REF px gap, so whiskers, fur strands and toe pads stay. In S01, a leg seen under the frame while the body was hidden by leaves floated on the canvas for 1.5 s; the contact guard now uses the same rule, so that leg no longer pulls the pop start forward. In a replay on the real S01 matte, the pop start moves from 3.75 s to 4.625 s.
- **Far half-transparent haze over the frame fades out**. This fixes the grey sheet beside a fast head shake in G03 frame 171.
- **Three-frame median of the matte over the frame only**. In G02, the tail over the frame blinked on and off and on at the break-out moment; that no longer happens.
- **QC counts what a viewer can see**:
  - suspects only in frames where the matte is drawn over the frame;
  - floating blobs no longer include whiskers or attached pads;
  - pop flicker (one-frame dips and spikes) is detected;
  - a worst 1-second window replaces reliance on the 240-frame mean.
  
  Both the quality gate and the golden bench use these. All three render fixes are on by default; set `outframe_anchor`, `outframe_haze` or `border_temporal_median` to `false` in `outframe_config` to turn one off.

## What's New in OutFrame-GG v4.17.1 (2026-12-06)

- **v4.17.1 — SeedVR2 prepend frames no longer break Stage 1b**: the community SeedVR2 CLI only strips its `--prepend_frames` context in the multi-GPU path; on a single GPU the 4 prepended (reversed) context frames leak into the output, so a 240-frame clip came back as 244 PNGs and Stage 1b raised `SeedVR2 wrote 244 frames, expected 240` (G01 on L40S, twice). Stage 1b now drops exactly those 4 leading frames when the count is n + 4 and keeps the real frames in order — the real frames keep the start-artifact benefit of the prepended context, and any other count is still a hard error. Verified locally with a stub CLI (13 → 9 frames, fidelity PSNR 69.3 dB) plus two regression tests.

## What's New in OutFrame-GG v4.17.0 (2026-12-06)

- **Golden samples**: four fixed real source clips (3 core + 1 stress) form the regression set — 3D-25 (short light fur, paw lands on the frame: the "ghost paw" case), 3D-16 (long backlit fur), 3D-20 (dark fur, tiny reed wisps, fast head shake), plus 3D-10 (heavy foreground occlusion, report only). Videos stay on Google Drive and in the Modal volume under `/_golden/`; the repo keeps only [`golden/golden_samples.json`](golden/golden_samples.json) (names, sha256, what each clip tests, acceptance rules) and the baseline. See [golden/README.md](golden/README.md).
- **`scripts/golden_bench.py`**: `verify` / `stage` the files by sha256, `plan` the renders (Modal first; Kaggle T4 only with `--approve-kaggle-t4`, never compared with an L40S baseline), `check` the outputs against the acceptance rules (0 ghost frames, ≤1 pop transition, pop inside the sample's window, 12D ≥ 8.5, …) and the frozen baseline, `freeze` a passing run as the new baseline. Exit code 1 on any core failure or regression, so it can gate a merge.
- **Modal `--source-folder`**: pins the exact episode folder in the sources volume (e.g. `_golden/3D-25-G01-…`). Golden folders live under `/_golden/`, which the default top-level lookup never enters, so golden and production runs of the same episode can't pick up each other's folder or cache.

## What's New in OutFrame-GG v4.16.4 (2026-12-05)

- **v4.16.4 — no more "ghost paw"**: the subject can only switch between behind and in front of the frame while none of it covers the frame. Whatever the trigger (`approach`, `median`, manual `pop_t`), the pop is moved earlier so the fade finishes before the first contact, and a retreat waits until the subject has left the frame. Before, a late trigger drew the paw behind the frame, then faded it in half-transparent over the frame. The manifest's `pop.contact_guard` records what was moved and `ghost_frames_after` (always 0).

## What's New in OutFrame-GG v4.16.3 (2026-12-05)

- **v4.16.3**: channel policy enforced in code — Modal first, Colab second, Kaggle T4 only after the owner's approval (`--approve-kaggle-t4` in the scheduler, `--allow-t4` in the pipeline), because a T4 run switches the SeedVR2 model to `3b_q8`.

- **v4.16.2**: documentation brought up to date (architecture, project tree, Colab runner, GPU channel and Modal guides); Modal render functions get a 2-hour timeout because SeedVR2 adds GPU time per episode.
- **v4.16.1**: final MP4 keeps its BT.709 colour tags on ffmpeg 7/8 (tags are set on the frames and written into the H.264 stream).

## What's New in OutFrame-GG v4.16.0 (2026-12-05)

- **SeedVR2 base plate** (`sr_engine`, default `seedvr2`): sub-1080p sources are restored to the 1080x1920 base plate by SeedVR2 (ByteDance Seed, Apache-2.0), a one-step diffusion-transformer video restorer that also targets AI-generated footage. It runs through a pinned Apache-2.0 CLI with BlockSwap, tiled VAE, overlapping temporal batches and LAB colour correction, so it fits a 16–24 GB GPU (tier by VRAM: `7b_fp16` ≥45 GB, `3b_fp16` ≥22 GB, `3b_q8` ≥14 GB). The plate keeps SeedVR2's fine detail but takes structure, exposure and hue from the source (low-frequency anchoring), and Stage 1b reports a fidelity PSNR. `realesrgan` remains as the fast engine.
- **1080p edge refinement** (`edge_refine`, default `auto`): the matte's edge band is re-estimated at delivery resolution by ViTMatte (Apache-2.0) from a trimap, in tiles, with motion-compensated temporal stabilization; interior and background stay bit-identical.
- **Break-out depth cues** (no sound effects): background parallax during the pop (`parallax`, depth-weighted when Stage 4 ran), light wrap of the frame onto the subject edge (`light_wrap`), a matte matched to the subject's motion blur over the frame (`motion_matte`, `shutter`), and a damped ~1% frame recoil at the break-out (`frame_recoil`).
- **`approach` pop trigger** (new default): picks the approach in which the subject breaks out (touching the frame while moving toward the camera); since v4.16.4 the pop is complete at the first touch of that approach.
- All new compositor options default to off at the function level; with them off the output is bit-identical to v4.15 (tested).

## What's New in OutFrame-GG v4.15.0 (2026-12-05)

- **Parametric frame engine**: the 8 frames are now presets of one engine (`FRAME_PRESETS` + `resolve_frame_layout` in `pipeline/overlays.py`), in three tiers — core `A` `M1` `G1` `TP`, optional `F1` `FL` `F2`, special `B2` (side-crossing shots). With `"safe_zone": "none"`, `"frame_tone": "native"` and `"edge_line": false` every frame renders pixel-identically to v4.14 (golden test).
- **Platform safe zone** (`safe_zone`, default `xiaohongshu`): Xiaohongshu's player covers about 250 px at the top, 330 px at the bottom (author row, caption, quoted note) and crops about 60 px per side on tall phones (measured on iPhone and Android, REF 1080x1920 px). Window and bar edges move so that `pop_band_px` (default `180`) of frame stays visible between the UI and the window — the break-out is no longer hidden under the caption. On a test frame the break-out visible outside the UI rose from 60–73k to 123–125k px for A / M1 / G1 / TP. Trade-off: the window is 7.5–12.5% shorter on the core frames (F1 27%, FL 18%).
- **Adaptive frame tone** (`frame_tone`, default `auto`; since v4.28 series episodes default to `native`, golden samples keep `auto`): bars, matte and bezel switch between dark and light per episode from the subject edge luminance (a black subject gets light bars, a white subject gets a dark matte). Light bars get a contact + drop shadow.
- **Edge line** (`edge_line`, default on for `A`): a thin contrasting line on the inner edge of the bars, so the frame edge reads even where bars meet a dark scene.
- **QC reference metric** `pop_visible_outside_ui` (never blocks delivery) and a `frame` block in the render manifest record the resolved layout, tone and subject luminance.

## What's New in OutFrame-GG v4.14.0 (2026-12-05)

- **720p analysis, layered 1080p delivery**: matting, verification, depth, compositing, 12D QC and auto-repair all run on a 720x1280 canvas. The 1080x1920 deliverable is rebuilt once from three separately upscaled layers: a Stage 1b base plate (native 1080p sources reused; smaller sources super-resolved with Real-ESRGAN), the final matte guided-upsampled against that base plate, and the frame overlay drawn natively at 1080. Overlay designs and QC thresholds are authored in 1080 reference units and scaled automatically, so profiles keep their meaning.
- **Faster**: on the CPU test harness the compositing/QC stage takes 39–46% less time; when auto-repair accepts no change the deliverable is rendered straight from the audited layers.
- **Subject-agnostic**: QC dimension `fur_detail` is now `fine_detail` (old profiles still load), cover metric `ear_intact_factor` is now `top_intact_factor`, and docs/skill rules no longer assume a particular animal.

## What's New in OutFrame-GG v4.13.0 (2026-12-05)

- **Renamed from "Plan B" to OutFrame-GG**: `scripts/outframe_render.py`, `notebooks/OutFrame_GG_Colab_Runner.ipynb`, episode config `outframe_config.json`, env vars `OUTFRAME_*`, Modal app `outframe-gg` with Volumes `outframe-sources` / `outframe-outputs` / `outframe-bgm`. Legacy `planb_config.json` and `_planb_batch_state.json` are still read. Migrate existing data once with `python3 drivers/migrate_legacy_names.py --base-dir <series folder> --apply` and `modal volume rename planb-sources outframe-sources` (same for `-outputs`, `-bgm`), then `modal deploy pipeline/modal_app.py`.

- **Correct colours on phones**: the final MP4 is now converted with the BT.709 matrix and tagged `bt709` (earlier versions used ffmpeg's default BT.601 matrix untagged, so phones showed greens/reds noticeably darker). `aq-mode=3` reduces banding in shadows and black-bar edges.
- **Soft-edge temporal stability** (`pipeline/temporal.py`, `temporal_alpha_flow`, `temporal_alpha_weight`): object-motion optical flow aligns the previous matte to the current frame and blends it only inside the soft edge band, so edges boil less while the subject walks toward the camera; solid interior and clean background are untouched.
- **Super-resolution shimmer reduction** (`sr_temporal`): the Real-ESRGAN detail layer is averaged across frames on static pixels (720p sources run Real-ESRGAN every time).
- **Pop-moment focus pull** (`focus_pull`, 0–1, default `0.6`): while the subject breaks out of the frame the in-window background softly defocuses and dims, adding depth-of-field and brightness separation cues. QC compares against the intended background, so the effect is not scored as a defect.

## What's New in OutFrame-GG v4.10.0 (2026-11-30)

- **Three-Platform Render Channels & Unified Scheduler**: Routes episodes across **Google Colab L4 (Primary)** -> **Kaggle T4 (Overflow, BGM pending)** -> **Modal Serverless L4 (3rd Channel, `$30/mo` hard cap)** via `drivers/scheduler.py`, `pipeline/modal_app.py`, and `drivers/modal-run-batch.py` (see [docs/modal-setup.md](docs/modal-setup.md) and [docs/v4.10.0-three-channel-requirements.md](docs/v4.10.0-three-channel-requirements.md)). Enforces Drive pre-check, protected-episode guard (`01/02/03/04/05/06/07/13`), cross-channel lockfile (`_logs/scheduler_locks.json`), and zero-extra-spend budget gates.
  - *Current policy (v4.12.0+, approval gate v4.16.3): Modal first (L40S → L4), Colab second (L4 → A100), Kaggle T4 only after the owner's approval — see Quick Start.*
- **8 Consolidated Overlay Schemes + Dual-Layer Physical Shadow**: Expands `VALID_TECHS` to `A / F1 / F2 / G1 / M1 / FL / TP / B2` (25-episode `KNOWN_PRESETS` unchanged), adds optional `bar_ratio` and `shadow_dir` (`bottom_right` | `bottom_left` | `bottom`), auto-defaults `B2` to `pop_trigger="border_touch"`, and upgrades all non-`A` schemes to dual-layer contact + depth-scaled drop shadows.
- **Formal Direct-Delivery & On-Demand Full-Frame QC**: Routine batches output finished MP4 deliverables directly (`--no-export-review-sheets`); full-frame numbered review sheets (`sheet_01`–`sheet_06`) are exported on demand (`--export-review-sheets`) only when a finished video fails visual review.

## What Makes OutFrame-GG Different

Most AI naked-eye 3D videos bake borders into the video generator prompt, causing warped bars, flickering edges, and blurry compression. OutFrame-GG strictly separates **clean borderless generation (Block A)** from **lossless GPU 3D compositing + 100% all-frame cross-verified QC & auto-repair (Block B)**. **NVIDIA L4 is the minimum** for full renders (pure CPU `--patch-frames` requires 0 GPU).

0. **Three-Layer Composite at Two Resolutions (v4.14–v4.16)**:
   - Every frame is split into a base plate, a virtual frame layer and a matted subject layer. Matting, verification, depth, compositing, 12D QC and auto-repair run on a 720x1280 analysis canvas; the deliverable is rebuilt once at 1080x1920 from a SeedVR2 base plate (Stage 1b), a guided-upsampled matte whose edge band is re-estimated at 1080p by ViTMatte, and a natively drawn 1080p frame.
   - One parametric frame engine (core `A` `M1` `G1` `TP`, optional `F1` `FL` `F2`, special `B2`) with platform safe zones and adaptive tone; break-out depth cues (parallax, light wrap, motion-matched matte, frame recoil) and the `approach` pop trigger.
1. **Modular `pipeline/` Architecture + Quality Profiles (v4.7+)**:
   - Clean separation across `pipeline/config.py`, `overlays.py`, `matting.py`, `qc.py`, `repair.py`, `delivery.py`, `temporal.py`, `upscale.py`, `seedvr2.py`, `edge_refine.py` and `cues.py`, while keeping `scripts/outframe_render.py` backward-compatible as the unified CLI entry.
   - Externalized quality profiles: `profiles/standard.json` (10s, max 3 auto-repair rounds) and `profiles/premium.json` (20s, max 5 rounds, lazy SAM2 enabled).
2. **Stage-Isolated Subprocesses + O(1)-RAM Disk Cache (v4.5+)**:
   - Each heavy stage runs in its own child subprocess (`--run-stage stage1..stage5`), so the OS reclaims **100% of host RAM, GPU VRAM, and CUDA allocator fragmentation** between stages and across episodes without hard-splitting clips into 50-frame chunks.
   - Completed stages (`stage1`..`stage4`) are cached by input fingerprint under `{cache_dir}/{ep}/`. Failed episodes preserve their cache so `--only-failed` resumes immediately without re-running GPU stages.
   - **On-Demand Depth Skipping (v4.7)**: Automatically skips Stage 4 Video-Depth-Anything when `pop_t`, `pop_frame_start`, or `pop_trigger="border_touch"` is configured.
3. **Production vs. Verification Model Separation + RAFT Optical Flow (v4.7)**:
   - **Stage 1b (Base Plate)**: [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) through the pinned [ComfyUI-SeedVR2_VideoUpscaler](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) CLI `f736211` (Apache-2.0), low-frequency anchored to the source; Real-ESRGAN x2plus as the fast engine.
   - **Stage 3 (Production)**: [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) `0079197` streaming lossless PNG mattes (`DiskMatteSource`, O(1) RAM).
   - **Stage 5 (1080p Edge Refinement)**: [ViTMatte](https://huggingface.co/hustvl/vitmatte-base-composition-1k) `bf486d0` (Apache-2.0) re-estimates the matte edge band at delivery resolution on GPU runs.
   - **Stage 3.5 (Independent Verification)**: [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) `1024x1024` FP16 batched cross-check (`--birefnet-verify`, 0 new pip deps) catching persistent missing thin parts & background false positives.
   - **Optical-Flow Temporal Audit**: `torchvision.models.optical_flow.raft_small` in native **FP32** on CUDA GPU (0 new pip deps, avoiding cuDNN `grid_sample` FP16/FP32 mismatch; CPU fallback: OpenCV `DISOpticalFlow`) with on-demand forward-backward occlusion & scene-cut verification.
4. **12-Dimension S/A/B/C/D Veto-First Scorecard & 100% Numbered Review Pack (v4.7)**:
   - Every frame (`#000`–`#N-1`) is scored across 12 interpretable dimensions with non-blocking severity flags (severe defects flag `D / FAIL` for repair priority without blocking final MP4 delivery), 4 explicit coverage metrics, `{ep}-frame-qc.json`, `{ep}-quality-summary.json`, 8×5 numbered review sheets (`{ep}-全帧复核/sheet_*.jpg`), and full-res `[Raw | Alpha | Composited]` suspect triptychs.
5. **Auto-Repair Closed Loop (`--auto-repair`) & Frame-Indexed Manual Patch (`--patch-frames`)**:
   - `--auto-repair` runs a fast in-memory preview audit first (no redundant intermediate MP4 encode), merges contiguous anomaly spans, escalates repairs across rounds (unified `refine_alpha` baseline, dual-neighbor optical-flow non-degradation + anti-BiRefNet self-verification rollback guard, optional lazy `--enable-sam2` with VRAM unloading), logs every attempt to `{ep}-repair-history.jsonl`, and **encodes the final MP4 only once**.
   - Manual `frame_fixes.json` + `--patch-frames` + `--export-review-cache` allows instant CPU-only targeted edits on exact frame indices without re-running Stage 1–4.
6. **Localized `pop_region` + Unified `-16 LUFS` Audio + BT.709 Delivery**:
   - Optional `pop_region` (`all` | `top_only` | `bottom_only`), `-16 LUFS` loudnorm + `-3 dB` hard limiter (`True Peak <= -1.0 dBTP` after AAC), BT.709 final encode with explicit colour tags, strict hard QC and atomic delivery. No sound effects are added at the break-out.

### `outframe_config.json` keys (all optional)

| Key | Meaning |
| --- | --- |
| `tech` | `A` `F1` `F2` `G1` `M1` `FL` `TP` `B2` (default: 25-episode preset) |
| `bar_ratio` | Optional top/bottom letterbox ratio for `A` (default `0.218`) |
| `shadow_dir` | Dual-layer shadow direction for non-`A` overlays: `bottom_right` (default), `bottom_left`, `bottom` |
| `pop_region` | `all` (default), `top_only`, `bottom_only` (localized pop-out region) |
| `source_video` / `source_revision` | Exact source clip file name, or revision such as `"R5"` |
| `expected_duration_sec` / `expected_fps` | Target specs; must match the real clip (default: read from the clip) |
| `z_thresh` | Manual frame depth (skips auto calibration) |
| `pop_trigger` | `approach` (default), `median`, `p90`, `border_touch`, `frame_range` |
| `pop_t` / `pop_end_t` | Manual pop-out start / optional retreat time in seconds (skips Stage 4 depth) |
| `pop_frame_start` / `pop_frame_end` | Exact frame-index pop-out window (skips Stage 4 depth) |
| `pop_allow_retreat` | Allow the subject to go back behind the frame (default `false`) |
| `pop_ramp_sec` | Pop transition length (default `0.12`; `0` = instant) |
| `sr_engine` | Stage 1b super-resolution engine: `seedvr2` (default) or `realesrgan` (fast) |
| `sr_model` | SeedVR2 tier: `auto` (by VRAM, default), `7b_fp16`, `3b_fp16`, `3b_q8` |
| `sr_batch` | SeedVR2 frames per batch (4n+1; default by tier) |
| `sr_strength` | Stage 1b base plate: SR vs bicubic blend `0`..`1` (default `1.0` for SeedVR2, `0.7` for Real-ESRGAN; `0` = plain bicubic, chosen explicitly) |
| `sr_temporal` | Stabilize the super-resolution detail layer across frames, SeedVR2 or Real-ESRGAN (default `true`) |
| `temporal_alpha_flow` / `temporal_alpha_weight` | Object-motion flow smoothing of the soft edge band (default `true` / `0.5`) |
| `focus_pull` | Pop-moment background defocus + dim strength `0`..`1` (default `0.6`; `0` = off) |
| `edge_refine` | 1080p ViTMatte edge refinement: `auto` (GPU runs, default), `on` (requires GPU), `off` |
| `parallax` | Background recede during the pop `0`..`1` (default `0.5`) |
| `light_wrap` | Frame light on the subject edge `0`..`1` (default `0.3`) |
| `motion_matte` / `shutter` | Match the matte to motion blur over the frame (default `true` / `0.5`) |
| `frame_recoil` | Frame push-back at the break-out `0`..`1` (default `0.5`, about 1.2%) |
| `safe_zone` | Platform UI bands to keep the frame edge clear of: `xiaohongshu` (default), `none`, or `{"top": .., "bottom": .., "side": ..}` in REF px |
| `pop_band_px` | REF px of frame kept visible between a UI band and the window edge (default `180`) |
| `frame_tone` | `auto`, `native`, `dark`, `light` — for `A`, `M1`, `F1`. Default: `native` for series episodes (v4.28), `auto` for golden samples |
| `edge_line` | Thin contrasting line on the inner edge of the `A` bars (default `true` for `A`) |
| `loudnorm_enabled` / `target_lufs` | Unified loudness normalization (default `true` / `-16.0`) |
| `composite_linear` | Composite in linear light (default `false`, for A/B comparison) |
| `qc_min_pop_px` / `qc_min_pop_frame_px` / `qc_min_pop_sec` | Real pop-out thresholds (defaults `4000` / `1500` / `0.5`) |
| `cover_t` / `cover_window` | Preferred cover time / window |

### CLI

`--episodes ...`, `--profile standard|premium`, `--birefnet-verify` / `--no-birefnet-verify`, `--optical-flow` / `--no-optical-flow`, `--auto-repair`, `--max-repair-rounds`, `--enable-sam2`, `--export-review-cache`, `--export-review-sheets` / `--no-export-review-sheets` (default: off for formal direct delivery), `--patch-frames`, `--gpu-patch`, `--frame-fixes`, `--preflight-only`, `--only-failed`, `--force`, `--cache-dir`, `--keep-cache`, `--clear-cache`, `--no-stage-isolation`, `--monitor-log`, `--monitor-interval`, `--allow-upstream-matting-fallback`, `--check-streaming-matting`, `--source-video`, `--matting-engine`, `--no-auto-depth`.

## Repository Structure

```text
naked-eye-3d-pipeline/
├── CHANGELOG.md                              # Detailed release notes & root-cause history
├── SKILL.md                                  # Agent skill specification
├── README.md
├── LICENSE
├── requirements.txt                          # Mirrors PINNED_PIP_PKGS (tests enforce it)
├── .github/workflows/cpu-regression.yml      # CPU regression on every push
├── models/
│   └── model_lock.json                       # Model version lock (MatAnyone2, BiRefNet, VDA, SeedVR2 CLI, ViTMatte, ...)
├── profiles/
│   ├── standard.json                         # 10s standard profile (12D weights/thresholds, max 3 repair rounds)
│   └── premium.json                          # 20s premium profile (stricter thresholds, max 5 rounds, lazy SAM2)
├── pipeline/
│   ├── config.py                             # Presets, REF/WORK/DELIVERY canvases, 3-channel specs, profiles & depth policy
│   ├── overlays.py                           # v4.15 parametric frame engine, safe zones, tone, shadows & compositor
│   ├── matting.py                            # Stage 3.5 BiRefNet independent cross-check & lazy SAM2 anomaly relocator
│   ├── qc.py                                 # RAFT/DIS optical flow, 12D S/A/B/C/D veto-first scorecard & review sheets
│   ├── repair.py                             # Span merging, auto-repair planner, rollback guard & repair_history.jsonl
│   ├── temporal.py                           # v4.13 soft-edge flow stabilizer & SR detail stabilization
│   ├── upscale.py                            # v4.14 guided matte upsampling & 16-bit layer I/O for 1080p delivery
│   ├── seedvr2.py                            # v4.16 SeedVR2 base-plate tiers, CLI args, low-frequency anchoring
│   ├── edge_refine.py                        # v4.16 1080p ViTMatte edge-band refinement with temporal stabilization
│   ├── cues.py                               # v4.16 parallax, light wrap, motion-matched matte & frame recoil
│   ├── delivery.py                           # -16 LUFS audio graph, BT.709 final encode, 3:4 cover & atomic promotion
│   ├── rules_3d.py                           # v4.20 every 3D rule value (timecodes, zones, thresholds, prompt terms)
│   ├── frame_check.py                        # v4.20 first-frame preflight + contact sheet
│   ├── prompt_check.py                       # v4.20 Block A prompt checks
│   ├── source_check.py                       # v4.19 raw-clip preflight (+ v4.20 spec and first-frame match)
│   ├── batch_state.py                        # v4.20 episode discovery, approval rules, _batch/status.json
│   ├── batch_render.py                       # v4.20 Modal submit (detached, no double submits), budget, Colab queue, collect
│   ├── batch_report.py                       # v4.20 batch report
│   ├── repro.py                              # v4.20 deterministic mode and stage fingerprints
│   └── modal_app.py                          # Modal Serverless 3rd render channel (L40S first, 3 Volumes, $30/mo cap)
├── drivers/
│   ├── migrate_legacy_names.py               # One-off Plan B -> OutFrame-GG name migration (dry-run by default)
│   ├── modal-run-batch.py                    # Modal batch submit/poll/download driver & spend gate
│   └── scheduler.py                          # Unified scheduler (Modal -> Colab -> Kaggle T4 on approval) & lockfile dedup
├── docs/
│   ├── UPDATE_LOG.md                         # Per-push GitHub update audit trail
│   ├── 批量生产操作手册.md                    # v4.20 operator handbook (Chinese): who does what, messages to Gemini / Muse
│   ├── calibration/2026-12-v420-preflight.md # How the preflight thresholds were calibrated on real frames and clips
│   ├── superpowers/specs/, superpowers/plans/ # Design and implementation plan of v4.20 batch production
│   ├── gpu-channels.md                       # GPU choice per channel, SeedVR2 tier per GPU, costs
│   ├── frame-qc-before-encode.md             # Frame QC before the final encode
│   ├── modal-setup.md                        # Modal Serverless setup, Volume init & batch run guide
│   ├── 2026-12-01-gpu-and-frame-qc.md        # 2026-12-01 GPU & frame-QC decision record
│   ├── v4.10.0-three-channel-requirements.md # v4.10.0 3-channel & 8-overlay requirements spec
│   ├── kaggle-temp-render-channel.md         # Kaggle T4 channel guide (approval-only since v4.16.3)
│   ├── v4.5.0-usage-issues.md                # v4.5.0 run feedback log
│   └── v4.6.0-requirements.md                # v4.6.0 spec & frame-indexed repair design
├── notebooks/
│   └── OutFrame_GG_Colab_Runner.ipynb        # One-click Colab formal batch runner (direct delivery)
├── golden/
│   ├── golden_samples.json                   # v4.17 golden set: files, sha256, what each clip tests, acceptance rules
│   └── README.md                             # How to verify, render, check and freeze the golden baseline
├── scripts/
│   ├── batch.py                              # v4.20 batch CLI (check-frames ... report)
│   ├── source_preflight.py                   # v4.19 raw-clip preflight CLI (single clips)
│   ├── outframe_render.py                    # OutFrame-GG unified CLI (stages 1-5, scheduler hooks, QC & repair)
│   └── golden_bench.py                       # v4.17 golden regression bench (verify / stage / plan / check / freeze)
└── tests/
    ├── test_outframe_v41.py                    # v4.1 API regression (P0-1 .. P1-5)
    ├── test_outframe_v44.py                    # v4.4 audit regression + auto-imports every later suite for CI
    ├── test_outframe_v45.py                    # v4.5 DiskMatteSource, stage isolation, cache & monitor tests
    ├── test_outframe_v46.py                    # v4.6 100% frame audit, --patch-frames & loudnorm
    ├── test_outframe_v47.py                    # v4.7 modules, profiles, BiRefNet cross-check, RAFT/DIS, 12D & auto-repair
    ├── test_outframe_v410.py                   # v4.10 8 overlays, dual-layer shadow, Modal budget gate & 3-channel scheduler
    ├── test_outframe_v411_fixes.py             # v4.11 fixes
    ├── test_outframe_v412_plus.py              # v4.12 GPU policy & 3-layer quality gate
    ├── test_outframe_v413.py                   # v4.13 BT.709 encode, edge & SR stability, focus pull, rename compat
    ├── test_outframe_v414.py                   # v4.14 720p analysis canvas & layered 1080p delivery
    ├── test_outframe_v415.py                   # v4.15 frame engine golden identity, safe zone & tone
    ├── test_outframe_v416.py                   # v4.16 SeedVR2, edge refinement, depth cues & approach trigger
    ├── test_outframe_v4164.py                  # v4.16.4 contact-safe pop (no half-transparent "ghost paw")
    ├── test_outframe_v417.py                   # v4.17 golden manifest, file checks, plan policy, acceptance & baseline
    ├── test_outframe_v418.py / v419.py / v420.py # anchor gate & visible QC / flicker guard & delivery QC / determinism, specks, grey zone
    ├── test_batch_*.py                         # v4.20 batch tools (rules, state, gates, CLI, render dispatch, report, review fixes)
    ├── fixtures/prompts/                       # prompt-check fixtures
    └── data/overlay_golden_v414_720.npz        # Golden frames for the v4.15 identity test
```

## Quick Start: Batch Production (recommended, v4.21)

The 3D series is produced batch by batch with `scripts/batch.py`; the full procedure, roles and rules are in [SKILL.md → Batch Production](SKILL.md#batch-production-v421-Gavin Gu-only-watches-the-finished-videos) and, in Chinese for the operators, in [docs/批量生产操作手册.md](docs/批量生产操作手册.md).

```bash
B="/path/to/裸眼3D大系列-第二批"           # one sub-folder per episode: 3D-XX-首帧.jpg, 3D-XX-视频提示词.md (plain text)
python3 scripts/batch.py import-gemini "$B" reply.md   # Gemini's reply to docs/gemini-裸眼3D生产任务书.md -> folders
python3 scripts/batch.py check-frames  "$B"   # first-frame preflight  -> _batch/首帧预检.jpg
python3 scripts/batch.py check-prompts "$B"   # Block A prompt checks  -> _batch/提示词检查.md
python3 scripts/batch.py approve       "$B" --auto   # PASS/WARN go on; FAIL is listed for Gemini to redo
python3 scripts/batch.py check-clips   "$B"   # raw-clip preflight (Modal T4) -> _batch/原片预检.md
python3 scripts/batch.py render        "$B"   # Modal L40S x4, $30/month cap, overflow queued for Colab L4
python3 scripts/batch.py collect       "$B"
python3 scripts/batch.py report        "$B"   # -> _batch/批次报告.md
```

Since v4.21 nobody reviews first frames by hand: the gates decide, and Gavin Gu watches only the finished videos. Protected (kept) episodes: 3D-01–3D-03. The 猫咪出圈 series assigns frames F1 50% / A 30% / TP 20% by episode number. First-frame preflight runs on CPU; since v4.26 the raw-clip preflight runs the same pinned models (BiRefNet and Depth Anything V2 Small) on a Modal T4, a few minutes per batch instead of about an hour per clip on a small cloud CPU. Every command re-runs safely and resumes from `_batch/status.json`.

## Quick Start (Three-Platform Routing)

> Channel order (owner decision): **Modal first** (L40S → L4), **Colab second** (L4 → A100), **Kaggle T4 only after the owner's approval** — a T4 run switches models (SeedVR2 `3b_fp16` → `3b_q8`), so `drivers/scheduler.py` lists T4-eligible episodes under `awaiting_approval` until it is run with `--approve-kaggle-t4`, and the pipeline refuses the T4 model without `--allow-t4`. GPU details per channel: [`docs/gpu-channels.md`](docs/gpu-channels.md). Deployers can change channels for their own setup.

1. **Modal (Primary, L40S → L4)**: Follow `docs/modal-setup.md` (`modal deploy pipeline/modal_app.py`, then `drivers/modal-run-batch.py`; `$30/mo` hard spend cap, outputs tagged with the GPU, e.g. `-Modal-L40S`, includes BGM). See `docs/gpu-channels.md` for the SeedVR2 tier each GPU gets.
2. **Colab (Secondary, L4 → A100)**: Open `notebooks/OutFrame_GG_Colab_Runner.ipynb`, select **L4 GPU** (A100 only after L4 is unavailable twice; T4 is not used here), keep `EXPORT_REVIEW_SHEETS = False`, run, and disconnect immediately when done.
3. **Kaggle T4 (only after the owner's approval)**: `python3 drivers/scheduler.py ... --kaggle-slots 2 --approve-kaggle-t4`, then follow `docs/kaggle-temp-render-channel.md` and run the pipeline with `--allow-t4` (max 2 concurrent GPU jobs, 30h/wk shared pool, outputs tagged `-Kaggle-T4`, BGM pending).
4. **Unified Planning**: Run `python3 drivers/scheduler.py --episodes ... --base-dir ... --plan-only` to generate a deduplicated, budget-gated dispatch plan.

## Roadmap

- **Out-of-frame retraction limit** (deferred): one v4.19 G01 run pulled the body back inside the frame in 0.25 s instead of ~0.75 s. Next step: render G01 twice with v4.20 and compare the stage fingerprints in `render-manifest.json` to find where the runs diverge, then limit the retraction at that stage.
- Automatic re-render of golden samples that land in the noise margin.

## Supported 3D Framing Techniques (v4.15.0 — one engine, 8 presets)

Tiers: **core** `A` `M1` `G1` `TP` (recommended for routine episodes), **optional** `F1` `FL` `F2`, **special** `B2` (subjects crossing from the side). Geometry below is the native layout; the default Xiaohongshu safe zone moves window and bar edges to clear the player UI.

| Code | Technique | Visual Effect |
| --- | --- | --- |
| `A` | Top/Bottom `#000000` Letterbox (`bar_ratio=0.218`) | Cinema widescreen dual pop-out (configurable bar height, no shadow) |
| `F1` | Centered Inset Rounded Phone Bezel | Inset screen inside dark charcoal outer canvas; the subject breaks out cleanly |
| `F2` | Tightened High-Contrast 4-Corner Viewfinder | 50% dim + subtle blur + bold 9px white L-brackets |
| `G1` | Adaptive Frosted Glass Frame | Dynamic outer Gaussian blur + ~20% dim + 3px translucent glass hairline |
| `M1` | Museum Warm Oat-Gray Matte (`#EAE6DF`) | Gallery paper border + thin inner bevel double-line + strong physical shadow |
| `FL` | Full-Wrap Text-Free 35mm Filmstrip | Left/right sprocket rails + top/bottom 360px frame dividers, zero text |
| `TP` | 6° Tilted Floating Photo Card | Rotated white-bordered photo card over blurred dark backdrop |
| `B2` | Bold 26px Dual White Vertical Bars | Vertical bars at x=25%/75%; auto-defaults `pop_trigger="border_touch"` |
