# naked-eye-3d-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gavin-gu-oss/naked-eye-3d-pipeline/blob/main/notebooks/PlanB_Colab_Runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **Naked-Eye 3D** pet short-video production skill and cinema-grade GPU post-production pipeline (**Plan B v4.6.0**). See [CHANGELOG.md](CHANGELOG.md) for release notes and [docs/UPDATE_LOG.md](docs/UPDATE_LOG.md) for per-push audit records.

## What Makes Plan B v4.6 Different

Most AI naked-eye 3D videos bake borders into the video generator prompt, causing warped bars, flickering fur, and blurry compression. Plan B strictly separates **clean borderless generation (Block A)** from **lossless 4-model GPU 3D compositing (Block B)**. **NVIDIA L4 is the minimum** for full renders (pure CPU `--patch-frames` requires 0 GPU).

1. **Stage-Isolated Subprocesses + O(1)-RAM Disk Cache (v4.5+)**:
   - Each heavy stage runs in its own child subprocess (`--run-stage stage1..stage5`), so the OS reclaims **100% of host RAM, GPU VRAM, and CUDA allocator fragmentation** between stages and across episodes without hard-splitting clips into 50-frame chunks.
   - Completed stages (`stage1`..`stage4`) are cached by input fingerprint under `{cache_dir}/{ep}/`. Failed episodes preserve their cache so `--only-failed` resumes immediately without re-running GPU stages.
   - **Full Observability**: Colab Cell 3 streams `python -u` logs live via `Popen` (never swallowed by Colab), tees logs to Drive, and records 5-second RAM / VRAM / disk watermarks in `resource_monitor.txt`.
2. **4 Pinned Models (Colab Python 3.13 Ready)**:
   - **Super-Resolution**: [xinntao/Real-ESRGAN](https://github.com/xinntao/real-esrgan) `RealESRGAN_x2plus` `v0.2.1` FP16 (batched `batch=4` with OOM fallback to `1`).
   - **First-Frame Anchor**: [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) `1024x1024` FP16.
   - **Temporal Video Matting**: [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) `0079197` (fallback [MatAnyone](https://github.com/pq-yang/MatAnyone) `e5ddc53`) cloned directly at pinned commits and run as **full-clip continuous streaming alpha-only inference** writing lossless `pha/00000.png..` straight to disk (`DiskMatteSource`, O(1) host RAM).
   - **Consistent Video Depth**: [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) `v1.3.1` Small via its Python API (`max_res=960` -> `540x960`), extracting compact `stage4_depth.json` curves.
3. **Technique Consolidation (A / F1 / F2 Only, v4.6)**:
   - Crisp `1080x1920` black letterbox bars (`A`), anti-aliased rounded phone bezel (`F1`), and 4-corner viewfinder brackets (`F2`). Legacy B / C / D / E removed and all 25 episodes remapped (`A: 13`, `F1: 11`, `F2: 1`).
4. **100% All-Frame Audit & Numbered Review Pack (v4.6)**:
   - Every frame (`#000`–`#239`) is audited programmatically (`{ep}-frame-qc.json`: `alpha_flicker`, `fg_area_jump`, `border_ghosting`, `floating_blob`, `pop_drop`) and exported into 8×5 numbered contact sheets (`{ep}-全帧复核/sheet_*.jpg`) plus full-res `[Raw | Alpha | Composited]` suspect triptychs (`{ep}-全帧复核/suspects/suspect_XXXX.jpg`).
5. **Frame-Indexed Targeted Repair (`frame_fixes.json` + `--patch-frames`, v4.6)**:
   - Repair ONLY listed problem frame indices (`interpolate_alpha`, `tighten_edge`, `fill_holes`, `override_pop`, `re_segment_birefnet`, `replace_alpha`, `replace_frame`) without touching good frames or re-running Stage 1–4.
   - Pass `--export-review-cache` to persist Stage 1–4 cache into `{ep}/_review_cache/` for fast CPU-only `--patch-frames` after Colab disconnect.
6. **Unified Audio Loudness (`-16 LUFS`, v4.6)**:
   - Integrated `-16 LUFS` loudnorm + `-3 dB` hard limiter (auto-level off), stereo 48 kHz, exact video length, True Peak `<= -1.0 dBTP` **after AAC**.
7. **Hard QC & Atomic Delivery**:
   - Verifies real video-stream frame count, `1080x1920`, `yuv420p`, fps, duration, stereo 48 kHz, True Peak `<= -1.0 dBTP`, matte frame count, pop transitions `<= 2`, and real pop-out visibility before atomically promoting deliverables.

### `planb_config.json` keys (all optional)

| Key | Meaning |
| --- | --- |
| `tech` | `A` `F1` `F2` (default: v4.6.0 25-episode preset) |
| `source_video` / `source_revision` | Exact source clip file name, or revision such as `"R5"` |
| `expected_duration_sec` / `expected_fps` | Target specs; must match the real clip (default: read from the clip) |
| `z_thresh` | Manual frame depth (skips auto calibration) |
| `pop_trigger` | `median` (default), `p90`, `border_touch` |
| `pop_t` / `pop_end_t` | Manual pop-out start / optional retreat time in seconds (depth estimation is skipped) |
| `pop_allow_retreat` | Allow the subject to go back behind the frame (default `false`) |
| `pop_ramp_sec` | Pop transition length (default `0.12`; `0` = instant) |
| `sr_strength` | Real-ESRGAN vs bicubic blend `0`..`1` (default `0.7`; `0` = no SR model) |
| `loudnorm_enabled` / `target_lufs` | Unified loudness normalization (default `true` / `-16.0`) |
| `composite_linear` | Composite in linear light (default `false`, for A/B comparison) |
| `qc_min_pop_px` / `qc_min_pop_frame_px` / `qc_min_pop_sec` | Real pop-out thresholds (defaults `4000` / `1500` / `0.5`) |
| `cover_t` / `cover_window` | Preferred cover time / window |

### CLI

`--episodes ...`, `--preflight-only`, `--only-failed`, `--force`, `--export-review-cache`, `--patch-frames`, `--frame-fixes`, `--cache-dir`, `--keep-cache`, `--clear-cache`, `--no-stage-isolation`, `--monitor-log`, `--monitor-interval`, `--allow-upstream-matting-fallback`, `--check-streaming-matting`, `--source-video`, `--matting-engine`, `--no-auto-depth`.

## Repository Structure

```text
naked-eye-3d-pipeline/
├── CHANGELOG.md                              # Detailed release notes & root-cause history
├── SKILL.md                                  # Agent skill specification
├── README.md
├── LICENSE
├── requirements.txt                          # Mirrors PINNED_PIP_PKGS (tests enforce it)
├── .github/workflows/cpu-regression.yml      # CPU regression on every push
├── docs/
│   ├── UPDATE_LOG.md                         # Per-push GitHub update audit trail
│   ├── v4.5.0-usage-issues.md                # v4.5.0 run feedback log
│   └── v4.6.0-requirements.md                # v4.6.0 spec & frame-indexed repair design
├── notebooks/
│   └── PlanB_Colab_Runner.ipynb              # One-click Colab batch runner + frame-indexed patch
├── scripts/
│   └── plan_b_render_v4.py                   # Plan B v4.6.0 renderer, 100% frame audit & --patch-frames
└── tests/
    ├── test_plan_b_v41.py                    # v4.1 API regression (P0-1 .. P1-5)
    ├── test_plan_b_v44.py                    # v4.4 audit regression + end-to-end CPU smoke test
    ├── test_plan_b_v45.py                    # v4.5 DiskMatteSource, stage isolation, cache & monitor tests
    └── test_plan_b_v46.py                    # v4.6 A/F consolidation, 100% frame audit, --patch-frames & loudnorm
```

## Quick Start (Recommended: Official Colab Web Notebook)

1. Open `notebooks/PlanB_Colab_Runner.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> L4 GPU** (**T4 is banned** due to host RAM OOM; switch to **A100** only after verifying L4 is unavailable twice).
3. Enter episode IDs (e.g. `3D-07 3D-13`), keep `EXPORT_REVIEW_CACHE = True`, and run all cells. Cell 4 displays the 100% numbered review sheets (`{ep}-全帧复核/`), suspect frame summary, and 3-in-1 cover candidates.
4. To fix specific frames after review, write `frame_fixes.json` in the episode folder with exact frame indices (e.g. `{"fixes": [{"frames": [142, 143], "action": "tighten_edge"}]}`), tick `PATCH_FRAMES = True`, and re-run — only those frames are patched in seconds without re-running Stage 1–4.
5. Click **Disconnect and delete runtime** as soon as the batch finishes.

## Supported 3D Framing Techniques (v4.6.0)

| Code | Technique | Visual Effect |
| --- | --- | --- |
| `A` | Top/Bottom `#000000` 21.8% Letterbox | Cinema widescreen dual pop-out (ears over top bar, paws over bottom bar) |
| `F1` | Minimalist Text-Free Rounded Phone Bezel | "Live wallpaper" cat stepping out of a clean phone screen |
| `F2` | Minimalist Text-Free 4-Corner Viewfinder | Candid street-camera frame break with subtle outer vignette |
