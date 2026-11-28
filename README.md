# naked-eye-3d-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gavin-gu-oss/naked-eye-3d-pipeline/blob/main/notebooks/PlanB_Colab_Runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **Naked-Eye 3D** pet short-video production skill and cinema-grade GPU post-production pipeline (**Plan B v4.4**).

## What Makes Plan B v4.4 Different

Most AI naked-eye 3D videos bake borders into the video generator prompt, causing warped bars, flickering fur, and blurry compression. Plan B strictly separates **clean borderless generation (Block A)** from **lossless 4-model GPU 3D compositing (Block B)**. **NVIDIA L4 is the minimum** for production and acceptance.

1. **4 Pinned Models**:
   - **Super-Resolution**: [xinntao/Real-ESRGAN](https://github.com/xinntao/real-esrgan) `RealESRGAN_x2plus` `v0.2.1` — exact `1080x1920` sources are reused without re-encoding, `sr_strength: 0` never loads the model, otherwise SR is blended with bicubic and downscaled with anti-aliasing.
   - **First-Frame Anchor**: [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) `1024x1024` FP16.
   - **Temporal Video Matting**: [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) `0079197` (fallback [MatAnyone](https://github.com/pq-yang/MatAnyone) `e5ddc53`) run as **streaming, alpha-only** inference with the same warm-up and temporal memory as upstream `process_video` (no full-clip float32 tensor, no unused foreground files). The matte is validated frame by frame and cached once; the lossy MP4 is only a loud, recorded last resort.
   - **Consistent Video Depth**: [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) `v1.3.1` Small via its Python API (depth only, no visualisation videos); skipped entirely when `pop_t` is set.
2. **Preflight from the real clip**: duration, fps, frame count, size, audio and decodability are read from the source before any GPU work. Production notes are for humans; target specs and the source revision come from `planb_config.json`, and conflicts abort at preflight.
3. **Frames are one RGBA layer**: the same colour + opacity is used to draw the frame and to composite the popped subject — A/B edges stay sharp, the D stroke and F2 brackets survive, C's soft edge is applied once, F1 keeps anti-aliased corners. The contact shadow is continuous and falls on the frame only.
4. **Clean pop-out edges**: foreground colour decontamination, gentle matte refinement (whiskers kept, small holes filled, small paw/tail parts kept briefly but never forever), colour-aware static-pixel stabilisation, optional linear-light compositing.
5. **Pop-out timing**: hysteresis state machine; stays in front by default (single-approach shots), `pop_allow_retreat` for story retreats; triggers `median`, `p90` (head/paws first), `border_touch` or manual `pop_t`. Every trigger's start time is written to the manifest so the most natural one can be picked on real footage.
6. **Audio**: graph chosen by what exists (source audio / BGM / neither), short BGM looped and faded, audio padded/trimmed to the exact video length (no `-shortest`), limiter at `-3 dB` with auto-level off, stereo 48 kHz.
7. **Hard QC on the staged file**: real video-stream frame count, `1080x1920`, `yuv420p`, fps, duration, stereo 48 kHz, True Peak `<= -1.0 dBTP` **after AAC**, matte frame count, pop transitions `<= 2`, and a **real pop-out** (peak area + continuous visible time over the frame). Tech E uses the natural-occlusion rule.
8. **Delivery & batch**: an episode's video, covers, QC grid and manifest are promoted only as a complete set; a failing episode does not stop the batch; `--only-failed` reruns failures; an unchanged passed render (same source, config, BGM, models, code) is reused unless `--force`.
9. **3:4 cover**: the crop is chosen per candidate frame and scored on what stays visible after cropping (visible pop-out, eye-area sharpness, ears not cut by the crop).

### `planb_config.json` keys (all optional)

| Key | Meaning |
| --- | --- |
| `tech` | `A` `B` `C` `D` `E` `F1` `F2` (default: built-in preset) |
| `source_video` / `source_revision` | Exact source clip file name, or revision such as `"R5"` |
| `expected_duration_sec` / `expected_fps` | Target specs; must match the real clip (default: read from the clip) |
| `z_thresh` | Manual frame depth (skips auto calibration) |
| `pop_trigger` | `median` (default), `p90`, `border_touch` |
| `pop_t` / `pop_end_t` | Manual pop-out start / optional retreat time in seconds (depth estimation is skipped) |
| `pop_allow_retreat` | Allow the subject to go back behind the frame (default `false`) |
| `pop_ramp_sec` | Pop transition length (default `0.12`; `0` = instant) |
| `sr_strength` | Real-ESRGAN vs bicubic blend `0`..`1` (default `0.7`; `0` = no SR model) |
| `composite_linear` | Composite in linear light (default `false`, for A/B comparison) |
| `qc_min_pop_px` / `qc_min_pop_frame_px` / `qc_min_pop_sec` | Real pop-out thresholds (defaults `4000` / `1500` / `0.5`) |
| `cover_t` / `cover_window` | Preferred cover time / window |

### CLI

`--episodes ...`, `--preflight-only`, `--only-failed`, `--force`, `--check-streaming-matting` (L4 acceptance: streaming vs upstream MatAnyone on the first 36 frames), `--source-video`, `--matting-engine`, `--no-auto-depth`.

## Repository Structure

```text
naked-eye-3d-pipeline/
├── SKILL.md                                  # Agent skill specification (v4.4.0)
├── README.md
├── LICENSE
├── requirements.txt                          # Mirrors PINNED_PIP_PKGS (tests enforce it)
├── .github/workflows/cpu-regression.yml      # CPU regression on every push
├── notebooks/
│   └── PlanB_Colab_Runner.ipynb              # One-click Colab batch runner (L4 check before Drive mount)
├── scripts/
│   └── plan_b_render_v4.py                   # Plan B v4.4.0 renderer + hard QC
└── tests/
    ├── test_plan_b_v41.py                    # v4.1 API regression (P0-1 .. P1-5)
    └── test_plan_b_v44.py                    # v4.4 audit regression + end-to-end CPU smoke test
```

## Quick Start (Recommended: Official Colab Web Notebook)

1. Open `notebooks/PlanB_Colab_Runner.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> L4 GPU** (**T4 is banned** due to host RAM OOM; switch to **A100** only after verifying L4 is unavailable twice).
3. Enter the episode IDs you want to batch render (e.g., `3D-07 3D-03` for the regression) and run all cells. Tick `PREFLIGHT_ONLY` first to check the source clips without spending GPU time, and `ONLY_FAILED` to rerun failures.
4. When finished, verify the inline QC contact sheet, `3-in-1` cover candidates, and `render-manifest.json`, then click **Disconnect and delete runtime** so zero compute units are wasted.

## Supported 3D Framing Techniques

| Code | Technique | Visual Effect |
| --- | --- | --- |
| `A` | Top/Bottom `#000000` 21.8% Letterbox | Cinema widescreen dual pop-out (ears over top bar, paws over bottom bar) |
| `B` | Split-Depth Dual White Vertical Lines | High-contrast depth slicing as the cat crosses the white lines |
| `C` | Photographic Out-of-Focus Dark Frame | Realistic blurred architectural window / cardboard / moon-gate frame |
| `D` | Matte Off-White Polaroid Frame | Tactile paper frame with dynamic contact shadow |
| `E` | Natural Optical Foreground Bokeh | Pure real-camera foreground foliage occlusion pass-through |
| `F1` | Minimalist Text-Free Rounded Phone Bezel | "Live wallpaper" cat stepping out of a clean phone screen |
| `F2` | Minimalist Text-Free 4-Corner Viewfinder | Candid street-camera frame break with subtle outer vignette |
