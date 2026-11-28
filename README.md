# naked-eye-3d-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gavin-gu-oss/naked-eye-3d-pipeline/blob/main/notebooks/PlanB_Colab_Runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **Naked-Eye 3D** pet short-video production skill and cinema-grade GPU post-production pipeline (**Plan B v4.5**). See [CHANGELOG.md](CHANGELOG.md) for full release notes and root-cause history.

## What Makes Plan B v4.5 Different

Most AI naked-eye 3D videos bake borders into the video generator prompt, causing warped bars, flickering fur, and blurry compression. Plan B strictly separates **clean borderless generation (Block A)** from **lossless 4-model GPU 3D compositing (Block B)**. **NVIDIA L4 is the minimum** for production and acceptance.

1. **Stage-Isolated Subprocesses + O(1)-RAM Disk Cache (v4.5)**:
   - Each heavy stage runs in its own child subprocess (`--run-stage stage1..stage5`), so the OS reclaims **100% of host RAM, GPU VRAM, and CUDA allocator fragmentation** between stages and across episodes without hard-splitting clips into 50-frame chunks (zero temporal seam flicker, zero depth-scale jumps).
   - Completed stages (`stage1`..`stage4`) are cached by input fingerprint under `{cache_dir}/{ep}/`. Failed episodes preserve their cache so `--only-failed` resumes immediately without re-running GPU stages; passed episodes clean up automatically unless `--keep-cache` is set.
   - **Full Observability**: Colab Cell 3 streams `python -u` logs live via `Popen` (never swallowed by Jupyter/Colab), tees logs to Drive, and runs a 5-second `ResourceMonitor` (`resource_monitor.txt`) recording RAM, GPU VRAM/util, and disk headroom.
2. **4 Pinned Models (Colab Python 3.13 Ready)**:
   - **Super-Resolution**: [xinntao/Real-ESRGAN](https://github.com/xinntao/real-esrgan) `RealESRGAN_x2plus` `v0.2.1` FP16 (batched `batch=4` with OOM fallback to `1`) — exact `1080x1920` sources are reused without re-encoding, `sr_strength: 0` never loads the model, otherwise SR is blended with bicubic and downscaled with anti-aliasing.
   - **First-Frame Anchor**: [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) `1024x1024` FP16.
   - **Temporal Video Matting**: [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) `0079197` (fallback [MatAnyone](https://github.com/pq-yang/MatAnyone) `e5ddc53`) cloned directly at pinned commits (bypassing Python 3.13 `hatchling` build issues) and run as **full-clip continuous streaming alpha-only inference** writing lossless `pha/00000.png..` straight to disk (`DiskMatteSource`, O(1) host RAM). Silent fallback to memory-heavy upstream `process_video` is disabled by default.
   - **Consistent Video Depth**: [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) `v1.3.1` Small via its Python API (`max_res=960` -> `540x960` for 9:16 portrait), extracting compact `stage4_depth.json` curves and discarding raw depth arrays immediately; skipped entirely when `pop_t` is set.
3. **Preflight from the real clip**: duration, fps, frame count, size, audio and decodability are read from the source before any GPU work. Production notes are for humans; target specs and the source revision come from `planb_config.json`, and conflicts abort at preflight.
4. **Frames are one RGBA layer**: the same colour + opacity is used to draw the frame at crisp `1080x1920` and to composite the popped subject — A/B edges stay sharp, the D stroke and F2 brackets survive, C's soft edge is applied once, F1 keeps anti-aliased corners. The contact shadow is continuous and falls on the frame only.
5. **Clean pop-out edges**: foreground colour decontamination, gentle matte refinement (whiskers kept, small holes filled, small paw/tail parts kept briefly but never forever), colour-aware static-pixel stabilisation, optional linear-light compositing.
6. **Pop-out timing**: hysteresis state machine; stays in front by default (single-approach shots), `pop_allow_retreat` for story retreats; triggers `median`, `p90` (head/paws first), `border_touch` or manual `pop_t`. Every trigger's start time is written to the manifest so the most natural one can be picked on real footage.
7. **Audio**: graph chosen by what exists (source audio / BGM / neither), short BGM looped and faded, audio padded/trimmed to the exact video length (no `-shortest`), limiter at `-3 dB` with auto-level off, stereo 48 kHz.
8. **Hard QC on the staged file**: real video-stream frame count, `1080x1920`, `yuv420p`, fps, duration, stereo 48 kHz, True Peak `<= -1.0 dBTP` **after AAC**, matte frame count, pop transitions `<= 2`, and a **real pop-out** (peak area + continuous visible time over the frame). Tech E uses the natural-occlusion rule.
9. **Delivery & batch**: an episode's video, covers, QC grid and manifest are promoted only as a complete set; a failing episode does not stop the batch; `--only-failed` reruns failures; an unchanged passed render (same source, config, BGM, models, code) is reused unless `--force`.
10. **3:4 cover**: the crop is chosen per candidate frame and scored on what stays visible after cropping (visible pop-out, eye-area sharpness, ears not cut by the crop).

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

`--episodes ...`, `--preflight-only`, `--only-failed`, `--force`, `--cache-dir`, `--keep-cache`, `--clear-cache`, `--no-stage-isolation`, `--monitor-log`, `--monitor-interval`, `--allow-upstream-matting-fallback`, `--check-streaming-matting`, `--source-video`, `--matting-engine`, `--no-auto-depth`.

## Repository Structure

```text
naked-eye-3d-pipeline/
├── CHANGELOG.md                              # Detailed release notes & root-cause history
├── SKILL.md                                  # Agent skill specification (v4.5.0)
├── README.md
├── LICENSE
├── requirements.txt                          # Mirrors PINNED_PIP_PKGS (tests enforce it)
├── .github/workflows/cpu-regression.yml      # CPU regression on every push
├── notebooks/
│   └── PlanB_Colab_Runner.ipynb              # One-click Colab batch runner (live logs + resource probe)
├── scripts/
│   └── plan_b_render_v4.py                   # Plan B v4.5.0 stage-isolated renderer + hard QC
└── tests/
    ├── test_plan_b_v41.py                    # v4.1 API regression (P0-1 .. P1-5)
    ├── test_plan_b_v44.py                    # v4.4 audit regression + end-to-end CPU smoke test
    └── test_plan_b_v45.py                    # v4.5 DiskMatteSource, stage isolation, cache & monitor tests
```

## Quick Start (Recommended: Official Colab Web Notebook)

1. Open `notebooks/PlanB_Colab_Runner.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> L4 GPU** (**T4 is banned** due to host RAM OOM; switch to **A100** only after verifying L4 is unavailable twice).
3. Enter the episode IDs you want to batch render (e.g., `3D-03 3D-06` or `3D-07 3D-03`) and run all cells. Cell 3 streams live logs directly into the notebook and archives both the run log and `resource_monitor.txt` to Drive. Tick `PREFLIGHT_ONLY` first to check source clips without spending GPU time, and `ONLY_FAILED` to resume failures from cached stages.
4. When finished, verify the inline QC contact sheet, `3-in-1` cover candidates, `render-manifest.json`, and resource watermarks, then click **Disconnect and delete runtime** so zero compute units are wasted.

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
