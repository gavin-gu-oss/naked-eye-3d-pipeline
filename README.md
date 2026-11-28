# naked-eye-3d-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gavin-gu-oss/naked-eye-3d-pipeline/blob/main/notebooks/PlanB_Colab_Runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **Naked-Eye 3D** pet short-video production skill and cinema-grade GPU post-production pipeline (**Plan B v4.3**).

## What Makes Plan B v4.3 Different

Most AI naked-eye 3D videos bake borders into the video generator prompt, causing warped bars, flickering fur, and blurry compression. Plan B strictly separates **clean borderless generation (Block A)** from **lossless 4-model GPU 3D compositing (Block B)**:

1. **4 Pinned Official GitHub / CVPR Models**:
   - **Super-Resolution**: [xinntao/Real-ESRGAN](https://github.com/xinntao/real-esrgan) (`RealESRGAN_x2plus` `v0.2.1` FP16) -> `1080x1920`. Skipped for native 1080p sources; otherwise blended with bicubic (`sr_strength`, default `0.7`) so per-frame hallucinated fur texture does not shimmer.
   - **First-Frame Anchor**: [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) (`1024x1024` FP16) -> automatic mask with zero manual clicks
   - **Temporal Video Matting**: [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) (`0079197`, auto-fallback to [pq-yang/MatAnyone](https://github.com/pq-yang/MatAnyone) `e5ddc53`) -> read as a **lossless PNG sequence** (`save_image=True`) instead of MatAnyone's lossy `quality=7` MP4 (kept only as a fallback)
   - **Consistent Video Depth**: [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) (`v1.3.1` Small) -> whole-subject depth curve
2. **Clean Pop-Out Edges**: foreground colour decontamination (Forte & Pitié blur-fusion) before compositing onto bars / frames, gentle matte refinement that keeps whiskers and soft fur, temporal keep of small components (paws, tail tips) and static-pixel matte stabilisation.
3. **Flicker-Free Pop-Out Timing**: the auto-calibrated frame depth (`z_frame = 0.58 * z_start + 0.42 * z_end`) drives a hysteresis state machine (separate pop / retreat thresholds, 0.5 s minimum dwell, 1 s retreat hold, eased 0.33 s ramp). Or set `pop_t` (seconds) in `planb_config.json` for a deterministic pop moment.
4. **Depth-Responsive 3D Contact Shadow** cast onto the virtual frame only.
5. **GPU Policy (L4 Primary -> A100 Fallback; T4 Banned)**: the renderer hard-aborts on T4 / < 22 GB VRAM / < 20 GB host RAM. Switch to **A100** ONLY after verifying L4 is unavailable twice.
6. **Hard Machine QC + Atomic Staging Delivery + Run Manifest**: `1080x1920`, `yuv420p`, native fps, expected duration (10 s & 20 s), stereo 48 kHz audio, `ebur128` True Peak (`<= -1.0 dBTP`), matte frame count, and **pop-state transitions (`<= 2`)**; edge-matte jitter is recorded in the manifest.
7. **Approved Source Discovery & Border-Overlap Cover Scoring**: `planb_config.json` `source_video` or the highest approved revision (`-R5`, `-R2`, ...), `--preflight-only` check, 3:4 cover candidates scored by true border-overlap and sharpness.

### `planb_config.json` keys (all optional)

| Key | Meaning |
| --- | --- |
| `tech` | `A` `B` `C` `D` `E` `F1` `F2` |
| `source_video` | Exact source clip file name |
| `z_thresh` | Manual frame depth (skips auto calibration) |
| `pop_t` / `pop_end_t` | Deterministic pop-out start / optional retreat time in seconds |
| `pop_ramp_sec` | Pop transition length (default `0.33`) |
| `sr_strength` | Real-ESRGAN vs bicubic blend, `0`..`1` (default `0.7`) |
| `cover_t` | Preferred cover time in seconds |

## Repository Structure

```text
naked-eye-3d-pipeline/
├── SKILL.md                                  # Agent skill specification (v4.3.0)
├── README.md                                 # Project overview & quick start
├── LICENSE                                   # MIT License
├── requirements.txt                          # Pinned Python dependencies
├── notebooks/
│   └── PlanB_Colab_Runner.ipynb              # One-click official Colab Web batch runner
├── scripts/
│   └── plan_b_render_v4.py                   # Staged-VRAM Plan B v4.3.0 renderer + hard QC
└── tests/
    ├── test_plan_b_v41.py                    # Offline regression tests for P0-1 .. P1-5
    └── test_plan_b_v43.py                    # Offline (no-GPU) regression tests for the v4.3 quality fixes
```

## Quick Start (Recommended: Official Colab Web Notebook)

1. Open `notebooks/PlanB_Colab_Runner.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> L4 GPU** (**T4 is banned** due to host RAM OOM; switch to **A100** only after verifying L4 is unavailable twice).
3. Enter the episode IDs you want to batch render (e.g., `3D-07 3D-03` for the 2-episode regression) and run all cells.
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
