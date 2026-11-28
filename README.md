# naked-eye-3d-pipeline

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gavin-gu-oss/naked-eye-3d-pipeline/blob/main/notebooks/PlanB_Colab_Runner.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end **Naked-Eye 3D** pet short-video production skill and cinema-grade GPU post-production pipeline (**Plan B v4.1**).

## What Makes Plan B v4.1 Different

Most AI naked-eye 3D videos bake borders into the video generator prompt, causing warped bars, flickering fur, and blurry compression. Plan B v4.1 strictly separates **clean borderless generation (Block A)** from **lossless 4-model GPU 3D compositing (Block B)**:

1. **4 Pinned Official GitHub / CVPR Models**:
   - **Super-Resolution**: [xinntao/Real-ESRGAN](https://github.com/xinntao/real-esrgan) (`RealESRGAN_x2plus` `v0.2.1` FP16) -> crisp `1080x1920`
   - **First-Frame Anchor**: [ZhengPeng7/BiRefNet](https://github.com/zhengpeng7/birefnet) (`1024x1024` FP16) -> automatic mask with zero manual clicks
   - **Temporal Video Matting**: [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) (`0079197`, CVPR 2026 Highlight, auto-fallback to [pq-yang/MatAnyone](https://github.com/pq-yang/MatAnyone) `e5ddc53`) -> zero fur/whisker flicker, with automatic `1088 -> 1080` ImageIO macroblock alignment and frame-count verification before compositing
   - **Consistent Video Depth**: [DepthAnything/Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) (`v1.3.1` Small FP16) -> true progressive 3D pop-out
2. **Auto-Calibrated Depth Plane**: Measures subject depth at start vs. close-up peak (`z_frame = 0.62 * z_start + 0.38 * z_end`) so every new clip pops out smoothly at the exact mid-close transition with zero manual threshold tuning.
3. **Depth-Responsive Dynamic 3D Shadow**: Casts a realistic soft contact shadow onto the virtual frame whose offset and softness scale naturally with depth emergence.
4. **GPU Policy (L4 Primary -> A100 Fallback; T4 Banned)**: Prefer **Colab L4 (24GB VRAM, 53GB RAM)**. **T4 is banned** (12.7GB host RAM OOMs during temporal matting/depth). Switch to **A100** ONLY after verifying L4 is unavailable twice. Staged VRAM offloading frees GPU memory between all 4 AI stages.
5. **Hard Machine QC + Atomic Staging Delivery + Run Manifest**: Enforces hard assertions on `1080x1920`, `yuv420p`, native fps, expected duration (10s & 20s), stereo 48 kHz audio, `ebur128` True Peak (`<= -1.0 dBTP`), and matte frame count. Outputs are written to a staging directory and promoted atomically only after QC passes, accompanied by `{ep}-render-manifest.json`.
6. **Approved Source Discovery & Border-Overlap Cover Scoring**: Resolves `planb_config.json` `source_video` or the highest approved revision (`-R5`, `-R2`, etc.) with a pre-load preflight check, and scores 3:4 cover candidates by true border-overlap pop-out area, foreground sharpness, and ear-intactness across dynamic `cover_t` / full-duration windows.

## Repository Structure

```text
naked-eye-3d-pipeline/
├── SKILL.md                                  # Agent skill specification (v4.1.2)
├── README.md                                 # Project overview & quick start
├── LICENSE                                   # MIT License
├── requirements.txt                          # Pinned Python dependencies
├── notebooks/
│   └── PlanB_Colab_Runner.ipynb              # One-click official Colab Web batch runner
├── scripts/
│   └── plan_b_render_v4.py                   # Staged-VRAM Plan B v4.1.2 renderer + hard QC
└── tests/
    └── test_plan_b_v41.py                    # Offline regression tests for P0-1 .. P1-5
```

## Quick Start (Recommended: Official Colab Web Notebook)

1. Open `notebooks/PlanB_Colab_Runner.ipynb` in Google Colab.
2. Select **Runtime -> Change runtime type -> L4 GPU** (**T4 is banned** due to host RAM OOM; switch to **A100** only after verifying L4 is unavailable twice).
3. Enter the episode IDs you want to batch render (e.g., `3D-07 3D-03 3D-02` for the 3-episode regression) and run all cells.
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
