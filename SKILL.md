---
name: naked-eye-3d-pipeline
description: End-to-end production pipeline for Xiaohongshu Naked-Eye 3D pet short videos (Plan B v4 maximum-quality architecture). Use when planning or revising Naked-Eye 3D episodes, generating borderless 9:16 first-frame images, writing 10-second clean Block A video prompts, running on-demand batch rendering in Google Colab Web Notebook (L4 primary, T4 16GB fallback, auto-calibrated depth pop-out, Real-ESRGAN, BiRefNet, MatAnyone 2 / MatAnyone, Video-Depth-Anything), mixing M16 instrumental BGM, running automated + 11-item visual QC, or designing high-CTR 3:4 Xiaohongshu covers.
---

# naked-eye-3d-pipeline

Production standard for Xiaohongshu Naked-Eye 3D pet short videos using the Plan B v4 maximum-quality architecture: clean borderless 10-second AI video generation paired with on-demand Colab GPU super-resolution, temporal video matting, auto-calibrated depth pop-out compositing, automated QC, and high-CTR 3:4 cover design.

## When to Use

Trigger this skill whenever the user asks to:

- Plan, rewrite, or batch-produce Naked-Eye 3D pet video episodes (first-frame images, prompts, and Xiaohongshu copy).
- Run or extend the Plan B v4 GPU post-production pipeline (`notebooks/PlanB_Colab_Runner.ipynb` and `scripts/plan_b_render_v4.py`).
- Perform automated and 11-item visual QC on raw or composited Naked-Eye 3D video clips.
- Design high-CTR 3:4 finished Xiaohongshu covers emphasizing cuteness, strong visual hooks, and unmistakable 3D pop-out depth.

## Division of Labor

Keep responsibilities strictly separated to avoid duplicate GPU/credit spend:

- **Planner & Creative Lead (Gemini)**: Own episode planning, locked borderless 9:16 first frames, verbatim Block A English prompts, Plan B rendering code, 11-item visual QC, and high-CTR 3:4 finished covers.
- **Generator & Batch Runner (Muse)**: Generate clean raw 10-second clips (`*-初版成片.mp4`, native 24fps, zero borders, zero BGM) strictly using the locked first frame and verbatim Block A prompt. On user command, execute on-demand batch rendering via official Google Colab Web Notebook (`notebooks/PlanB_Colab_Runner.ipynb`), upload finished clips back to Drive, release the GPU runtime immediately, and report `ffprobe` proof and actual credit consumption.
- **Credit Reporting Rule**: Only report Flow or Colab credit consumption and remaining balance on turns that actually generated video or consumed GPU compute units.

## Step 1: Naming, Character Lock, and Borderless 9:16 First Frame

Enforce these visual and naming rules on every episode:

- **Species-Only Public Naming**: Never place internal pet names in titles, copy, filenames, or Drive folder names. Always use breed names only (for example: `三花猫`, `黑白奶牛猫`, `海豹双色布偶猫`, `英短金渐层`, `缅因猫银虎斑`).
- **Youthful Realism Standard**: Generate 4-6 month kitten proportions (6-8 months for Maine Coon), glossy dark pupils covering 75%-85% of the eye with crisp white catchlights, rounded non-scowling eyelids, and zero collars, clothes, human hands, text, or watermarks.
- **Strictly Borderless 9:16 Full-Bleed Frame**: Never bake black bars, white vertical lines, Polaroid frames, phone bezels, or viewfinder brackets into the first frame. All 3D framing is composited losslessly in Block B.
- **Composition Runway**: Place the kitten in the mid-ground (25%-35% frame height) with generous empty headroom above the ears (0% ear cropping) and a clear forward path toward the camera.
- **Inline Visual Review**: Always inspect every generated first frame and display all locked images inline for user review before handing off to video generation.

## Step 2: Block A Clean 10-Second Video Prompt

Write Block A in English as a single unbroken 10.0-second live-action continuous shot with explicit timecodes:

- `0.0-2.8s`: Grounded opening interaction in the mid-ground (tapping a leaf, petal, reed, or stepping across a threshold).
- `2.8-5.6s`: Continuous forward trot or walk straight toward the static low-angle camera with natural weight and zero cuts or zooms.
- `5.6-7.6s`: Arrival in crisp macro foreground close-up with full ear clearance (0% ear cropping).
- `7.6-10.0s`: Self-initiated solo kitten close-up ending action (licking nose tip, high-five paw tap, sniffing lens, gentle yawn, kneading, shaking off dew, or slow affectionate blink) without retreating. Never prompt human hands touching the cat.
- **Audio Lock**: Authentic quiet real-world ambient sound and soft cat footsteps/sniffs/purrs only. Strictly prohibit background music and vocals in Block A.

## Step 3: Block B Plan B v4 GPU Post-Production (Zero-Downgrade)

Run on-demand batches in the official Google Colab Web Notebook (`notebooks/PlanB_Colab_Runner.ipynb`) calling `scripts/plan_b_render_v4.py`. Never silently downgrade to CPU, Lanczos upscaling, `u2net`, `mp4v` intermediate compression, or 30fps frame duplication.

- **GPU Priority and Staged VRAM Offloading**: Prefer Colab **L4 (24GB)**; if L4 has no capacity (503), switch to **T4 (16GB)**. `scripts/plan_b_render_v4.py` loads each AI stage sequentially and calls `gc.collect()` + `torch.cuda.empty_cache()` between stages so peak VRAM stays under 8 GB with 100% identical model weights and zero quality downgrade.
- **4-Model Official GitHub Stack**:
  1. `xinntao/Real-ESRGAN` (`RealESRGAN_x2plus` FP16) for 1080x1920 super-resolution.
  2. `ZhengPeng7/BiRefNet` (1024x1024 FP16) for automatic first-frame cat mask anchoring.
  3. `pq-yang/MatAnyone2` (CVPR 2026 Highlight, with automatic fallback to `pq-yang/MatAnyone`) for temporal-memory video matting with crisp fur and whisker edges.
  4. `DepthAnything/Video-Depth-Anything` (Small FP16) for temporally consistent depth maps with **auto-calibrated virtual frame depth** (`z_frame = 0.62 * z_start + 0.38 * z_end`), plus depth-responsive dynamic 3D contact shadows.
- **3D Techniques Supported Dynamically**: Technique A (top/bottom `#000000` 21.8% letterbox), B (dual white vertical lines), C (photographic dark out-of-focus architectural frame), D (matte off-white Polaroid frame), E (natural optical foreground bokeh), F1 (text-free matte black rounded phone bezel), and F2 (text-free 4-corner white viewfinder brackets).
- **Zero-Hardcode Episode Discovery**: `scripts/plan_b_render_v4.py` auto-discovers any `{ep}-*` folder and resolves technique/parameters from `planb_config.json` or the episode prompt `.md` file, so future episodes require zero code edits.
- **Lossless Encoding, BGM Mix, and Automated Hard QC**: Pipe raw BGR24 frames directly to `ffmpeg` (`libx264 -crf 17 -preset slow`, native 24fps, 0 duplicate frames) while mixing 1 matched instrumental M16 track from `_BGM库/` at `-15 dB` with a `0.5s` fade-out. Automatically run `ffprobe` + `ebur128` True Peak verification (at or below `-1.0 dBTP`), export a 2fps 20-frame QC contact sheet (`3D-XX-质检拼图-2fps.jpg`), and score/export 3 sharpest 3:4 cover candidates (`3D-XX-封面3选1-PlanB.jpg` + best `3D-XX-封面底图-PlanB.jpg`).

## Step 4: 11-Item Visual QC and High-CTR 3:4 Cover

Inspect the automated QC contact sheet, `ffprobe`/`ebur128` logs, and 3 cover candidates before marking any episode ready:

1. Resolution is `1080x1920` and native 24fps with zero duplicate frames.
2. Zero border flicker, ghosting, or frame drift across the 10-second timeline.
3. True progressive depth pop-out (cat starts behind frame and emerges cleanly in front).
4. Zero ear cropping or clipped muzzle at close-up peak.
5. Breed markings match V4.0 lock with zero anatomical glitches.
6. Zero unrequested collars, clothes, human hands, or extra props.
7. Zero stray text, watermarks, or fake UI icons.
8. Smooth natural motion without mid-clip freezing or sudden jumps.
9. Clean audio mix (ambient + M16 BGM at `-15 dB`, True Peak at or below `-1.0 dBTP`, smooth 0.5s tail fade).
10. Species-only naming verified across folder, filenames, title, and copy.
11. High-CTR 3:4 finished cover (`1080x1440`) built from the best peak pop-out candidate with crisp eye catchlights, unmistakable 3D overhang shadow, and 4-8 character hook text that never covers the cat's face or ears.

## Gotchas

- **Avoid Third-Party CLI WebSockets**: Do not rely on `google-colab-cli exec` for long GPU runs (its unofficial WebSocket connection frequently drops with `Connection was lost`). Run on-demand batches in the official Google Colab Web Notebook instead.
- **Release Runtime Immediately**: Always disconnect and delete the Colab runtime as soon as the batch finishes uploading to Drive so zero compute units are wasted.
