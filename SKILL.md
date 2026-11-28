---
name: naked-eye-3d-pipeline
description: End-to-end production pipeline for Xiaohongshu Naked-Eye 3D pet short videos (Plan B v4.3.0 maximum-quality architecture). Use when planning or revising Naked-Eye 3D episodes, generating borderless 9:16 first-frame images, writing 10-second or 20-second clean Block A video prompts, running on-demand batch rendering in Google Colab Web Notebook (L4 primary, A100 fallback only after verifying L4 is unavailable twice, T4 banned due to RAM OOM, pinned Real-ESRGAN/BiRefNet/MatAnyone 2/Video-Depth-Anything, 1088-to-1080 matte alignment, atomic hard QC + render-manifest.json, border-overlap cover scoring), mixing M16 instrumental BGM, running automated + 11-item visual QC, or designing high-CTR 3:4 Xiaohongshu covers.
---
# naked-eye-3d-pipeline

Production standard for Xiaohongshu Naked-Eye 3D pet short videos using the Plan B v4.3 maximum-quality architecture: clean borderless AI video generation paired with on-demand Colab GPU super-resolution, temporal video matting, auto-calibrated depth pop-out compositing, hard atomic QC, reproducible manifests, and high-CTR 3:4 cover design.

## When to Use

Trigger this skill whenever the user asks to:

- Plan, rewrite, or batch-produce Naked-Eye 3D pet video episodes (first-frame images, prompts, and Xiaohongshu copy).
- Run or extend the Plan B v4.3 GPU post-production pipeline (`notebooks/PlanB_Colab_Runner.ipynb` and `scripts/plan_b_render_v4.py`).
- Perform automated and 11-item visual QC on raw or composited Naked-Eye 3D video clips.
- Design high-CTR 3:4 finished Xiaohongshu covers emphasizing cuteness, strong visual hooks, and unmistakable 3D pop-out depth.

## Division of Labor

Keep responsibilities strictly separated to avoid duplicate GPU/credit spend:

- **Planner & Creative Lead (Gemini)**: Own episode planning, locked borderless 9:16 first frames, verbatim Block A English prompts, Plan B rendering code, 11-item visual QC, and high-CTR 3:4 finished covers.
- **Generator & Batch Runner (Muse)**: Generate clean raw clips (`*-初版成片.mp4` or revisioned `*-初版成片-R*.mp4`, native 24fps, zero borders, zero BGM) strictly using the locked first frame and verbatim Block A prompt. On user command, execute on-demand batch rendering via official Google Colab Web Notebook (`notebooks/PlanB_Colab_Runner.ipynb`), upload finished clips back to Drive, release the GPU runtime immediately, and report `ffprobe` proof, `render-manifest.json` summary, and actual credit consumption.
- **Credit Reporting Rule**: Only report Flow or Colab credit consumption and remaining balance on turns that actually generated video or consumed GPU compute units.

## Step 1: Naming, Character Lock, and Borderless 9:16 First Frame

Enforce these visual and naming rules on every episode:

- **Species-Only Public Naming**: Never place internal pet names in titles, copy, filenames, or Drive folder names. Always use breed names only (for example: `三花猫`, `黑白奶牛猫`, `海豹双色布偶猫`, `英短金渐层`, `缅因猫银虎斑`).
- **Youthful Realism Standard**: Generate 4-6 month kitten proportions (6-8 months for Maine Coon), glossy dark pupils covering 75%-85% of the eye with crisp white catchlights, rounded non-scowling eyelids, and zero collars, clothes, human hands, text, or watermarks.
- **Strictly Borderless 9:16 Full-Bleed Frame**: Never bake black bars, white vertical lines, Polaroid frames, phone bezels, or viewfinder brackets into the first frame. All 3D framing is composited losslessly in Block B.
- **Composition Runway**: Place the kitten in the mid-ground (25%-35% frame height) with generous empty headroom above the ears (0% ear cropping) and a clear forward path toward the camera.
- **Inline Visual Review**: Always inspect every generated first frame and display all locked images inline for user review before handing off to video generation.

## Step 2: Block A Clean Video Prompt (10s Standard / 20s Extend)

Write Block A in English as a single unbroken live-action continuous shot with explicit timecodes:

- `0.0-2.8s`: Grounded opening interaction in the mid-ground (tapping a leaf, petal, reed, or stepping across a threshold).
- `2.8-5.6s`: Continuous forward trot or walk straight toward the static low-angle camera with natural weight and zero cuts or zooms.
- `5.6-7.6s`: Arrival in crisp macro foreground close-up with full ear clearance (0% ear cropping).
- `7.6-10.0s`: Self-initiated solo kitten close-up ending action (licking nose tip, high-five paw tap, sniffing lens, gentle yawn, kneading, shaking off dew, or slow affectionate blink) without retreating. Never prompt human hands touching the cat.
- **Audio Lock**: Authentic quiet real-world ambient sound and soft cat footsteps/sniffs/purrs only. Strictly prohibit background music and vocals in Block A.

## Step 3: Block B Plan B v4.3 GPU Post-Production (Zero-Downgrade)

Run on-demand batches in the official Google Colab Web Notebook (`notebooks/PlanB_Colab_Runner.ipynb`) calling `scripts/plan_b_render_v4.py`. Never silently downgrade to CPU, Lanczos upscaling, `u2net`, `mp4v` intermediate compression, or 30fps frame duplication.

- **GPU Priority Policy (Updated 2026-11-29)**: Prefer Colab **L4 (24GB VRAM, 53GB RAM)**. **Colab T4 is strictly banned** (12.7GB host RAM OOMs during temporal matting / depth). Fallback to **A100** is allowed **ONLY after verifying L4 is unavailable twice**. `scripts/plan_b_render_v4.py` enforces a hard guard rejecting T4 / <22 GB VRAM / <20 GB host RAM and still frees VRAM between stages (`gc.collect()` + `torch.cuda.empty_cache()`).
- **4-Model Pinned Official GitHub Stack**:
  1. `xinntao/Real-ESRGAN` (`RealESRGAN_x2plus` `v0.2.1` FP16) for `1080x1920` super-resolution. Skipped for native 1080p sources; otherwise blended with bicubic (`sr_strength`, default `0.7`) to stop per-frame fur shimmer.
  2. `ZhengPeng7/BiRefNet` (`1024x1024` FP16) for automatic first-frame cat mask anchoring.
  3. `pq-yang/MatAnyone2` (`0079197`, CVPR 2026 Highlight, automatic fallback to `pq-yang/MatAnyone` `e5ddc53`) for temporal-memory video matting. The matte is read as a **lossless PNG sequence** (`save_image=True`) instead of MatAnyone's lossy `quality=7` `_pha.mp4` (kept only as a fallback). Before compositing, foreground colours are decontaminated (blur-fusion estimator), soft fur/whiskers are preserved, small paw/tail components are kept with temporal hysteresis, and static matte pixels are stabilised.
  4. `DepthAnything/Video-Depth-Anything` (`v1.3.1` Small) for a whole-subject depth curve with **auto-calibrated virtual frame depth** (`z_frame = 0.58 * z_start + 0.42 * z_end`) driving a **pop-out hysteresis state machine** (pop at `z_frame + 0.02`, retreat only after 1 s below `z_frame - 0.05`, 0.5 s minimum dwell, eased 0.33 s ramp). For a deterministic pop moment set `pop_t` (seconds, optionally `pop_end_t`) in `planb_config.json`. Depth-responsive contact shadows are cast on the virtual frame only.
- **3D Techniques Supported Dynamically**: Technique A (top/bottom `#000000` 21.8% letterbox), B (dual white vertical lines), C (photographic dark out-of-focus architectural/cardboard frame), D (matte off-white Polaroid frame), E (natural optical foreground bokeh), F1 (text-free matte black rounded phone bezel), and F2 (text-free 4-corner white viewfinder brackets).
- **Approved Source Discovery & Preflight**: Auto-discovers `{ep}-*`, prioritizes `planb_config.json` `source_video` (then highest revision `{ep}-初版成片-R*.mp4`, then `{ep}-初版成片.mp4`), and prints all selected raw clips and specs before loading any GPU model.
- **Hard Atomic QC, Dynamic Cover Scoring & Manifest**: Pipe raw BGR24 frames to `ffmpeg` (`libx264 -crf 17 -preset slow`, native 24fps) into a staging directory while mixing 1 M16 track from `_BGM库/` at `-15 dB` (`0.5s` fade-out, `-1.2 dB` limiter). Enforce hard assertions on resolution (`1080x1920`), `yuv420p`, fps, expected duration (10s & 20s), stereo 48 kHz audio, `ebur128` True Peak (`<= -1.0 dBTP`), matte frame count, and pop-state transitions (`<= 2`, i.e. no pop-out flicker); edge-matte jitter is recorded in the manifest. Only promote staged outputs atomically after QC passes, write `{ep}-render-manifest.json`, export a 20-frame QC grid covering full duration, and score 3:4 cover candidates by **true border-overlap pop-out ratio**, foreground sharpness, and ear-intactness across dynamic `cover_t` / full-duration windows.

## Step 4: 11-Item Visual QC and High-CTR 3:4 Cover

Inspect `{ep}-render-manifest.json`, the automated QC contact sheet, and 3 cover candidates before marking any episode ready:

1. Resolution is `1080x1920` and native 24fps with zero duplicate frames.
2. Zero border flicker, ghosting, or frame drift across the full timeline.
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
- **2-Episode Regression First**: Before scaling to a full 25-episode batch, run `3D-07` (10s Tech A) and `3D-03` R5 (10s Tech B) end-to-end and verify on a real phone (pop-out moment and fur edges over the bars/lines).
