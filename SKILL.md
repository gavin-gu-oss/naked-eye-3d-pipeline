---
name: naked-eye-3d-pipeline
description: End-to-end production pipeline for Xiaohongshu Naked-Eye 3D pet short videos (Plan B v4.4.0 maximum-quality architecture). Use when planning or revising Naked-Eye 3D episodes, generating borderless 9:16 first-frame images, writing 10-second or 20-second clean Block A video prompts, running on-demand batch rendering in Google Colab Web Notebook (L4 primary, A100 fallback only after verifying L4 is unavailable twice, T4 banned due to RAM OOM, pinned Real-ESRGAN/BiRefNet/MatAnyone 2/Video-Depth-Anything, 1088-to-1080 matte alignment, atomic hard QC + render-manifest.json, border-overlap cover scoring), mixing M16 instrumental BGM, running automated + 11-item visual QC, or designing high-CTR 3:4 Xiaohongshu covers.
---
# naked-eye-3d-pipeline

Production standard for Xiaohongshu Naked-Eye 3D pet short videos using the Plan B v4.4 maximum-quality architecture: clean borderless AI video generation paired with on-demand Colab GPU super-resolution, temporal video matting, auto-calibrated depth pop-out compositing, hard atomic QC, reproducible manifests, and high-CTR 3:4 cover design.

## When to Use

Trigger this skill whenever the user asks to:

- Plan, rewrite, or batch-produce Naked-Eye 3D pet video episodes (first-frame images, prompts, and Xiaohongshu copy).
- Run or extend the Plan B v4.4 GPU post-production pipeline (`notebooks/PlanB_Colab_Runner.ipynb` and `scripts/plan_b_render_v4.py`).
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

## Step 3: Block B Plan B v4.4 GPU Post-Production (Zero-Downgrade)

Run on-demand batches in the official Google Colab Web Notebook (`notebooks/PlanB_Colab_Runner.ipynb`) calling `scripts/plan_b_render_v4.py`. Never silently downgrade to CPU, Lanczos upscaling, `u2net`, `mp4v` intermediate compression, or 30fps frame duplication.

- **GPU Priority Policy (Updated 2026-11-29)**: Prefer Colab **L4 (24GB VRAM, 53GB RAM)**. **Colab T4 is strictly banned** (12.7GB host RAM OOMs during temporal matting / depth). Fallback to **A100** is allowed **ONLY after verifying L4 is unavailable twice**. `scripts/plan_b_render_v4.py` enforces a hard guard rejecting T4 / <22 GB VRAM / <20 GB host RAM and still frees VRAM between stages (`gc.collect()` + `torch.cuda.empty_cache()`).
- **4-Model Pinned Official GitHub Stack**:
  1. `xinntao/Real-ESRGAN` (`RealESRGAN_x2plus` `v0.2.1` FP16). Exact `1080x1920` sources are reused without re-encoding; `sr_strength: 0` never loads the model; otherwise SR is blended with bicubic (`sr_strength`, default `0.7`) and downscaled with anti-aliasing.
  2. `ZhengPeng7/BiRefNet` (`1024x1024` FP16) for automatic first-frame cat mask anchoring.
  3. `pq-yang/MatAnyone2` (`0079197`, automatic fallback to `pq-yang/MatAnyone` `e5ddc53`) run as **streaming, alpha-only** inference with the same warm-up and temporal memory as upstream `process_video`; import is tested right after install and every failure keeps its traceback in the manifest. The matte actually used is validated frame by frame (contiguous numbering, decodable, size) and cached once; the lossy MP4 is only a loud, recorded last resort. `--check-streaming-matting` compares streaming vs upstream on L4. Before compositing: foreground colour decontamination, gentle refinement (whiskers kept, small holes filled, small paw/tail parts kept briefly but never forever), colour-aware static-pixel stabilisation.
  4. `DepthAnything/Video-Depth-Anything` (`v1.3.1` Small, Python API, depth only) for the subject depth curve (median and 90th percentile) with auto-calibrated frame depth (`z_frame = 0.58 * z_start + 0.42 * z_end`) driving a hysteresis state machine. Default: stays in front after popping (`pop_allow_retreat` for story retreats), 0.12 s fade. Triggers `median` / `p90` / `border_touch` / manual `pop_t` (depth skipped); all candidate start times are in the manifest so the most natural one is chosen on real footage.
- **3D Techniques Supported Dynamically**: Technique A (top/bottom `#000000` 21.8% letterbox), B (dual white vertical lines), C (photographic dark out-of-focus architectural/cardboard frame), D (matte off-white Polaroid frame), E (natural optical foreground bokeh), F1 (text-free matte black rounded phone bezel), and F2 (text-free 4-corner white viewfinder brackets).
- **Real-Clip Preflight**: before any GPU work, every source is probed (frame count, fps, duration, size, audio, rotation) and decoded at its first and last frame. Production notes are for humans only; target specs (`expected_duration_sec`, `expected_fps`) and the source revision (`source_video` / `source_revision`) live in `planb_config.json`, otherwise the real clip and the highest `-R*` revision are used. Config-vs-source conflicts abort at preflight.
- **Frames as one RGBA layer**: the same colour + opacity draws the frame and composites the popped subject (A/B sharp edges, D stroke, F2 brackets, C soft edge applied once, F1 anti-aliased corners); the continuous contact shadow falls on the frame only.
- **Audio**: graph chosen by what exists (source audio / BGM from `_BGM库/` at `-15 dB` / neither); short BGM looped with 0.5 s fade-out; audio padded/trimmed to the exact video length (no `-shortest`); `alimiter` at `-3 dB` with auto-level **off** (its default re-normalises to 0 dBFS); stereo 48 kHz AAC.
- **Hard Atomic QC, Cover & Manifest**: encode with `libx264 -crf 17 -preset slow` into staging, then assert real video-stream frame count, `1080x1920`, `yuv420p`, fps, duration, stereo 48 kHz, True Peak `<= -1.0 dBTP` measured after AAC, matte frame count, pop transitions `<= 2`, and a real pop-out over the frame (peak area and continuous visible time; Tech E uses the natural-occlusion rule). The video, 3:4 covers (crop chosen per candidate, scored on visible pop-out, eye sharpness and ears not cut by the crop), QC grid (`{ep}-质检拼图-{fps}fps.jpg`, 20 tiles) and `{ep}-render-manifest.json` are promoted only as a complete set. A failing episode does not stop the batch; `--only-failed` reruns failures and unchanged passed renders are reused unless `--force`.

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
- **Regression First**: before scaling to a full 25-episode batch, run `3D-07` (10s Tech A: black bars, fur, leaves) and `3D-03` R5 (10s Tech B: white lines) on L4 and verify on a real phone (pop-out moment, fur edge trails, 3:4 cover). The audit also recommends `3D-06` (second 10s clip) and `3D-02` (20s Tech C: soft frame and audio/frame integrity) when they are back in scope.
