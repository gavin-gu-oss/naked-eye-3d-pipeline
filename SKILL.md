---
name: outframe-gg
description: End-to-end production of naked-eye 3D "out-of-frame" short videos of any subject (animals, objects) with OutFrame-GG v4.20 — locked borderless 9:16 first frames and Block A prompts, three automatic preflight gates (first frame, prompt, raw clip), one-command batch rendering on Modal L40S ($30/month cap, overflow to Colab L4), 720p analysis + SeedVR2 base plate + layered 1080p delivery, 12D QC with auto-repair, batch report, golden-sample regression bench. Use when planning, generating, checking, rendering, repairing or reviewing naked-eye 3D episodes, or designing their 3:4 covers.
---
# OutFrame-GG (naked-eye-3d-pipeline)

Production standard for naked-eye 3D "out-of-frame" short videos, **OutFrame-GG v4.20**. The pipeline is subject-agnostic: anything that can be matted (an animal, a toy, a product, a vehicle) can break out of the frame. A clean borderless AI video (Block A) is turned into a three-layer composite — base plate, virtual frame, matted subject — on a GPU (Block B), checked frame by frame and delivered at 1080x1920.

Scope: the **3D series (`3D-XX`)** only. The comedy (`GX-XX`) and drama (`JQ-XX`) series follow their own rules in the Drive master spec and are not checked by these tools.

## When to Use

- Plan or batch-produce 3D episodes: first frames, Block A prompts, post copy, covers.
- Run the batch tools (`scripts/batch.py`), the renderer (`scripts/outframe_render.py`, `pipeline/modal_app.py`, the Colab notebook) or the golden bench (`scripts/golden_bench.py`).
- Repair a finished episode (`--export-review-sheets`, `frame_fixes.json`, `--patch-frames`).

## Roles

| Who | Does | Never |
|---|---|---|
| **Gemini** | Episode planning; locked borderless 9:16 first frames (`3D-XX-首帧.jpg`); Block A prompts as **plain-text** `3D-XX-视频提示词.md`; post copy (`3D-XX-小红书发布文案.md`); 3:4 covers. Fixes whatever the preflight sends back. | Save prompts as Google Docs; mix prompt and copy in one file. |
| **Gavin Gu** | Looks at `_batch/首帧预检.jpg` and `_batch/提示词检查.md`, tells Muse which episodes to approve; reviews only the episodes under 需要人看 in the batch report. | — |
| **Muse** | Runs every `batch.py` command; generates the 10 s raw clips itself, and only the 20 s premium cut (10 s + Extend) in Google Flow (`3D-XX-初版成片.mp4`, native 24 fps, no borders, no BGM) strictly from the approved first frame and the verbatim prompt; runs the Colab notebook for the Colab queue; uploads results and the report to Drive. | Render an episode that is not approved; use Kaggle T4 without Gavin Gu's approval; downgrade on failure. |
| **Claude** | Code, tests, docs and `docs/UPDATE_LOG.md`; diagnosis of failed or suspicious renders. | Push without a version bump and an UPDATE_LOG entry. |

- **Credit reporting**: report Flow / Colab / Modal spend only on turns that actually generated video or used a GPU.
- **GitHub update rule**: every push to `gavin-gu-oss/naked-eye-3d-pipeline` bumps the semantic version and prepends an entry to `docs/UPDATE_LOG.md` (time, author, version/commit, changes, reason, files, rollback point, verification). "Push to GitHub" means updating `main`.

## Batch Production (v4.21: Gavin Gu only watches the finished videos)

One batch is one series folder (e.g. `小红书视频工作流/裸眼3D大系列-第二批/`) with one sub-folder per episode (`3D-XX-...`). Each episode folder holds:

| File | From | Notes |
|---|---|---|
| `3D-XX-首帧.jpg` / `.png` | Gemini image, saved by Muse | A newer version is saved as `-v2`, `-v3`; the highest one is used. |
| `3D-XX-视频提示词.md` | Gemini text, written by `import-gemini` | **Plain-text file.** A Google Doc is only a shortcut in the synced folder and cannot be read. |
| `3D-XX-小红书发布文案.md` | Gemini text, written by `import-gemini` | Not checked by the tools. |

Gemini (web app, task mode, **Gemini 4 Neon**, thinking **High**, driven by Muse in Gavin Gu's Chrome) works from `docs/gemini-裸眼3D生产任务书.md`, which fixes the first-frame and prompt standard and a reply format (`=== 3D-XX | subject | scene ===` blocks ending in `=== END ===`). Its worked example is pinned by a test to pass `check-prompts`.
| `3D-XX-初版成片.mp4` | Muse | A regenerated clip is saved as `-R2`, `-R3`; the highest one is used. |

Run the commands in this order. Each one reads and updates `<batch>/_batch/status.json`, skips work already done, and can be run again after an interruption.

```bash
B="/path/to/小红书视频工作流/裸眼3D大系列-第二批"
python3 scripts/batch.py plan 3D-04 3D-10                # cat + frame per episode, and the sentence for Gemini
python3 scripts/batch.py import-gemini "$B" "$B/_batch/gemini-回复-<date>.md"   # episode folders + prompt + caption
#   Muse saves each first frame as 3D-XX-首帧.jpg (then -v2, -v3)
python3 scripts/batch.py check-frames  "$B"          # -> _batch/首帧预检.jpg (one tile per episode, verdict on top)
python3 scripts/batch.py check-prompts "$B"          # -> _batch/提示词检查.md
python3 scripts/batch.py approve       "$B" --auto   # PASS/WARN approved; FAIL listed as REGENERATE -> back to Gemini (2 rounds max)
#   Muse generates the 10 s raw clips itself (20 s premium cut: Google Flow) from the approved first frames and prompts
python3 scripts/batch.py check-clips   "$B"          # Modal T4 (v4.26) -> _batch/原片预检.md; FAIL -> regenerate as -R2
python3 scripts/batch.py render        "$B"          # Modal L40S, 4 at a time; overflow printed for the Colab notebook
python3 scripts/batch.py status        "$B"          # any time
python3 scripts/batch.py collect       "$B"          # when renders have finished
python3 scripts/batch.py hook          "$B"          # release cut <ep>-发布版.mp4: 2 s hook (break-out -> lean-in) + film
python3 scripts/batch.py report        "$B"          # -> _batch/批次报告.md (upload with the outputs)
```

Rules the tools enforce:

- **Approval**: `approve --auto` (the default flow since v4.21) approves every checked episode with no FAIL and records `approved_by: auto`; it never approves a FAIL. Named approval stays available: only episodes whose first frame and prompt were both checked can be approved. A FAIL, or an episode rejected at the clip check, can only be approved with `--override` carrying Gavin Gu's own words, which is stored. If the first frame or prompt changes after approval, the episode goes back to waiting for approval.
- **Budget**: Modal's monthly cap stays **$30**. `render` reads the month's spend from the renderer's own log on the Modal volume (all batches and all runs), the local log and `--spent-usd` (the Modal dashboard figure), and uses the highest. Episodes that do not fit are written to `_batch/colab_queue.txt` and printed as one line for the notebook's `EPISODES` (Colab **L4** only, never T4). It warns at 80% of the cap.
- **No double renders**: the state is saved before and after every submit. An interrupted `render` never starts an episode twice; a submit whose app id did not appear in time is picked up from its log (`_batch/logs/<ep>.log`) on the next run instead of being resubmitted.
- **Release cut (v4.25)**: `hook` writes `<ep>-发布版.mp4` next to the QC'd film: 2 s from max(pop start + 0.8 s, end − 3.2 s) — paws already over the frame, into the 吸猫 lean-in as the purring starts — hard-cut to the film from 0.0 s (30 ms audio fades at the cut). The film itself is untouched; the release cut is what gets posted.
- **Raw-clip preflight on Modal T4 (v4.26)**: `check-clips` uploads the episode folders that need a check and runs `preflight_clips_modal_t4` once for all of them (BiRefNet + Depth Anything V2 Small, 40 frames per clip): a few minutes and a few cents per batch, recorded in the Modal spend log as `kind: preflight` and kept out of the per-episode render estimate. There is no CPU path (v4.26.1; it took about an hour per clip on Muse's cloud computer): when Modal fails, nothing is recorded and the command exits 1. Each episode's result is saved as soon as it arrives.
- **No downgrade**: a failed render is reported as failed — no GPU swap, no lower resolution, no skipped QC.
- **Protected episodes** (`3D-01`, `3D-02`, `3D-03` — the three kept finished episodes) are never submitted, and `import-gemini` refuses to write them.
- **Frame template (猫咪出圈 series, v4.22)**: F1 50% / A 30% / TP 20%, fixed by the episode number's last digit (`pipeline.config.SERIES_TECH_PATTERN`: 0 F1, 1 A, 2 F1, 3 TP, 4 F1, 5 A, 6 F1, 7 TP, 8 F1, 9 A), so every ten episodes hit the mix exactly and neighbours never share a frame. An episode's own `outframe_config.json` `tech` wins. The first-batch per-episode presets (`KNOWN_PRESETS`) apply only to the golden-sample folders. `check-clips` uses each episode's frame unless `--tech` is given.
- **Cast (猫咪出圈, v4.23)**: leads 三花猫 and 黑白奶牛猫 (4 + 4 of every ten), guests 2 of ten — 橘白虎斑猫 the main guest (every other guest slot), 海豹双色布偶猫 and 英短金渐层 sharing the rest — fixed by the episode number (`series_cast`, `SERIES_CAST_PATTERN`, `SERIES_GUEST_CYCLE`). `batch.py plan 3D-04 3D-10` prints cat and frame per episode plus the sentence for Gemini; `import-gemini` refuses a block whose breed differs (`--any-cast` when Gavin Gu changed it). Gemini reads the character cards from the shared Drive (paths in the brief), and the brief carries each breed's verbatim lock phrase. Prompts follow the V5.1 skeleton (positive description, no frame names, a final `Avoid:` line, which the prompt gate reads as a negation).

What each gate checks (all thresholds in `pipeline/rules_3d.py`; calibration notes in `docs/calibration/2026-12-v420-preflight.md`):

| Gate | FAIL | WARN | Reported only |
|---|---|---|---|
| First frame | not 9:16 (±3%), short side < 720; a bar or bezel baked in; subject cut by the image edge; > 15% of the subject outside the central zone; subject taller than 50% of the frame; ≥ 15% of the subject hidden by something nearer the lens | 10–15% outside the zone; height outside 22–40%; 7–15% hidden; dark subject against strong backlight or rim light; flat background; subject in the app UI bands | objects on the forward path |
| Prompt | v4.19 timecodes missing; no 4.5–6.5 s head/front-led break-out; no reference to this episode's `3D-XX-首帧`; black bars, bezels, text, logos or watermarks, zoom, cuts or hands asked for (a "NO …" in the same clause cancels it); no "NO background music" | no closest-distance limit, or "macro" / "fills the frame" before 7.6 s; shake, pounce, swipe, jump after 7.6 s; backlight / rim light for a dark subject; shot through leaves or flowers | — |
| Raw clip | not 10 ± 0.2 s, 24 fps, 9:16; a bar baked in; subject over the frame before 1.5 s; ≥ 15% foreground occlusion; frame outline hidden at the closest point | opening touch before 4 s; break-out outside 4.5–6.5 s; fast motion after the break-out; frame 0 does not match the locked first frame | — |

## Step 1: First Frame (borderless 9:16)

- **Public naming**: titles, copy, file and folder names use the breed or object name, never internal names.
- **Subject lock**: keep each subject's proportions, colours and markings consistent across episodes; no text, watermarks or props that the matte would cut.
- **Strictly borderless full-bleed 9:16**: never bake black bars, phone bezels or viewfinder brackets into the image; all framing is added in Block B.
- **Size and place**: the subject is 25–35% of the frame height, in the mid-ground, with headroom above it and a clear path toward the camera.
- **Whole subject inside the window**: in the first frame and for the first 4 s the whole subject — tail, ears, whiskers, anything it holds — stays inside the central zone (x 20–80%, y 30–65%). Prefer a frontal or three-quarter pose; avoid a side-on pose with the tail stretched sideways (G01: the tail was over the frame at 0.0 s, so there was no break-out moment).
- **Nothing between subject and lens**: no leaves, grass, flowers, bars or glass in front of the subject at any time; such elements may sit behind or beside it (S01: sunflower leaves in front left a floating leg over the frame).
- **Light**: soft frontal or side light. For dark subjects avoid strong backlight and sunset rim light — the bright rim reads as an outline against the light canvas around the frame.
- **Break-out edge**: with the default Xiaohongshu frame the window runs from about y = 22% to 73% of the height. The leading part (head, paws, the front of an object) crosses the lower edge (the upper one for a jump) inside the middle 80% of the width, never in the top 13% or bottom 17% where the app UI sits.
- **Depth-friendly background**: a floor or path receding, objects at several distances; no flat wall right behind the subject.
- **No human review of first frames** (since v4.21): the first-frame and prompt gates decide; a FAIL goes back to Gemini.

## Step 2: Block A Prompt (10 s; 20 s = 10 s + Extend)

English, one unbroken live-action shot, explicit timecodes — this is the only valid standard (the Drive master spec V2.0 text `2.8–5.6 / 5.6–7.6` is outdated):

- Start with `Start directly from the locked first frame 3D-XX-首帧.jpg.`
- `0.0–2.8s`: a grounded opening action in the mid-ground (a small interaction with the scene, or crossing a threshold).
- `2.8–6.5s`: continuous movement straight toward the static low camera, natural weight, no cuts or zooms, accelerating into the last steps. **The head or front paws (the front of an object) break out at 4.5–6.5 s**; tail and fur tips must not reach the frame edge earlier.
- `6.5–7.6s`: arrival in a crisp foreground close-up, **about one body length from the lens, in sharp focus** ("focus stays on the face, the whole subject in focus"); the head at most about a third of the frame width. At least half of the frame outline, its top edge included, stays visible (G01: the cat walked into the lens and hid the frame; G02 is large too but the frame stays visible above it).
- `7.6–10.0s` (**吸猫 ending**, v4.24; **full screen allowed since v4.27**, Gavin Gu 2026-12-07): the kitten slowly leans in and sniffs toward the lens until its face fills the whole screen edge to edge — nose closest, eyes sharp. The frame only has to read until 7.6 s: the raw-clip gate `frame_visible` judges the samples before 7.6 s, and the prompt gate `closest` ignores "fills the frame" inside the ending segment. No licking or touching the lens, no head shakes, whips, pounces or fast paw swipes, no retreat. Audio asks for close soft breathing from 6.5 s and gentle purring from 7.6 s (prompt gate `purr_audio` FAILs if missing, since v4.25); delivery ducks the BGM a further 10 dB from 2.6 s before the end (0.4 s ramp).
- Motion blur: ask for "natural 180-degree shutter motion blur"; keep the action after the break-out slow.
- Audio: quiet real ambient sound and the subject's own sounds; end with `STRICTLY NO background music, NO vocals.`
- Write negatives as "NO …" phrases (`STRICTLY NO borders, NO black bars, NO cuts, NO camera zoom, NO human hands, NO text, NO watermarks`).

## Step 3: Block B Rendering

**Channels** (owner decision; deployers may change them): **Modal first** (L40S → L4, $30/month hard cap), **Colab second** (L4 → A100 after L4 is unavailable twice; T4 banned), **Kaggle T4 only after Gavin Gu's approval** (it switches SeedVR2 to `3b_q8`; `--allow-t4`). Batches go through `scripts/batch.py render`; single episodes through `modal run --detach pipeline/modal_app.py --episode 3D-XX --gpu L40S --force --source-folder <folder> --spawn-only` (v4.28.1: spawns the render and exits; nothing has to stay running locally). Outputs are tagged by channel: `3D-XX-最终剪辑版-B块.mp4` (Colab), `-Modal-L40S`, `-Kaggle-T4`.

**Stages** (each in its own subprocess, cached by input fingerprint):

1. Stage 1 — 720x1280 working video (never super-resolved).
2. Stage 1b — 1080x1920 base plate: SeedVR2 (pinned CLI, low-frequency anchored to the source; tier by GPU memory: `3b_fp16` on L40S/L4/A10/A100-40GB, `7b_fp16` only at ≥ 60 GB, `3b_q8` on T4). A cached plate is reused only when it was made with the tier this GPU would pick.
3. Stage 2 — BiRefNet first-frame anchor. Stage 3 — MatAnyone2 streaming matte (lossless PNGs). Stage 3.5 — BiRefNet full-frame cross-check. Stage 4 — Video-Depth-Anything (skipped when the pop is timed manually).
4. Stage 5 — 720p composite, 12D scorecard on every frame, auto-repair, then one 1080p delivery from three layers (base plate, guided-upsampled matte refined by ViTMatte, natively drawn frame), BT.709, -16 LUFS.

**What keeps the break-out clean**:

- Pop timing: `approach` trigger with a contact guard — the subject is already in front of the frame when it first touches it.
- Over the frame, only pieces joined to the subject inside the window are drawn (anchored gate); far half-transparent haze fades out; a 3-frame temporal median on the frame band — applied again after auto-repair — removes one-frame blinks.
- Auto-repair rolls back any repair that would make the part over the frame blink.
- At delivery, floating specks over the frame are removed; the delivered 1080p matte is audited (flicker, specks, drift from the 720p audit).
- Determinism: seeded RNGs, no cuDNN autotuning, deterministic kernels where available; `render-manifest.json` records fingerprints of the base plate, matte, depth curves and final video, so two runs can be compared stage by stage.

**Quality gate** (`{ep}-quality-summary.json`, non-blocking: the video is delivered, the report flags it): residual D frames ≤ 2, active-pop average ≥ 8.5, bad run ≤ 4 frames, worst 1 s window ≥ 8.0, pop flicker ≤ 2 frames (preview and delivery), no floating specks left in the delivery.

**Frames**: one parametric engine — core `A` `M1` `G1` `TP`, optional `F1` `FL` `F2`, special `B2` (side crossings, `border_touch` trigger). Xiaohongshu safe zone and adaptive tone by default (window y ≈ 430–1410 REF px).

**Effect defaults**: parallax 0.5, light wrap 0.3, motion-matched matte (shutter 0.5), frame recoil 0.5, focus pull 0.6; no sound effect at the break-out (by decision). Any of them can be set per episode in `outframe_config.json`.

## Step 4: Delivery, Review and Repair

- Routine batches deliver finished MP4s, covers and machine QC directly. Full-frame review sheets (`{ep}-全帧复核/`) are exported only when a finished video fails review (`--export-review-sheets`), then repaired with `frame_fixes.json` + `--patch-frames` (CPU, no Stage 1–4 rerun).
- 11-item visual QC on demand; source-clip defects are listed separately; item 10 (close-up face width ≥ 40%, dual pop-out) is a reference metric only.
- 3:4 cover (1080x1440) from the best pop-out moment, with a visible 3D overhang and 4–8 characters of hook text that never covers the subject's face.

## Golden Samples (regression gate)

- Before merging anything that touches matting, pop timing, frames or delivery: render the golden set on Modal L40S in parallel (`--detach`) and run `python3 scripts/golden_bench.py check --outputs <dir> --gpu L40S`. Core: G01 (3D-25), G02 (3D-16, pop window 2.5–6.5 s), G03 (3D-20); S01 (3D-10, foreground occlusion) is report-only.
- A sample that misses a threshold only by run-to-run noise (visible suspects ≤ 3 over the cap, worst 1 s window ≤ 0.3 under) is `rerun`: the bench prints the command; render it once more and check again.
- Do not freeze a baseline until two runs of the same version agree (v4.19: G01 gave 13 vs 3 visible suspects).
- Golden clips live on Drive (`黄金样片｜OutFrame-GG 回归基准 v1`) and on the Modal volume under `/_golden/`; never overwrite a clip of an existing set.

## Deferred (planned, not built)

- **Out-of-frame retraction limit**: in the v4.19 noise test, one G01 run pulled the body back inside the frame in 0.25 s instead of about 0.75 s. Before building a limiter, render G01 twice with v4.20 and compare the stage fingerprints to find where the runs diverge (about $1.6 on Modal).
- Automatic re-render of grey-zone golden samples (today the command is printed).

## Gotchas

- Use the official Colab web notebook for long GPU runs, never a CLI websocket; release the runtime as soon as the upload finishes.
- v4.28.1: `batch.py render` submits with `--spawn-only` and waits for the `[SPAWNED] fc-… app=ap-…` line (up to 15 min for an image build); the local client then exits and the render runs on Modal alone. An app id without that line means the client died before the render existed — nothing is running and the episode may be resubmitted. `status` asks `modal app info` how an app without a video ended and stores `stop_info` (`stopped_by` set = someone ran `modal app stop` or used the dashboard).
- Never `.half()` torchvision RAFT; it stays in native FP32.
