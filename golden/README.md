# 黄金样片（Golden samples）· OutFrame-GG 回归基准 v1

Four fixed real source clips. Every change that touches matting, pop timing, frames or delivery gets re-rendered on them and compared against the frozen baseline before it is merged. That way "looks better" turns into numbers, and a fix in one place that breaks another shows up.

## The samples

| ID | Episode | Tier | Subject / scene | What it guards |
|---|---|---|---|---|
| G01 | 3D-25 | core | British Shorthair golden shaded, cream short fur, warm desk lamp, white sketchbook | Contact-safe pop (the paw lands on the bottom edge at 5.6–7.6 s, the same situation as the v4.12 "ghost paw"); light subject on a light background |
| G02 | 3D-16 | core | Seal bicolor Ragdoll, long fur, strong backlight on a ginkgo bench | Semi-transparent backlit fur edges (ViTMatte), long whiskers, open mouth while yawning, small leaves not matted as subject |
| G03 | 3D-20 | core | Black-and-white tuxedo, sunset reeds, dark boardwalk | Dark fur on a dark background, tiny backlit reed wisps, fast head shake (motion blur, temporal stability) |
| S01 | 3D-10 | stress | Tuxedo in sunflowers, large blurred leaves right at the lens | Heavy foreground occlusion. **Report only, never blocks a merge** |

Why these: together the three core clips cover short / long / dark fur, low-contrast backgrounds, and backlight in both warm interior and outdoor light, plus the exact contact case that went wrong before. All four are 672×1216, 24 fps, 240 frames, 10.0 s, with AAC audio, and none have frames or BGM.

## Where the files are

- **Main store**: Google Drive `小红书视频工作流/黄金样片｜OutFrame-GG 回归基准 v1/`, one folder per sample. Each folder holds:
  - `3D-XX-初版成片.mp4`: the source clip.
  - `3D-XX-首帧.jpg`: the locked first frame.
  - `_参考-旧版成片-…mp4`: the render from 2026-11-30, made before v4.16.4. It is for looking at only; it is not a baseline and is not uploaded to Modal.
- **Render copy**: the Modal volume `outframe-sources` under `/_golden/<folder>/`. The production lookup only scans top-level folders, so golden runs and production runs never pick up each other's folder.
- **This repo**: only `golden_samples.json` (names, sizes, sha256, what each clip tests, acceptance rules), `baseline.json` (once frozen) and `scripts/golden_bench.py`. No video is kept in git.

## Run it

```bash
# 1. download the four folders from Drive (or let Drive for desktop sync them), then check them
python3 scripts/golden_bench.py verify --src ~/Downloads/黄金样片

# 2. copy them into the volume layout and upload (prints the exact modal volume put lines)
python3 scripts/golden_bench.py stage --src ~/Downloads/黄金样片 --out ./golden_stage

# 3. render: Modal first (prints the commands; nothing runs by itself)
python3 scripts/golden_bench.py plan --gpu L40S
#   modal run pipeline/modal_app.py --episode 3D-25 --gpu L40S --force --source-folder '_golden/3D-25-G01-短毛浅色-触框爪'
#   ...
#   v4.19.0: start the four with `modal run --detach ...` at the same time; each runs on its own GPU, so the wall
#   time drops from about 93 min to about 25 min and the cost is the same. --detach also survives a restart of the
#   machine that launched it (the v4.17.1 and v4.18.0 runs each lost one attempt to that).
#   Noise check (once per pipeline version that changes rendering): after the four finish, copy G01's output aside
#   and render G01 a second time; the per-metric differences between the two G01 runs are the bench's noise floor.

# 4. fetch the outputs and check them
modal volume get outframe-outputs /3D-25-G01-短毛浅色-触框爪 ./golden_out/   # once per sample
python3 scripts/golden_bench.py check --outputs ./golden_out --gpu L40S

#    v4.20: a sample that misses a threshold only by run-to-run noise is `rerun` (overall RERUN): check prints the
#    `modal run --detach` command; render it once more and run check again.

# 5. only after a run passes, you have looked at it, and two runs of the same version agree: freeze the baseline
python3 scripts/golden_bench.py freeze --results golden_results.json
```

Channel rules are the same as for production. Modal comes first and Colab second. Kaggle T4 runs need `--approve-kaggle-t4` because T4 switches to another matting / SeedVR2 model. Their numbers are never compared with an L40S baseline: `check` skips the baseline comparison when the channel or GPU differs.

## Acceptance (every core sample)

| Rule | Threshold |
|---|---|
| Hard QC | passed (no `render-manifest-FAILED.json`) |
| Source | `source_sha256` equals the manifest value |
| Frames | 240 |
| Ghost frames after the contact guard | 0 |
| Pop transitions | ≤ 1 |
| Pop start | inside the sample's window (G01, G03: 4.5–8.5 s; G02: 2.5–6.5 s since v4.19) |
| 12D average | ≥ 8.5 |
| 12D average while popped out | ≥ 8.5 |
| Visible suspect frames left after auto-repair (v4.18.0) | ≤ 12 |
| Worst 1 s window of popped frames (v4.18.0) | ≥ 8.0 |
| Pop flicker frames — the part over the frame blinks off or on for one frame (v4.18.0) | ≤ 2 |

v4.18.0 rule changes, after the first real run (v4.17.1, 2026-12-06):

- A suspect counts only when the matte is drawn over the frame in that frame (`visible`). Before the pop, matting errors cannot be seen. In that run, 15 of G03's 21 suspects were in frames like this.
- Whiskers and toe pads that a 0.3 threshold separates from the face or paw are no longer floating blobs. In that run, G01 and G02 each had 12–13 suspects for this reason alone.
- When the contact guard moves the pop start earlier, the window is checked against the trigger time. The move is reported as a warning (`pop_moved_by_contact_guard`).
- A pop that starts before 1.0 s gets the warning `no_build_up`. G01 pops from frame 0, so there is no break-out moment.
- Results written before v4.18 have no visible count, so `check` falls back to the old remaining-suspect count for them.

v4.20.0 grey zone (noise margin, from the v4.19 G01 noise test: 13 vs 3 visible suspects on identical input):

| Rule | Fails | `rerun` instead of fail |
|---|---|---|
| Visible suspect frames ≤ 12 | > 15 | 13–15 |
| Worst 1 s window ≥ 8.0 | < 7.7 | 7.7–8.0 |

A sample is `rerun` only when every failure is inside the margin; the overall verdict is then `RERUN`.

Against the baseline (same channel and GPU class):

| Check | Result |
|---|---|
| 12D average or popped-out average drops > 0.30 | fail |
| Suspect frames left rise by > 3 | fail |
| Any single dimension drops > 0.50 | warning |
| Pop start moves > 0.5 s | warning |
| Render time rises > 40 % | warning |

The pop windows and score floors are **first estimates** from the prompt timelines and the current QC scale. Tighten them in `golden_samples.json` and freeze the baseline only once two runs of the same version agree (not yet, as of v4.20.0).

## Adding or replacing a sample

Bump `set_version` (v1 → v2), create a new Drive folder, and fill in the sha256 values with `sha256sum`. Freeze a new baseline. Never overwrite a file inside an existing set: the hashes are what make old reports comparable.
