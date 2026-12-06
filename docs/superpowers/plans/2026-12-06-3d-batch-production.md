# 3D Batch Production (v4.20.0) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Three automatic preflight gates (first frame, prompt, raw clip), a resumable one-command batch render (Modal up to the $30 cap, overflow to Colab), a batch report, and the v4.20 render-stability items.

**Architecture:** Pure check functions live in `pipeline/` (one module per gate plus `rules_3d.py` holding every threshold). `scripts/batch.py` is a thin CLI over a per-batch `status.json` state machine (`pipeline/batch_state.py`); Modal calls go through an injectable runner so dispatch, backoff and budget are unit-tested without Modal. Models (BiRefNet, Depth Anything V2 Small) are reused from `scripts/source_preflight.py`.

**Tech Stack:** Python 3, NumPy, OpenCV, PyTorch/transformers (existing pinned models), pytest, Modal CLI.

**Spec:** `docs/superpowers/specs/2026-12-06-3d-batch-production-design.md`

## Global Constraints

- 3D series (`3D-XX`) only.
- Timecode standard (SKILL.md v4.19): `0.0–2.8s`, `2.8–6.5s` (break-out at 4.5–6.5 s, led by the head or front paws), `6.5–7.6s`, `7.6–10.0s`.
- Every 3D threshold is defined once, in `pipeline/rules_3d.py`; no other module hard-codes a rule value.
- Preflight runs on CPU on Muse's machine. Models are only the pinned BiRefNet and Depth Anything V2 Small; no new model downloads.
- Modal: L40S, `modal run --detach`, at most 4 in parallel (configurable), monthly cap stays **$30**, warn at 80%.
- Episodes Modal's budget cannot cover go to the Colab L4 queue (official notebook, run by Muse; T4 is not allowed). Kaggle is not used.
- Never downgrade on failure (no GPU swap, no lower resolution, no skipped QC).
- Protected episodes (`PROTECTED_EPISODES` in `pipeline/config.py`) are never submitted.
- Never delete user files; only write under `<batch>/_batch/` and the episode folders' output names.
- A FAIL can only be approved with `--override "<Gavin Gu原话>"`, which is stored in status.
- Version bump to 4.20.0 with a `docs/UPDATE_LOG.md` entry and CHANGELOG; the golden baseline stays unfrozen.

## Review Focus

1. Several versions in one folder (`3D-21-首帧.jpg` + `3D-21-首帧-v3.jpg`; `初版成片.mp4` + `初版成片-R2.mp4`): the newest is used and the report names the file it used.
2. The prompt exists only as a Google Doc (`.gdoc` shortcut in the synced folder): the gate reports `prompt_missing (Google Doc — save as 3D-XX-视频提示词.md)`, not a crash.
3. Re-running any command after an interruption: finished episodes are not redone, an episode already `rendering` is never submitted twice.
4. Spend log missing or a new month: spent counts as $0 for that month; a batch that exactly reaches $30 still fits, one cent over goes to Colab.
5. Chinese folder names with spaces and full-width characters: every path goes through `subprocess` argument lists, never a shell string.

---

## File Map

| File | Responsibility |
|---|---|
| `pipeline/rules_3d.py` (new) | All 3D thresholds and term lists |
| `pipeline/source_check.py` (modify) | Import its constants from `rules_3d`; add clip spec and first-frame-match checks |
| `pipeline/frame_check.py` (new) | First-frame checks + review contact sheet |
| `pipeline/prompt_check.py` (new) | Block A extraction and text rules |
| `pipeline/batch_state.py` (new) | Episode discovery, `status.json`, stage transitions |
| `pipeline/batch_render.py` (new) | Budget split Modal/Colab, detached submit with backoff, polling, collect |
| `pipeline/batch_report.py` (new) | Markdown/JSON batch report |
| `pipeline/repro.py` (new) | Determinism switches, stage fingerprints |
| `scripts/batch.py` (new) | CLI: `check-frames check-prompts approve check-clips render status collect report` |
| `scripts/source_preflight.py` (modify) | `check_clip` also returns spec checks; `Models` reused by batch |
| `scripts/outframe_render.py`, `pipeline/qc.py` (modify) | Determinism at start, fingerprints, delivery floating-blob cleanup |
| `scripts/golden_bench.py` (modify) | Grey zone → `rerun` |
| `pipeline/config.py` (modify) | `MODAL_EST_COST_PER_EP_USD` default 0.77, measured mean helper |
| `SKILL.md`, `README.md`, `CHANGELOG.md`, `docs/UPDATE_LOG.md`, `pipeline/__init__.py`, `.github/workflows/cpu-regression.yml` | Docs, version, CI |
| `tests/test_batch_*.py`, `tests/test_outframe_v420.py` (new) | Tests per task |

---

### Task 1: Rules module

**Files:**
- Create: `pipeline/rules_3d.py`
- Modify: `pipeline/source_check.py:16-39` (constants become `from pipeline.rules_3d import ...`)
- Test: `tests/test_batch_rules.py`

**Interfaces:**
- Produces (module constants, used by Tasks 3–5):
  - existing names moved unchanged: `OPENING_SEC=4.0, OPENING_FAIL_SEC=1.5, CONTACT_PX=300, BREAK_PX=3000, BREAK_WINDOW_SEC=(4.5,6.5), BREAK_TOO_EARLY_SEC=2.0, OCCLUSION_WARN=0.07, OCCLUSION_FAIL=0.15, NEARER_MARGIN=0.10, SIZE_WARN_H=0.60, OUTLINE_RING_PX=24, OUTLINE_FAIL_P10=0.45, OUTLINE_WARN_MIN=0.55, MOTION_IOU_WARN=0.55, MIN_SUBJECT_FRAC=0.01, LUMA_RANGE=(25.0,235.0), PENALTY`
  - `TIMECODES = ((0.0,2.8),(2.8,6.5),(6.5,7.6),(7.6,10.0))`
  - `CENTRAL_ZONE = (0.20,0.80,0.30,0.65)` (x0,x1,y0,y1 as fractions); `OUTSIDE_FAIL=0.15, OUTSIDE_WARN=0.03`
  - `SUBJECT_H_FAIL=0.50, SUBJECT_H_WARN=(0.22,0.40)`
  - `UI_TOP=0.13, UI_BOTTOM=0.17, WINDOW_BOTTOM_Y=0.73`
  - `ASPECT=9/16, ASPECT_TOL=0.01, MIN_SHORT_SIDE=720`
  - `BAKED_BORDER_FRAC=0.015, BAKED_BORDER_STD=3.0`
  - `PATH_NEAR_FRAC=0.02`, `DARK_SUBJECT_LUMA=90, BACKLIGHT_DELTA=60, RIM_DELTA=35, FLAT_DEPTH_SPAN=0.15`
  - `CLIP_DURATION=(9.8,10.2), CLIP_FPS=24.0, FIRST_FRAME_SSIM_WARN=0.50`
  - Term lists (lower-case regex fragments): `CLOSEST_REQUIRED`, `CLOSEST_BANNED`, `ENDING_BANNED`, `FRAME_BANNED`, `CAMERA_BANNED`, `LIGHT_RISK`, `FOREGROUND_RISK`, `NEGATORS` — values exactly as in spec §4.4 (`one body length|in sharp focus|whole subject in focus`; `macro|extreme close-up|fills? the (close-up )?frame`; `shake|shakes|shaking|whip|pounce|swipe|jump|leap`; `black bars?|bezel|letterbox|picture frame|polaroid|text|logo|watermark|subtitles?`; `zoom|cuts?|hands?`; `backlit|backlight|rim light|rimming|golden hour|silhouette|sunset`; `through the (leaves|grass|flowers|branches|bars)|behind the (leaves|grass|flowers|branches)|framed by`; `no|not|without|zero|never`).

- [ ] **Step 1: Write the failing test** `test_rules_single_source`: `import pipeline.rules_3d as R, pipeline.source_check as S`; assert `S.BREAK_WINDOW_SEC is R.BREAK_WINDOW_SEC`, `R.TIMECODES[1] == (2.8, 6.5)`, `R.CENTRAL_ZONE == (0.20,0.80,0.30,0.65)`, and that `grep`-style scan of `pipeline/source_check.py` source text has no line matching `^[A-Z_]+ = [0-9(]`.
- [ ] **Step 2: Run** `python3 -m pytest -q tests/test_batch_rules.py` → FAIL (`No module named pipeline.rules_3d`).
- [ ] **Step 3: Create `pipeline/rules_3d.py`, move constants, import them in `source_check.py`.**
- [ ] **Step 4: Run** `python3 -m pytest -q tests/test_batch_rules.py tests/test_outframe_v419.py` → all pass.
- [ ] **Step 5: Commit** `refactor(v4.20): single 3D rules module`.

### Task 2: Batch state and discovery

**Files:**
- Create: `pipeline/batch_state.py`
- Test: `tests/test_batch_state.py`

**Interfaces:**
- Produces:
  - `STAGES = ("new","frame_checked","prompt_checked","approved","clip_checked","rendering","rendered","delivered")`, plus terminal `"rejected"`.
  - `discover_episodes(batch_dir: str) -> dict[str, dict]` → `{ep: {"folder": abs, "frame": path|None, "prompt": path|None, "prompt_gdoc": bool, "clip": path|None}}`. Episode folders match `^(3D-\d+)(-|$)`. First frame `^{ep}-首帧(?:-v(\d+))?\.(jpe?g|png)$` → highest v (none = 1). Prompt: `{ep}-视频提示词.md`, else `{ep}-提示词与小红书内容.md` (plain file); a `.gdoc` of either name sets `prompt_gdoc=True`. Clip `^{ep}-初版成片(?:-R(\d+))?\.mp4$` → highest R (none = 0).
  - `class BatchState`: `load(batch_dir) -> BatchState`, `save()` (atomic write to `<batch>/_batch/status.json` via temp file + `os.replace`), `get(ep) -> dict`, `set_result(ep, gate: str, report: dict)`, `advance(ep, stage: str, note: str = "")` (appends `{"t","stage","note"}` to history), `approve(ep, override: str|None) -> None` (raises `ValueError("FAIL needs --override")` when any stored gate verdict is FAIL and override is falsy).
- [ ] **Step 1: Tests** (use `tmp_path`, create empty files):
  - `test_discover_picks_latest_versions`: files `3D-21-首帧.jpg`, `3D-21-首帧-v3.jpg`, `3D-21-初版成片.mp4`, `3D-21-初版成片-R2.mp4` → frame endswith `-v3.jpg`, clip endswith `-R2.mp4`.
  - `test_discover_gdoc_prompt`: only `3D-22-视频提示词.md.gdoc` → `prompt is None and prompt_gdoc is True`.
  - `test_discover_chinese_folder_names`: folder `3D-23-布偶 猫（午后）` is found.
  - `test_state_roundtrip_and_history`: advance twice, reload, `history[-1]["stage"]=="prompt_checked"`.
  - `test_approve_fail_needs_override`: `set_result(ep,"frame",{"verdict":"FAIL"})`; `approve(ep, None)` raises; `approve(ep,"Gavin Gu：这张可以")` stores `override`.
- [ ] **Step 2: Run** `python3 -m pytest -q tests/test_batch_state.py` → FAIL (import error).
- [ ] **Step 3: Implement** `pipeline/batch_state.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): batch state and episode discovery`.

### Task 3: First-frame check

**Files:**
- Create: `pipeline/frame_check.py`
- Test: `tests/test_batch_frame_check.py`

**Interfaces:**
- Consumes: `pipeline.rules_3d` constants; `pipeline.source_check.occlusion_ratio(mask, depth)`.
- Produces:
  - `detect_baked_border(gray: np.ndarray) -> list[str]` (sides among `"top","bottom","left","right"` where a strip `BAKED_BORDER_FRAC` of the size wide has std < `BAKED_BORDER_STD` and mean < 20 or > 235).
  - `evaluate_first_frame(bgr: np.ndarray, mask: np.ndarray, depth: np.ndarray|None) -> dict` with the same shape as `evaluate_source` (`{"verdict","score","checks":[{"check","level","detail","value"}]}`), checks named `aspect, baked_border, subject_cut, central_zone, subject_height, occlusion, path_clear, light, depth_range, ui_zone` with the FAIL/WARN rules and values of spec §4.3 (score = 10 − `PENALTY` sum, floor 0). `light` and `depth_range` are WARN-only; `ui_zone` WARN-only. Report also carries `"subject_luma": float` (median gray inside mask), used by Task 4.
  - `render_frame_sheet(items: list[tuple[str, np.ndarray, np.ndarray, dict]], out_path: str, cols: int = 5, tile_w: int = 240) -> None` (ep, bgr, mask, report → grid; mask outline green, central zone rectangle white, header text `"{ep} {verdict}"` + first non-PASS check name; FAIL header red, WARN amber).
- [ ] **Step 1: Tests** with synthetic 1080×1920 images (background gray 120, subject = filled ellipse of luma 180, mask = that ellipse, depth = background 0.2 / subject 0.6):
  - `test_good_frame_passes`: ellipse centred at (540, 900), height 0.30·1920 → `verdict=="PASS"`.
  - `test_subject_cut_fails`: ellipse touching the left edge → check `subject_cut` FAIL.
  - `test_outside_central_zone`: centre at y=0.75·1920 (still fully in image) → `central_zone` FAIL.
  - `test_too_large`: height 0.55 → `subject_height` FAIL; height 0.45 → WARN.
  - `test_black_bar_fails`: rows 0..60 set to 0 → `baked_border` FAIL with `"top"` in detail.
  - `test_foreground_occluder`: a rectangle with depth 0.95 covering 20% of the subject → `occlusion` FAIL.
  - `test_path_blocked`: rectangle depth 0.95 below the subject between subject bottom and `WINDOW_BOTTOM_Y` → `path_clear` FAIL.
  - `test_dark_subject_backlit_warns`: subject luma 40, background 220 → `light` WARN, `subject_luma < 90`.
  - `test_wrong_aspect_fails`: 1080×1080 image → `aspect` FAIL.
  - `test_sheet_written`: `render_frame_sheet` on 3 items writes a JPEG readable by `cv2.imread`.
- [ ] **Step 2: Run** `python3 -m pytest -q tests/test_batch_frame_check.py` → FAIL.
- [ ] **Step 3: Implement.** Path region: rows from subject bbox bottom to `WINDOW_BOTTOM_Y·H`, columns = subject bbox widened 10% each side; FAIL when pixels with depth > subject p90 + `NEARER_MARGIN`·(depth span) exceed `PATH_NEAR_FRAC` of the region. Rim: 4 px inner ring of the mask vs interior median. Depth range: p95−p5 of non-subject depth divided by the full depth span.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): first-frame preflight and review sheet`.

### Task 4: Prompt check

**Files:**
- Create: `pipeline/prompt_check.py`
- Create: `tests/fixtures/prompts/3D-19-old.md` (the Block A paragraph of 3D-19 as it is today, English only), `tests/fixtures/prompts/good.md` (a compliant Block A written for the test)
- Test: `tests/test_batch_prompt_check.py`

**Interfaces:**
- Produces:
  - `extract_block_a(text: str) -> str` — if the text contains a heading line matching `(?im)^#+.*(block a|a 块)`, return everything after it up to the next `#`-heading that matches `(?im)^#+.*(block b|b 块|小红书|发布)`; otherwise return the whole text.
  - `parse_timecodes(block: str) -> list[tuple[float, float, str]]` — segments from `\[?\s*(\d+(?:\.\d+)?)\s*(?:s)?\s*[–-]\s*(\d+(?:\.\d+)?)\s*s\b\]?`, each with its text up to the next timecode.
  - `check_prompt(text: str, ep: str, frame_report: dict|None = None) -> dict` (same report shape; checks `timecodes, break_out, first_frame_ref, closest, ending, frame_terms, camera_terms, audio, light, foreground`; each WARN/FAIL `detail` quotes the matched sentence, max 120 chars). A banned term counts only when no `NEGATORS` word appears within the 4 preceding words. `light` is WARN only when `frame_report` is given and `frame_report["subject_luma"] < DARK_SUBJECT_LUMA`, otherwise PASS with the term noted.
- [ ] **Step 1: Tests:**
  - `test_good_prompt_passes`: `good.md` → `verdict=="PASS"`.
  - `test_3d19_old_prompt`: verdict FAIL; `timecodes` FAIL (missing `(2.8, 6.5)`); `closest` WARN with `"macro"` in detail.
  - `test_negated_terms_ignored`: `"STRICTLY NO digital borders, NO black bars, NO cuts, NO camera zoom, NO human hands"` added to `good.md` → still PASS.
  - `test_unnegated_zoom_fails`: `"the camera slowly zooms in"` → `camera_terms` FAIL.
  - `test_wrong_episode_frame_ref`: `good.md` checked as ep `3D-30` while it references `3D-29-首帧.jpg` → `first_frame_ref` FAIL.
  - `test_shake_after_7_6`: segment `7.6–10.0s` contains `shakes its head` → `ending` WARN; same phrase in `0.0–2.8s` → PASS.
  - `test_missing_no_music_fails`: remove the `NO background music` line → `audio` FAIL.
  - `test_light_warns_only_for_dark_subject`: `rimming its tail` with `frame_report={"subject_luma": 60}` → WARN; with `{"subject_luma": 150}` → PASS.
  - `test_extract_block_a_from_combined_doc`: a doc with `## 二、A 块…`, Block A text, `## 四、小红书发布文案…` → returned text excludes the 小红书 section.
- [ ] **Step 2: Run** `python3 -m pytest -q tests/test_batch_prompt_check.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): Block A prompt checks`.

### Task 5: Raw-clip spec and first-frame match

**Files:**
- Modify: `pipeline/source_check.py` (add functions), `scripts/source_preflight.py:111-128` (`check_clip` adds spec checks; new kwarg `first_frame=None`)
- Test: `tests/test_batch_clip_check.py`

**Interfaces:**
- Consumes: `frame_check.detect_baked_border`, `rules_3d` clip constants.
- Produces:
  - `clip_spec_checks(duration_s: float, fps: float, width: int, height: int) -> list[dict]` (checks `duration`, `fps` (|fps−24| > 0.01 → FAIL), `aspect` (FAIL rules of spec §4.6)).
  - `first_frame_match(frame0_bgr: np.ndarray, still_bgr: np.ndarray) -> float` (SSIM on grayscale, both resized to 256×456; implement SSIM with OpenCV Gaussian blur, no new dependency).
  - `check_clip(path, models, tech, fps_sample, break_window, dump=None, first_frame=None)` returns the existing report with the extra checks merged into `checks`, verdict/score recomputed with `PENALTY`; `first_frame_match` WARN when < `FIRST_FRAME_SSIM_WARN`; baked border on frame 0 and the middle frame → FAIL.
- [ ] **Step 1: Tests:** `test_spec_ok` (10.0 s, 24, 720×1280 → no FAIL); `test_spec_bad_duration` (8.0 → `duration` FAIL); `test_spec_bad_fps` (30 → FAIL); `test_spec_bad_aspect` (1280×720 → FAIL); `test_first_frame_match_identical` (same image → > 0.99); `test_first_frame_match_different` (noise vs gradient → < 0.5); `test_check_clip_merges_spec` (write a 2 s 24 fps 720×1280 synthetic mp4 with `cv2.VideoWriter`, fake `models` object whose `mask` returns a centred ellipse and `depth_map` returns None, `device="cpu"` → report has a `duration` FAIL and verdict FAIL).
- [ ] **Step 2: Run** `python3 -m pytest -q tests/test_batch_clip_check.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the new tests plus `tests/test_outframe_v419.py` → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): raw-clip spec and first-frame match`.

### Task 6: `batch.py` preflight commands

**Files:**
- Create: `scripts/batch.py`
- Test: `tests/test_batch_cli.py`

**Interfaces:**
- Consumes: Tasks 2–5; `scripts.source_preflight.Models`.
- Produces CLI (argparse, subcommands share positional `batch_dir`):
  - `check-frames batch_dir [--episodes ...] [--device cpu] [--biref-size 1024]` → for each episode with a frame: report into state (`gate="frame"`), stage `frame_checked`; writes `_batch/首帧预检.jpg` and `_batch/首帧预检.json`; missing frame → `{"verdict":"FAIL","checks":[{"check":"frame_missing",...}]}`.
  - `check-prompts batch_dir` → gate `prompt` (uses stored frame report for `light`); gdoc → FAIL `prompt_missing (Google Doc — save as {ep}-视频提示词.md)`; writes `_batch/提示词检查.md`.
  - `approve batch_dir EP [EP ...] [--override TEXT]` → `BatchState.approve`; prints which were approved/refused.
  - `check-clips batch_dir [--tech F1]` → only `approved` episodes with a clip; gate `clip`; stage `clip_checked` unless FAIL (then `rejected` with reason); writes `_batch/原片预检.md` with 4 thumbnails per episode saved as `_batch/clips/{ep}.jpg`.
  - Every command skips episodes whose stored report for that gate has the same input file mtime and size (re-run safe); `--force` re-checks.
  - `make_models(args)` factory function so tests inject fakes via `batch.MODEL_FACTORY`.
- [ ] **Step 1: Tests** (fake models; `tmp_path` batch with two episodes: one good synthetic frame + good prompt, one frame with black bar + 3D-19 old prompt):
  - `test_check_frames_and_prompts_flow`: run `main(["check-frames", b])`, `main(["check-prompts", b])` → state verdicts `PASS/FAIL` respectively, `首帧预检.jpg` exists.
  - `test_rerun_skips_unchanged`: second `check-frames` calls the fake mask 0 times.
  - `test_approve_refuses_fail_without_override`: exit code 1 and stage unchanged; with `--override` → `approved`.
  - `test_gdoc_prompt_reported`.
- [ ] **Step 2: Run** `python3 -m pytest -q tests/test_batch_cli.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): batch preflight CLI`.

### Task 7: Render dispatch (Modal + Colab overflow)

**Files:**
- Create: `pipeline/batch_render.py`
- Modify: `pipeline/config.py:56` (`MODAL_EST_COST_PER_EP_USD = 0.77`), add `measured_cost_per_ep(spend_log_path, n=10, default=MODAL_EST_COST_PER_EP_USD) -> float` (mean of the last n episode entries of `_logs/modal_spend.json`)
- Modify: `scripts/batch.py` (subcommands `render`, `status`, `collect`)
- Test: `tests/test_batch_render.py`

**Interfaces:**
- Consumes: `check_modal_budget`, `record_modal_spend`, `VOL_SOURCES_NAME`, `VOL_OUTPUTS_NAME` (`pipeline/modal_app.py`); `channel_output_filename`, `PROTECTED_EPISODES`, `MODAL_MONTHLY_BUDGET_USD` (`pipeline/config.py`).
- Produces:
  - `split_budget(episodes: list[str], spent: float, cap: float, per_ep: float) -> tuple[list[str], list[str]]` (Modal list = as many as fit with `spent + k·per_ep <= cap`, rest Colab; order kept).
  - `class Runner` protocol: `run(argv: list[str]) -> tuple[int, str]`; default `SubprocessRunner` (no shell).
  - `submit_modal(ep: str, folder: str, gpu: str, runner, sleep=time.sleep) -> str` — `modal volume put outframe-sources <folder> /<name>` then `modal run --detach pipeline/modal_app.py --episode EP --gpu GPU --force --source-folder <name>`; returns the `ap-…` id parsed from output (`r"ap-[A-Za-z0-9]+"`); on output containing `RESOURCE_EXHAUSTED` retries after 120, 240, 480, 960 s, then raises `SubmitError`.
  - `render_batch(state, gpu="L40S", max_parallel=4, runner=..., spend_log=...) -> dict` — takes `clip_checked` episodes not protected, splits budget, submits up to `max_parallel` Modal ones (stage `rendering`, stores `app_id`, `submitted_at`), writes `_batch/colab_queue.txt` and returns `{"modal": [...], "colab": [...], "colab_episodes_line": "3D-31 3D-32", "warn_80": bool}`. Episodes already `rendering`/`rendered` are skipped. Running `render` again submits the next queued Modal ones while fewer than `max_parallel` are `rendering`.
  - `poll(state, runner) -> dict[ep, str]` — `modal app list --json`; app `state` `"stopped"` + final mp4 on `modal volume ls outframe-outputs /<name> --json` → `done`; stopped without mp4 → `failed`; else `running`.
  - `collect(state, runner, spend_log) -> dict` — Modal `done` → `modal volume get outframe-outputs /<name> <batch_dir>` then verify the four files (`channel_output_filename(ep,"modal","L40S")`, quality-summary, frame-qc, render-manifest) exist, `record_modal_spend(spend_log, ep, gpu, elapsed_sec from quality-summary)`, stage `rendered`; Colab episodes become `rendered` when `channel_output_filename(ep,"colab")` exists in the folder.
- [ ] **Step 1: Tests** with a `FakeRunner` recording argv and returning scripted outputs:
  - `test_split_budget_exact_cap`: spent 28.46, cap 30, per_ep 0.77 → 2 Modal (28.46+1.54=30.00), rest Colab; spent 28.47 → 1 Modal.
  - `test_split_budget_new_month_no_log`: spend log missing → spent 0.
  - `test_submit_parses_app_id`; `test_submit_backoff_then_success` (first two outputs contain `RESOURCE_EXHAUSTED`, sleeps recorded `[120, 240]`); `test_submit_gives_up_after_4`.
  - `test_render_never_double_submits`: call `render_batch` twice → each episode submitted once.
  - `test_render_respects_parallel`: 6 episodes, max 4 → 4 `rendering`, 2 waiting; after poll marks 1 done, next call submits 1.
  - `test_protected_never_submitted`: `3D-13` in batch → not in argv.
  - `test_argv_no_shell_with_chinese_names`: folder `3D-31-布偶 猫` passed as one argv element.
  - `test_collect_modal_and_colab`.
- [ ] **Step 2: Run** `python3 -m pytest -q tests/test_batch_render.py` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): detached Modal batch render with Colab overflow`.

### Task 8: Batch report

**Files:**
- Create: `pipeline/batch_report.py`
- Modify: `scripts/batch.py` (subcommand `report`)
- Test: `tests/test_batch_report.py`

**Interfaces:**
- Consumes: state; per-episode `quality-summary.json` from the folder (both channel names).
- Produces: `build_report(state) -> dict` and `render_report_md(report: dict) -> str`; `report` writes `_batch/批次报告.md` and `.json`.
  - Summary keys: `episodes, rendered, pass_rate, first_pass_rate` (rendered episodes whose history never contains `rejected` and no gate was re-run after a FAIL), `modal_usd`, `colab_episodes`, `needs_review: [{"ep","reasons"}]`.
  - Per-episode row: `ep, frame, prompt, clip` verdicts, `gate` (`quality_gate.status`), `visible_suspects`, `delivery_pop_flicker`, `floating_blob_frames`, `channel`, `elapsed_min`, `usd`, `needs_review` (true when any gate WARN/FAIL, quality gate not PASS, or an override exists; reasons listed).
  - Markdown: summary table first, then "需要人看" list, then the per-episode table.
- [ ] **Step 1: Tests:** `test_report_counts` (3 episodes: one clean, one with clip WARN, one rejected → `rendered==1`, `first_pass_rate` 1/3, `needs_review` contains the WARN one); `test_report_md_has_sections` (strings `需要人看` and the episode ids).
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): batch report`.

### Task 9: Determinism and stage fingerprints

**Files:**
- Create: `pipeline/repro.py`
- Modify: `scripts/outframe_render.py` (call `enable_determinism(seed)` before Stage 1; record `fingerprints` into `render-manifest.json`)
- Test: `tests/test_outframe_v420.py`

**Interfaces:**
- Produces:
  - `REPRO_SEED = 20261206`
  - `enable_determinism(seed: int = REPRO_SEED) -> dict` — sets `PYTHONHASHSEED`-independent seeds (`random`, `numpy`, `torch`, `torch.cuda`), `torch.backends.cudnn.benchmark=False`, `torch.backends.cudnn.deterministic=True`, `torch.use_deterministic_algorithms(True, warn_only=True)`, `os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")`; returns the applied settings (works without CUDA).
  - `fingerprint_array(a: np.ndarray, q: int = 8) -> str` — sha256 of the array quantised to `q` bits after rounding (so bit-level float noise below 1/2^q does not change it); `fingerprint_dir(path: str, pattern: str) -> str` over sorted files' quantised contents.
  - Manifest key `fingerprints`: `{"stage1b_base": ..., "matte_pha": ..., "depth": ..., "final_alpha_preview": ...}`.
- [ ] **Step 1: Tests:** `test_enable_determinism_cpu` (returns `cudnn_deterministic=True`, env var set); `test_fingerprint_stable_under_tiny_noise` (array + 1e-6 noise → same hash; + 0.05 → different); `test_fingerprint_dir_order_independent_of_listing`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement; wire into the render (manifest only, no behaviour change).** **Step 4: Run** the new tests + `tests/test_outframe_v419.py` → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): deterministic mode and stage fingerprints`.

### Task 10: Delivery floating-blob cleanup + gate

**Files:**
- Modify: `pipeline/qc.py` (new function; `evaluate_episode_quality_gate` reason), `scripts/outframe_render.py` (`_render_delivery`: apply before compositing the delivery frame)
- Test: `tests/test_outframe_v420.py`

**Interfaces:**
- Consumes: `measure_floating_blobs`, `anchored_outframe_keep`.
- Produces: `remove_floating_outframe_blobs(alpha_hi: np.ndarray, region_hi: np.ndarray, k: float, min_px: int = 120) -> tuple[np.ndarray, int]` — zeroes alpha components over the frame region that are not joined to the subject inside the window and whose area (REF px, scaled by `k²`) is below `min_px`; returns cleaned alpha and removed px. Gate: new reason `delivery_floating_blob_frames:N>0` when `delivery_qc.floating_blob_frames` (measured after cleanup) is non-empty.
- [ ] **Step 1: Tests:** `test_blob_removed` (subject joined across the frame edge + a separate 40 px dot over the frame → dot gone, subject kept); `test_large_detached_piece_kept` (detached 2000 px piece kept); `test_gate_flags_remaining_blobs`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): remove floating out-of-frame specks at delivery`.

### Task 11: Golden bench grey zone

**Files:**
- Modify: `scripts/golden_bench.py` (`evaluate_sample`, `render_markdown`, `main`)
- Test: `tests/test_outframe_v420.py`

**Interfaces:**
- Produces: `GREY_MARGIN = {"visible_suspects": 3, "worst_window": 0.3}`; `evaluate_sample` returns verdict `"rerun"` when the only failing rules are within the margin of their threshold (e.g. visible suspects 13–15 against ≤12; worst 1 s window 7.7–8.0 against ≥8.0); `check` prints the `modal run --detach` command for each `rerun` sample; overall verdict is `RERUN` instead of `FAIL` when every failure is `rerun`.
- [ ] **Step 1: Tests:** `test_grey_zone_visible_suspects` (13 → `rerun`; 16 → `fail`); `test_overall_rerun`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `feat(v4.20): golden bench grey zone`.

### Task 12: Docs, version, CI, full suite

**Files:**
- Modify: `SKILL.md` (Division of Labor + Steps 1–3 follow spec §5 order; prompt saved as plain-text `3D-XX-视频提示词.md`; timecode standard line), `README.md` ("What's New"), `CHANGELOG.md`, `docs/UPDATE_LOG.md` (author, version, files, rollback point `50c64e3`), `pipeline/__init__.py` (`4.20.0`) and version asserts in tests, `.github/workflows/cpu-regression.yml` (add the new test files)
- [ ] **Step 1:** Update docs; add to SKILL.md the note that 总规范 V2.0 §三.1 timecodes must be changed to the v4.19 standard (outside the repo).
- [ ] **Step 2: Run** the whole suite in the background: `python3 -m pytest -q -p no:cacheprovider tests` → all pass (≈13 min).
- [ ] **Step 3: Commit** `feat(v4.20.0): batch production tooling` and push to main: `git -c push.negotiate=true push origin HEAD:main`; `gh run watch` → success.

### Task 13: Calibration on real data (no GPU)

**Files:**
- Create: `docs/calibration/2026-12-v420-preflight.md`
- Modify: `pipeline/rules_3d.py` only if calibration requires it (each change noted in the doc and UPDATE_LOG)
- [ ] **Step 1:** Download from Drive `3D-10`…`3D-19` first frames and prompt docs (export prompt Google Docs as text into a scratch batch folder named `3D-XX-视频提示词.md`), plus the four golden sources; run `check-frames`, `check-prompts`, `check-clips` (clips that exist) on CPU.
- [ ] **Step 2:** Compare with eyeballed judgement; acceptance: every FAIL matches a visible problem, WARN rate ≤ 30%. Record a table per episode.
- [ ] **Step 3:** Adjust thresholds if needed, re-run, commit `chore(v4.20): calibrate preflight thresholds`, push to main.

## Deferred (needs a GPU diagnosis first)

Spec §4.9 item 1 (out-of-frame retraction limit and hysteresis) is not planned as code here. The G01 run-to-run difference starts before auto-repair (13 vs 22 initial suspects), and the cause (matte, depth or the anchored gate) is not yet known; a limiter written blind could add ghosts. Task 9's fingerprints make the cause findable: after this plan ships, render G01 twice on Modal (≈ $1.6), compare `fingerprints` stage by stage, then write a follow-up plan for the limiter against the stage that diverges.
