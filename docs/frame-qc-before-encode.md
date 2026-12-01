# 需求：合成视频前逐帧质检（先审帧、再编码）

> 状态：**仅记录、未实施**（用户 2026-12-01 提出）。本文只记录需求与代码依据，不改任何管线代码。
> 版本：v4.11.1 现行 · 记录日期：2026-12-01

## 1. 背景

用户反馈：后面几集（3D-08 起批次）质量比前面几集差。现行流程是整集渲染完、合成视频后才做 12D 机器质检与（按需）全帧终审，问题帧在成片里才被发现，返修要重跑 Stage 5。

用户要求：**在合成视频之前，对每一帧图先做质检**，有问题的帧先修掉 / 先拦下来，不要等整集视频合成完才发现。

## 2. 结论先行：做得到，不用先渲染完再拆帧

用户的疑问是“是不是做不到、是不是要先渲染完才能拆分每一帧图”。代码核实结论：**做得到，不需要先渲染完再拆帧**。原因：

- 合成帧在写进 ffmpeg 之前，已经以 numpy 数组的形式存在于内存里（`comp`），逐帧质检可以直接对它做。
- 逐帧质检函数已经在循环里对每一帧跑了（见 §3），缺的只是一道“先审后写”的闸门，不是质检能力本身。
- `defer_encode` 预览模式（见 §4）已经证明了“先合成+质检全部帧、不编码，修完再编码”这条路是通的。

## 3. 代码依据（2026-12-01 核实，`scripts/plan_b_render_v4.py`）

### 3.1 合成循环：逐帧处理，comp 在内存里

`_run_composite_pass()`（约 2682–2775 行）：

```python
def _run_composite_pass(active_matte, compute_flow=True, encode_mp4=True):
    cap_up = cv2.VideoCapture(work_video)
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE) if encode_mp4 else None
    ...
    for i in range(n_frames):
        ret, fr = cap_up.read()
        alpha_f32 = active_matte.alpha(i)
        ...
        comp, _, eff_a, ov_px = composite_depth_3d(
            fr, alpha_f32, None, tech, z_thresh, border_mask=border_mask, ...)
        ...
        rec = analyze_frame_qc(          # 第 2743 行：每帧都跑逐帧质检
            i, fps, alpha_f32, prev_alpha, eff_a, border_mask, ov_px, prev_ov_px, pop_w,
            raw_bgr=fr, comp_bgr=comp, flow_warp_mae=fw_mae, ...)
        qc_recs.append(rec)
        thumbs.append(cv2.resize(comp, (REVIEW_THUMB_W, REVIEW_THUMB_H), ...))
        ...
        if proc is not None:             # 只有编码时才写 ffmpeg
            proc.stdin.write(np.ascontiguousarray(comp).tobytes())
```

要点：

- 每一帧的 `comp` 都是先合成出来、再决定写不写进 ffmpeg。`encode_mp4=False` 时根本不启动 ffmpeg 进程，帧只合成、不编码。
- `analyze_frame_qc()`（`pipeline/qc.py:239`，本文件第 152 行引入）已经在循环里对**每一帧**执行，入参就包括内存里的 `comp_bgr=comp`。12D 机器质检不是事后补的，是逐帧同步跑的。
- 每帧的缩略图已保留在内存 `thumbs` 列表里（供封面打分与终审三联图用），但**全分辨率 comp 帧目前不落盘**——这是“先审帧”要补的一块（见 §5）。

### 3.2 `defer_encode`：已有的“先审后编”模式

约 2777–2781 行：

```python
defer_encode = bool(auto_repair_on and max_repair_rounds > 0)
best_per_win, ... = _run_composite_pass(matte, encode_mp4=not defer_encode)
```

- `auto_repair_on` 且 `max_repair_rounds > 0` 时，`defer_encode=True`：第一遍只合成+质检全部帧、不编码；随后按 `summarize_frame_qc()` 的疑点清单做自动修复（`_OverlayMatteSource` 修 matte、重算疑点帧，约 2808–2920 行），修完再重跑合成并编码。
- 这就是“先审帧、再编码”的现成骨架：**新需求不需要发明新架构，只需要在这个骨架上加一道“帧级放行闸门”**。

### 3.3 已有的相关机制（复用，不重造）

- `--export-review-sheets`（CLI 默认关，Python API 默认开）：只在成品不合格时才导出全帧编号接触表与疑点三联图（v4.9.0 定）。
- `_review_cache/`：Stage 1–4 缓存落盘，`--patch-frames` 可只重跑 Stage 5 修指定帧，不用整集重算。
- `summarize_frame_qc()`：汇总全部 `frame_qc_records`，给出 `suspect_details`（疑点帧清单）、`overall_grade`、12D 均分/最低分。

## 4. 实施思路（待定方案，不实施）

以下为记录的候选做法，具体方案等用户 / Neon 定：

**A. 帧级放行闸门（推荐方向）**：在 `_run_composite_pass` 循环里，`analyze_frame_qc()` 返回后先判 `rec` 是否过关；不过关的帧暂不写进 ffmpeg（记入待修清单），过关的帧才写。整集跑完后，对待修帧应用修复（复用现有 `apply_frame_alpha_fixes` / `apply_frame_comp_fixes` 或 `_review_cache` + `--patch-frames`），再补写。优点：不用等整集跑完才发现问题；缺点：要改写帧顺序的流式写入逻辑（ffmpeg stdin 是顺序流，跳帧后补写需重排或二次编码）。

**B. 复用 `defer_encode` 先审后编**：把“预览审计”变成默认前置步骤——第一遍 `encode_mp4=False` 跑完，全集 240 帧的 QC 结果先汇总；疑点帧修完后，第二遍才编码。优点：零新架构，现成的 `defer_encode` + 自动修复闭环直接可用；缺点：每集要多跑一遍合成（Stage 5），耗时约翻倍（以 L4 / A100 实测的单集时间为准）。

**C. 全分辨率 comp 帧落盘 + 离线审**：在循环里把每帧 `comp` 按帧号存 PNG/JPG 到 `_review_cache/frames/`，编码前先由质检（机器 12D 或人工抽查）过一遍，全部过关才编码。优点：帧级证据可留存、可人工复核；缺点：240 帧 × 1080×1920 落盘占磁盘、费 IO。

**共同约束**：

- 质检标准沿用现有 12D 机器质检（`analyze_frame_qc` + `summarize_frame_qc`）与质检第一原则（动物主体抠图完整且在遮盖层上面，优先于一切；用户看片判定高于技术质检）。
- 音频淘汰项已降为参考项（2026-11-30 定），帧级质检不碰音频。
- 文件名/文件夹纯品种命名；版本号升一位并记入 `UPDATE_LOG.md`。

## 5. 与用户原问题的对照

| 用户原问题 | 核实结论 |
|---|---|
| 是不是做不到这一点？ | 做得到。comp 帧在内存里、逐帧 QC 已在循环里跑、`defer_encode` 已有先审后编骨架。 |
| 是不是要先渲染完，才能去拆分每一帧图？ | 不用。合成是逐帧流式进行的，每帧的 comp 在写进 ffmpeg 前就已存在；不需要先出完整视频再拆帧。 |
| 那现在缺的是什么？ | 一道“先审后写”的闸门（方案 A），或把 `defer_encode` 预览审计常态化（方案 B），或 comp 帧落盘（方案 C）。三者都是增量改动，不是重构。 |

## 6. 待定事项

- 选 A / B / C 哪种做法（或组合），等用户拍板；可先问 Neon 意见。
- 帧级过关阈值：沿用 12D 单帧评分，还是另设更严的帧级门（例如疑点帧零容忍）——待定。
- 实施前须先在单集（建议 3D-08 复核集）上验证耗时与效果，再推广到批量。
