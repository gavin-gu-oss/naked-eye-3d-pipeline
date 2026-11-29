# GitHub 更新留痕记录（Update Audit Log）

> **硬性规范（2026-11-29 确立）**：每次向本仓库推送更新前，必须在本文件顶部追加一条留痕记录，完整填写以下字段：
> - **更新时间**（北京时间 `YYYY-MM-DD HH:MM`）
> - **更新人**（执行者及审批/提出人）
> - **版本 / Commit**
> - **更新内容**（具体改了什么）
> - **更新原因**（为什么改、解决了什么问题）
> - **变更文件**（涉及路径）
> - **影响范围与回滚点**（是否影响云盘已成片、Notebook、CI 或历史参数）
> - **验收状态**（单测 / CI / Colab L4 实跑情况）

---

## 留痕总表（按时间倒序）

### [2026-11-29 16:40] v4.6.0 完整代码落地：手法收敛 A/F + 全帧 100% 复核 + 按帧序号修复 + `-16 LUFS` 响度规范化
- **更新时间**：2026-11-29 16:40（UTC+8）
- **更新人**：Gemini（按Gavin Gu拍板设计与完整实施）
- **版本 / Commit**：`v4.6.0`（基于 `fbc7249` 提交并推送至 `main`）
- **更新内容**：
  1. **手法收敛与 25 集重排**：`scripts/plan_b_render_v4.py` 仅保留 `A` / `F1` / `F2`，彻底删除 `B` / `C` / `D` / `E` 分支及冗余辅助函数，落地 25 集重排表（A 13 / F1 11 / F2 1）。
  2. **全帧 100% 程序化硬扫与编号复核包**：Stage 5 逐帧审计全部 `0..N-1` 帧输出 `{ep}-frame-qc.json`（5 项指标：`alpha_flicker` / `fg_area_jump` / `border_ghosting` / `floating_blob` / `pop_drop`），生成 6 张 `8×5` 带 `#000`–`#239` 序号的全帧复核接触表（`{ep}-全帧复核/sheet_*.jpg`）及疑似问题帧原分辨率 `[Raw | Alpha | Composited]` 三联诊断图。
  3. **按问题帧序号定点修复与修图缓存**：新增 `frame_fixes.json` 解析与 7 种定点修复动作（`interpolate_alpha`、`tighten_edge`、`fill_holes`、`override_pop`、`re_segment_birefnet`、`replace_alpha`、`replace_frame`），新增 `--export-review-cache`（持久化 Stage 1–4 缓存与 `pha.tar`）及 `--patch-frames`（免重跑 Stage 1–4，纯 CPU 秒级局部修复）。
  4. **音频响度统一**：`build_audio_args` 默认接入 `-16 LUFS` 响度规范化 + `-3 dB` 硬限幅器，解决 `3D-07` 音量偏热（`-2.8 dBTP`）问题。
  5. **测试、CI、Notebook 与文档留痕**：更新 `tests/test_plan_b_v41/v44/v45.py`，新增 `tests/test_plan_b_v46.py` 并接入 `.github/workflows/cpu-regression.yml`；更新 `notebooks/PlanB_Colab_Runner.ipynb`、`CHANGELOG.md`、`README.md`、`docs/v4.6.0-requirements.md`、`docs/v4.5.0-usage-issues.md` 及本留痕台账 `docs/UPDATE_LOG.md`。
- **更新原因**：
  1. 解决原 `2fps` 抽样质检漏帧误差大、以及「每 2 秒一组按时间修图」粒度过粗易误伤正常帧的问题；
  2. 清理已放弃的 B/C/D/E 手法死代码，收敛维护成本并提升 A/F 全帧精检准确率；
  3. 统一 25 集听感音量（修复 `3D-07` 偏热）；
  4. 建立每次 GitHub 更新必记的文档留痕机制。
- **变更文件**：
  - `scripts/plan_b_render_v4.py`
  - `notebooks/PlanB_Colab_Runner.ipynb`
  - `tests/test_plan_b_v41.py`、`tests/test_plan_b_v44.py`（已自动引入 v4.5/v4.6 全套测试供 CI 执行）、`tests/test_plan_b_v45.py`、`tests/test_plan_b_v46.py`
  - `CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`、`docs/v4.6.0-requirements.md`、`docs/v4.5.0-usage-issues.md`
- **影响范围与回滚点**：核心渲染管线升级至 `v4.6.0`（破坏性移除 B/C/D/E 手法；不影响云盘已成片文件）；回滚点 `fbc7249`（v4.5.0 + 需求文档基线）。
- **验收状态**：本机 `py_compile` 全量脚本/测试及 Notebook 编译通过；推送后由 GitHub Actions `cpu-regression` 自动执行全套 4 份离线回归测试（含端到端 `--export-review-cache` + `--patch-frames`）。

---

### [2026-11-29 15:00] 补录 v4.5.0 实跑问题清单与 v4.6.0 初版需求文档
- **更新时间**：2026-11-29（对应提交 `fbc7249`）
- **更新人**：Muse 2 号（按Gavin Gu看片反馈记录）
- **版本 / Commit**：`fbc7249`（基线 `d37d5ff`）
- **更新内容**：
  - 新增 `docs/v4.5.0-usage-issues.md`，汇总 2026-11-29 v4.5.0 两轮实跑（`3D-03/06` 与 `3D-07/08/09/10/13`）的 16 项使用与代码观察。
  - 新增 `docs/v4.6.0-requirements.md`，记录仅保留手法 A 与 F（删除 B/C/D/E）、25 集重排表及初版每 2 秒修图设想。
- **更新原因**：沉淀 v4.5.0 实跑暴露的驱动、渲染、黑框细节及代码冗余问题，作为 v4.6.0 规划输入。
- **变更文件**：
  - `docs/v4.5.0-usage-issues.md`
  - `docs/v4.6.0-requirements.md`
- **影响范围与回滚点**：仅文档新增，无代码与产物影响；回滚点 `d37d5ff`。
- **验收状态**：已推送至 `origin/main`（`fbc7249`）。

---

### [2026-11-29] v4.5.0 阶段隔离磁盘缓存、Colab Python 3.13 修复与全链路可观测性
- **更新时间**：2026-11-29（对应提交 `d37d5ff`）
- **更新人**：Gavin Gu / Gemini
- **版本 / Commit**：`v4.5.0` / `d37d5ff`
- **更新内容**：落地 Stage 1–5 子进程物理隔离、`pha/00000.png..` 磁盘流式无损遮罩缓存、Colab Python 3.13 `omegaconf` 与 `MatAnyone2` 纯源码加载修复、实时日志流式输出与 5 秒资源探针。
- **更新原因**：彻底解决 v4.4.0 在 Colab L4 连跑时的日志吞没、`omegaconf` 版本撕裂崩溃及跨阶段内存累积问题。
- **变更文件**：`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v45.py`、`CHANGELOG.md` 等。
- **影响范围与回滚点**：核心渲染管线升级，已通过离线回归测试及 Colab L4 实跑（7 集全部 `passed`）；回滚点 `cce5fba`。
- **验收状态**：CI 回归通过 + Colab L4 实跑 7 集通过（3D-03/06/07/08/09/10/13）。
