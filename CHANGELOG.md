# Changelog

All notable changes to `naked-eye-3d-pipeline` (Plan B GPU post-production pipeline) are documented here.

---

## [4.5.0] - 2026-11-29

### 问题根因（从 Google 云盘 `_planb_batch_state.json` 实证定位）

`v4.4.0` 在 Google Colab L4（Python 3.13）连跑 `3D-03 + 3D-06` 约 14.5 分钟后返回 `Exit code: 1` 且单元格无输出，经核查 `_planb_batch_state.json` 与源码，确认**并非主进程被 Linux OOM Killer 杀死（否则返回码应为 `-9` / `137`）**，而是由以下 3 个确定性问题叠加导致：

1. **Colab 吞掉子进程全部输出**：`PlanB_Colab_Runner.ipynb` Cell 3 使用裸 `subprocess.run(cmd)`，Jupyter/Colab 不会将子进程底层 OS fd 1/2 转发到单元格输出，导致所有 `[PROOF]` / `[HEARTBEAT]` / Python Traceback 全部不可见，最终只打印父进程的 `Exit code: 1`。
2. **Colab Python 3.13 下 `omegaconf` 内存/磁盘版本撕裂崩溃**：Colab 预装了 `omegaconf 2.4.0`，`v4.4.0` 的 `ensure_dependencies()` 先用 `__import__("omegaconf")` 将 `2.4.0` 加载进 `sys.modules`，随后安装 `hydra-core 1.3.x` 时 `pip` 将磁盘上的 `omegaconf` 降级覆写为 `2.3.0`。Stage 3 解析模型配置 `${model.embed_dim}` 时，内存中的 `2.4.0` 尝试懒加载 `omegaconf.vendor.antlr4.LL1Analyzer` 失败，直接抛出 `ModuleNotFoundError`。
3. **`MatAnyone2` 安装失败且报错被吞**：`pip install --no-deps git+...` 在 Python 3.13 下触发 `hatchling` 构建失败，`ensure_dependencies()` 又用后续 `ModuleNotFoundError` 覆盖了原始安装报错；而 `MatAnyone2` / `MatAnyone1` 实际均为 100% 纯 Python 代码库，无需走 wheel 构建。

### 架构升级（替代“50 帧硬切片”，零画质损失 + 恒定 O(1) 内存）

针对内存防爆与断点续跑需求，**刻意不采用“每 50 帧清零状态硬切片”**（硬切片会破坏 `MatAnyone2` 的时序记忆导致每 2 秒毛发边缘跳变，并破坏 `Video-Depth-Anything` 全局深度 `scale/shift` 尺度导致破框时机算崩），而是落地 **「Stage 级子进程物理隔离 + 整集连续流式落盘 + Stage 磁盘缓存」**：

- **Stage 级子进程物理隔离（`--run-stage stage1..stage5`）**：
  - Stage 1（1080P 源片复用 / 批量 `RealESRGAN_x2plus` FP16 超分，默认 `batch=4` 并在 CUDA OOM 时自动降级 `batch=1`）
  - Stage 2（`BiRefNet` 1024 FP16 首帧锚点）
  - Stage 3（`MatAnyone2` / `MatAnyone1` **整集连续流式推理**，不再在 RAM 中分配 `(N, 1920, 1080)` 数组，每帧无损对齐后直接流式写入磁盘 `pha/00000.png..`，主机内存恒定有界；同时**默认关闭静默回退到高内存上游 `process_video`**，需显式 `--allow-upstream-matting-fallback` 才启用）
  - Stage 4（`Video-Depth-Anything-Small` FP16 以 `max_res=960`（9:16 精确半分辨率 `540×960`，短边 `>= 518` 匹配 ViT 输入且省 ~44% 内存）运行，流式读取磁盘 `pha/*.png` 单遍算出 `z_med`/`z_p90`，仅落盘轻量的 `stage4_depth.json` 并立即删除原始 `depths.npy`；配置了 `pop_t` 时继续跳过）
  - Stage 5（**纯轻量 CPU 独立子进程**，0 VRAM 占用、恒定 `< 300 MB` RAM，逐帧读 1 帧 1080P 原片 + 1 帧磁盘 `pha/*.png`，1080P 精度绘制破框线/边框与去色溢、直通 `ffmpeg` 编码、3:4 封面评分、硬 QC 与完整产物原子投递）
  - 每个 Stage 退出后由操作系统 100% 回收全部 RAM、VRAM 与 CUDA 分配器碎片，杜绝跨阶段、跨集内存累积。
- **Stage 级磁盘缓存与断点续跑（`--cache-dir` / `--keep-cache` / `--clear-cache`）**：
  - 按 `source_sha256 + 模型/配置指纹` 生成分阶段缓存键（`stage1..stage4`）。修改 `pop_t`、`pop_trigger`、`tech`、BGM 或 QC 失败重跑时，已完成的 Stage 1–4 秒级命中缓存跳过，不再重烧 GPU；
  - 单集失败时**自动保留缓存**以便 `--only-failed` 断点续跑；单集成功投递云盘后自动清理本地缓存（除非指定 `--keep-cache`），防止 25 集批跑撑爆 Colab 本地盘。
- **Colab Python 3.13 依赖与安装修复**：
  - `ensure_dependencies()` 改用 `importlib.util.find_spec` 检查缺包（不提前污染 `sys.modules`），一次 `pip install` 统一解析版本；并在全新子进程中自检 `OmegaConf` `${...}` 插值，异常时自动重装修复；
  - 直接 `git clone` 并检出锁定提交的 `MatAnyone2`（`0079197`）与 `MatAnyone`（`e5ddc53`）源码目录注入 `sys.path` / `PYTHONPATH`，彻底绕开 `hatchling` 构建失败，且分别完整保留 clone 报错与 import 报错。
- **全链路可观测性（Colab 实时日志 + 5 秒资源探针）**：
  - `PlanB_Colab_Runner.ipynb` Cell 3 改为 `python -u` + `subprocess.Popen(stdout=PIPE, stderr=STDOUT)` 实时逐行打印到单元格，并同步 `tee` 写入云盘 `_planb_run_{ts}.log`；
  - 新增内置 `ResourceMonitor`（`--monitor-log` / `--monitor-interval 5`），每 5 秒 `fsync` 落盘主机 RAM、GPU 显存/利用率、磁盘剩余空间到 `resource_monitor.txt`（并在 Cell 3 结束/异常时归档回云盘），峰值水位写入 `render-manifest.json`。
- **其他细节优化**：
  - 技法 A 纯黑边跳过无效的阴影高斯模糊（结果逐像素一致，合成提速）；
  - 新增离线回归测试 `tests/test_plan_b_v45.py`（覆盖 `DiskMatteSource`、Stage 缓存键与断点命中、真实子进程 `--run-stage stage1/stage5` 端到端集成、`ResourceMonitor`、依赖卫生与 Notebook 实时日志检查），接入 GitHub Actions `cpu-regression`。

---

## [4.4.0] - 2026-11-29

- 实测源片 Preflight（`ffprobe` + 首尾帧解码检查），`planb_config.json` 与源片冲突在烧 GPU 前即中止；制作笔记不再覆盖渲染参数。
- 硬 QC 增补真实视频流帧数校验、真实破框面积与持续时长校验（Tech E 走自然遮挡规则）。
- 完整音频滤镜图（兼容无音轨/短 BGM 循环/精确对齐时长去 `-shortest`/`alimiter` 关自动增益设 `-3 dB`、AAC 后复测 True Peak）。
- 统一单层 RGBA 虚拟边框模型（修复 Tech D 拍立得内描边与 Tech F2 取景框白线被削半、Tech C 软边去重、Tech F1 抗锯齿圆角）。
- 流式 `MatAnyone` 推理（去除全片 float32 张量与无用 `fgr` 产物）、色彩感知 `stabilize_alpha`、内部小洞填补、衰减式小连通域保留、多触发候选（`median`/`p90`/`border_touch`/`pop_t`）、动态 3:4 封面选框与框内计分、完整产物集原子投递、`--only-failed` 与 `render_key` 复用。

## [4.3.0] - 2026-11-29

- 无损 PNG matte 读取（替换有损 `quality=7` `_pha.mp4`）、Forte & Pitié blur-fusion 前景去色溢、温和 `refine_alpha`、迟滞状态机消除弹出闪烁、原生 1080p 跳过 Real-ESRGAN、弹出状态切换次数硬 QC。

## [4.2.0] - 2026-11-29

- 对象级平滑深度弹出门控 + 连通域杂点清理。

## [4.1.x] - 2026-11-28

- 禁用 Colab T4（强制 L4 起步，L4 两次不可用才降级 A100）；`1088 -> 1080` matte 宏块对齐；硬 QC + staging 原子投递；`torchvision.io.read_video` 兼容垫片；版本锁定与 `render-manifest.json`。
