# Modal Serverless 渲染通道部署与操作指南（OutFrame-GG v4.17.0）

本文档说明如何配置、部署和使用 Modal Serverless 渲染通道。原设计为第三通道（Colab L4 主力 -> Kaggle T4 溢出 -> Modal 补位）；按 2026-12-01 选卡决定，Modal 现为首选通道、第一选择 L40S（见 `docs/gpu-channels.md`）。

> **v4.16 提醒**：源片低于 1080p 时，Stage 1b 用 SeedVR2 生成底片（L40S / L4 走 `3b_fp16` 档），每集 GPU 时间与费用明显增加，且每个新容器都要重新下载约 7 GB SeedVR2 权重；每集函数超时已从 1 小时提到 2 小时。想省额度的集数在 `outframe_config.json` 写 `"sr_engine": "realesrgan"`。

---

## 1. 账号与额度基线（2026-11-30 核实）

- **登录方式**：Google 登录（`354140945+gavin-gu-oss@users.noreply.github.com`），工作区 `gavin409477287`，Starter 套餐（已绑卡）。
- **免费额度**：每月 **$30** 计算额度，按月重置（每月 1 号刷新，不累计、不滚存）；仅覆盖计算（Functions / Sandboxes），不覆盖 Model APIs。
- **硬上限守卫**：
  - Modal 控制台 Usage Limit 已锁定为 **$30**（禁止自动上调）；
  - 代码层 `pipeline/modal_app.py` 与 `drivers/modal-run-batch.py` 双重检查 `_logs/modal_spend.json`，月度估算支出达到 `$30.00` 时硬阻断提交，确保**零追加支出**。
- **GPU 费率（按秒计费，$/小时）**：
  - `L4 24GB`：`$0.80/hr`（主力，约 37 小时/月；单集 10s 视频约 25–35 分钟，约 `$0.30–$0.50`/集）
  - `A10 24GB`：`$1.10/hr`（备用）
  - `T4 16GB`：`$0.59/hr` | `L40S 48GB`：`$1.95/hr` | `A100 40GB`：`$2.10/hr` | `A100 80GB`：`$2.50/hr` | `H100 80GB`：`$3.95/hr`
- **Starter 限额**：3 席位、250 容器、10 GPU 并发、1 TiB/月免费出站、1 TiB Volumes 免费、日志保留 1 天；默认抢占式计费（不开启非抢占 3x 或区域锁定 1.15–1.75x）。

---

## 2. 环境初始化（一次性）

```bash
# 1. 安装 Modal CLI
pip install modal

# 2. 登录绑定 gavin409477287 工作区
modal setup

# 3. 创建 3 个持久化 Volume（1 TiB 免费）
modal volume create outframe-sources
modal volume create outframe-outputs
modal volume create outframe-bgm

# 4. 上传 BGM 曲库到 outframe-bgm
modal volume put outframe-bgm "/path/to/_BGM库" /

# 5. 部署 OutFrame-GG v4.10.0 Modal 应用
modal deploy pipeline/modal_app.py
```

---

## 3. 日常批量渲染

### 3.1 干跑检查（不产生任何费用）
```bash
python3 drivers/modal-run-batch.py \
  --episodes 3D-08 3D-09 3D-10 \
  --base-dir "/path/to/裸眼3D大系列-第一批25条" \
  --bgm-dir "/path/to/_BGM库" \
  --gpu L4 \
  --dry-run
```

### 3.2 正式提交（直出模式 + 12D 质检 + BGM 混音）
```bash
python3 drivers/modal-run-batch.py \
  --episodes 3D-08 3D-09 \
  --base-dir "/path/to/裸眼3D大系列-第一批25条" \
  --bgm-dir "/path/to/_BGM库" \
  --gpu L4
```

### 3.3 产物命名与共存规则
- Modal 产物自动加 `-Modal-<GPU>` 后缀，例如：
  - `3D-08-最终剪辑版-B块-Modal-L4.mp4`
  - `3D-08-封面底图-Modal-L4.jpg`
  - `3D-08-render-manifest-Modal-L4.json`
  - `3D-08-frame-qc-Modal-L4.json`
- 若同集后续由 Colab 重出正式版（无后缀 `3D-08-最终剪辑版-B块.mp4`），以 Colab 版为基准，**严禁删除**既有 Modal / Kaggle 副本。
- 已审核通过的保护集（`3D-01/02/03/04/05/06/07/13`）默认自动跳过，绝不覆盖。

### 3.4 黄金样片回归（v4.17.0）
- 黄金样片放在 `outframe-sources` 卷的 `/_golden/<样片文件夹>/`，不放在顶层，日常渲染的默认查找不会进入 `_golden`，两边互不干扰。
- 上传：`python3 scripts/golden_bench.py stage --src <云盘下载目录> --out ./golden_stage` 会先校验 sha256，再打印每个文件夹的 `modal volume put` 命令。
- 渲染：`python3 scripts/golden_bench.py plan --gpu L40S` 打印命令，形如 `modal run pipeline/modal_app.py --episode 3D-25 --gpu L40S --force --source-folder '_golden/3D-25-G01-短毛浅色-触框爪'`。`--source-folder` 指定后，缓存目录也按样片文件夹区分。
- 产物写到 `outframe-outputs` 卷的 `/<样片文件夹>/`，下载后用 `golden_bench.py check` 对照验收规则与基线。说明见 `golden/README.md`。

---

## 4. 抢占重试与断点续跑

- `pipeline/modal_app.py` 已配置 `timeout=7200`（v4.16.2 起，原为 3600）、`retries=modal.Retries(max_retries=2, initial_delay=15.0, backoff_coefficient=2.0)`，并将 Stage 1–4 缓存挂载到 `/vol/outputs/_cache/<ep>`（`--keep-cache`）。
- 若容器被抢占中断，重试时自动命中已完成 Stage 的磁盘缓存，无需重跑已完成的 GPU 阶段；单集通过 QC 并提交 Volume 后自动清理该集缓存。

## Migrating from the pre-rename "Plan B" names (v4.13.0)

Volumes are renamed in place with the official Modal CLI, so sources, outputs and caches are kept:

```bash
modal volume rename planb-sources outframe-sources
modal volume rename planb-outputs outframe-outputs
modal volume rename planb-bgm     outframe-bgm
modal deploy pipeline/modal_app.py        # deploys the new app name `outframe-gg`
```

Stop the old `planb-naked-eye-3d` app in the Modal dashboard if it is still deployed. Episode folders may keep
`planb_config.json` (still read, with a warning); `python3 drivers/migrate_legacy_names.py --base-dir <folder> --apply`
renames them to `outframe_config.json` without overwriting anything.

