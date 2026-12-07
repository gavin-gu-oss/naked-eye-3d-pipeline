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

### [2026-12-07 22:55] v4.28.1 Modal 提交改为 spawn，取消也记账，消失的 app 不再卡在 rendering
- **更新时间**：2026-12-07 22:55（UTC+8）
- **更新人**：Claude。依据二哈（Muse）2026-12-07 的"3D-05 重渲两次死亡 bug 报告"，Gavin Gu转交并于 22:30 同意修复。
- **版本 / Commit**：`v4.28.1`（基于 v4.28.0 `ccf9126`）
- **更新内容**：`modal_app.cli_entry` 新增 `--spawn-only`（`fn.spawn` 后打印 `[SPAWNED]` 行即返回）；`batch_render.submit_modal` 带 `--spawn-only` 并等 spawn 行，只有 app id 时报错可重提；`_recover_pending` 必须看到 spawn 行；`_run_episode_modal_impl` 捕获 `BaseException`，被取消的渲染记为 `cancelled` 并提交 Volume；`poll` 对不在列表里且无成片的 app 查 `modal app info`，存 `stop_info`。
- **更新原因**：3D-05 两次失败都因为渲染依赖提交机器上常驻的本地客户端：第一次客户端在 `.remote()` 前断开，第二次在最终编码时被取消；第一次的状态还一直显示 rendering。
- **变更文件**：`pipeline/modal_app.py`、`pipeline/batch_render.py`、`pipeline/__init__.py`、`tests/test_outframe_v4281.py`（新增）、`tests/test_batch_render.py` 与 `tests/test_batch_review_fixes.py`（假 runner 改为打印 spawn 行）、版本号断言、CI 列表、`SKILL.md`、`CHANGELOG.md`。
- **影响范围与回滚点**：只影响 `batch.py render` / `status` 的 Modal 提交与轮询；渲染本身、阶段缓存、已出成片不变。回滚到 `ccf9126`。
- **验收状态**：CI 同款单测加 Modal 相关单测共 437 项通过（含新增 13 项，跳过 1 项）；Modal 实跑待二哈重提 3D-05 验证。

### [2026-12-07 14:10] v4.28.0 系列用原色框、预算读实际账单、代码运行时挂载
- **更新时间**：2026-12-07 14:10（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 13:47 的消息："一起做吧。但我感觉白色的边框有点假，质感比较差。"
- **版本 / Commit**：`v4.28.0`（基于 v4.27.1 `c0835b7`，推送 `main`）
- **更新内容**：系列集 `frame_tone` 默认 `native`（黄金样片仍 `auto`）；`render` 预算取 Modal 账单（按小时）、流水账、`--spent-usd` 的最大值；Modal 镜像不再复制仓库，改为启动时挂载。
- **变更文件**：`pipeline/config.py`、`scripts/outframe_render.py`、`pipeline/batch_render.py`、`scripts/batch.py`、`pipeline/modal_app.py`、`pipeline/__init__.py`、`tests/test_outframe_v428.py`（新增）、`tests/test_outframe_v415.py`（自动配色测试显式写 `auto`）、版本号断言、CI 列表、`README.md`、`docs/批量生产操作手册.md`、`CHANGELOG.md`。
- **影响范围与回滚点**：新渲染的系列集一律深色框；已渲染的 3D-05 仍是白边，要换需重新渲染。回滚到 `c0835b7`。
- **验收状态**：CI 同款单测通过；Modal 上首次运行（镜像会因改动重建最后一次）待二哈验证。

### [2026-12-07 13:30] v4.27.1 collect 中文文件名误判修复
- **更新时间**：2026-12-07 13:30（UTC+8）
- **更新人**：Claude。依据二哈（Muse）2026-12-07 的 bug 报告"collect 误判两集失败 — _volume_has 的中文文件名比对失效"，Gavin Gu转交。
- **版本 / Commit**：`v4.27.1`（基于 v4.27.0 `53e4b94`，推送 `main`）
- **更新内容**：`pipeline/batch_render.py` 新增 `_unescape_name`，`_volume_has` 比对前解码字面量 `\uXXXX` 并做 NFC 规范化。
- **变更文件**：`pipeline/batch_render.py`、`pipeline/__init__.py`、`tests/test_outframe_v427.py`（新增 2 项）、版本号断言、`CHANGELOG.md`。
- **影响范围与回滚点**：只影响 `poll` 判断 Modal 输出是否存在。回滚到 `53e4b94`。
- **验收状态**：单测通过；待二哈对第二批重跑 `collect` 验证。

### [2026-12-07 11:10] v4.27.0 吸猫收尾可以铺满屏幕
- **更新时间**：2026-12-07 11:10（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 10:48 的消息："我觉得太近没关系吧，甚至铺满整个屏幕都可以啊。要不我们就极端一点，最后就直接铺满整个屏幕。"
- **版本 / Commit**：`v4.27.0`（基于 v4.26.2 `2f7f245`，推送 `main`）
- **更新内容**：原片预检画框可见度只判 7.6 秒以前；提示词预检允许收尾段写铺满；任务书收尾句改为铺满屏幕。
- **更新原因**：3D-04-R2、3D-05 都在收尾凑到满屏，被判 FAIL；Gavin Gu决定收尾可以铺满。取代 v4.24 方案①。
- **变更文件**：`pipeline/rules_3d.py`、`pipeline/source_check.py`、`pipeline/prompt_check.py`、`pipeline/__init__.py`、`docs/gemini-裸眼3D生产任务书.md`、`SKILL.md`、`tests/test_outframe_v427.py`（新增）、版本号断言、CI 列表、`CHANGELOG.md`。
- **影响范围与回滚点**：已查过的集要用 `check-clips --force` 重查才会按新规则出结果。回滚到 `2f7f245`。
- **验收状态**：CI 同款单测通过；3D-04-R2、3D-05 待 Muse 重查。

### [2026-12-07 10:50] v4.26.2 原片预检分段计时
- **更新时间**：2026-12-07 10:50（UTC+8）
- **更新人**：Claude。依据 Muse 首次实跑结果（GPU 计费 61 秒、端到端约 11 分钟）。
- **版本 / Commit**：`v4.26.2`（基于 v4.26.1 `c01fffa`，推送 `main`）
- **更新内容**：`check-clips` 分段打印上传、`modal run`、GPU 计费用时，以及是否重建镜像。只加日志，不改检查逻辑。
- **变更文件**：`pipeline/batch_render.py`、`scripts/batch.py`、`pipeline/__init__.py`、`tests/test_outframe_v426.py`、版本号断言、`CHANGELOG.md`。
- **回滚点**：`c01fffa`。

### [2026-12-07 06:45] v4.26.1 原片预检去掉 CPU 路径
- **更新时间**：2026-12-07 06:45（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 06:29 的消息："CPU 路径不要保留，直接去掉吧。"
- **版本 / Commit**：`v4.26.1`（基于 v4.26.0 `a11fa13`，推送 `main`）
- **更新内容**：`check-clips` 只走 Modal T4；删除 `--where` 和 CPU 退路；Modal 失败不记录结果、返回 1。
- **更新原因**：CPU 一集约 1 小时，留着退路会在 Modal 出问题时悄悄退回 CPU 慢跑。
- **变更文件**：`scripts/batch.py`、`pipeline/__init__.py`、`tests/test_outframe_v426.py`、`tests/test_batch_cli.py`、`tests/fake_modal.py`（新增）、版本号断言、`docs/批量生产操作手册.md`、`SKILL.md`、`CHANGELOG.md`。
- **影响范围与回滚点**：只影响 `check-clips`。回滚到 `a11fa13`。
- **验收状态**：CI 同款单测通过；Modal T4 实跑待 Muse 下一次 `check-clips`。

### [2026-12-07 06:15] v4.26.0 原片预检改到 Modal T4
- **更新时间**：2026-12-07 06:15（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 05:49 的消息："你看一下要解决这个问题"（Muse 报告 3D-04 原片预检在 CPU 上用了约 1 小时，中途机器重启白跑 58 分钟）。
- **版本 / Commit**：`v4.26.0`（基于 v4.25.0 `a1e2ad7`，推送 `main`）
- **更新内容**：
  - `check-clips` 默认把待查原片一次性交给 Modal T4（`preflight_clips_modal_t4`），模型和阈值不变。
  - 每查完一集立即保存，重启可续跑；CPU 路径打印进度和剩余时间。
  - 预检花费记入 Modal 花费日志（`kind: preflight`），不计入每集渲染成本估算。
- **更新原因**：CPU 预检一集约 1 小时，批量 10～20 集不可行；整批结束才保存，重启就全部白跑。
- **变更文件**：
  - 代码：`pipeline/modal_app.py`、`pipeline/batch_render.py`、`pipeline/config.py`、`pipeline/__init__.py`、`scripts/batch.py`、`scripts/source_preflight.py`。
  - 测试：`tests/test_outframe_v426.py`（新增），版本号断言同步到 4.26.0。
  - 文档：`docs/批量生产操作手册.md`、`SKILL.md`、`README.md`、`CHANGELOG.md`。
- **影响范围与回滚点**：只影响 `check-clips`；首帧预检、渲染、Colab 笔记本不变。已成片不受影响。回滚到 `a1e2ad7`，或临时用 `check-clips --where local`。
- **验收状态**：CI 同款单测全部通过（batch 系列 123 项、unittest 231 项）；新增 9 项单测（假 Modal runner）。Modal T4 实跑待 Muse 下一次 `check-clips` 验证。

### [2026-12-07 02:00] v4.25.0 开头钩子（方案③）与呼吸声、呼噜声必写
- **更新时间**：2026-12-07 02:00（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 01:58 的消息："一般是 720P，或者是稍微小一点……不影响。24 FPS 是没问题的。原片是有声音的，但是我觉得你的提示词说明要放进去。钩子，按照你的推荐来"。
- **版本 / Commit**：`v4.25.0`（基于 v4.24.1 `58287f6`，推送 `main`）
- **更新内容**：
  - 新增 `pipeline/hook.py` 和 `batch.py hook`，生成发布版。
  - `purr_audio` 改为 FAIL。
  - 手册、任务书、SKILL.md 同步。
- **更新原因**：
  - 钩子按方案③做：开头 2 秒同时有出框和吸猫，提高前 3 秒留存，又不剧透整个出框过程。
  - Gavin Gu要求提示词必须写明声音。
- **变更文件**：
  - 代码：`pipeline/hook.py`（新增）、`pipeline/prompt_check.py`、`scripts/batch.py`。
  - 文档：`docs/批量生产操作手册.md`、`docs/gemini-裸眼3D生产任务书.md`、`SKILL.md`、`CHANGELOG.md`。
  - 测试与 CI：`tests/test_outframe_v425.py`（新增）、`tests/test_outframe_v424.py`、`tests/test_batch_cli.py`、版本号测试、`.github/workflows/cpu-regression.yml`。
- **影响范围与回滚点**：
  - 发布版是新增文件，成片和质检不变。
  - 漏写声音的提示词从此会被退回。
  - 回滚点：v4.24.1（`58287f6`）。
- **验收状态**：全量单测 500 项通过；CI 见推送后结果。

### [2026-12-07 01:37] v4.24.1 原片生成与角色卡位置更正
- **更新时间**：2026-12-07 01:37（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 01:37 的说明："不走 flow，目前是由 muse 直接生成 10 秒的视频""角色卡可以告诉 Gemini 在什么位置……能看到""只有20秒精品走flow"。
- **版本 / Commit**：`v4.24.1`（基于 v4.24.0 `50a4ae9`，推送 `main`）
- **更新内容**：
  - 手册、任务书、SKILL.md 改为：10 秒原片由 Muse 直接生成，20 秒精品版走 Flow。
  - 补充原片生成设置。
  - 任务书新增角色卡位置表（文件名已在云盘核对）。
- **更新原因**：文档原来写的是"在 Flow 生成"和"Muse 上传角色卡"，与实际做法不符。
- **变更文件**：`docs/批量生产操作手册.md`、`docs/gemini-裸眼3D生产任务书.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`、`pipeline/__init__.py`、版本号测试
- **影响范围与回滚点**：
  - 不影响代码。
  - 回滚点：v4.24.0（`50a4ae9`）。
- **验收状态**：任务书示例测试和版本号测试通过；CI 见推送后结果。

### [2026-12-07 00:52] v4.24.0 吸猫收尾（方案①）
- **更新时间**：2026-12-07 00:52（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 的三条消息：
  - 00:13 "离人很近，人可以听到猫咪的一些呼吸声、呼噜声……'吸猫'的感觉"；
  - 00:42 "就按方案 1"；
  - 00:43 "先做两集吧，4和5"。
- **版本 / Commit**：`v4.24.0`（基于 v4.23.0 `f1dc5f4`，推送 `main`）
- **更新内容**：
  - 收尾 BGM 自动再压低 10 dB。
  - 提示词预检新增 `purr_audio` 检查，以及"碰镜头"警告。
  - 任务书收尾改为"凑近嗅一嗅、半张脸、耳朵上方留空"，Audio 固定为呼吸声加呼噜声。
  - SKILL.md、手册同步。
- **更新原因**：Gavin Gu希望系列收尾有"吸猫"的近距离感和声音。选方案①（半张脸）而不是整屏大脸，是为了保住画框上沿和立体感；G02 和 G01 的对比说明了这一点。
- **变更文件**：
  - 代码：`pipeline/delivery.py`、`pipeline/rules_3d.py`、`pipeline/prompt_check.py`、`scripts/outframe_render.py`。
  - 文档：`docs/gemini-裸眼3D生产任务书.md`、`docs/批量生产操作手册.md`、`SKILL.md`、`CHANGELOG.md`。
  - 测试与 CI：`tests/test_outframe_v424.py`（新增）、`tests/fixtures/prompts/good.md`、`tests/test_batch_gemini_import.py`、版本号测试、`.github/workflows/cpu-regression.yml`。
- **影响范围与回滚点**：
  - 所有新成片的收尾 BGM 都会压低；金样本的画面指标不受影响。
  - 回滚点：v4.23.0（`f1dc5f4`）。
- **验收状态**：全量单测 496 项通过；CI 见推送后结果。

### [2026-12-07 00:11] v4.23.0 猫咪出圈出场猫排班（方案③ + 橘猫主客串）
- **更新时间**：2026-12-07 00:11（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-07 的两条指令：
  - 00:09 "方案3"；
  - 00:10 "客串再加一个橘猫吧，而且橘猫变成主客串，相当于 3 号位"。
- **版本 / Commit**：`v4.23.0`（基于 v4.22.1 `2c7f198`，推送 `main`）
- **更新内容**：
  - 出场猫按集号排班：三花、奶牛各占 40%；客串占 20%，橘白占其中一半，布偶、金渐层分另一半。
  - 新增 `plan` 命令；`import-gemini` 核对出场猫。
  - 同步更新任务书、手册、SKILL.md、CI。
- **更新原因**：Gavin Gu认为六猫均匀轮换不利于小红书运营，改为双主角加客串，由程序排班，人不需要逐批指定。
- **变更文件**：
  - 代码：`pipeline/config.py`、`pipeline/gemini_import.py`、`scripts/batch.py`。
  - 文档：`docs/gemini-裸眼3D生产任务书.md`、`docs/批量生产操作手册.md`、`SKILL.md`、`CHANGELOG.md`。
  - 测试与 CI：`tests/test_batch_series.py`（新增）、`tests/test_batch_cli.py`、`tests/test_batch_gemini_import.py`、版本号测试、`.github/workflows/cpu-regression.yml`。
- **影响范围与回滚点**：
  - 不改渲染算法和画框分配。
  - 云盘《小红书运营总规范》V5.1 里"六猫均匀轮换"的写法需另行同步（Claude 无该文件的编辑权限）。
  - 回滚点：v4.22.1（`2c7f198`）。
- **验收状态**：全量单测 491 项通过；CI 见推送后结果。

### [2026-12-06 23:58] v4.22.1 更正留痕记录
- **更新时间**：2026-12-06 23:58（UTC+8）
- **更新人**：Claude（自查发现）
- **版本 / Commit**：`v4.22.1`（基于 v4.22.0 `c211d78`，推送 `main`）
- **更新内容**：v4.22.0 推送时，一次批量替换误改了 v4.21.0 记录的"验收状态"一行（写成了 485 项），现恢复为当时的实际结果（470 项、CI 通过）。同时把 v4.22.0 的 CI 结果补记为通过。
- **更新原因**：留痕记录必须如实。
- **变更文件**：`docs/UPDATE_LOG.md`、`CHANGELOG.md`、`pipeline/__init__.py`、版本号测试
- **影响范围与回滚点**：
  - 只改文档。
  - 回滚点：v4.22.0（`c211d78`）。
- **验收状态**：版本号测试通过；CI 见推送后结果。

### [2026-12-06 23:28] v4.22.0 猫咪出圈系列：画框比例自动分配，任务书对齐总规范 V5.1
- **更新时间**：2026-12-06 23:28（UTC+8）
- **更新人**：Claude（按Gavin Gu 23:23 指令"做一个分支吧，专门针对猫咪出圈的，A30%，TP20%，F1 50%"）
- **版本 / Commit**：`v4.22.0`（基于 v4.21.1 `97a3ee4`，推送 `main`）
- **更新内容**：
  - 猫咪出圈系列画框按集号分配，比例为 F1 50%、A 30%、TP 20%。
  - Gemini 任务书改为只用 V4.2 六猫，提示词和文案改为 V5.1 写法。
  - 预检把 Avoid 行视为否定。
  - 手册新增出场猫与角色卡的说明、画框分配表。
- **更新原因**：
  - Gavin Gu定下画框比例。
  - 核对总规范 V5.1 时发现 v4.21 任务书与它冲突：任务书允许猫以外的主体，并要求写 `NO black bars`（V5.1 规定不写框名）。另外，V5.1 标准 Avoid 行会被预检误判为 FAIL。
- **变更文件**：
  - 代码：`pipeline/config.py`、`pipeline/prompt_check.py`、`scripts/batch.py`。
  - 文档：`docs/gemini-裸眼3D生产任务书.md`、`docs/批量生产操作手册.md`、`SKILL.md`、`README.md`、`CHANGELOG.md`。
  - 测试：`tests/test_outframe_v420.py`、`tests/test_outframe_v41.py`、`tests/test_outframe_v44.py`（默认画框改为系列规则）、`tests/test_batch_prompt_check.py`、`tests/test_batch_gemini_import.py`、版本号测试。
- **影响范围与回滚点**：
  - 金样本文件夹仍用原预设，基线不受影响。
  - 新集的画框从全部 A 改为按比例分配。
  - 回滚点：v4.21.1（`97a3ee4`）。
- **验收状态**：全量单测 485 项通过（2 项旧测试的默认画框预期已改为系列规则）；CI 通过。

### [2026-12-06 23:00] v4.21.1 给 Gemini 和 Muse 补上"先了解制作流程"
- **更新时间**：2026-12-06 23:00（UTC+8）
- **更新人**：Claude（按Gavin Gu 22:59 提问"是不是要告诉他们先去了解一些我们的制作流程"）
- **版本 / Commit**：`v4.21.1`（基于 v4.21.0 `611e5d6`，推送 `main`）
- **更新内容**：
  - Gemini 任务书新增第零节，讲清效果、链路和规则原因。
  - 操作手册新增 Muse 首次开工必读清单和 5 句话复述。
- **更新原因**：Gemini 和 Muse 只拿到规则、不知道原因时，遇到规则没写到的情况容易判断错。
- **变更文件**：`docs/gemini-裸眼3D生产任务书.md`、`docs/批量生产操作手册.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`、`pipeline/__init__.py`、版本号测试
- **影响范围与回滚点**：
  - 不影响代码和渲染。
  - 回滚点：v4.21.0（`611e5d6`）。
- **验收状态**：任务书示例测试和版本号测试通过；CI 见推送后结果。

### [2026-12-06 22:40] v4.21.0 只看成片的新流程，第二批从 3D-04 开始
- **更新时间**：2026-12-06 22:40（UTC+8）
- **更新人**：Claude。依据Gavin Gu 2026-12-06 的三条指令：
  - "只保留了3集……先做4~10集。从头开始，不被之前的影响"（保护集"改成1、2、3"）；
  - 22:33 "做 4~10 集新的裸眼3D系列"；
  - 22:35 "我不看首帧图了……muse操作我的chrome去找网页版本的gemini……我只看成片"。
- **版本 / Commit**：`v4.21.0`（基于 v4.20.1 `7512c21`，推送 `main`）
- **更新内容**：
  - 保护集改为 3D-01–03。
  - 旧逐集预设只用于金样本文件夹，`check-clips` 按每集自己的画框检查。
  - 新增 `import-gemini`、`approve --auto`、Gemini 任务书。
  - 重写操作手册的流程部分；同步更新 SKILL.md、README、CHANGELOG 和 CI。
- **更新原因**：
  - 旧的不合格集已删除，新一批要和旧数据完全隔开，所以新 3D-04 不能继承旧 3D-04 的预设。
  - Gavin Gu不再审首帧，放行改由程序决定：只放 PASS/WARN，FAIL 退回 Gemini 重做，最多 2 轮。
- **变更文件**：
  - 代码：`pipeline/config.py`、`pipeline/batch_state.py`、`pipeline/gemini_import.py`（新增）、`scripts/batch.py`、`scripts/outframe_render.py`、`drivers/modal-run-batch.py`（注释）。
  - 文档：`docs/gemini-裸眼3D生产任务书.md`（新增）、`docs/批量生产操作手册.md`、`SKILL.md`、`README.md`、`CHANGELOG.md`。
  - 测试与 CI：`tests/test_batch_gemini_import.py`（新增）、`tests/test_batch_state.py`、`tests/test_batch_cli.py`、`tests/test_batch_render.py`、`tests/test_outframe_v420.py`、版本号测试、`.github/workflows/cpu-regression.yml`。
- **影响范围与回滚点**：
  - 不改渲染算法。
  - 金样本文件夹的预设不变，所以金样本基线不受影响。
  - 旧 3D-04–07、3D-13 不再受保护（它们已被删除）。
  - 回滚点：v4.20.1（`7512c21`）。
- **验收状态**：全量单测 470 项通过，CI 通过（v4.22.1 更正：此行曾被 v4.22.0 推送时误改）。

### [2026-12-06 22:40] v4.20.1 文档整理
- **更新时间**：2026-12-06 22:40（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-06 22:16 指令"把所有的文档都改清楚，出框收回限速放到后面"）
- **版本 / Commit**：`v4.20.1`（基于 v4.20.0 `58865dd`，推送 `main`）
- **更新内容**：
  - 重写 SKILL.md；更新 README、golden/README.md、docs/gpu-channels.md、CHANGELOG。
  - 新增 docs/批量生产操作手册.md。
  - 出框收回限速记为暂缓。
- **更新原因**：SKILL.md 仍写着 v4.16 的分工和渠道顺序（Colab 为主、Gemini 管代码）、7b 档 45 GB 等过时内容，和 v4.20 的批量流程对不上；操作人员需要一份中文手册。
- **变更文件**：`SKILL.md`、`README.md`、`CHANGELOG.md`、`golden/README.md`、`docs/gpu-channels.md`、`docs/批量生产操作手册.md`（新增）、`docs/UPDATE_LOG.md`、`pipeline/__init__.py`、版本号相关测试
- **影响范围与回滚点**：
  - 不影响渲染结果。
  - 回滚点：v4.20.0（`58865dd`）。
- **验收状态**：版本号测试和批量工具测试通过；CI 见推送后结果。

---

### [2026-12-06 21:30] v4.20.0 裸眼 3D 批量生产：三道预检、批量渲染、批次报告、渲染稳定化
- **更新时间**：2026-12-06 21:30（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-06 19:52 指令"可以，开始"；设计与计划见 `docs/superpowers/specs/2026-12-06-3d-batch-production-design.md`、`docs/superpowers/plans/2026-12-06-3d-batch-production.md`）
- **版本 / Commit**：`v4.20.0`（基于 v4.19.0 `50c64e3`，推送 `main`）
- **更新内容**：
  - 新增批量工具 `scripts/batch.py` 及 `pipeline/batch_state.py`、`batch_render.py`、`batch_report.py`。
  - 新增首帧预检 `pipeline/frame_check.py`、提示词检查 `pipeline/prompt_check.py`；原片预检补充规格、内嵌边框、首帧一致性检查。
  - 规则集中到 `pipeline/rules_3d.py`。
  - 可复现模式与阶段指纹（`pipeline/repro.py`），写入 render-manifest。
  - 交付时清除框外孤立噪点，质量门新增一条。
  - 黄金样片测试台灰区（`rerun`）。
  - 每集费用估算改为实测；画幅容差 3%。
  - SKILL.md 新增"Batch Production"一节。
- **更新原因**：Gavin Gu要求高质量、高效率批量生产，首帧、提示词、原片都要自动预检；v4.19 实跑中 G01 两次运行结果不同、交付成片有框外噪点。
- **变更文件**：
  - 新增：`scripts/batch.py`、`pipeline/{rules_3d,batch_state,batch_render,batch_report,frame_check,prompt_check,repro}.py`、`tests/test_batch_*.py`、`tests/test_outframe_v420.py`、`tests/fixtures/prompts/*`、`docs/superpowers/{specs,plans}/2026-12-06-*`
  - 修改：`pipeline/{source_check,qc,overlays,config,__init__}.py`、`scripts/{source_preflight,outframe_render,golden_bench}.py`、`SKILL.md`、`README.md`、`CHANGELOG.md`、`.github/workflows/cpu-regression.yml`、版本号相关测试
- **影响范围与回滚点**：
  - 渲染结果：只有交付时清除框外噪点会改变成片像素；可复现模式可能让同一集与 v4.19 的输出略有不同。
  - 已有成片、Notebook 参数不受影响。
  - 回滚点：v4.19.0（`50c64e3`）。
- **验收状态**：本地全量单测通过；CI 见推送后结果。出框收回限速未做，等用阶段指纹定位 G01 分歧后另行处理。

---

### [2026-12-06 17:30] v4.19.0 修复闪烁、1080p 成片质检、原片预检、版本锁定
- **更新时间**：2026-12-06 17:30（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-06 16:18 指令"开始改吧"）
- **版本 / Commit**：`v4.19.0`（基于 v4.18.0 `39e0d03`，推送 `main`）
- **更新内容**：
  - 自动修复后再做一次框外三帧中值；会造成框外闪烁的修复一律回滚。
  - 1080p 成片逐帧质检，质量门加一条成片闪烁检查。
  - 最差 1 秒窗口只在连续帧段内计算。
  - SeedVR2 档位固定，命中缓存时核对档位。
  - 权重全部锁定到具体提交，Video-Depth-Anything 做 sha256 校验。
  - 新增原片预检；SKILL.md 原片规则重写。
  - G02 出框时间窗改为 [2.5, 6.5]。
- **更新原因**：v4.18.0 实跑中：
  - G02 尾巴闪烁仍在。用真实蒙版回放后确认，闪烁来自自动修复逐帧各修各的。
  - 同一种 GPU 的 SeedVR2 档位不一致。
  - G01、S01 的主要问题出在原片本身，后期修不回来。
- **变更文件**：
  - 修改：`pipeline/qc.py`、`pipeline/seedvr2.py`、`pipeline/config.py`、`pipeline/__init__.py`、`scripts/outframe_render.py`、`scripts/golden_bench.py`、`models/model_lock.json`、`golden/golden_samples.json`、`SKILL.md`、`README.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`、`tests/test_outframe_v4*.py`（版本号）、`.github/workflows/cpu-regression.yml`
  - 新增：`pipeline/source_check.py`、`scripts/source_preflight.py`、`tests/test_outframe_v419.py`
- **影响范围与回滚点**：
  - 权重版本和档位进入缓存键，升级后第一次渲染会重跑 Stage 1–4。
  - 回滚点：v4.18.0（`39e0d03`）。
- **验收状态**：
  - 本地全量单测通过，含新增 19 项。
  - 原片预检已在 4 条黄金样片原片上实跑。
  - 4 条样片待在 Modal L40S 上重跑，G01 再跑一次用于测指标噪声。

### [2026-12-06 13:30] v4.18.0 黄金样片首跑问题修复：框外断腿、鬼影、出框闪烁，质检按可见画面计
- **更新时间**：2026-12-06 13:30（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-06 12:23 指令"直接改项目……要重新跑任务"）
- **版本 / Commit**：`v4.18.0`（基于 v4.17.1 `4924664`，推送 `main`）
- **更新内容**：
  - 出框锚定闸门：画在框上的部分必须和窗口内的主体连着。接触保护按同一规则判断是否碰框。
  - 框外远处半透明淡出。
  - 框区域蒙版做三帧中值。
  - 质检新增：可见疑帧、碎块新口径、出框闪烁、最差 1 秒；质量门加两条。
  - 黄金样片验收改为按可见疑帧判定，出框时间窗改为按触发时刻判定。
- **更新原因**：v4.17.1 首跑的成片里，有质检没抓到的缺陷：
  - S01 框外漂着断腿约 1.5 秒；
  - G03 第 171 帧有灰色鬼影；
  - G02 出框瞬间尾巴闪烁。
  
  同时，挂掉 bench 的"疑帧 > 12"主要来自出框前的帧和胡须，这些是误报。
- **变更文件**：
  - 修改：`pipeline/overlays.py`、`pipeline/qc.py`、`pipeline/config.py`、`pipeline/__init__.py`、`scripts/outframe_render.py`、`scripts/golden_bench.py`、`golden/golden_samples.json`、`golden/README.md`、`tests/test_outframe_v4*.py`（版本号）、`CHANGELOG.md`、`docs/UPDATE_LOG.md`、`.github/workflows/cpu-regression.yml`
  - 新增：`tests/test_outframe_v418.py`
- **影响范围与回滚点**：
  - 默认开启后，所有新渲染的框外部分都会变化，需要重跑黄金样片。三项都可在 `outframe_config` 里单独关闭。
  - 旧的已交付成片不受影响。
  - 回滚点：v4.17.1（`4924664`）。
- **验收状态**：
  - 本地全量单测通过，含新增 21 项。
  - 用 S01 真实蒙版回放：旧逻辑出框起点 3.75s，与 manifest 一致；新逻辑为 4.625s，帧 94–110 不再出框。
  - 4 条黄金样片待在 Modal L40S 上重跑。

### [2026-12-06 01:50] v4.17.1 SeedVR2 多写 4 帧修复
- **更新时间**：2026-12-06 01:50（UTC+8）
- **更新人**：Muse（按Gavin Gu 2026-12-06 指令修 SeedVR2 帧数 bug 后重跑黄金基准）
- **版本 / Commit**：`v4.17.1`（`main`）
- **更新内容**：
  - `scripts/outframe_render.py`：Stage 1b 在 CLI 写出 n + 4 帧时丢掉前 4 帧（prepend 上下文），其他帧数仍硬报错；`pipeline/__init__.py` 版本号升到 `4.17.1`，相关断言同步。
  - `tests/test_outframe_v416.py`：新增 2 个回归测试（n + 4 正常渲、n + 2 仍报错）。
  - `README.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`：版本与记录同步。
- **更新原因**：G01 在 Modal L40S 上两次失败于 `SeedVR2 wrote 244 frames, expected 240`。实测确认根因是社区 CLI 单 GPU 路径不剥离 `--prepend_frames 4` 的上下文帧（只在多 GPU 路径剥离），不是 overlap 的问题；修法保留 prepend 的去伪影收益，只丢多写的前 4 帧。
- **变更文件**：
  - 修改：`scripts/outframe_render.py`、`pipeline/__init__.py`、`tests/test_outframe_v416.py`、`tests/test_outframe_v41.py`、`tests/test_outframe_v410.py`、`tests/test_outframe_v412_plus.py`、`tests/test_outframe_v413.py`、`tests/test_outframe_v47.py`、`README.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：
  - 只影响 Stage 1b 的 SeedVR2 帧数校验；Real-ESRGAN 路径、其他 stage、已成片不受影响。回滚：恢复 `stage1b_seedvr2_plate` 的严格等值校验即可。
- **验收状态**：本地单测通过（`TestV416SeedVR2` 8 个全过；v4.16 + v4.17 共 42 个全过）；黄金基准待 Modal L40S 重跑验收。

### [2026-12-06 00:50] v4.17.0 黄金样片回归基准
- **更新时间**：2026-12-06 00:50（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-06 指令"黄金样片文件夹清单和脚本……觉得哪个比较合适就放进来"）
- **版本 / Commit**：`v4.17.0`（分支 `v4.17.0-golden-samples`，合并进 `main`）
- **更新内容**：
  - 选定 3 条核心样片（3D-25、3D-16、3D-20）和 1 条压力样片（3D-10），复制到云盘新文件夹"黄金样片｜OutFrame-GG 回归基准 v1"；原文件未动。
  - 新增 `golden/golden_samples.json`、`golden/README.md`、`scripts/golden_bench.py`。
  - Modal 新增 `--source-folder`，以及按样片文件夹区分的缓存。
- **更新原因**：把"效果是否变好"变成可重复比较的数字，防止修一处坏另一处（例如 v4.16 的 approach 触发引入了鬼爪）。
- **变更文件**：
  - 新增：`golden/golden_samples.json`、`golden/README.md`、`scripts/golden_bench.py`、`tests/test_outframe_v417.py`
  - 修改：`pipeline/modal_app.py`、`pipeline/__init__.py`、`tests/test_outframe_v44.py`、`tests/test_outframe_v4*.py`（版本号）、`README.md`、`SKILL.md`、`docs/modal-setup.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：
  - 渲染结果不变：不指定 `--source-folder` 时 Modal 行为与 v4.16.4 相同。
  - 云盘只新增文件，没有移动或删除任何文件。
  - 回滚点：v4.16.4（`d161058`）。
- **验收状态**：
  - CI 等价环境全部测试通过，含新增 16 项。
  - 四条片源在本地核对过 sha256 与规格：672×1216、24fps、240 帧、10.0s、AAC。
  - 黄金样片尚未在 Modal 上真跑，基线（`golden/baseline.json`）待首跑并人工看片后冻结。

### [2026-12-06 00:05] v4.16.4 修复：出框时半透明猫爪
- **更新时间**：2026-12-06 00:05（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-05 23:42 反馈的 v4.12 成片截图）
- **版本 / Commit**：`v4.16.4`（分支 `fix/v4.16.4-contact-safe-pop`）
- **更新内容**：`scripts/outframe_render.py` 新增 `contact_safe_pop_target`、`ghost_frames`，`build_pop_schedule` 对任何触发方式都先过接触保护；`approach_target` 说明更正；新增测试 `tests/test_outframe_v4164.py`。
- **更新原因**：出框时刻与"爪子何时碰框"脱节——爪子先被画在框后，触发后的淡入期间半透明压在框上（鬼影），再突然变实。
- **变更文件**：`scripts/outframe_render.py`、`pipeline/__init__.py`、`tests/test_outframe_v4164.py`（新）、`tests/test_outframe_v44.py`、`tests/test_outframe_v4*.py`（版本号）、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：出框开始时刻可能提前（最多到第一次碰框前 0.12 秒），收回可能延后；不影响任何缓存（只改 Stage 5 的出框时间表）。已交付的成片需重渲染才会修正。回滚点：v4.16.3（`7034f53`）。
- **验收状态**：CI 等价环境全部测试通过（含 5 项新测试，复现截图里的情况）；未用真实片源重渲染。

### [2026-12-05 23:10] v4.16.3 通道策略落实到代码：Modal 优先、Colab 其次、Kaggle T4 须经同意
- **更新时间**：2026-12-05 23:10（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-05 22:52 指令"Modal 优先、Colab 其次、Kaggle 的 T4 要等我同意，因为 T4 要换另一种模型"）
- **版本 / Commit**：`v4.16.3`（分支 `feat/v4.16.3-kaggle-t4-approval`，合并进 `main`）
- **更新内容**：
  1. 调度器 Kaggle T4 派单须 `--approve-kaggle-t4`；未同意的集数进 `awaiting_approval`，标明模型切换内容。
  2. 管线 SeedVR2 T4 档（`3b_q8`）须 T4 运行获准，否则报错停止。
  3. 资料同步，并更正 v4.16.2 README 中关于调度顺序的错误说明。
- **更新原因**：用户明确通道策略；原代码只要传 `--kaggle-slots` 就会派 Kaggle T4，没有单独的同意环节，且 T4 会自动换用另一档 SeedVR2 模型。
- **变更文件**：`drivers/scheduler.py`、`pipeline/config.py`、`pipeline/seedvr2.py`、`scripts/outframe_render.py`、`pipeline/__init__.py`、`tests/test_outframe_v410.py`、`tests/test_outframe_v416.py`、`tests/test_outframe_v44.py`、`tests/test_outframe_v4*.py`（版本号）、`README.md`、`notebooks/OutFrame_GG_Colab_Runner.ipynb`、`docs/gpu-channels.md`、`docs/kaggle-temp-render-channel.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：Modal、Colab 派单逻辑不变；以前靠 `--kaggle-slots` 直接派 Kaggle 的用法现在需加 `--approve-kaggle-t4`。回滚点：v4.16.2（`9eba2d5`）。
- **验收状态**：CI 等价环境全部测试通过；推送后 GitHub CI 通过再合并。

### [2026-12-05 22:45] v4.16.2 资料更新 + 合并进 main
- **更新时间**：2026-12-05 22:45（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-05 22:22 指令"合并进 main，资料更新到最新"）
- **版本 / Commit**：`v4.16.2`；分支 `feat/v4.13.0-quality-stability`（v4.13.0–v4.16.2）合并进 `main`
- **更新内容**：
  1. README、SKILL、Colab 运行器说明、`docs/gpu-channels.md`、`docs/modal-setup.md`、`docs/kaggle-temp-render-channel.md` 更新到现行版本（详见 CHANGELOG 4.16.2）。
  2. `pipeline/modal_app.py`：每集函数超时 3600 → 7200 秒。
- **更新原因**：多份资料仍停在 v4.10（"8 套框""Real-ESRGAN 底片""Colab→Kaggle→Modal L4"），与 v4.13–v4.16 的实际管线不符；SeedVR2 增加单集 GPU 时间，Modal 1 小时超时有风险。
- **变更文件**：`README.md`、`SKILL.md`、`notebooks/OutFrame_GG_Colab_Runner.ipynb`、`docs/gpu-channels.md`、`docs/modal-setup.md`、`docs/kaggle-temp-render-channel.md`、`pipeline/modal_app.py`、`pipeline/__init__.py`、`tests/test_outframe_v4*.py`（版本号）、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：除 Modal 超时外均为文档；超时只放宽上限，不改变计费单价（按实际运行时间计费）。历史文档（`v4.5.0-usage-issues.md`、`v4.6.0-requirements.md`、`v4.10.0-three-channel-requirements.md`、`2026-12-01-gpu-and-frame-qc.md`、`frame-qc-before-encode.md`）为当时记录，保持原样。三个渲染通道配置与调度顺序不变。回滚点：合并前的 `main`（v4.12.0，`88344c1`）。
- **验收状态**：CI 等价环境全部测试通过；推送后 GitHub CI（ffmpeg 8）通过再合并。

### [2026-12-05 22:05] v4.16.1 修复：新版 ffmpeg 下成片色彩标记丢失
- **更新时间**：2026-12-05 22:05（UTC+8）
- **更新人**：Claude（Gavin Gu同意推送后，GitHub CI 首次运行发现）
- **版本 / Commit**：`v4.16.1`（分支 `feat/v4.13.0-quality-stability`）
- **更新内容**：`pipeline/delivery.py` 的成片编码参数在滤镜链加 `setparams`（BT.709 原色/传递/矩阵/有限范围），x264 参数加 `colorprim=bt709:transfer=bt709:colormatrix=bt709`。
- **更新原因**：CI 运行环境升级到 Ubuntu 26.04 + ffmpeg 8.0.1，`test_bt709_matrix_and_tags_preserve_colour_on_709_players` 失败（`color_primaries` 为空）。ffmpeg 7/8 以画面帧的色彩属性为准，只设输出参数会丢标记；Colab / Kaggle / Modal 镜像一旦升级 ffmpeg，成片同样会缺标记，播放器可能按错误色域显示。
- **变更文件**：`pipeline/delivery.py`、`pipeline/__init__.py`、`tests/test_outframe_v4*.py`（版本号）、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：只影响成片色彩标记，像素数值不变；不影响任何缓存。回滚点：v4.16.0 提交。
- **验收状态**：本地 ffmpeg 6.1 色彩测试通过；ffmpeg 8 由 GitHub CI 验证（本次推送触发）。

### [2026-12-05 19:40] v4.16.0 升级：SeedVR2 底片 + 1080p 边缘精修 + 出框立体感 + approach 出框时机
- **更新时间**：2026-12-05 19:40（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-05 18:36 指令"先不考虑测试和片源，从理论上做到最好，选 SeedVR2，全部做，不加出框音效"实施）
- **版本 / Commit**：`v4.16.0`（分支 `feat/v4.13.0-quality-stability`，基于 v4.15.0 提交）
- **更新内容**：
  1. **SeedVR2 底片**：新增 `pipeline/seedvr2.py`；Stage 1b 默认 `sr_engine=seedvr2`，按显存分档，低频锚定 + 保真度 PSNR；`models/model_lock.json` 锁定 CLI 与上游提交。
  2. **1080p 边缘精修**：新增 `pipeline/edge_refine.py`（ViTMatte，分块、只改边缘带、时序稳定），接入 1080 交付合成。
  3. **出框立体感**：新增 `pipeline/cues.py`（背景视差、光包裹、运动匹配抠图、框后撤），`composite_depth_3d` 新增对应参数（函数层默认关闭），Stage 5 审片、修复候选、1080 交付三处一致使用；Stage 4 保存小深度图。
  4. **出框时机**：`approach` 触发并设为默认。
  5. **创作规范**：SKILL 首帧与 Block A 提示词增加出框边位置、纵深背景、加速靠近、自然运动模糊的要求。
- **更新原因**：Gavin Gu要求"从理论上做到最好"：底片画质（Real-ESRGAN → SeedVR2）、毛发等细边缘（720p 视频抠图 → 1080p 边缘重算）、出框冲击力（视差、光、运动模糊、框后撤）。按指示不加出框音效。
- **变更文件**：`pipeline/seedvr2.py`（新）、`pipeline/edge_refine.py`（新）、`pipeline/cues.py`（新）、`pipeline/overlays.py`、`pipeline/config.py`、`pipeline/__init__.py`、`models/model_lock.json`、`scripts/outframe_render.py`、`tests/test_outframe_v416.py`（新）、`tests/test_outframe_v4*.py`（版本号与 trigger 断言）、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：
  - Stage 1b 缓存全部失效（引擎变化），SeedVR2 首次运行要下载约 7 GB（3B fp16 + VAE）权重，单集 GPU 时间明显增加（未实测，预计 L4 上每 10 秒片十几分钟量级），Modal 每月 30 美元上限需要留意；可按集设 `"sr_engine": "realesrgan"` 回到快速档。
  - Stage 4 缓存失效一次（新增小深度图）；出框时机默认改为 `approach`，未指定 `pop_trigger` 的集数出框时刻可能变晚。
  - 恢复 v4.15 观感：`"sr_engine": "realesrgan", "edge_refine": "off", "parallax": 0, "light_wrap": 0, "motion_matte": false, "frame_recoil": 0, "pop_trigger": "median"`。
  - 三个渲染通道配置不变。回滚点：v4.15.0 提交。
- **验收状态**：按指示未用真实片源测试。CI 等价环境（无 torch）166 项通过、1 项按设计跳过；完整环境 166 项通过；替身 CLI 验证 SeedVR2 流程与低频锚定（人为偏色后 PSNR > 30 dB）；新参数关闭时合成与 v4.15 逐像素一致；合成测试帧目检发现并修复了光包裹在窗口边界产生的接缝。**SeedVR2 与 ViTMatte 均未在 GPU 上实跑**，分档批次大小为理论值。

### [2026-12-05 19:00] v4.15.0 升级：遮盖框参数化整合 + 小红书安全区 + 明暗自适应
- **更新时间**：2026-12-05 19:00（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-05 确认"直接优化整合"并提供 iPhone / 安卓小红书播放页截图实施）
- **版本 / Commit**：`v4.15.0`（分支 `feat/v4.13.0-quality-stability`，基于 v4.14.0 提交）
- **更新内容**：
  1. **框引擎**：`pipeline/overlays.py` 改为预设表 + 布局解析（`FRAME_PRESETS`、`resolve_frame_layout`），三档分级（核心 A/M1/G1/TP、可选 F1/FL/F2、特殊 B2）；旧几何在关闭新选项时逐像素不变。
  2. **安全区**：`safe_zone`（默认 `xiaohongshu`：顶 250 / 底 330 / 侧 60 参考像素）+ `pop_band_px`（默认 180）；Stage 3.5 复核与 Stage 5 合成、1080 交付共用同一布局。
  3. **明暗自适应**：`frame_tone`（auto / native / dark / light），按主体边缘亮度中位数选择；浅色黑边加阴影。
  4. **A 边线**：`edge_line`（A 默认开）。
  5. **质检与留痕**：参考指标 `pop_visible_outside_ui`；manifest 新增 `frame` 段；日志新增 `[PROOF][FRAME]`、`[PROOF][SAFE-ZONE]`。
- **更新原因**：v4.14 的框边约一半落在小红书 UI 遮挡带内（A 57%、F1/FL 50%），出框瞬间常被顶部图标和底部文案盖住；黑色主体配黑边时出框轮廓不清。
- **变更文件**：`pipeline/overlays.py`、`pipeline/__init__.py`、`scripts/outframe_render.py`、`tests/test_outframe_v415.py`（新）、`tests/data/overlay_golden_v414_720.npz`（新）、`tests/test_outframe_v4*.py`（版本号断言）、`.gitignore`（放行测试金样本）、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：默认开启安全区与自适应明暗，**重渲染的集数画面会变**（窗口变矮约 7.5–12.5%，深色主体的 A 框变浅色）；要与旧成片完全一致，在该集 `outframe_config.json` 写 `"safe_zone": "none", "frame_tone": "native", "edge_line": false`。Stage 3.5 缓存键加入框几何，改安全区会重跑复核（BiRefNet）；Stage 1–3、4 缓存不受影响。已交付成片不会被静默复用（`render_key` 随版本变化）。三个渲染通道配置不变。回滚点：v4.14.0 提交。
- **验收状态**：CI 等价环境（无 torch）144 项通过、1 项按设计跳过；完整环境 144 项通过；8 种框 × 2 画布金样本逐像素一致；端到端测试（深色主体 + A 框）自动选中浅色黑边并输出安全区指标。**尚未在 GPU 上用真实片源实跑**；安全区数值来自 2 张 iPhone + 2 张安卓播放页截图，其他机型可能有 ±50 px 偏差。

### [2026-12-05 18:00] v4.14.0 升级：720p 全流程分析 + 分层放大 1080p 交付 + 通用主体
- **更新时间**：2026-12-05 18:00（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-05 17:06 拍板"折中方案：720p 处理，最后分层放大再合成"及"不强调猫，可复用到所有动物和物体"实施）
- **版本 / Commit**：`v4.14.0`（分支 `feat/v4.13.0-quality-stability`，基于 v4.13.0 提交）
- **更新内容**：
  1. **分辨率模型**：分析画布 720×1280、交付 1080×1920、几何与阈值以 1080 参考单位编写并自动换算（`pipeline/config.py`、`pipeline/overlays.py`、`pipeline/qc.py`、`pipeline/delivery.py`）。
  2. **Stage 1 / 1b**：720p 工作视频与 1080p 底片分开生成、分开缓存；超分参数只影响 Stage 1b。
  3. **分层交付**：新增 `pipeline/upscale.py`（导向放大抠图、16 位图层读写）；Stage 5 先在 720p 审片修复，再在 1080p 用底片 + 放大抠图 + 原生框合成一次、编码一次；无修复时跳过第二遍分析。
  4. **通用主体**：`fur_detail` → `fine_detail`（旧 profile 兼容）、`ear_intact_factor` → `top_intact_factor`、`clean_cat_alpha` → `clean_subject_alpha`；README、SKILL、注释改为通用表述。
  5. **修复**：非超分路径不导入 torch；帧修复按图层尺寸对齐；无 GPU 时 Stage 1b 明确报错。
- **更新原因**：提速（分析环节像素量降到 44%）并保持交付画质（框 1080 原生绘制、底片只对干净源片超分、抠图边缘按底片导向放大）；项目定位为可复用于任意主体的开源管线。
- **变更文件**：`pipeline/config.py`、`pipeline/overlays.py`、`pipeline/qc.py`、`pipeline/delivery.py`、`pipeline/repair.py`、`pipeline/matting.py`、`pipeline/temporal.py`、`pipeline/upscale.py`（新）、`pipeline/__init__.py`、`scripts/outframe_render.py`、`profiles/*.json`、`tests/*.py`、`tests/test_outframe_v414.py`（新）、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`、`notebooks/OutFrame_GG_Colab_Runner.ipynb`
- **影响范围与回滚点**：所有集数的 Stage 1–4 缓存失效一次（抠图在 720p 重跑，GPU 成本一次性）；`render_key` 随版本变化，已交付成片不会被静默复用。新增子进程阶段 `stage1b`，Modal / Colab 用同一 CLI，无需改通道配置。`--patch-frames` 需要 `_review_cache` 中带 Stage 1b 底片（已加入导出清单）。回滚点：v4.13.0 提交。
- **验收状态**：CI 等价环境（无 torch）128 项通过、1 项按设计跳过；同一 720p 合成源片 v4.13 / v4.14 端到端 A/B（A、M1 框）通过，合成+质检阶段提速 39–46%；导向放大在毛发类边缘上经 Real-ESRGAN 真实底片（CPU 实跑）验证优于双线性。**尚未在 GPU 上用真实片源实跑**，建议先跑 `3D-08` 单集对比 v4.12 成片。

### [2026-12-05 17:10] v4.13.0 升级：项目更名 OutFrame-GG + 成片色彩修正 + 毛边/超分时序稳定 + 破框焦点转移
- **更新时间**：2026-12-05 17:10（UTC+8）
- **更新人**：Claude（按Gavin Gu 2026-12-05 指令"在效果、质量和成片稳定性上做提升"实施）
- **版本 / Commit**：`v4.13.0`（分支 `feat/v4.13.0-quality-stability`，基于 `88344c1`）
- **更新内容**：
  1. **成片色彩修正（`pipeline/delivery.py`、`scripts/plan_b_render_v4.py`）**：最终编码改 BT.709 矩阵 + 显式色彩标签 + `aq-mode=3`，修复手机端偏色（绿色明显发暗）。
  2. **毛边时序稳定（新增 `pipeline/temporal.py`）**：`FlowAlphaStabilizer` 主体运动光流对齐上一帧 alpha，只在毛边过渡带混合，接入 Stage 5 合成循环。
  3. **超分细节时序稳定（Stage 1）**：`stabilize_sr_detail` 稳定 Real-ESRGAN 细节层，减少 720p 源片超分后的毛发闪烁。
  4. **破框焦点转移（`pipeline/overlays.py`）**：破框时窗内背景轻微虚化 + 压暗，强化立体感；`focus_pull` 可调或关闭。
  5. **质检适配（`pipeline/qc.py`）**：焦点转移时保真度与清晰度按预期背景计算，评分口径不变。
  6. **新配置键**：`focus_pull`、`temporal_alpha_flow`、`temporal_alpha_weight`、`sr_temporal`（均可在 `outframe_config.json` 覆盖）。
  7. **项目更名 Plan B → OutFrame-GG（按Gavin Gu 2026-12-05 16:51 指令"全部改掉"）**：脚本、Notebook、测试、配置文件名、环境变量、Modal 应用与存储卷、批次状态与工作目录全部改名；旧 `planb_config.json` / `_planb_batch_state.json` 仍可读；新增 `drivers/migrate_legacy_names.py` 与 `modal volume rename` 迁移步骤（见 `docs/modal-setup.md`）。仓库名不变。历史留痕条目保持原文。
- **更新原因**：提升成片效果（立体感）、画质（色彩准确、超分闪烁）与稳定性（毛边闪烁）。源片改 720p 后 Real-ESRGAN 会常态运行，超分时序稳定随之变为必要。
- **变更文件**：（更名）`scripts/plan_b_render_v4.py` → `scripts/outframe_render.py`、`notebooks/PlanB_Colab_Runner.ipynb` → `notebooks/OutFrame_GG_Colab_Runner.ipynb`、`tests/test_plan_b_*.py` → `tests/test_outframe_*.py`、`drivers/migrate_legacy_names.py`（新）、`.github/workflows/cpu-regression.yml`、`docs/*.md`；`pipeline/temporal.py`（新）、`pipeline/overlays.py`、`pipeline/qc.py`、`pipeline/delivery.py`、`pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`tests/test_plan_b_v413.py`（新）、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v44.py`、`tests/test_plan_b_v47.py`、`tests/test_plan_b_v410.py`、`tests/test_plan_b_v412_planb_plus.py`、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：更名后 Modal 须先执行 3 条 `modal volume rename` 再 `modal deploy`，否则新应用会挂载空卷；Colab 书签、Muse/Gemini 流程中的旧脚本与 Notebook 路径需更新。版本号与配置进入 `render_key`，已交付成片不会被静默复用为新版本；受保护集数规则不变。Stage 1–4 缓存仅在 Real-ESRGAN 实际运行的集数失效。三通道（Colab / Kaggle / Modal）配置不变，Modal 镜像按 `pipeline` 包整体打包，自动带上新模块。回滚点 `88344c1`。
- **验收状态**：本机 CPU 全量回归 115 项通过（1 项按原设计跳过）；v4.12 / v4.13 同一合成测试集端到端 A/B 渲染通过（A、M1 两种框型）。**尚未在 GPU 上用真实猫片实跑**，建议先跑 `3D-08` 单集复核。

### [2026-12-01 14:45] v4.12.0 升级：Modal L40S 选卡策略 + 方案 B+ 三层质量闭环 + 最终质检结果图交付
- **更新时间**：2026-12-01 14:45（UTC+8）
- **更新人**：Gemini（按Gavin Gu审定方案及 `docs/2026-12-01-gpu-and-frame-qc.md` 实施）
- **版本 / Commit**：`v4.12.0`（基于 `9ea82ef` 提交至 `main`）
- **更新内容**：
  1. **GPU 选卡与通道优先级（`pipeline/config.py`、`pipeline/modal_app.py`、`drivers/modal-run-batch.py`、`drivers/scheduler.py`）**：Modal 升为首选并新增 `L40S` 支持（第一选择 `L40S`、第二选择 `L4`，备选 `A100/A10/H100` 需用户审批）；Colab 顺位 `L4 → A100`（备选 `H100/G4` 需审批）；Kaggle 不淘汰 T4，保留完整驱动作为按需指定通道（默认 `--kaggle-slots 0`）。
  2. **方案 B+ 三层质量闭环（`pipeline/repair.py`、`pipeline/qc.py`、`scripts/plan_b_render_v4.py`）**：CLI 与 Modal 默认开启 `--auto-repair`（`defer_encode` 先审后编），二遍编码无修复帧时跳过重复光流计算；将 `border_hard_cut` 接入自动修复主路径；新增 `evaluate_episode_quality_gate`（残留 D 级帧允许 `≤ 2` 帧、破框段均分 `≥ 8.5`、连续异常段 `≤ 4` 帧、尾段漂移 `≤ 0.12`），判定 `NEEDS_REVIEW` 时自动导出全帧复核表与 `_review_cache/`。
  3. **最终质检结果图（`pipeline/qc.py`、`scripts/plan_b_render_v4.py`、`pipeline/modal_app.py`）**：新增 `render_qc_summary_card` 生成 `{ep}-质检结果图.jpg`（Modal 自动带 `-Modal-<GPU>` 后缀），一图展示初检问题/修复结果/残留数、12D 各项得分条形图、最终结论与 4 关键帧抽览。
  4. **测试与版本同步**：版本号升至 `4.12.0`，新增 `tests/test_plan_b_v412_planb_plus.py` 并同步 `v41`/`v47`/`v410`/`v411` 测试。
- **更新原因**：针对 3D-08 起批次成片质量下滑问题，将原本默认关闭的先审后修闭环常态化，补齐 `border_hard_cut` 自动修复与整片质量闸门，并按用户要求新增一目了然的最终质检结果图与 L40S 主通道选卡配置。
- **变更文件**：`pipeline/__init__.py`、`pipeline/config.py`、`pipeline/repair.py`、`pipeline/qc.py`、`pipeline/modal_app.py`、`scripts/plan_b_render_v4.py`、`drivers/modal-run-batch.py`、`drivers/scheduler.py`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`tests/test_plan_b_v410.py`、`tests/test_plan_b_v411_fixes.py`、`tests/test_plan_b_v412_planb_plus.py`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：核心管线与调度器升级至 `v4.12.0`，向后兼容所有历史 CLI、Notebook、云盘已成片与 Kaggle T4 按需通道；回滚点 `9ea82ef`。
- **验收状态**：本机全量 `py_compile`、离线纯 Python 单测及质检结果图渲染自检通过；推送后由 GitHub Actions `cpu-regression` 执行含 `cv2` 的全套回归测试，随后可于 `3D-08` 单集实测 L40S 效果。

### [2026-11-30 20:53] v4.11.1 热修复：Modal VDA 镜像排除 `numpy` 解决 `numpy==1.24.0` 版本冲突
- **更新时间**：2026-11-30 20:53（UTC+8）
- **更新人**：Gemini（按Gavin Gu指令实施，并同步整合二哈 `v4.11.1-audio-policy.patch`）
- **版本 / Commit**：`v4.11.1`（基于 `83de99e` 推送至 `main`）
- **更新内容**：
  1. `pipeline/modal_app.py` 中 `VDA_EXCLUDED_PKGS` 新增 `"numpy"`，过滤 VDA `requirements.txt` 钉死的 `numpy==1.24.0`，直接复用基础镜像已安装的 `numpy 1.26.4`（保留 `numpy>=1.26.0,<2.0.0` 约束不动）。
  2. `tests/test_plan_b_v411_fixes.py` 增加 `numpy==1.24.0` 过滤回归断言；`CHANGELOG.md` 的 `[4.11.1]` 条目同步补录本修复。
- **更新原因**：`modal deploy pipeline/modal_app.py` 构建第二张 VDA 镜像时，VDA `requirements.txt` 钉死 `numpy==1.24.0` 与构建约束 `numpy>=1.26.0` 冲突导致 `pip ResolutionImpossible`（发生在构建阶段，未消耗 GPU 费用）。
- **变更文件**：`pipeline/modal_app.py`、`tests/test_plan_b_v411_fixes.py`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅扩展 `VDA_EXCLUDED_PKGS` 排除 `numpy`，不改动现有 Volume 名称、挂载点、缓存路径规则、核心渲染逻辑与基础镜像 `numpy` 版本；回滚点 `83de99e`。
- **验收状态**：本机 `py_compile` 与 `v41`/`v47`/`v410`/`v411` 单测通过；推送后由二哈侧执行 `modal deploy` 与 `3D-08` 断点续跑验证。

### [2026-11-30 20:39] v4.11.1：音频淘汰条款全部降为参考项（真峰超标与缺失测量不再卡交付）
- **更新时间**：2026-11-30 20:39（UTC+8）
- **更新人**：二哈（Muse 2号，按Gavin Gu 2026-11-30 19:43 指令实施；Gemini 整合推送）
- **版本 / Commit**：`v4.11.1`（对应补丁 `16e467d`，推送至 `main`）
- **更新内容**：
  1. **硬 QC 音频真峰改参考项（`scripts/plan_b_render_v4.py`）**：`evaluate_qc_metrics` 中 `true_peak_exceeded`（真峰超标）与 `missing_true_peak_measurement`（缺失真峰测量）不再计入 `failures`、不再影响 `passed`，改记入新增的 `reference_notes` 字段；`[PROOF][QC]` 日志同步输出 `reference_notes`。-16 LUFS 响度归一化照常做。
  2. **版本与测试同步**：`PIPELINE_VERSION` 升至 `4.11.1`；`tests/test_plan_b_v41.py` 中 `test_p0_2_hard_qc_rejects_bad_clips_and_accepts_good_clip` 改断言（`true_peak_exceeded` 不在 `failures`、在 `reference_notes`），`v41`/`v47`/`v410` 版本断言同步至 `4.11.1`；`CHANGELOG.md` 新增 `[4.11.1]` 条目。
- **更新原因**：用户 2026-11-30 19:43 指令“音频不许耽误项目，所有音频淘汰条款变参考”。21 v1 只栽真峰 -0.80 dBTP（画面 240/240、12D 9.71），按旧口径 QC 中止、按新口径算通过；此前音频已多次拖住交付，改为参考项后不再卡交付。
- **变更文件**：`scripts/plan_b_render_v4.py`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`tests/test_plan_b_v410.py`、`pipeline/__init__.py`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅改动硬 QC 音频真峰的通过性判定与对应单测、版本号与文档；不改动渲染画质、模型、12D 质检、-16 LUFS 归一化与云盘已成片；回滚点 `83de99e`（v4.11.0 + Modal VDA 修复）。
- **验收状态**：本机 `py_compile` 与离线单测通过；推送后由 GitHub Actions `cpu-regression` 自动复验。

### [2026-11-30 20:18] v4.11.0 热修复：根治 Modal 镜像缺 VDA 运行期依赖与 `No module named 'pipeline'`
- **更新时间**：2026-11-30 20:18（UTC+8）
- **更新人**：Gemini（按Gavin Gu指令修复 Modal 08 冒烟失败根因）
- **版本 / Commit**：`v4.11.0`（推送至 `main`，待 08 断点续跑通过后打 `v4.11.0` tag）
- **更新内容**：
  1. **补齐 Video-Depth-Anything 全部运行期依赖与构建期自检（`pipeline/modal_app.py`）**：
     - 镜像基础 `pip_install` 显式补齐 `easydict`、`decord`、`scikit-image` 等关键包；
     - 在镜像构建期按 `model_lock.json` 锁定版本（`v1.3.1`）克隆 `Video-Depth-Anything` 至 `/content/Video-Depth-Anything`，基于其 `requirements.txt` 过滤 `torch`/`torchvision`/`torchaudio`/`xformers`/`opencv-python` 后批量安装（附加 `numpy>=1.26.0,<2.0.0` 约束防版本冲突）；
     - 镜像构建末尾新增 `python3 -c` 导入检查，实测导入 `pipeline.*`、`VideoDepthAnything`、`read_video_frames` 及全部核心依赖，缺包在构建期即 fail-fast。
  2. **根治 `No module named 'pipeline'` 并移除外部 shim 依赖（`pipeline/modal_app.py`）**：
     - 确认 `pipeline/__init__.py` 存在，在 `modal_app.py` 入口顶部补齐 `_REPO_ROOT` / `/root/naked-eye-3d-pipeline` / `/root` 到 `sys.path`；
     - 镜像构建通过 `add_local_python_source("pipeline", copy=True)` 保留 `pipeline` 包层级结构，并设置 `PYTHONPATH=/root/naked-eye-3d-pipeline:/root` 与 `PLANB_MODEL_LOCK`；
     - 在 `_run_episode_modal_impl` 入口补充 `vol_outputs.reload()`，保持现有 Volume 名称（`planb-sources`/`planb-outputs`/`planb-bgm`）、`mount_path` 与 `/vol/outputs/_cache/<episode>` 缓存路径规则完全不变（保留 08 的 stage1–3 缓存）。
  3. **单元测试补强（`tests/test_plan_b_v411_fixes.py`）**：新增 `test_vda_requirements_filter_and_modal_volume_invariants` 回归断言。
- **更新原因**：根治 Modal 08 冒烟中暴露的 VDA 运行期缺包崩溃及容器导入 `pipeline` 报 `ModuleNotFoundError` 两个问题，移除对外部 shim 的依赖。
- **变更文件**：`pipeline/modal_app.py`、`tests/test_plan_b_v411_fixes.py`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅改动 Modal 镜像构建、模块导入路径与对应单测，不改动现有 Volume 名称/挂载点/缓存路径与任何渲染逻辑；回滚点 `2321f19`。
- **验收状态**：本机 `py_compile` 与纯 Python 单元测试全绿；推送至 `main` 后待具备 Modal CLI 凭证环境执行无 shim 镜像构建与 3D-08 stage4 断点续跑冒烟，全流程通过后打并推送 `v4.11.0` tag。

### [2026-11-30 19:26] v4.11.0 升级：黑条 Alpha 洁净门控 + MatAnyone 尾段反向重锚 + 破框硬切/闪断 12D Veto + Modal 五档 GPU 与修帧透传
- **更新时间**：2026-11-30 19:26（UTC+8）
- **更新人**：Gemini（按Gavin Gu审定方案 1+2+4 及 3D 项目问题清单 A1/A2 实施）
- **版本 / Commit**：`v4.11.0`（推送至 `main`）
- **更新内容**：
  1. **黑条区 Alpha 洁净门控（`pipeline/overlays.py`）**：新增 `clean_border_alpha`（黑条区 `<=0.12` 归零、`0.12–0.28` 平滑过渡）并将 `estimate_foreground` 去溢色门槛提至 `0.25`，消除下黑条灰白噪点与狭缝渗色。
  2. **MatAnyone 尾段反向重锚融合（`scripts/plan_b_render_v4.py`）**：Stage 2 顺手产出 85% 特写帧 `tail_mask.png`，Stage 3 双向传播并通过 `fuse_forward_reverse_alpha` 在 55%–72% 平滑融合（默认开启，支持 `--no-reanchor-tail`），修复大特写边界硬切与耳尖漏抠。
  3. **破框硬切/闪断 12D Veto（`pipeline/qc.py`、`pipeline/config.py`）**：新增 `detect_border_hard_cut_run`（`>=45px` 直线硬切触发 `veto_border_hard_cut`）、`veto_pop_flicker_drop`（`>0.45`）及破框活跃帧独立统计（`active_pop_avg_score_12d` / `active_pop_min_score_12d`）。
  4. **Modal 五档 GPU（T4/L4/A10/A100/H100）与修帧透传（`pipeline/modal_app.py`、`drivers/modal-run-batch.py`、`pipeline/config.py`、`scripts/plan_b_render_v4.py`）**：支持 `T4 / L4 / A10 / A100 / H100` 完整调度与计费（`T4` 自动附带 `--allow-t4`，Colab 默认仍禁 T4），新增 `--frame-fixes`、`--export-review-cache`、`--patch-frames`、`--no-reanchor-tail` 透传。
  5. **单元测试与版本同步**：新增 `tests/test_plan_b_v411_fixes.py`，版本号升级至 `4.11.0`。
- **更新原因**：针对 3D-23 实片暴露的大特写边缘硬切、下黑条噪点与 12D 均分稀释问题，以及 2026-11-30 问题清单 A1/A2 中 Modal 缺多卡支持（需覆盖 T4/L4/A10/A100/H100）和无法透传修帧/留底参数的缺口。
- **变更文件**：`pipeline/__init__.py`、`pipeline/config.py`、`pipeline/overlays.py`、`pipeline/qc.py`、`pipeline/modal_app.py`、`drivers/modal-run-batch.py`、`scripts/plan_b_render_v4.py`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`tests/test_plan_b_v410.py`、`tests/test_plan_b_v411_fixes.py`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：渲染管线与 Modal 通道升级至 `v4.11.0`，向后兼容全部历史 CLI 与云盘已成片；回滚点为 `v4.10.1`。
- **验收状态**：本机全量 `py_compile` 与纯 Python 单元测试（Modal 五档 GPU、参数透传、Veto 配置、调度器）全部通过；推送后由 GitHub Actions `cpu-regression` 自动执行全套回归测试。

### [2026-11-30 17:48] v4.10.1 热修复：修复 GitHub Actions `cpu-regression` 两项测试断言失败
- **更新时间**：2026-11-30 17:48（UTC+8）
- **更新人**：Gemini（按Gavin Gu反馈的 CI 失败截图定位并修复）
- **版本 / Commit**：`v4.10.1`（基于 `61096ff` 提交并推送至 `main`）
- **更新内容**：
  1. `tests/test_plan_b_v47.py`：`test_raft_small_uses_fp32_not_half` 过滤 `#` 注释行后再断言不含 `.half()`，消除 `v4.7.6` 起因注释文本触发的假阳性失败。
  2. `tests/test_plan_b_v410.py`：`test_all_8_schemes_build_composite_and_preserve_center_window` 将测试前景横向覆盖范围调整为 `220:860`（跨越 `B2` 双白竖线 `x=270, 810`），并同步 `PIPELINE_VERSION` 至 `4.10.1`。
- **更新原因**：GitHub Actions `cpu-regression`（Run `46392850700`）86 项测试中 84 项通过，仅上述 2 项测试断言失败。
- **变更文件**：`pipeline/__init__.py`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`tests/test_plan_b_v410.py`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅修复单元测试断言与补丁版本号递增至 `v4.10.1`，不改动任何渲染逻辑与云盘已成片；回滚点 `61096ff`（v4.10.0）。
- **验收状态**：本机全量 `py_compile` 与纯 Python 单元测试通过，推送后实时核验 GitHub Actions `cpu-regression` 全绿。

### [2026-11-30 17:30] v4.10.0 升级：8 套遮盖层与双层物理阴影 + 三平台渲染通道（Colab / Kaggle / Modal）统一调度
- **更新时间**：2026-11-30 17:30（UTC+8）
- **更新人**：Gemini（按Gavin Gu审定方案及二哈三平台需求文档实施，版本号经Gavin Gu确认规范为 `v4.10.0`）
- **版本 / Commit**：`v4.10.0`（基于 `d5d3ea2` 提交并推送至 `main`）
- **更新内容**：
  1. **8 套遮盖层与双层物理阴影**：`pipeline/overlays.py`、`pipeline/config.py` 与 `scripts/plan_b_render_v4.py` 将 `VALID_TECHS` 扩展至 `("A", "F1", "F2", "G1", "M1", "FL", "TP", "B2")`（25 集 `KNOWN_PRESETS` 保持不变），修正居中内缩手机框 `F1` 与收紧高对比取景框 `F2`，新增 `G1`/`M1`/`FL`/`TP`/`B2`（`B2` 自动默认 `pop_trigger="border_touch"`），新增可选 `bar_ratio` / `shadow_dir` 参数及材质分级双层物理阴影（接触影 + 动态浮动投影）。
  2. **Modal Serverless 第三渲染通道与三平台统一调度**：新增 `pipeline/modal_app.py`（L4 GPU、三 Volume、同款 4 个 FP16 模型、直出模式 + 12D 质检 + BGM 混音、抢占缓存重试、`$30/月` 硬预算闸门）、`drivers/modal-run-batch.py`（批量提交回拉驱动）与 `drivers/scheduler.py`（Colab L4 主力 -> Kaggle T4 溢出 -> Modal L4 补位、云盘预检与受保护集 `01/02/03/04/05/06/07/13` 防覆盖、`_logs/scheduler_locks.json` 跨通道防重锁、多通道共存不删副本）。
  3. **测试与文档同步**：新增 `docs/modal-setup.md`、`docs/v4.10.0-three-channel-requirements.md`、`tests/test_plan_b_v410.py`（接入 CI `test_plan_b_v44.py`），同步更新 `notebooks/PlanB_Colab_Runner.ipynb`、`README.md`、`SKILL.md`、`CHANGELOG.md`、既有回归测试及云盘《视频制作全流程.md》。
- **更新原因**：1）在既有 `A`/`F` 基础上丰富高质感的裸眼 3D 遮盖层视觉样式并引入双层物理投影增强立体感；2）应对 Colab L4 持续紧缺（2026-11-30 11 次抢卡全败），将已开通 `$30/月` 免费额度的 Modal Serverless 纳入正式第三渲染通道，实现三平台零追加支出统一调度。
- **变更文件**：
  - 新增：`pipeline/modal_app.py`、`drivers/modal-run-batch.py`、`drivers/scheduler.py`、`docs/modal-setup.md`、`docs/v4.10.0-three-channel-requirements.md`、`tests/test_plan_b_v410.py`
  - 更新：`pipeline/__init__.py`、`pipeline/config.py`、`pipeline/overlays.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v44.py`、`tests/test_plan_b_v46.py`、`tests/test_plan_b_v47.py`、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`（另同步云盘《视频制作全流程.md》）
- **影响范围与回滚点**：核心渲染管线与调度器升级至 `v4.10.0`，不触碰 `01/02/03/04/05/06/07/13` 已有成品、不动《视频归档台账》状态列、不删云盘文件、不改 4 个核心模型与 12D 质检逻辑；回滚点 `d5d3ea2`（v4.9.0）。
- **验收状态**：本机全量 `py_compile`、Notebook 编译检查及纯 Python 单元测试（`TestThreeChannelSchedulerV410`）通过；含 `cv2` 的完整离线回归测试（`v41/v44/v45/v46/v47/v410`）推送后由 GitHub Actions `cpu-regression` 自动复验。

### [2026-11-30 13:45] v4.9.0 正式版投产策略升级：默认直出成品、按需触发全帧检验并同步 11 项终审新口径
- **更新时间**：2026-11-30 13:45（UTC+8）
- **更新人**：Gemini（按Gavin Gu指令实施）
- **版本 / Commit**：`v4.9.0`（基于 `2a2a7e5` 提交并推送至 `main`）
- **更新内容**：
  1. `scripts/plan_b_render_v4.py` 新增 `--export-review-sheets` / `--no-export-review-sheets`（CLI 默认 `False`）：常规正式批次直接产出成品 MP4、封面与机器质检报告，跳过 `{ep}-全帧复核/` 接触表与三联图导出；仅成品不合格时再按需开启全帧复核。Python API `process_episode(..., export_review_sheets=True)` 保持向后兼容。
  2. `notebooks/PlanB_Colab_Runner.ipynb` 升级至 `v4.9.0`，Cell 3 新增 `EXPORT_REVIEW_SHEETS = False` 开关，并在说明栏同步正式版直出成品策略。
  3. 同步更新 `pipeline/__init__.py`、`README.md`、`SKILL.md`、`CHANGELOG.md`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`（新增 `test_v490_direct_delivery_skips_review_sheets_when_disabled` 回归测试）及云盘《视频制作全流程.md》，固化 2026-11-30 11 项终审新口径（片源问题单列；第 10 项脸宽与破框改参考项）。
- **更新原因**：3D-03～07 共 8 份（Colab + Kaggle）全帧视觉终审已全部 PASS，方案稳定性达到正式版生产标准；用户决定后续常规批次不再全量做全帧检验，直接出成品，仅在成品不合格时再触发全帧复核，大幅降低送审耗时与额度消耗。
- **变更文件**：`pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`README.md`、`SKILL.md`、`CHANGELOG.md`、`docs/UPDATE_LOG.md`（另同步云盘《视频制作全流程.md》）
- **影响范围与回滚点**：仅新增 `--export-review-sheets` 开关（CLI 默认直出成品，Python API 默认兼容）与文档/版本同步至 `v4.9.0`，不改变核心渲染画质、模型锁与云盘已成片；回滚点 `2a2a7e5`（v4.8.1）。
- **验收状态**：本机全量 `py_compile` 与全部离线回归单元测试通过；推送后由 GitHub Actions `cpu-regression` 自动复验。

### [2026-11-29 23:06] v4.8.1 日志目录收口：运行日志、监控与批次状态统一写入 `_logs/` 子目录
- **更新时间**：2026-11-29 23:06（UTC+8）
- **更新人**：Gemini（按Gavin Gu确认实施）
- **版本 / Commit**：`v4.8.1`（基于 `6dd3546` 提交并推送至 `main`）
- **更新内容**：
  1. `scripts/plan_b_render_v4.py` 新增 `LOGS_SUBDIR = "_logs"`，`save_batch_state` 自动建目录并写入 `{BASE_DIR}/_logs/_planb_batch_state.json`；`load_batch_state` 优先读 `_logs/` 并向后兼容旧根目录 `_planb_batch_state.json`。
  2. `notebooks/PlanB_Colab_Runner.ipynb` Cell 3 将 `_planb_run_{ts}.log` 和 `_planb_resource_monitor_{ts}.txt` 统一写入 `{BASE_DIR}/_logs/`；Cell 4 优先读取 `{BASE_DIR}/_logs/_planb_batch_state.json` 并兼容旧路径。
  3. 递增补丁版本号至 `4.8.1`，同步更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`（含新增 `_logs/` 与旧路径兼容单元测试）、`CHANGELOG.md`、`README.md` 与本留痕台账。
- **更新原因**：避免每次 Colab 渲染在 `裸眼 3D 大系列-第一批 25 条` 根目录平铺大量 `_planb_run_*.log`、`_planb_resource_monitor_*.txt` 和 `_planb_batch_state.json` 干扰剧集目录浏览。
- **变更文件**：`pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅调整运行日志与批次状态文件的存放子目录并递增补丁版本号 `v4.8.1`，向后兼容旧根目录状态文件，不影响云盘已成片与核心渲染逻辑；回滚点 `6dd3546`（v4.8.0）。
- **验收状态**：本机全量 `py_compile` 与离线单元测试通过；推送后由 GitHub Actions `cpu-regression` 自动复验。

### [2026-11-29 21:35] v4.8.0 新增 Kaggle T4 临时渲染通道文档并递增小版本
- **更新时间**：2026-11-29 21:35（UTC+8）
- **更新人**：Muse 2 号（按Gavin Gu指令记录并推送）
- **版本 / Commit**：`v4.8.0`（基于 `26ede37` 提交并推送至 `main`）
- **更新内容**：
  1. 新增 `docs/kaggle-temp-render-channel.md`，把 Kaggle Tesla T4 确立为 Colab L4 无空位时的临时并行渲染通道，写清启用原因（Colab 10 轮抢不到 L4、Colab 无「只接受指定 GPU」开关、3D-04 在 Kaggle T4 上 17.6 分钟跑通）与 10 项注意点（2 并发上限、中文文件名被剥、数据集挂载路径、VRAM 闸门只动 Kaggle 侧副本、BGM 待补、排队拥堵、额度与 1 号共享、不顺则凌晨回 Colab、归档质检不变）。
  2. 递增版本号至 `4.8.0`，同步更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md` 与本留痕台账。
- **更新原因**：Colab L4 当晚 10 轮（20:29–21:28）一次都没分到，五集批量无法开始；用户 20:48 特批 Kaggle 用 T4（T4 禁令只管 Colab）、21:27 令停 Colab 重试改走 Kaggle，并令把 Kaggle 作为临时方案写进项目流程、升一个小版本、线上线下都推。3D-04 已在 Kaggle T4 上跑通，证明该通道可行，需以版本化文档沉淀下来。
- **变更文件**：新增 `docs/kaggle-temp-render-channel.md`；更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅版本号标识与文档新增；管线渲染逻辑未改动（`scripts/plan_b_render_v4.py` 的 VRAM 闸门与「T4 禁止」口径保持不变，仅指 Colab）；不影响云盘已成片、Notebook 执行逻辑与 CI；回滚点 `26ede37`（v4.7.6 文档同步）。
- **验收状态**：本机全量 `py_compile` 通过；版本断言已同步至 4.8.0；推送后由 GitHub Actions `cpu-regression` 自动复验。Kaggle 通道本身已由 3D-04 实跑验证（T4、17.6 分钟、PASSED、无 OOM）。

### [2026-11-29 20:10] 文档同步：更新 SKILL.md、README.md 与云盘《视频制作全流程.md》至 Plan B v4.7.6
- **更新时间**：2026-11-29 20:10（UTC+8）
- **更新人**：Gemini（按Gavin Gu指令同步视频流程文档）
- **版本 / Commit**：`v4.7.6` 文档同步（基于 `2765ebc` 提交并推送至 `main`）
- **更新内容**：
  1. `SKILL.md` 从 `v4.5.0` 完整升级至 `v4.7.6`：同步 6 模块架构、`models/model_lock.json`、双质量档位、手法收敛 `A/F1/F2` + `pop_region`、Stage 3.5 BiRefNet 交叉复核、RAFT 原生 FP32 按需双向光流、12 维非阻断评分与 4 种覆盖率、`--auto-repair` 一次性最终编码、三模式隔离（`full_render/cpu_patch/gpu_patch`）、`-16 LUFS` 响度规范化与 `{ep}-quality-summary.json`。
  2. `README.md` 修正 `raft_small` 精度说明为原生 FP32，补充 `models/model_lock.json`、`--gpu-patch`、一次性最终编码与 `{ep}-quality-summary.json` 交付说明。
  3. 同步更新 Google 云盘权威操作手册《视频制作全流程.md》顶部版本元信息、第二节工具表与第八节四大硬闸门至 `v4.7.6`。
- **更新原因**：消除仓库 `SKILL.md` / `README.md` 与云盘《视频制作全流程.md》仍停留在旧版 `v4.1.2` / `v4.5.0` / `RAFT FP16` 的口径漂移，确保 Gemini 与 Muse/二哈严格按 `v4.7.6` 最新规范执行。
- **变更文件**：`SKILL.md`、`README.md`、`docs/UPDATE_LOG.md`（另同步 Google 云盘《视频制作全流程.md》）
- **影响范围与回滚点**：仅文档更新，不改动渲染代码与缓存指纹；回滚点 `2765ebc`。
- **验收状态**：文档内容与 `v4.7.6` 源码 100% 对齐。

---

### [2026-11-29 19:30] v4.7.6 热修复：修复 Stage 5 RAFT 光流 FP16/FP32 grid_sample 类型冲突崩溃
- **更新时间**：2026-11-29 19:30（UTC+8）
- **更新人**：Gemini（按Gavin Gu反馈的 Colab L4 第三轮实跑根因修复）
- **版本 / Commit**：`v4.7.6`（基于 `27ccbe3` 提交并推送至 `main`）
- **更新内容**：
  1. `pipeline/qc.py` 中 `OpticalFlowEngine` 加载 `torchvision.models.optical_flow.raft_small` 时移除 `.half()`，模型权重与输入张量统一使用原生 **FP32**（`torchvision_raft_small_fp32`），避免与 RAFT 内部 FP32 采样坐标在 cuDNN `grid_sample` 中产生 `Half vs Float` 类型冲突崩溃。
  2. `tests/test_plan_b_v47.py` 新增 `test_raft_small_uses_fp32_not_half` 回归守卫，防止后续误改回 `.half()`。
  3. 递增版本号至 `4.7.6`，同步更新 `pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`CHANGELOG.md`、`README.md` 与本留痕台账。
- **更新原因**：Colab L4 实跑 `v4.7.5` 时，Stage 5 首次调用 RAFT 光流质检即因 FP16 特征与内部 FP32 采样网格不匹配导致 cuDNN `grid_sample` 必现崩溃；`raft_small` 在 `272×480` 下 FP32 显存与耗时极低，改为原生 FP32 即可彻底根治。
- **变更文件**：`pipeline/qc.py`、`pipeline/__init__.py`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：仅修复 Stage 5 GPU 光流推理精度与版本标识，不影响 Stage 1–4 缓存（Colab 可直接复用既有缓存重跑 Stage 5）；回滚点 `27ccbe3`（v4.7.5）。
- **验收状态**：本机全量 `py_compile` 与防退化断言检查通过；推送后由 GitHub Actions `cpu-regression` 自动复验，随后在 Colab L4 直接重跑 `3D-07` 验证 Stage 5 通过。

---

### [2026-11-29 18:30] v4.7.5 工程稳定性、统一模型锁、光流防误判、修复闭环与一次性编码升级
- **更新时间**：2026-11-29 18:30（UTC+8）
- **更新人**：Gemini（综合第三方源码/CI 审查意见与Gavin Gu确认方案实施）
- **版本 / Commit**：`v4.7.5`（基于 `2439f03` 提交并推送至 `main`）
- **更新内容**：
  1. **修复全部 4 类 CI 回归测试问题与三模式严格隔离**：明确划分 `full_render` / `cpu_patch` / `gpu_patch` 三种运行模式，`cpu_patch` 严禁静默加载 BiRefNet/SAM2/RAFT CUDA；修复 `test_plan_b_v47.py` `torch.nn` 依赖问题、`test_plan_b_v45.py` 缓存指纹按真实 `stage35(tech)` 依赖断言与离线子进程关闭 `birefnet_verify`、`test_plan_b_v46.py` 离线子进程与时长边界，新增 V4.7.5 专项单测。
  2. **统一模型版本锁与全链路留痕**：新增 `models/model_lock.json` 统一管理 MatAnyone2/1、BiRefNet、SAM2.1、Video-Depth-Anything、RAFT Small 与 Real-ESRGAN（支持 SHA256 校验）；Stage 3.5 与 Stage 5 记录实际解析的模型 Commit SHA，并在模型切换时显式卸载防 VRAM 共驻。
  3. **按需双向光流防高速运动/遮挡/镜切误判**：常规帧保持单向光流零额外开销，仅疑似帧触发前向-后向一致性校验与镜头切换检测；可靠光流确认运动平滑时不再因原始 `alpha_iou_prev` 误判为 D 级闪烁。
  4. **自动修复闭环 4 项核心修复**：取消 `round_accepted == 0` 提前 `break` 允许 Round 1→2→3 分级升级；统一修复前后 `refine_alpha` 标准化蒙版评价基准；补全前后双邻帧光流不劣化检查；增加 BiRefNet 自我验证偏差拦截守卫；新增 `flow_guided_interpolate` 运动补偿插值。
  5. **取消冗余中间视频编码**：启用 `--auto-repair` 时，初遍仅做逐帧三层合成预览与全帧质检（不启动 `ffmpeg` 编码），全部修复完成后统一一次性编码最终 MP4。
  6. **非阻断目标字段、4 种覆盖率与质量总表**：`profiles/{standard,premium}.json` 明确 `visual_score_blocks_delivery: false` 及 `target_average_score`/`target_frame_score`；输出 `decode / programmatic_qc / independent_model_verify / human_or_vlm_review` 4 种覆盖率及 `{ep}-quality-summary.json`。
- **更新原因**：
  1. 解决 V4.7.0 在 GitHub Actions CI 中的 4 类回归失败及 `cpu_patch` 误触 GPU 隐患；
  2. 消除自动修复单轮无采纳提前终止、蒙版基准错位、高速运动误报与 BiRefNet 自我验证偏差；
  3. 避免 `--auto-repair` 开启时的二次 `libx264` 冗余编码，为 `3D-07` Colab L4 同源盲测与批量生产做好工程收口。
- **变更文件**：
  - 新增：`models/model_lock.json`
  - 更新：`pipeline/__init__.py`、`pipeline/config.py`、`pipeline/matting.py`、`pipeline/qc.py`、`pipeline/repair.py`、`profiles/standard.json`、`profiles/premium.json`、`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v45.py`、`tests/test_plan_b_v46.py`、`tests/test_plan_b_v47.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：核心管线升级至 `v4.7.5`（100% 向后兼容历史 CLI 与产物，不影响云盘已成片）；回滚点 `2439f03`（v4.7.0 基线）。
- **验收状态**：全量 107 项离线回归测试（`v41/v44/v45/v46/v47`）已全部通过（0 fail, 0 error），本机全量 `py_compile` 通过；推送后触发 GitHub Actions `cpu-regression` 复验，随后在 Colab L4 执行 `3D-07` 实跑与 `model_lock.json` SHA 固化。

---

### [2026-11-29 17:30] v4.7.0 工程质量架构升级：6 模块拆分 + BiRefNet 独立交叉复核 + RAFT 光流 + 12 维 S/A/B/C/D 评分 + 自动修复闭环
- **更新时间**：2026-11-29 17:30（UTC+8）
- **更新人**：Gemini（按Gavin Gu审定方案设计与实施）
- **版本 / Commit**：`v4.7.0`（基于 `9a7ffc8` 提交并推送至 `main`）
- **更新内容**：
  1. **6 大核心模块解耦与双质量档位配置**：新建 `pipeline/`（`config.py`、`overlays.py`、`matting.py`、`qc.py`、`repair.py`、`delivery.py`）与 `profiles/standard.json`（10s/3 轮修复）、`profiles/premium.json`（20s/5 轮修复+懒加载 SAM2），保留 `scripts/plan_b_render_v4.py` 作为 100% 向后兼容 CLI 与导出门面。
  2. **Stage 3.5 BiRefNet 全帧独立交叉复核**：严格分离生产模型（MatAnyone2）与复核模型（BiRefNet 1024 FP16 批量推理，0 新增依赖），逐帧比对核心 IoU、召回率、耳/头上区召回率与背景误抠率，差异帧自动落盘参考蒙版。
  3. **光流运动补偿时序质检**：GPU 优先启用 `torchvision.models.optical_flow.raft_small` FP16（0 新增依赖），CPU 自动切换 OpenCV `DISOpticalFlow`，通过光流 warp MAE 区分猫咪快速运动与真实抠图闪烁。
  4. **12 维 S/A/B/C/D 评分卡 + Veto-First 一票否决**：逐帧输出 12 维得分与等级（`S/A/B/C/D`），严重缺陷一票否决强制判 `D/FAIL`，等级印在 100% 编号复核接触表上。
  5. **`--auto-repair` 多轮自动修复闭环 + 回滚守卫 + 懒加载 SAM2**：合并连续异常区间、按轮递增策略、修复前后及相邻帧不劣化自动回滚、永久写入 `{ep}-repair-history.jsonl`，并在重度持续漏抠时支持懒加载 SAM2 重定位（不可用时显式告警并干净回退 BiRefNet）。
  6. **按需跳过深度估计 + 局部破框区域**：`pop_t` / `pop_frame_start` / `border_touch` 自动跳过 Stage 4 深度估计；新增 `pop_region`（`all` | `top_only` | `bottom_only`）。
  7. **Notebook 与全套离线回归测试**：更新 `notebooks/PlanB_Colab_Runner.ipynb` 接入 v4.7.0 全部参数与 12 维评分展示；新增 `tests/test_plan_b_v47.py` 并挂载到 `tests/test_plan_b_v44.py` 供 CI 自动执行。
- **更新原因**：
  1. 吸收第三方 v4.6 工程化方案中的高价值设计（生产/复核分离、光流运动补偿、12 维分级+一票否决、连续区间自动修复闭环与回滚、模块化配置、按需深度与局部破框），在不引入脆弱依赖、不牺牲稳定性的前提下大幅提升工程质量与自动化成片率；
  2. 解决单模型自查无法发现稳定漏抠耳朵/误抠背景的盲区，以及单文件过长不利维护的问题。
- **变更文件**：
  - 新增：`profiles/standard.json`、`profiles/premium.json`、`pipeline/__init__.py`、`pipeline/config.py`、`pipeline/overlays.py`、`pipeline/matting.py`、`pipeline/qc.py`、`pipeline/repair.py`、`pipeline/delivery.py`、`tests/test_plan_b_v47.py`
  - 更新：`scripts/plan_b_render_v4.py`、`notebooks/PlanB_Colab_Runner.ipynb`、`tests/test_plan_b_v41.py`、`tests/test_plan_b_v44.py`、`CHANGELOG.md`、`README.md`、`docs/UPDATE_LOG.md`
- **影响范围与回滚点**：核心管线升级至 `v4.7.0`（100% 向后兼容 `v4.1`–`v4.6` CLI 与测试接口，不影响云盘已成片）；回滚点 `9a7ffc8`（v4.6.0 基线）。
- **验收状态**：本机 `py_compile` 全量模块/脚本/测试及 Notebook 编译通过；推送后由 GitHub Actions `cpu-regression` 自动执行全套 5 份离线回归测试（`v41/v44/v45/v46/v47`），随后在 Colab L4 对 `3D-07` 实跑验收。

---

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
