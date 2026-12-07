# Changelog

All notable changes to OutFrame-GG (repository `naked-eye-3d-pipeline`) are documented here.
For per-push audit records (time, author, reason, files, scope & rollback), see [docs/UPDATE_LOG.md](docs/UPDATE_LOG.md).

---

## [4.28.1] - 2026-12-07

3D-05 奶牛猫重渲两次都没出片（二哈 2026-12-07 报告）。第一次只建完镜像，渲染函数从未启动；第二次跑了约 20 分钟，在最终编码时被 Modal 取消。管线代码里没有任何地方会发取消，两次都出在提交方式：渲染要靠提交机器上一个一直挂着的 `modal run --detach` 进程。

### Fixed
- **提交改为 spawn，不再依赖本地客户端一直在线**：`cli_entry` 新增 `--spawn-only`，用 `fn.spawn()` 起渲染、打印 `[SPAWNED] fc-… app=ap-…` 后立即返回。`batch.py render` 带上这个参数，等这一行出现（最多 15 分钟，覆盖镜像重建），再给客户端最多 60 秒自行退出。以前一见 `ap-` 就返回，客户端在 `.remote()` 之前或渲染途中被回收，渲染就没了。
- **只有 app id、没有 spawn 行，视为没起来**：提交时报 `SubmitError`（"nothing is running, safe to resubmit"）；从日志恢复 pending 时也必须看到 spawn 行才进 `rendering`，状态里记下 `call_id`。
- **取消也记账**：Modal 的 `InputCancellation` 是 `BaseException`，原来的 `except Exception` 接不住，被取消的渲染既不记流水账也不提交 Volume。现在用 `record_interrupted_run` 记为 `cancelled` / `failed` 并提交 Volume（尽力而为）。这是流水账比账单少的原因之一。
- **`status` 不再把消失的 app 一直显示成 rendering**：app 已不在 `modal app list` 里、Volume 上也没有成片时，查 `modal app info <id> --json`；已停止就判 failed，并在状态里存 `stop_info`（`state`、`stopped_at`、`stopped_by`）。`stopped_by` 有值说明有人执行了 `modal app stop` 或在网页上停的。查不到时仍按 running 处理（和以前一样）。

### Notes
- 阶段缓存不受影响：重提 3D-05 时 stage1–4 命中缓存，只重跑 stage5（stage5 本身没有中途存档）。
- 不经 `batch.py` 的直跑（`golden_bench.py` 打印的命令、`drivers/modal-run-batch.py`）仍用阻塞的 `.remote()`，行为不变。

## [4.28.0] - 2026-12-07

Gavin Gu："一起做吧。但我感觉白色的边框有点假，质感比较差。"

### Changed
- **系列集默认用框的原色**（`config.SERIES_FRAME_TONE = "native"`，`episode_frame_tone`）：黑边、深色手机框不再因为猫是深色就自动换成浅色（3D-05 奶牛猫因此出现了白边）。黄金样片仍是 `auto`；单集仍可在 `outframe_config.json` 里写 `frame_tone` 覆盖。
- **渲染预算改读 Modal 实际账单**：`render` 先跑 `modal billing report --for "this month" -r h --json`（按小时，当天到最近一个整点也算进去），取账单、管线流水账、`--spent-usd` 三者最大值。输出里同时打印账单和流水账；读不到账单时提示改用 `--spent-usd`。原因：流水账漏记黄金样片直跑和容器开销（12-07：流水账 $7.71，账单 $13.12）。
- **仓库代码改为容器启动时挂载**（`add_local_dir(copy=False)`）：改代码不再重建 Modal 镜像。镜像里的检查改成只查第三方依赖和 Video-Depth-Anything（`DEPS_IMPORT_CHECK_CODE`），并且排在挂载之前；挂载时忽略 `.git`、`.github`。上一版每次 `git pull` 后第一次运行都要多等约 3 分钟。

## [4.27.1] - 2026-12-07

修复 collect 把已完成的渲染误判为失败（二哈 2026-12-07 报告）。

### Fixed
- **`_volume_has` 中文文件名比对失效**：`modal volume ls --json` 返回的非 ASCII 文件名里，`\uXXXX` 是字面量（反斜杠加 u 加十六进制），`json.loads` 之后也不会解码，所以 `3D-04-最终剪辑版-B块-Modal-L40S.mp4` 永远对不上，`poll` 判 failed，`collect` 拒绝下载。现在先把连续的 `\uXXXX` 解码（含代理对），再做 NFC 规范化后比对；不属于 `\uXXXX` 的反斜杠保持原样。
- 影响：第二批 3D-04、3D-05 在 Modal 上都 PASSED（S 级 9.82 / 9.79），却卡在 `rendering`。修好后重跑 `collect` 即可，不用重新渲染。

## [4.27.0] - 2026-12-07

吸猫收尾可以铺满屏幕（Gavin Gu："要不我们就极端一点，最后就直接铺满整个屏幕"）。取代 v4.24 的方案①（半张脸、画框上沿露着）。

### Changed
- **原片预检 `frame_visible` 只看 7.6 秒以前的帧**（`rules_3d.ENDING_START_SEC`）。7.6 秒以后猫脸盖住画框不再扣分；7.6 秒以前盖住画框仍然 FAIL，阈值不变。提示语改为"7.6 秒前停在约一个身长，只有吸猫收尾可以铺满屏幕"，不再和收尾设计矛盾。
- **提示词预检 `closest`**：`fills the frame`、`extreme close-up`、`macro` 只在 7.6 秒以前的段落里给 WARN；收尾段可以写。
- **Gemini 任务书**：收尾句改为 `until its face fills the whole screen edge to edge; nose closest to the lens, eyes in sharp focus`；原因表、自查清单同步，并新增一条"6.5–7.6 秒仍停在约一个身长"。示例仍由测试保证通过预检。
- SKILL.md 同步。

### 不变
- 0–7.6 秒的规则全部不变：开头在窗口内、4.5–6.5 秒出框、6.5–7.6 秒停在约一个身长。出框的立体感靠这一段。
- 收尾仍不许舔、碰镜头，不许甩头、扑、后退。

## [4.26.2] - 2026-12-07

原片预检分段计时。第一次实跑：GPU 计费 61 秒（约 $0.010），端到端约 11 分钟，需要查清另外约 10 分钟花在哪里。

### Changed
- `check-clips` 结束时分段打印：每个集文件夹的上传用时、`modal run` 总用时、GPU 计费秒数，以及这次是否重建了 Modal 镜像（输出里有 `Building image`）。

## [4.26.1] - 2026-12-07

原片预检去掉 CPU 路径（Gavin Gu："CPU 路径不要保留，直接去掉吧"）。

### Removed
- **`check-clips --where` 和 CPU 退路**：原片预检只在 Modal T4 上跑。Modal 失败时打印 `Modal preflight FAILED`，什么都不记录，返回 1；没装 modal CLI 也直接报错。`check-clips` 不再接受 `--device`、`--biref-size`。

### Changed
- 测试新增 `tests/fake_modal.py`：假的 Modal runner 在本地执行 T4 函数的同一段代码，检查逻辑仍按真实阈值测。

## [4.26.0] - 2026-12-07

原片预检从 CPU 搬到 Modal T4，解决"一集预检要 1 小时"的问题。

### Changed
- **`check-clips` 默认在 Modal T4 上跑**（`pipeline/modal_app.py` 新增 `preflight_clips_modal_t4`，`pipeline/batch_render.py` 新增 `preflight_remote`）：
  - 把这一批待查的集的文件夹传到 `outframe-sources` 卷（和渲染用同一路径），一次 T4 调用查完全部，用 `modal run -w` 取回结果。
  - 模型、阈值、采样（每秒 4 帧，每集 40 帧）和 CPU 路径完全一样，只是换了硬件。一批几分钟、几美分。
  - 花费记入 Modal 花费日志，标 `kind: preflight`；`measured_cost_per_ep` 只算渲染，不会被预检拉低。
  - `--where auto|modal|local`：auto（默认）Modal 不可用时退回 CPU 并警告；modal 失败就报错；local 只用 CPU。
- **断点续跑**：每查完一集立刻写入 `status.json`。以前整批查完才保存，机器中途重启会白跑（这次 3D-04 第一轮跑了 58 分钟没出结果）。
- **CPU 路径打印进度**：每集约 8 次，显示第几帧、已用时间、大约剩余时间（`check_clip(progress=...)`）。
- 一集原片读不出来时记为 FAIL（`clip_unreadable`），不影响同批其他集。

## [4.25.0] - 2026-12-07

开头钩子（Gavin Gu选方案③），呼吸声和呼噜声改为必写。

### Added
- **发布版 = 2 秒钩子 + 成片**（`pipeline/hook.py`、`batch.py hook`）：
  - 截取起点取"出框时刻 + 0.8 秒"和"片尾前 3.2 秒"两者中较晚的一个，截 2 秒。这一段从爪子已越过画框开始，到凑近吸猫、呼噜声响起为止。
  - 硬切后接完整成片，切点两侧各做 30 毫秒音频淡入淡出。输出 `<集号>-发布版.mp4`，约 12 秒，24 fps。
  - 原成片不动。状态里记录钩子截取的时间窗。

### Changed
- **`purr_audio` 从 WARN 改为 FAIL**：提示词漏写呼吸声或呼噜声，会被自动退回 Gemini。
- 手册：
  - 原片分辨率约 720p 即可，略小一点也行（预检本来就不卡原片分辨率）；
  - 生成原片要用提示词全文，包括 Audio 行；
  - 第 5 步改为 collect → hook → report，发小红书用发布版。

## [4.24.1] - 2026-12-07

文档更正，代码不变。

### Changed
- **原片生成**：10 秒标准版由 Muse 直接生成，只有 20 秒精品版走 Google Flow。手册写明生成设置：9:16、10 秒、24 fps、≥720p、以首帧为第一帧、带声音。
- **角色卡**：Gemini 已连接云盘，任务书新增六只猫的角色卡和写实参考图位置表，Muse 不再上传。

## [4.24.0] - 2026-12-07

吸猫收尾（Gavin Gu选方案①）。

### Added
- **成片收尾 BGM 自动压低**（`pipeline/delivery.py`）：从片尾前 2.6 秒起（10 秒片即 7.4 秒），用 0.4 秒把 BGM 再压低 10 dB，让呼吸声、呼噜声听得清。整体仍 -16 LUFS。render-manifest 记录 `bgm_ending_duck_db`。
- **提示词预检新增两项**：
  - `purr_audio`：Audio 行没写呼吸声或呼噜声时给 WARN。
  - `ending` 增加一种情况：舔、碰镜头会导致失焦，给 WARN。

### Changed
- **Gemini 任务书**：
  - 7.6–10 秒改为"慢慢凑近镜头嗅一嗅"：脸最大到画面宽度一半，耳朵上方留空，画框上沿要露着。
  - Audio 行固定为 6.5 秒起的近距离呼吸声、7.6 秒起的呼噜声。
  - 示例、第零节原因表、自查清单、退回对照表同步更新。示例仍由测试保证通过预检。
- SKILL.md、手册同步；手册注明先试做 3D-04、3D-05。

## [4.23.0] - 2026-12-07

猫咪出圈系列出场猫排班（Gavin Gu选方案③，并把橘猫定为主客串）。

### Added
- **出场猫按集号排班**（`pipeline.config.series_cast`）：
  - 主角是三花猫、黑白奶牛猫，每 10 集各 4 集。
  - 客串每 10 集 2 集。客串顺序为 金渐层 → 橘白 → 布偶 → 橘白，每 5 集换一次，所以橘白虎斑猫占一半客串（第 3 号位）。
  - 相邻两集不会是同一只猫。
- **`batch.py plan <起> <止>`**：列出每集的猫和画框，并打印发给 Gemini 的那句话。保护集不会被排进去。
- **`import-gemini` 核对出场猫**：块头的品种和排班不符时拒绝导入。只有Gavin Gu临时换猫时才加 `--any-cast`。

### Changed
- 任务书：每集用哪只猫照 Muse 消息逐集写，程序会核对。
- 手册：Muse 先跑 `plan`，不再问Gavin Gu出场猫；新增排班表。

## [4.22.1] - 2026-12-06

### Fixed
- docs/UPDATE_LOG.md：恢复被 v4.22.0 误改的 v4.21.0 验收记录。

## [4.22.0] - 2026-12-06

猫咪出圈系列：画框按比例自动分配；Gemini 任务书对齐《小红书运营总规范》V5.1。

### Added
- **猫咪出圈系列画框分配**（`pipeline.config.series_tech`）：
  - 比例为 F1 50%、A 30%、TP 20%，按集号个位数固定分配（0 F1、1 A、2 F1、3 TP、4 F1、5 A、6 F1、7 TP、8 F1、9 A）。
  - 每 10 集正好是这个比例，相邻两集不同框，重渲染不变。
  - 本集 `outframe_config.json` 的 `tech` 优先；`check-clips` 用同一规则。

### Changed
- **Gemini 任务书对齐总规范 V5.1**：
  - 主角只用 V4.2 六猫中Gavin Gu指定的出场猫，附六个品种锁定短语和共用尾句，要求逐字照抄。
  - 首帧对照角色卡出图。
  - 提示词改为 V5.1 骨架：正面描述，不写任何框的名字，最后一行是 Avoid 行。
  - 文案改为 3 个备选标题（6–14 字）、正文 ≤15 字、4–6 个标签。
  - 完整示例换成三花猫，仍由测试保证通过 `check-prompts`。
  - v4.21 任务书里"猫狗兔等各种主体""每集换主体"的写法和总规范"只用六猫"的红线冲突，已删除。
- **操作手册**：Muse 要把出场猫的角色卡一起上传给 Gemini；Gavin Gu没指定出场猫时先问他。新增画框分配表。

### Fixed
- **提示词预检误判 V5.1 的 Avoid 行**：`Avoid: text, watermark, human hands, …` 原来被当成"要求画文字、人手"判为 FAIL，现在整行视为否定。

## [4.21.1] - 2026-12-06

文档补充，代码行为不变。

### Added
- **Gemini 任务书新增第零节"先了解我们在做什么"**：说明成片效果、一集的生产链路（Gemini → Flow → 程序 → 成片），并逐条解释每条规则的原因。
- **操作手册新增"第一次开工前（Muse 必读）"**：列出四份必读文件。读完后 Muse 先用 5 句话向Gavin Gu复述理解，Gavin Gu确认后再开工。

## [4.21.0] - 2026-12-06

Gavin Gu不再看首帧，只看成片；第二批从 3D-04 重新开始。

### Added
- **docs/gemini-裸眼3D生产任务书.md**：发给 Gemini 网页版（任务模式 · Gemini 4 Neon · 思考 High）的任务书。内容包括：
  - 首帧标准和提示词五段时间码；
  - 文案要求；
  - 程序能拆分的输出格式（`=== 3D-XX | 主体 | 场景 ===` 块，以 `=== END ===` 结尾）；
  - 自查清单，以及每个检查项被退回时怎么改。
  - 其中的完整示例由测试保证能通过 `check-prompts`。
- **`batch.py import-gemini <批次> <回复文件>`**（`pipeline/gemini_import.py`）：把 Gemini 的回复拆成每集文件夹、`视频提示词.md` 和 `小红书发布文案.md`。重做时更新同一集的文件夹；拒绝写入保护集。
- **`batch.py approve --auto`**：自动放行首帧和提示词都没有 FAIL 的集（记为 `approved_by: auto`）；有 FAIL 的集列为 REGENERATE，退回 Gemini。FAIL 永远不会自动放行。

### Changed
- **保护集改为 3D-01、3D-02、3D-03**（Gavin Gu保留的三集），原为 3D-01–07、3D-13。
- **第一批的逐集预设（`KNOWN_PRESETS`）只用于金样本文件夹**：新的 3D-04 等从默认（A 框）和本集 `outframe_config.json` 开始，不再继承第一批同号集的画框（例如旧 3D-08 是 F1）。
- **`check-clips` 默认按每集自己的画框检查**（`outframe_config.json` 的 `tech`，否则 A）；原来所有集都按 F1。
- 操作手册、SKILL.md、README 改为新流程：Gavin Gu说做哪几集 → Muse 驱动 Gemini → 导入 → 预检 → 自动放行 → Flow → 渲染 → 交成片。

## [4.20.1] - 2026-12-06

文档整理，代码行为不变。

### Changed
- **SKILL.md 按 v4.20 重写**：
  - 分工改为 Gemini / Gavin Gu / Muse / Claude 四方：代码和审计记录由 Claude 负责，Gemini 不再负责代码；
  - 渠道顺序更正为 Modal 优先、Colab 其次、Kaggle T4 需同意（原文还写着 Colab 为主）；
  - SeedVR2 7b 档门槛更正为 60 GB；
  - 列出三道预检的判定表、放行规则和预算规则；
  - 汇总 v4.18–v4.20 的出框保护措施和质量门；
  - 新增"暂缓"一节。
- **README**：新增批量生产快速入门、路线图；仓库结构补上 v4.19–v4.20 新增的文件。
- **golden/README.md**：补上 G02 的出框时间窗、灰区规则，以及"两次运行一致后才冻结基线"。
- **docs/gpu-channels.md**：7b 档门槛改为 60 GB。

### Added
- **docs/批量生产操作手册.md**：中文操作手册，内容包括流程、文件约定、发给 Gemini 的首帧与提示词标准（替代总规范 V2.0 的裸眼 3D 一节）、每一步发给 Muse 的话、常见情况处理。

### Deferred
- 出框收回限速：先用 v4.20 的阶段指纹定位 G01 两次运行从哪一步开始分叉，再做。

## [4.20.0] - 2026-12-06

裸眼 3D 批量生产：三道自动预检、一条命令批量渲染、批次报告，以及 v4.19 实跑暴露的渲染稳定性问题。

### Added
- **批量工具** `scripts/batch.py`（状态存在 `<批次>/_batch/status.json`，每条命令可重跑、可续跑）：
  - `check-frames`：首帧预检，生成拼图 `_batch/首帧预检.jpg`；
  - `check-prompts`：提示词检查，生成 `_batch/提示词检查.md`；
  - `approve`：Gavin Gu放行（不合格的集必须带 `--override "<原话>"`）；
  - `check-clips`：原片预检，生成 `_batch/原片预检.md`；
  - `render` / `status` / `collect`：Modal L40S 4 条并行、后台运行，限流时退避重试；月度上限 $30 不变，预算放不下的集排进 Colab L4 队列；
  - `report`：`_batch/批次报告.md`，列出需要人看的集。
- **首帧预检** `pipeline/frame_check.py`：画幅、内嵌边框、主体被裁、中央区域、主体高度、前景遮挡、前进路线、逆光与轮廓光、背景纵深、平台界面区。
- **提示词检查** `pipeline/prompt_check.py`：v4.19 时间码四段、4.5–6.5 秒头或前爪先破框、引用本集首帧、最近距离、结尾慢动作、禁用词（带否定词的不算）、无背景音乐、逆光、隔物拍摄。
- **原片预检补充**：时长、帧率、画幅；内嵌边框；原片开头是否就是锁定首帧（结构相似度）。
- **规则唯一来源** `pipeline/rules_3d.py`。
- **可复现模式与阶段指纹** `pipeline/repro.py`：渲染开始时固定随机种子、关闭 cuDNN 自动调优、启用确定性算子；render-manifest 记录底片、蒙版、深度曲线和成片的指纹，两次运行可以逐阶段比对差异从哪里开始。
- **黄金样片测试台灰区**：只差在噪声范围内（可见疑帧超出 ≤3 帧、最差 1 秒窗口低 ≤0.3）的样片判为 `rerun` 并给出重跑命令，不直接判失败。

### Fixed
- **交付时清除框外孤立噪点**（G01 v4.19 第 146/153/154 帧）；清除后仍测得噪点时质量门报 `delivery_floating_blob_frames`。
- **每集费用估算**从 $0.30 改为实测约 $0.77，并按最近 10 次记录的均值更新。

### Changed
- 画幅容差 3%：Flow 原片是 672×1216，Gemini 首帧是 768×1344，都比 9:16 偏 1.6–1.8%。

## [4.19.0] - 2026-12-06

基于 v4.18.0 黄金样片实跑（Modal L40S）的结果修改。

### Fixed
- **出框闪烁的真正来源是自动修复（G02 帧 54/55/59）**：
  - 原始蒙版的框外面积是平滑的。闪烁来自自动修复：相邻帧用了不同的修法（收紧边缘、不同比例的 BiRefNet 混合），边缘收紧又把虚化的尾巴削掉了。修复后的帧直接替换蒙版，绕过了 v4.18 的框外三帧中值。
  - 修法：自动修复结束后，在修复过的蒙版上再做一次框外三帧中值（`BorderTemporalMatteSource` 透传 `has_override`）；修复候选若会让框外面积相对前后帧出现单帧缺失或冒出（`repair_creates_pop_flicker`），一律回滚。
- **最差 1 秒窗口不再跨越空档**：只在连续帧段内滑动。v4.18 先把出框帧挑出来拼在一起再滑动，出框分成两段时，窗口会把相隔几秒的帧连起来算。
- **SeedVR2 档位固定**：
  - 7b 的显存门槛从 45 GB 提到 60 GB。L40S 主机报告的显存在 44.4–47.4 GB 之间，同一种卡有时选 7b、有时选 3b。
  - 命中 Stage 1b 缓存时，核对底片是哪个档位做的；与本机应选的档位不一致就重跑。没有 GPU 的 CPU 补帧仍直接复用缓存。

### Added
- **1080p 成片质检**：交付时对实际成片的蒙版（放大加 ViTMatte 精修之后）逐帧统计框外面积、碎块和闪烁，并对比 720p 审片的偏差（`delivery_frame_stats` / `summarize_delivery_qc`）。质量门加一条：成片闪烁帧 ≤ 2。结果写入 quality-summary 的 `delivery_qc`，bench 的闪烁帧取预览和成片两者中较大的值。
- **原片预检** `scripts/source_preflight.py` + `pipeline/source_check.py`。渲染前用 BiRefNet 和 Depth Anything V2 Small 对原片抽帧检查，共 6 项：
  - 开场 4 秒主体完整在框内（1.5 秒前就出框判 FAIL，1.5–4 秒之间判 WARN）；
  - 主体和镜头之间没有遮挡（只算盖在主体轮廓内、比主体更近的东西，脚下的地面和旁边的物体不算）；
  - 破框时刻在 4.5–6.5 秒；
  - 最近时框仍然看得见：用框外轮廓带未被主体盖住的比例衡量，不用主体高度。在 4 条原片上校准：G01 的 10% 分位是 39%，判 FAIL；G02、G03 在 70% 以上。主体高度区分不开好坏，G02 最近时有 88% 高，成片照样好看；
  - 破框后没有快动作；
  - 主体曝光正常。
  
  任何一项 FAIL 就退回重新生成。CPU、MPS、CUDA 都能跑；CPU 上可加 `--biref-size 512` 提速。
  
  4 条黄金样片原片的实测结果与肉眼判断一致：

  | 原片 | 结果 | 原因 |
  |---|---|---|
  | G01 | FAIL | 开场就出框、没有铺垫、框被盖住 |
  | S01 | FAIL | 前景叶子遮挡 22% |
  | G02 | WARN | 尾巴 2.5 秒碰框 |
  | G03 | WARN | 3.0 秒碰框，破框后甩头 |
- **SKILL.md 原片规则**（与预检一一对应）：
  - 开场 4 秒主体（含尾巴、耳朵）在中间区域内；
  - 主体和镜头之间不能有任何东西；
  - 深色主体避免强逆光；
  - 破框在 4.5–6.5 秒、由头或爪子领先；
  - 最近时框要看得见；
  - 破框后只做慢而小的动作。

### Changed
- `models/model_lock.json` 升到 1.1 版：所有 Hugging Face 权重锁定到具体提交，各项补上许可证说明，Video-Depth-Anything 权重做 sha256 校验。MatAnyone2 锁定的版本与 v4.17.1 实跑解析出的提交一致。权重版本参与缓存键，所以升级后第一次运行会重跑 Stage 1–4。
- 黄金样片 G02 的出框时间窗改为 [2.5, 6.5]。两次实跑的触发时刻都是 3.04 秒；v4.17.0 定的 [4.5, 8.5] 是实跑之前的估计。

### Tests
- `tests/test_outframe_v419.py`（19 项）：修复闪烁检查、修复后中值、窗口不跨空档、成片质检、门控、SeedVR2 档位与缓存核对、权重锁定、原片预检六项、G02 时间窗。

## [4.18.0] - 2026-12-06

第一次黄金样片实跑（v4.17.1，Modal L40S）暴露了两类问题：成片里有肉眼可见的缺陷，而质检没有抓到，或者抓了一堆看不见的东西。本版两边一起改。

### Fixed — 成片缺陷
- **框外漂浮的断腿（S01 帧 94–129，约 1.5 秒）**：猫身体被前景叶子挡住，框下只剩一截腿，被当成主体画在画布上。
  - 新增出框锚定闸门 `anchored_outframe_keep`：画在框上的部分，必须和窗口内至少 1500 REF px 的不透明主体连在一起（允许 24 REF px 间隙，胡须、毛丝、爪垫仍算连着），否则不画。窗口内像素不动。
  - 接触保护判断"是否碰框"时也用这条规则（`subject_border_overlap(anchored=True)`），断开的腿不再把出框起点往前拉。用 S01 真实蒙版回放：出框起点从 3.75s 回到 4.625s，帧 94–110 不再出框；v4.17 逻辑回放仍得 3.75s，与 manifest 一致。
- **甩头时框外的灰色半透明片（G03 帧 171）**：新增 `outframe_haze_weight`，框上、alpha < 0.6、离不透明主体超过 36 REF px 的部分逐渐淡出，到 72 REF px 时为 0。毛边和胡须在这个距离内，不受影响。闸门按主体运动方向同步做运动模糊，快速运动的爪子保留拖影。
- **出框瞬间尾巴闪烁（G02 帧 54–61：出、消失、出、又消失）**：新增 `BorderTemporalMatteSource`，只在框的区域对蒙版做前后三帧逐像素中值，补掉单帧丢失，也去掉单帧冒出的碎块。窗口内蒙版不变。
- 三项默认开启；配置项 `outframe_anchor`、`outframe_haze`、`border_temporal_median` 可单独关闭。manifest `depth_cues` 记录开关状态，每帧 QC 记录闸门去掉的像素 `outframe_gate_removed_px`。

### Changed — 质检口径（按观众实际看到的画面）
- **可见性**：每帧记录 `visible`（出框权重 > 0.02）。出框前，蒙版不会画到框上，蒙版错误观众看不到。v4.17 的 G03 有 21 个疑帧，其中 15 个属于这种情况。新增 `visible_suspect_count` / `visible_suspect_frames`；质量门的残留 D 帧和连续坏帧只统计可见帧，同时另报包含不可见帧的数字。
- **漂浮碎块**：`measure_floating_blobs` 只统计离主体超过 12 REF px、且粗于毛丝（内切半径 > 2 REF px）的小块。v4.17 把胡须、爪垫算成碎块，G01、G02 的疑帧中各有 12–13 个是这个原因。旧口径值保留为 `floating_blob_px_v417`。
- **出框闪烁**：新增 `detect_pop_flicker`。出框部分的面积低于前后两帧的 60%（缺失），或高于两帧的 1/0.6 倍（冒出），即记为 `pop_flicker`。旧 `pop_drop` 要求上一帧 ≥ 3000 px，而且只看缺失。
- **最差 1 秒**：新增 `worst_window_score`，统计出框帧中任意连续 1 秒的 12D 最低均分。240 帧平均会把 1.5 秒的崩坏摊薄：S01 均分 9.15，但这一段根本没法看。
- 质量门新增两条：最差 1 秒均分 ≥ 8.0；出框闪烁帧 ≤ 2。
- 光流否决阈值显示到三位小数（v4.17 的 G03 显示"0.18>0.18"，实际是 0.1834）。

### Changed — 黄金样片验收（`golden_bench.py` / `golden_samples.json`）
- 疑帧上限改看可见疑帧（`visible_suspect_frames_max` 12）。旧结果里没有这个字段时，仍按剩余疑帧判定。
- 新增：最差 1 秒均分 ≥ 8.0、出框闪烁帧 ≤ 2。
- 出框时间窗：接触保护把起点提前时，按触发时刻判定，并给出警告 `pop_moved_by_contact_guard`。出框起点早于 1 秒时给出警告 `no_build_up`（G01 从第 0 帧就出框，没有破框瞬间）。
- 报告表新增"最差 1 秒""可见疑帧（全部）""出框闪烁"三列；基线冻结同样记录这些字段。

### Tests
- `tests/test_outframe_v418.py`（21 项）覆盖：
  - 锚定闸门（连着保留、断开去掉、胡须保留、默认关闭时与旧版逐像素一致）；
  - 远处半透明淡出、S01 式出框起点不再被拉前、三帧中值补洞去刺；
  - 碎块新口径、闪烁缺失与冒出（含 G02 的小尾巴）、最差 1 秒、质量门只计可见帧；
  - 验收规则改动。

## [4.17.1] - 2026-12-06

### Fixed — SeedVR2 prepend frames leaked into the Stage 1b output
- G01 (3D-25) failed twice on Modal L40S with `RuntimeError: SeedVR2 wrote 244 frames, expected 240`. Root cause, verified against the pinned CLI (`numz/ComfyUI-SeedVR2_VideoUpscaler` @ `f736211`): the CLI prepends 4 reversed context frames (`--prepend_frames 4`) inside `compute_generation_info` but only strips them in the multi-GPU path (`_gpu_processing`); the single-GPU streaming path (`_stream_video_chunks`) removes only the inter-chunk overlap context, so 240 real frames come back as 244 PNGs.
- `stage1b_seedvr2_plate` now drops exactly the first 4 frames when the CLI wrote n + 4 (they are the prepended context, written first with zero-padded names), keeping the real frames in order and their start-artifact benefit. Any other count is still a hard error.
- Regression tests: stub-CLI run with n + 4 frames renders exactly n frames with the right first frame (fidelity PSNR 69.3 dB); a stub writing n + 2 still raises. `tests/test_outframe_v416.py` (+2 tests).

## [4.17.0] - 2026-12-06

### Added — 黄金样片回归基准
- 从第一批 25 条里选 4 条真实片源固定为回归集（Gavin Gu同意放进项目）：
  - **G01 3D-25** 英短金渐层，浅色短毛压白画册，爪子 5.6–7.6s 落在下沿，和 v4.12"鬼爪"是同一类场景；
  - **G02 3D-16** 布偶长毛，强逆光毛边，打哈欠张嘴；
  - **G03 3D-20** 奶牛猫，黑毛压暗木板，鼻尖芦苇絮，快速甩头；
  - **S01 3D-10** 大面积前景向日葵叶遮挡，作为压力样片，只出报告、不拦合并。
- 视频不进 git：云盘 `小红书视频工作流/黄金样片｜OutFrame-GG 回归基准 v1` 为主存，Modal 卷 `/_golden/` 为渲染副本。仓库只存 `golden/golden_samples.json`，含文件名、字节数、sha256、各条考什么、验收规则与回归容差。
- `scripts/golden_bench.py` 提供五个命令：
  - `verify` / `stage`：按 sha256 校验并整理上传目录；
  - `plan`：打印渲染命令，Modal 优先；Kaggle T4 须 `--approve-kaggle-t4`，且不与 L40S 基线比较；
  - `check`：读取 manifest 与 quality-summary，判定验收加基线回归，生成 JSON 与 Markdown 报告，核心样片失败时退出码为 1；
  - `freeze`：只有通过的结果才能冻结为基线。
- 验收规则：
  - 硬质检通过、源片 sha256 一致、240 帧；
  - 接触保护后鬼影帧为 0，出框切换不超过 1 次，出框起点落在样片时间窗内；
  - 12D 均分与出框段均分 ≥ 8.5，修复后剩余可疑帧 ≤ 12。
- 回归规则：
  - 均分降超过 0.30、剩余可疑帧增加超过 3，判失败；
  - 单维度降超过 0.50、出框起点移动超过 0.5s、耗时增加超过 40%，给警告。
  - 时间窗与分数下限是按提示词时间轴定的初值，第一次真跑后再收紧。

### Changed — Modal `--source-folder`
- `pipeline/modal_app.py` 新增 `resolve_modal_source_dir`，所有 GPU 函数与 `cli_entry` 加 `source_folder` 参数。
- 指定后严格使用该文件夹（相对卷根，末级必须属于该集），缓存目录也按文件夹区分。
- 未指定时保持原来的顶层查找规则；`_golden/` 不在顶层，日常渲染不会误用黄金样片。

### Tests
- `tests/test_outframe_v417.py`（16 项，已接入 CI）覆盖：
  - 清单校验、文件篡改检测、计划的通道门禁；
  - 鬼影帧、出框窗、源片不符、硬质检失败、压力样片不拦截；
  - 基线回归与冻结、命令行退出码、`_golden` 隔离。

## [4.16.4] - 2026-12-05

### Fixed — 出框时"半透明猫爪"（鬼影）
- 现象（Gavin Gu提供的 v4.12 成片截图，F1 手机框）：猫爪先被框压在后面，下一帧半透明地出现在框上，再下一帧才变实。
- 原因：出框时刻由深度曲线（`median`）或手动 `pop_t` 决定，和猫爪何时碰到框无关；触发晚于碰框时，爪子先"钻到框后面"，触发后 0.12 秒淡入期间被画成半透明。v4.16 的 `approach` 选"冲得最快的那一帧"，同样可能晚于第一次碰框。
- 修复：`contact_safe_pop_target` 对所有触发方式生效——出框只能在主体没有压到框时切换。开始出框提前到该次接触开始之前（淡入在碰框前完成），收回延后到主体完全离开框；从第 1 帧就压框的直接不淡入。manifest `pop.contact_guard` 记录调整与鬼影帧数（修复后为 0）。
- 测试：`tests/test_outframe_v4164.py`（5 项，复现截图里的情况并验证修复，已接入 CI）。

## [4.16.3] - 2026-12-05

### Changed — 渲染通道：Modal 优先、Colab 其次、Kaggle T4 须经同意
- 调度器（`drivers/scheduler.py`）：Kaggle T4 不再因传了 `--kaggle-slots` 就派单，必须再加 `--approve-kaggle-t4`（用户同意后）；未同意时，本该落到 Kaggle 的集数列入计划的 `awaiting_approval`，并写明要换的模型。Kaggle 派单记录 `approved_by_owner`、`model_switch` 与运行参数 `--allow-t4`。
- 管线：SeedVR2 的 T4 档（`3b_q8`）是另一种模型，只有在 T4 运行获准（`--allow-t4` / `OUTFRAME_ALLOW_T4=1`）时才会选用，否则报错停止，不会静默换模型。
- `pipeline/config.py` 新增 `T4_MODEL_SWITCH`；Kaggle 通道标记 `requires_approval`。

### Docs
- 更正 v4.16.2 的错误说明：调度器代码自 v4.12.0 起就是 Modal → Colab → Kaggle 顺序，v4.16.2 README 误写为"仍按 Colab → Kaggle → Modal"（被调度器文件头的旧注释误导）；文件头注释一并更正。
- README 快速上手按 Modal、Colab、Kaggle（须同意）重排；`docs/gpu-channels.md`、`docs/kaggle-temp-render-channel.md`、Colab 运行器说明同步。

### Tests
- 新增通道顺序与 Kaggle 同意门禁测试；SeedVR2 T4 档需获准的测试。

## [4.16.2] - 2026-12-05

### Docs — 资料全部更新到现行版本
- README：架构说明改为三层合成 + 两种分辨率、模型清单加 SeedVR2 与 ViTMatte、项目目录补全 v4.11–v4.16 的模块/测试/文档、`sr_temporal` 说明、Modal 通道描述、快速上手加选卡现状说明（Modal 优先、Colab 其次、Kaggle 停用 3D、不用 T4；调度器代码顺序未改）。
- SKILL：模型锁定清单、遮盖框引擎说明更新到 v4.15/v4.16。
- Colab 运行器说明单元格重写为 v4.16.2。
- `docs/gpu-channels.md` 新增第 6 节：SeedVR2 按显存分档与各卡对应、时间与费用估计（未实测）。
- `docs/modal-setup.md`、`docs/kaggle-temp-render-channel.md` 加现行说明。

### Changed
- Modal 每集渲染函数超时从 3600 秒提到 7200 秒（`MODAL_EPISODE_TIMEOUT_SEC`），给 SeedVR2 底片留出时间。

## [4.16.1] - 2026-12-05

### Fixed — 成片色彩标记在新版 ffmpeg 下丢失
- GitHub CI 换到 Ubuntu 26.04（ffmpeg 8.0.1）后，成片缺少 `color_primaries=bt709` 标记：ffmpeg 7/8 从画面帧上取色彩属性，不再只看输出参数。现在同时在滤镜链里给每帧打上 BT.709（`setparams`），并由 x264 直接写进码流（`colorprim/transfer/colormatrix`），新旧 ffmpeg 都输出完整的 BT.709 标记；像素数值不变。

## [4.16.0] - 2026-12-05

### Added — SeedVR2 底片（默认超分引擎）
- Stage 1b 对低于 1080p 的源片默认用 SeedVR2（ByteDance Seed，Apache-2.0，一步扩散 Transformer 视频修复，面向 AI 生成视频）生成 1080×1920 底片；通过锁定版本的 Apache-2.0 命令行实现（`numz/ComfyUI-SeedVR2_VideoUpscaler@f736211`）运行，带 BlockSwap、分块 VAE、时间批次重叠、LAB 色彩校正，权重下载时校验 SHA-256。
- 按显存自动分档：≥45 GB `7b_fp16`、≥22 GB（L4）`3b_fp16`、≥14 GB（T4）`3b_q8`；`sr_model` 可指定。显存不足或无 GPU 时明确报错，不静默降级。
- **低频锚定**：底片保留 SeedVR2 的细节，但结构、曝光、色相取自源片（σ=2 参考像素以下的低频），扩散模型不会改形状或偏色；Stage 1b 记录底片与源片的保真度 PSNR。
- `"sr_engine": "realesrgan"` 保留为快速档；`sr_strength` 在 SeedVR2 下默认 1.0。

### Added — 1080p 抠图边缘精修
- 交付合成前，用 ViTMatte（Apache-2.0）在 1080p 上按三分图重算抠图边缘带：只处理含边缘的 512 px 分块（羽化拼接），主体内部和背景逐像素不变；每帧修正量与上一帧（按主体运动平移）混合，防止单帧模型带来边缘闪烁。
- `edge_refine`：`auto`（默认，GPU 运行时启用，CPU 运行记录跳过原因）/ `on`（必须 GPU）/ `off`。

### Added — 出框瞬间立体感（不加音效）
- **背景视差** `parallax`（默认 0.5）：出框时窗内背景轻微后退（最多约 1.5%），有深度图时远处退得更多；只动背景，主体不动（背景用推拉金字塔补全，误差只出现在极窄的露出带）。Stage 4 新增保存 90×160 小深度图。
- **光包裹** `light_wrap`（默认 0.3）：主体压在框上的边缘带一点框的颜色光，主体和框处在同一光环境；边缘只按主体轮廓计算，窗口边界处不产生接缝。
- **运动匹配抠图** `motion_matte` / `shutter`（默认开 / 0.5）：主体快速运动时，框上那部分抠图沿运动方向补足与画面一致的运动模糊，去掉硬边和光晕。
- **框后撤** `frame_recoil`（默认 0.5）：出框瞬间框向后退约 1.2%，带阻尼回弹；质检使用每帧实际框位置。

### Changed — 出框时机
- 新触发方式 `approach` 设为默认：主体碰到框、且朝镜头靠近速度达到峰值 60% 的那一刻出框；从未碰框时回退到 `median`。

### Tests
- 新增 `tests/test_outframe_v416.py`（22 项，已接入 CI），全部用替身模型，不用真实片源和 GPU。CI 等价环境（无 torch）166 项通过、1 项按设计跳过；完整环境 166 项通过。新参数全部关闭时，合成结果与 v4.15 逐像素一致。

## [4.15.0] - 2026-12-05

### Changed — 遮盖框整合为参数化引擎
- 8 种框改为同一引擎的预设（`FRAME_PRESETS` + `resolve_frame_layout`），分三档：核心 `A` `M1` `G1` `TP`，可选 `F1` `FL` `F2`，特殊 `B2`（侧向穿越镜头）。`safe_zone="none"`、`frame_tone="native"`、`edge_line=false` 时与 v4.14 逐像素一致（金样本测试：720 与 1080 画布、8 种框、合成结果共 90 组数组全部相同）。

### Added — 平台安全区（默认小红书）
- 按 iPhone / 安卓真机截图实测：顶部图标行约 250 px、底部作者行+文案（含引用笔记）约 330 px、长屏两侧各裁约 60 px（1080×1920 参考单位）。窗口/黑边边缘自动后移，在 UI 与窗口之间保留 `pop_band_px`（默认 180）可见框带，出框不再被文案挡住。
- 测试帧（同一主体、同一出框位置）上，不被 UI 挡住的出框像素：A 60k→125k、M1 68k→125k、G1 61k→125k、TP 73k→123k。代价：核心框窗口高度缩短 7.5–12.5%（F1 27%、FL 18%）。
- 新增参考指标 `pop_visible_outside_ui`（不拦截交付），manifest 新增 `frame` 段记录最终几何、明暗与主体边缘亮度。

### Added — 明暗自适应与边线
- `frame_tone`（默认 `auto`）：A 黑边、M1 卡纸、F1 外框按主体边缘亮度在深/浅之间切换（深色主体用浅色边、白色主体用深色卡纸），接近时保持原色。浅色黑边启用接触+投影双层阴影。
- `edge_line`（A 默认开）：黑边内沿一条细对比线，暗场景下也能看清框边。

### Tests
- 新增 `tests/test_outframe_v415.py`（16 项，已接入 CI）与金样本 `tests/data/overlay_golden_v414_720.npz`。CI 等价环境（无 torch）144 项通过、1 项按设计跳过；完整环境 144 项全部通过。

## [4.14.0] - 2026-12-05

### Changed — 720p analysis, layered 1080p delivery
- **全部分析环节改在 720×1280 画布**：抠图、复核、深度、合成、12 维质检、自动修复都在 720p 上做（`TARGET_W/H` = `WORK_W/H`）。框的设计与质检像素阈值仍按 1080 参考尺寸编写（`REF_W/H`），自动换算：框先在 1080 画好再面积缩放；质检面积类指标除以 k²、长度类除以 k，报告口径与旧版一致，profiles 不用改。
- **Stage 1 拆成两步**：Stage 1 只做 720p 工作视频（720p 源片直接复用，大于 720p 的缩小，从不超分）；新增 Stage 1b 生成 1080p 底片（1080p 源片直接复用，更小的源片才用 Real-ESRGAN，带细节时序稳定）。改 `sr_strength` 只重跑 Stage 1b，不重跑抠图。
- **分层放大再合成（`pipeline/upscale.py`）**：最终成片在 1080×1920 上合成一次——Stage 1b 底片 + 最终抠图用导向滤波放大（以底片为引导）+ 框在 1080 原生绘制，然后一次编码。封面从 1080 成片截取。自动修复没有采纳任何改动时，直接用审过的图层出片，不再重跑一遍 720p 分析。
- **实测（CPU 测试桩，48 帧，同一 720p 源片）**：合成+质检阶段耗时 A 框 38.8→20.9 秒（-46%），M1 框 45.9→27.8 秒（-39%）。GPU 模型阶段（抠图等）按像素量估计同样受益，未实测。
- **抠图放大方式（合成真值测试）**：毛发类高频边缘上导向放大优于双线性（锐利边缘误差 0.095→0.056，以 Real-ESRGAN 底片为引导）；大尺度平滑边缘上略逊于双线性。默认导向放大，只改动边缘过渡带，主体内部与背景逐像素不变。

### Changed — subject-agnostic
- 质检维度 `fur_detail` 改名 `fine_detail`（中文"细节保留"），旧 profile 自动兼容；封面指标 `ear_intact_factor` 改名 `top_intact_factor`；`clean_cat_alpha` 改名 `clean_subject_alpha`；代码注释、README、SKILL.md 改为通用主体表述（动物、物体均可），SKILL 的首帧与 Block A 规则改为通用规则。

### Fixed
- 非超分路径不再导入 torch（v4.13 及以前 720p 源片在无 torch 的 CPU 环境下会直接报错）。
- 帧修复（`replace_alpha` / `replace_frame`）按实际图层尺寸对齐，不再依赖全局画布常量。
- 需要超分但没有 GPU 时，Stage 1b 明确报错并提示设 `"sr_strength": 0`，绝不静默降级。

### Tests
- 新增 `tests/test_outframe_v414.py`（9 项，已接入 CI）；旧测试改为显式声明 1080 参考画布。CI 等价环境（无 torch）128 项通过、1 项按设计跳过。

## [4.13.0] - 2026-12-05

### Renamed: Plan B → OutFrame-GG
- 项目名由 "Plan B" 改为 **OutFrame-GG**（仓库名 `naked-eye-3d-pipeline` 不变）：主脚本 `scripts/outframe_render.py`、Notebook `notebooks/OutFrame_GG_Colab_Runner.ipynb`、测试 `tests/test_outframe_v*.py`、每集配置 `outframe_config.json`、环境变量 `OUTFRAME_*`、Modal 应用 `outframe-gg` 与存储卷 `outframe-sources` / `outframe-outputs` / `outframe-bgm`、批次状态 `_outframe_batch_state.json`、工作目录 `/content/outframe_work`。
- 兼容：旧 `planb_config.json` 与 `_planb_batch_state.json` 仍可读（打印警告）。新增 `drivers/migrate_legacy_names.py`（默认演练，`--apply` 执行，绝不覆盖已有文件），并给出 `modal volume rename` 迁移命令（数据原地保留）。
- 本文件与 `docs/UPDATE_LOG.md` 中 v4.12.0 及以前的历史条目保持原文（留痕记录），其中的 Plan B 文件名指改名前路径。

### Fixed
- **成片偏色（`pipeline/delivery.py` 新增 `final_video_encode_args`）**：v4.12 及以前最终编码把 bgr24 按 ffmpeg 默认 BT.601 矩阵转 YUV 且不写色彩标签，手机和小红书播放器按 BT.709 解码，所有成片都偏色（实测纯绿 `#30C050` 显示成约 `#22A94B`，合成测试片背景绿通道低 16 级）。现改为 BT.709 矩阵 + 显式 `bt709` 标签；另加 `aq-mode=3` 减少阴影与黑条边缘色带。

### Added
- **毛边时序稳定（`pipeline/temporal.py` `FlowAlphaStabilizer`）**：用"主体运动光流"（取主体内部光流向外扩散，避开轮廓处背景运动的污染）把上一帧 alpha 对齐到当前帧，只在毛边过渡带、光流可信且两帧大致一致处混合；主体内部与干净背景不动，场景切换跳过，新出现的爪子等真实形变不被抹掉。旧的 `stabilize_alpha` 只处理颜色没变的像素，猫走向镜头的整段破框都不起作用。合成真值测试：毛边闪烁降低 5–12%，毛边误差降低约 8%。配置 `temporal_alpha_flow`（默认 `true`）、`temporal_alpha_weight`（默认 `0.5`）。稳定器用自己的 OpenCV DIS 光流，12D 质检的 RAFT 光流审计保持独立。
- **超分细节时序稳定（Stage 1，`stabilize_sr_detail`）**：Real-ESRGAN 逐帧放大会让毛发纹理每帧略有不同（毛发闪烁）。把输出拆成双三次底图 + 细节层，底图没变的像素上把细节与上一帧平均；运动像素保留本帧细节，不拖影。合成测试：静止区细节闪烁降低约 59%，运动区零改动。配置 `sr_temporal`（默认 `true`）；只在 Real-ESRGAN 实际运行（如 720p 源片）时改变 Stage 1 缓存键，1080p 源片缓存不受影响。
- **破框瞬间焦点转移（`focus_pull_background` / `focus_pull_schedule`）**：猫破框时窗内背景轻微虚化（最大 σ 5px）并压暗（最大 10%），景深与明暗双重线索强化"猫在框前"。主体扣除式归一化模糊，毛色不会渗进背景；主体内部像素逐位不变。焦点权重用 0.4 秒居中平滑曲线，比破框略早开始、不跳变。配置 `focus_pull`（0–1，默认 `0.6`，`0` 关闭）。
- **质检适配**：`analyze_frame_qc` 新增 `focus_ref_bgr`，开焦点转移时 `source_fidelity` 对照预期背景、`sharpness` 在窗内撤销虚化后计算，评分口径与 v4.12 一致，不会把有意虚化误判为缺陷；逐帧记录新增 `focus_pull_active`。
- **测试**：新增 `tests/test_plan_b_v413.py`（15 项，已接入 CI）。

## [4.12.0] - 2026-12-01

### Added & Changed
- **GPU 选卡与三通道优先级更新（`pipeline/config.py`、`pipeline/modal_app.py`、`drivers/modal-run-batch.py`、`drivers/scheduler.py`）**：
  - **Modal 升为首选通道**：新增 `L40S`（48GB / `$1.95/hr`）注册与调度支持，自动顺位 `L40S → L4`，备选 `A100 / A10 / H100` 标记为需用户审批启用，禁用 T4；默认 GPU 切为 `L40S`。
  - **Colab 降为第二通道**：自动顺位 `L4 → A100`，备选 `H100 / G4` 标记为需用户审批启用，禁用 T4。
  - **Kaggle 保留为按需通道**：不淘汰 T4，完整保留驱动与 `--allow-t4` 支持，默认自动调度不主动派单（`--kaggle-slots 0`），用户单独指定时随时可用。
- **方案 B+ 三层质量闭环（`pipeline/repair.py`、`pipeline/qc.py`、`scripts/plan_b_render_v4.py`）**：
  - **合成前先审后编常态化**：CLI 与 Modal 默认开启 `--auto-repair`（走 `defer_encode` 先审后修再编码，支持 `--no-auto-repair` 关闭），并在无采纳修复帧时跳过第二遍编码的重复光流计算。
  - **补齐边框硬切自动修复**：`pipeline/repair.py` 将 `border_hard_cut` 纳入自动修复主路径（Round 1 优先融合 Stage 3.5 `ref_pha` + 收边填洞，Round 2 升级 GPU BiRefNet 重抠）。
  - **整片质量分级闸门（`evaluate_episode_quality_gate`）**：按用户拍板标准（残留 D 级帧 `≤ 2` 帧、破框核心段均分 `≥ 8.5`、最长连续异常段 `≤ 4` 帧、尾段召回漂移 `≤ 0.12`）输出 `PASS` / `NEEDS_REVIEW`；判定 `NEEDS_REVIEW` 时自动触发导出全帧编号复核表、疑点三联图与 `_review_cache/`（供 `--patch-frames` 秒修）。
- **新增最终质检结果图交付物（`{ep}-质检结果图.jpg` / `-Modal-<GPU>.jpg`）**：
  - `pipeline/qc.py` 新增 `render_qc_summary_card` 与 12 维全片均值统计（`dimension_averages`），单张清晰图呈现最终结论（PASS / NEEDS_REVIEW）、总等级与 12D 均分、初检异常数 → 自动修好数 → 最终残留数、12 项中文维度得分进度条以及开场/破框/峰值/收尾 4 张关键帧抽览。
- **测试覆盖**：新增 `tests/test_plan_b_v412_planb_plus.py` 并同步更新 `v41`/`v47`/`v410`/`v411` 测试套件。

## [4.11.1] - 2026-11-30

### Changed & Fixed
- **音频淘汰条款全部降为参考项（`scripts/plan_b_render_v4.py`）**：硬 QC（`evaluate_qc_metrics`）中 `true_peak_exceeded`（真峰超标）与 `missing_true_peak_measurement`（缺失真峰测量）不再计入 `failures`、不再影响 `passed`，改记入新增的 `reference_notes` 字段并在 `[PROOF][QC]` 日志中输出；-16 LUFS 响度归一化照常做。按用户 2026-11-30 19:43 指令：音频不许耽误项目。21 v1（真峰 -0.80 dBTP）按新口径算通过。测试 `tests/test_plan_b_v41.py` 同步更新（`true_peak_exceeded` 改断言为参考项）。
- **Modal VDA 镜像 `numpy` 版本冲突修复（`pipeline/modal_app.py`）**：在 `VDA_EXCLUDED_PKGS` 中新增 `numpy`，过滤 VDA `requirements.txt` 钉死的 `numpy==1.24.0`，直接复用基础镜像已安装的 `numpy>=1.26.0,<2.0.0`（`1.26.4`），保持 `numpy>=1.26.0,<2.0.0` 构建约束不变；同步在 `tests/test_plan_b_v411_fixes.py` 增加 `numpy==1.24.0` 过滤断言。

## [4.11.0] - 2026-11-30

### Added & Improved
- **#1 黑条区 Alpha 洁净门控（`pipeline/overlays.py`）**：新增 `clean_border_alpha`，在黑条/边框区（`Fa > 1e-3`）将低 alpha 残值（`<= 0.12`）归零、`0.12–0.28` 平滑过渡，同时将 `estimate_foreground` 前景去溢色门槛从 `0.002` 提高至 `0.25`，消除黑条区灰白噪点与狭缝亮边渗色，开窗区逐像素零改动。
- **#2 MatAnyone 尾段反向重锚融合（`scripts/plan_b_render_v4.py`）**：Stage 2 同一次 BiRefNet 加载顺手生成 85% 特写尾帧引导蒙版 `tail_mask.png`，Stage 3 新增 `matanyone_streaming_tail_reanchor` 与 `fuse_forward_reverse_alpha`，从特写锚点双向传播并在 55%–72% 区间平滑融合（默认开启，可用 `--no-reanchor-tail` 关闭），解决大特写记忆衰减导致的边界硬切与耳尖漏抠。
- **#4 破框活跃帧 12D 质检增强与硬切/闪断 Veto（`pipeline/qc.py`、`pipeline/config.py`）**：新增 `detect_border_hard_cut_run`（黑条交界 `>= 45px` 直线硬切触发 `veto_border_hard_cut`）及 `veto_pop_flicker_drop`（`pop_drop > 0.45`），并在汇总中单独输出破框活跃帧均分/最低分（`active_pop_avg_score_12d` / `active_pop_min_score_12d`），避免前 5 秒无破框帧稀释后段瑕疵。
- **A1/A2 Modal 通道五档 GPU 全覆盖与修帧参数透传（`pipeline/config.py`、`pipeline/modal_app.py`、`drivers/modal-run-batch.py`、`scripts/plan_b_render_v4.py`）**：`--gpu` 完整支持 `T4 / L4 / A10 / A100 / H100`（`A100` 映射至 `A100-40GB`，`T4` 自动透传 `--allow-t4` 放行显存检查，Colab 默认仍保持禁 T4）；透传 `--frame-fixes`、`--export-review-cache`（同步回传 `_review_cache/`）、`--patch-frames` 与 `--no-reanchor-tail`。
- **测试覆盖**：新增 `tests/test_plan_b_v411_fixes.py`。

## [4.10.1] - 2026-11-30

### Fixed
- **CI `cpu-regression` 两项回归断言修复**：
  - `tests/test_plan_b_v47.py` 中 `test_raft_small_uses_fp32_not_half` 在检查 `.half()` 前过滤注释行，修复其误匹配 `OpticalFlowEngine._init` 说明注释导致 `v4.7.6` 以来持续误报的问题。
  - `tests/test_plan_b_v410.py` 中 `test_all_8_schemes_build_composite_and_preserve_center_window` 将合成前景横向区间从 `320:760` 扩至 `220:860`，使其覆盖 `B2` 双白竖线（`x=270` 与 `x=810`）。

## [4.10.0] - 2026-11-30

### Added & Changed
- **8 套整合遮盖层体系与双层物理阴影（`pipeline/overlays.py`、`pipeline/config.py`、`scripts/plan_b_render_v4.py`）**：
  - 将 `VALID_TECHS` 扩展为 8 套方案：`A`（可配 `bar_ratio`，默认 `0.218`）、`F1`（修正为居中内缩圆角手机框 `F1_SCREEN=(130, 290, 950, 1630, 68)`，四周留出炭灰外画布方便破框）、`F2`（收紧取景框 `F2_WINDOW=(155, 420, 925, 1480)` + 50% 压暗与轻模糊 + 9px 粗白 L 角标）、`G1`（动态高斯模糊磨砂玻璃框）、`M1`（美术馆暖燕麦灰卡纸 `#EAE6DF` + 内斜切双线）、`FL`（全包无字 35mm 电影胶片框）、`TP`（6° 倾斜悬浮白边照片卡）、`B2`（26px 加粗双白竖线，未显式配置时自动默认 `pop_trigger="border_touch"` 防止切脸）。25 集 `KNOWN_PRESETS` 映射表保持不变。
  - 所有非 `A` 方案升级为**双层物理阴影**（Layer 1 接触影 `dx=2, dy=4, sigma=3.5` + Layer 2 随 `pop_drive` 缩放的浮动投影 `dx=8..18, dy=12..26, sigma=14..22`），按材质分级调强弱，并支持 `planb_config.json` 配置 `shadow_dir`（`bottom_right` | `bottom_left` | `bottom`）；开放窗口区域 `Fa==0` 保持逐像素零改动。
- **三平台渲染通道与统一调度（Colab L4 主力 + Kaggle T4 溢出 + Modal L4 补位）**：
  - `pipeline/config.py` 新增 `CHANNELS`、`CHANNEL_SPECS`、`PROTECTED_EPISODES`、`MODAL_GPU_RATES_USD_HR`、`MODAL_MONTHLY_BUDGET_USD=30.0` 与 `channel_output_filename()`（Colab 无后缀基准版、Kaggle `-Kaggle-T4`、Modal `-Modal-<GPU>`）。
  - 新增 `pipeline/modal_app.py`（Modal Serverless L4 容器、三 Volume 挂载、与 Colab/Kaggle 一致的 4 个 FP16 模型、直出模式 + 12D 质检 + BGM 混音、抢占缓存重试、`$30/月` 硬预算闸门与 `_logs/modal_spend.json` 记账）。
  - 新增 `drivers/modal-run-batch.py`（Modal 批量上传/提交/回拉驱动与 `_logs/` 汇总）及 `drivers/scheduler.py`（三平台统一调度器：Colab -> Kaggle -> Modal 路由、云盘既有成品与受保护集 `01/02/03/04/05/06/07/13` 预检保护、`_logs/scheduler_locks.json` 跨通道防重锁、多通道共存以 Colab 为基准不删副本）。
  - 新增 `docs/modal-setup.md`、`docs/v4.10.0-three-channel-requirements.md` 及 `tests/test_plan_b_v410.py`（已接入 CI `test_plan_b_v44.py`）。

## [4.9.0] - 2026-11-30

### Changed & Added
- **正式版投产策略（直出成品 + 按需全帧检验）**：3D-03～07 共 8 份全帧视觉终审全 PASS 验证通过后，Plan B 正式升级为生产方案。
  - `scripts/plan_b_render_v4.py` 新增 `--export-review-sheets` / `--no-export-review-sheets`（CLI 默认 `False`，常规正式批次直接交付成品 MP4、封面与机器质检报告，跳过 `{ep}-全帧复核/` 6 张全帧接触表与三联图导出；Python API 默认 `True` 保持向后兼容）。
  - 仅当成品目检不合格或出现明显异常时，再开启 `--export-review-sheets`（或在 Colab Notebook 勾选 `EXPORT_REVIEW_SHEETS = True`）导出全帧复核表排障并配合 `--patch-frames` 定点修补。
  - 同步更新 `notebooks/PlanB_Colab_Runner.ipynb`、`SKILL.md`、`README.md` 及 11 项视觉终审新口径（片源问题单列不作唯一否决项；第 10 项脸宽 ≥40% 与上下双向破框改参考项，总结论以其余 10 项为准）。

## [4.8.1] - 2026-11-29

### Improved
- **运行日志与批次状态收口至 `_logs/` 子目录**：`scripts/plan_b_render_v4.py` 新增 `LOGS_SUBDIR = "_logs"`，将 `_planb_batch_state.json` 统一写入 `{BASE_DIR}/_logs/_planb_batch_state.json`（读取时向后兼容旧根目录路径）；`notebooks/PlanB_Colab_Runner.ipynb` 同步将 `_planb_run_{ts}.log` 和 `_planb_resource_monitor_{ts}.txt` 写入 `{BASE_DIR}/_logs/`，保持剧集根目录整洁。

## [4.8.0] - 2026-11-29

### Added
- **Kaggle T4 临时渲染通道（Temporary Render Channel）**：新增 `docs/kaggle-temp-render-channel.md`，把 Kaggle Tesla T4 确立为 Colab L4 无空位时的临时并行渲染通道。Colab 仍是主通道；Kaggle 仅在 Colab L4 持续无空位时启用。
  - **为什么**：2026-11-29 晚 Colab 重试循环 10 轮一次 L4 都没分到（4 次无后端、6 次分到 T4 按铁律终止），五集批量（3D-03~07）从未开始渲染；Colab 没有「只接受指定 GPU」的开关，选了 L4 没空位时会静默降级给 T4。用户 20:48 拍板 Kaggle 用 T4 是当次授权的特殊情况（T4 禁令只管 Colab），21:27 再令停 Colab 重试、改走 Kaggle。
  - **实测依据**：3D-04 在 Kaggle T4 上 17.6 分钟完整跑通（Stage 1–5 全过，无 OOM，QC 通过，1080×1920/24fps/10.0s），证明 T4（14.6 GB 显存）跑 Plan B 可行。
  - **注意点（见文档全文）**：Kaggle 并发上限 2 个 GPU 任务；Kaggle 会剥掉数据集文件名的中文字符（暂存后须重命名回 `3D-XX-初版成片[-R*].mp4`）；数据集挂在 `/kaggle/input/datasets/<用户>/<slug>/`（须递归 glob）；VRAM 闸门绕过只动 Kaggle 侧副本、仓库本体不动；测试版不带 BGM、正式交付须补；Kaggle GPU 排队可能拥堵；Kaggle GPU 额度（每周 30 小时）与 1 号竞赛共享；不顺则凌晨恢复抢 Colab。
  - **版本说明**：管线渲染逻辑未改动（仅版本号递增至 4.8.0 以标记工作流新增）；仓库本体「T4 禁止」口径保持不变（仅指 Colab），Kaggle T4 是用户特批的临时例外。

## [4.7.6] - 2026-11-29

### Fixed
- **Stage 5 CUDA Optical Flow Crash (`raft_small` FP16/FP32 `grid_sample` mismatch)**: Switched `OpticalFlowEngine` (`pipeline/qc.py`) from `.half()` (FP16) to native FP32 (`torchvision_raft_small_fp32`) for both weights and inputs. `torchvision` RAFT constructs FP32 coordinate grids internally, so FP16 caused an immediate cuDNN `grid_sample` dtype crash on the first GPU optical-flow call. Added a regression test in `tests/test_plan_b_v47.py`.

## [4.7.5] - 2026-11-29

### Fixed & Improved
- **CI Regression & 3-Mode Isolation**: Fixed all 4 CI failures (`torch.nn` stub, Stage 3.5 unexpected GPU trigger in offline subprocess tests, `stage35` cache-key dependency assertion, and `v46` test clip length). Explicitly separated `full_render`, `cpu_patch`, and `gpu_patch` modes so `cpu_patch` never touches GPU models.
- **Unified Model Version Lock (`models/model_lock.json`)**: Centralized version pins for MatAnyone2/1, BiRefNet, SAM2.1, Video-Depth-Anything, RAFT Small, and Real-ESRGAN (with optional SHA256 verification). Recorded resolved commits for Stage 3.5 & Stage 5 and added explicit VRAM unloading between repair models.
- **On-Demand Forward-Backward Optical Flow**: Prevented fast cat motion, occlusions, and scene cuts from triggering false `alpha_flicker` vetoes without doubling normal-frame compute; added `flow_guided_interpolate` for motion-compensated span repair.
- **Auto-Repair Closed-Loop Fixes**: Removed premature `round_accepted == 0` early break so Round 1->2->3 escalation always executes; unified `refine_alpha` baseline before/after repair; added dual-neighbor (prev + next) optical-flow non-degradation checks and anti-BiRefNet self-verification bias guard.
- **Single Final MP4 Encoding**: When `--auto-repair` is enabled, the initial pass runs as a fast in-memory preview + 100% QC audit without launching `ffmpeg`, encoding the final MP4 only once after all repairs finish.
- **Non-Blocking 12D Targets, 4 Coverage Metrics & Quality Summary**: Clarified `visual_score_blocks_delivery: false` in `profiles/*.json`, split 4 coverage metrics, and emitted `{ep}-quality-summary.json`.

## [4.7.0] - 2026-11-29

### 1. 6 大核心模块解耦（`pipeline/`）+ 双质量档位配置（`profiles/`）
- 将核心逻辑拆分为职责清晰的 6 个模块：`pipeline/config.py`（配置与档位）、`pipeline/overlays.py`（三层合成与破框区域）、`pipeline/matting.py`（BiRefNet 独立交叉复核 + SAM2 懒加载异常重定位）、`pipeline/qc.py`（RAFT/DIS 光流时序质检 + 12 维 S/A/B/C/D 评分卡 + 全帧复核表）、`pipeline/repair.py`（连续异常区间合并 + 自动修复规划 + 回滚守卫 + 审计日志）、`pipeline/delivery.py`（`-16 LUFS` 音频与 3:4 封面/原子投递）；`scripts/plan_b_render_v4.py` 保持 100% 向后兼容的统一 CLI 与导出门面。
- 新增 `profiles/standard.json`（10 秒普通版，最多 3 轮自动修复）与 `profiles/premium.json`（20 秒精品版，最多 5 轮自动修复，启用懒加载 SAM2），所有 12 维权重、等级阈值与一票否决红线均外置可调。

### 2. 生产模型与复核模型分离（Stage 3.5 BiRefNet 全帧独立交叉复核）
- 在 Stage 3（MatAnyone2 连续时序抠图）之后新增独立子进程阶段 **Stage 3.5（`--birefnet-verify` / `--no-birefnet-verify`）**，使用 BiRefNet 1024×1024 FP16 批量推理（`batch=8`，0 新增依赖）对全部帧逐帧比对 `core_iou`、`recall`、上半区耳/头 `upper_recall`、`fp_ratio` 与 `border_iou`，专治 MatAnyone2 连续多帧稳定漏抠耳朵/爪子或稳定误抠背景却不触发时序跳变的盲区；仅对差异帧落盘参考蒙版 `ref_pha/`。

### 3. 稠密光流运动补偿时序质检（`OpticalFlowEngine`）
- CUDA GPU 环境优先使用 PyTorch/torchvision 原生内置 **`raft_small` FP16**（0 新增 pip 依赖），离线 CPU / `--patch-frames` 自动切换为 OpenCV `DISOpticalFlow`；将上一帧 Alpha 沿光流 warp 对齐到当前帧再计算 `flow_warp_mae`，精准区分“猫咪高速运动”与“真实抠图闪烁”。

### 4. 十二维可解释评分卡（S / A / B / C / D）+ 一票否决红线（Veto-First）
- `score_frame_12d` 基于全部真实测量值计算 12 维评分（主体完整性 15%、帧间一致性 15%、背景误抠 10%、主体漏抠 10%、边缘精度 10%、毛发细节 10%、破框准确性 10%、空间遮挡 5%、原片保真度 5%、清晰度 4%、光影自然度 3%、合成自然度 3%），并强制执行 **Veto-First 一票否决**（严重漏抠/误抠/闪断/鬼影直接判 `D / FAIL`，绝不被高均分掩盖）；等级徽章直接印在 100% 编号复核接触表上。

### 5. `--auto-repair` 多轮自动修复闭环 + 劣化自动回滚 + SAM2 懒加载异常重定位
- 新增 `--auto-repair`、`--max-repair-rounds`、`--enable-sam2`：自动将相邻异常帧合并为连续区间（`merge_anomaly_spans`），按轮次递增修复强度（Round 1 插值/收边/填洞/参考蒙版融合 → Round 2 BiRefNet 重抠 → Round 3+ SAM2 懒加载重定位，不可用时显式告警并干净回退 BiRefNet）。
- 严格执行**修复前后 + 相邻帧不劣化验收**（`evaluate_repair_acceptance`），不达标自动回滚原 Alpha；每轮每次决策永久写入 `{ep}-repair-history.jsonl`；有采纳修复时自动重编码终版 MP4 并刷新复核表与封面。

### 6. 按需跳过深度估计 + 局部破框区域（`pop_region`）
- 当配置 `pop_t`、`pop_frame_start` 或 `pop_trigger="border_touch"` 时，`should_skip_depth_stage` 自动跳过 Stage 4 Video-Depth-Anything（省约 30% GPU 耗时）。
- `planb_config.json` 新增 `pop_frame_start` / `pop_frame_end`（按帧区间破框）及 `pop_region`（`all` | `top_only` | `bottom_only`，支持顶部单独破框/底部保留边框）。

---

## [4.6.0] - 2026-11-29

### 1. 手法收敛与 25 集重排（仅保留 A 与 F）
- **仅保留 `A`（上下纯黑边）与 `F`（`F1` 手机圆角框 + `F2` 四角取景框）**，彻底移除 `B` / `C` / `D` / `E` 手法、相关辅助函数（`make_photographic_window_frame`、`make_polaroid_overlay`、`D_WINDOW` 等）以及全管线 `tech != "E"` 死分支。
- **25 集重排表落地**：`B → A`、`C → F1`、`D → F1`、`E → A`（合计 **A 13 集、F1 11 集、F2 1 集**；`z` 统一对齐目标手法默认值 `A/F1 = 0.50`、`F2 = 0.52`）。

### 2. 全帧 100% 复核 + 按问题帧序号直接修复（替代原 2fps 抽样与每 2 秒分组）
- **全量 0..N-1 帧程序化硬扫（`{ep}-frame-qc.json`）**：Stage 5 逐帧计算相邻帧遮罩 IoU 跳变（`alpha_flicker`）、前景面积突变（`fg_area_jump`）、边框半透明鬼影（`border_ghosting`，专治黑框版 A 边缘发虚/渗色）、边框孤立碎块（`floating_blob`）与破框回缩（`pop_drop`），自动生成按严重度排序的 `suspect_frames` 清单。
- **100% 全帧编号视觉复核包（`{ep}-全帧复核/`）**：输出 6 张 `8×5`（40 帧/张，240 帧全覆盖）高清编号接触表（每帧醒目标注 `#000`–`#239`，异常帧红框标 `!`、已修帧绿框标 `*FIX`），并对标红帧额外导出原分辨率 `[Raw | Alpha | Composited]` 三联诊断图（`suspects/suspect_XXXX.jpg`）。
- **按问题帧序号定点修复（`frame_fixes.json` + `--patch-frames`）**：支持按单帧或区间（如 `[142, 143]`、`"150-152"`）执行 7 种定点修复动作：`interpolate_alpha`、`tighten_edge`、`fill_holes`、`override_pop`、`re_segment_birefnet`、`replace_alpha`、`replace_frame`。好帧一像素不动；纯 CPU 修复（不含 `re_segment_birefnet` 时）跳过 GPU 检查与依赖安装，数秒完成重合成与硬 QC。
- **持久化修图缓存（`--export-review-cache`）**：将 Stage 1–4 底材（`stage1` 视频、`pha.tar`、`stage4_depth.json`）暂存到单集 `_review_cache/`，Colab 断开重连后运行 `--patch-frames` 自动恢复并跳过 Stage 1–4。

### 3. 音频响度统一规范化（解决 `3D-07` 音量偏热）
- `build_audio_args` 默认启用 `-16 LUFS` 响度规范化（`loudnorm=I=-16.0:TP=-2.0:LRA=11.0`，可通过 `planb_config.json` 的 `loudnorm_enabled` / `target_lufs` 覆盖），随后接 `-3 dB` 硬限幅器，拉平 25 集听感音量并确保 AAC 后 True Peak `<= -1.0 dBTP`。

### 4. 测试、Notebook 与留痕规范
- 更新 `tests/test_plan_b_v41.py`、`v44.py`、`v45.py` 适配 A/F，新增 `tests/test_plan_b_v46.py` 并全部接入 `.github/workflows/cpu-regression.yml`。
- 更新 `notebooks/PlanB_Colab_Runner.ipynb` 新增 `EXPORT_REVIEW_CACHE` / `PATCH_FRAMES` 开关与全帧复核展示。
- 新建 `docs/UPDATE_LOG.md` 确立每次 GitHub 更新的 8 项标准留痕台账。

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
