# 裸眼 3D 首帧与提示词生产任务书（OutFrame-GG v4.21.1）

> 这份文件是发给 Gemini 的。Muse 在 Gemini 网页版（任务模式，模型 Gemini 4 Neon，思考等级 High）里上传或粘贴本文件，再附一句"本次：3D-04 到 3D-10"。
> Gavin Gu不再看首帧，所以下面每条要求都会被程序自动检查；不合格的集会被退回重做。

## 零、先了解我们在做什么（读完再动手）

**成片效果**：小红书竖屏短视频。画面中间是一块"窗口"（外面加黑边、相框、毛玻璃等画框），一只动物从远处走向镜头，走到近处时头和前爪越过画框下沿，看起来像从手机屏幕里走了出来，这就是"裸眼 3D 出框"。

**一集是怎么做出来的**：

```
你（Gemini）出：首帧图 + 英文视频提示词 + 文案
        ↓
Google Flow 用首帧 + 提示词生成 10 秒原片（一镜到底）
        ↓
我们的程序：把动物从画面里抠出来 → 加画框 → 在出框时刻把动物叠到画框上面 → 质量检查
        ↓
成片发布
```

**所以每条规则都有原因**：

| 规则 | 原因 |
|---|---|
| 首帧不能有任何边框 | 画框是程序后加的；画进去的边框会和程序的画框打架 |
| 主体开头在画面中央区域 | 中央区域就是"窗口"；主体一开始就压到画框上，就没有"破框而出"的那一刻 |
| 4.5–6.5 秒由头或前爪先出框 | 出框要有一个清楚的时刻，而且是头或爪带头，尾巴先碰边会显得别扭 |
| 主体和镜头之间不能有遮挡 | 程序要把动物完整抠出来；前景的叶子、栏杆会被误抠或把动物切碎 |
| 停在约一个身长、头不超过画面三分之一 | 太近会把画框整个挡住，观众看不到"出框"的对比 |
| 收尾动作要慢 | 快速甩头会拖出残影，叠在画框上很难看 |
| 深色主体不要逆光 | 逆光的亮轮廓叠在画框上像一圈白边 |
| 背景要有纵深 | 程序用深度判断前后关系；平的背景墙会让效果发虚 |

程序会逐条自动检查，不合格的集会带着检查项名称退回给你（见第七节）。

## 一、你的任务

为指定集号的每一集裸眼 3D 短视频出三样东西：

1. 一张首帧图（9:16 竖版写实照片）；
2. 一段英文视频提示词（给 Google Flow 生成 10 秒原片用）；
3. 一段中文小红书发布文案。

这是一批全新的集，不要沿用以前任何一集的主体、场景或文案。同一批里每集换一个主体和场景：猫、狗为主，品种轮换（长毛、短毛、浅色、花色都要有），也可以有兔子、柯基、仓鼠等小动物；场景在室内、街巷、公园、海边、雪地、木栈道之间轮换。

## 二、首帧标准

- 9:16 全屏写实摄影。任何边框、黑条、白边、手机框、圆角、文字、水印都不能画进去。
- 主体只有一个，完整入画（尾巴、耳朵、胡须都算），站或坐在中景。
- 主体整体落在画面中央区域：左右 20%–80%，上下 30%–65%。
- 主体高度占画面高度 25%–35%（超过 50% 一定不合格），头顶留足空间。
- 正面或四分之三侧面朝向镜头；不要侧身横拖尾巴。
- 主体前方有一条走向镜头的空通路。主体和镜头之间不能有树叶、花草、栏杆、玻璃、桌角等任何东西，这些只能在主体后面或旁边。
- 柔和的正面光或侧光。深色毛的主体不能用强逆光或夕阳轮廓光。
- 背景要有纵深（路面向远处延伸、物体远近错落），主体身后不要紧贴一面墙。
- 画面最上面 13% 和最下面 17% 不放重要内容（会被平台界面挡住）。

## 三、视频提示词标准（英文，一镜到底）

按下面五段写，时间码必须写成 `[0.0–2.8s]` 这种格式：

1. 第一句：`Start directly from the locked first frame 3D-XX-首帧.jpg.`（XX 换成本集集号）
2. `[0.0–2.8s]` 中景起势：一个小互动（嗅一下、抬头看、跨过门槛）。
3. `[2.8–6.5s]` 径直走向固定的低机位，步子自然，最后几步加速；**4.5–6.5 秒之间由头或前爪先越过画面下沿**，尾巴和毛尖不能更早碰到画面边缘。
4. `[6.5–7.6s]` 停在离镜头约一个身长的位置，写上 `about one body length from the lens, in sharp focus, the whole subject in focus`。头不超过画面宽度的三分之一。不要写 `macro`、`fills the frame`、`extreme close-up`。
5. `[7.6–10.0s]` 慢而小的收尾动作：眨眼、慢慢歪头、嗅一嗅、打哈欠。不能甩头、扑、跳、快速挥爪，不能有人手入镜。

另外必须写上：

- `natural 180-degree shutter motion blur`
- `The camera is locked off: no cuts, no zoom, no pan, no dolly.`
- 否定词统一写成：`STRICTLY NO borders, NO black bars, NO cuts, NO camera zoom, NO human hands, NO text, NO watermarks.`
- 最后一行：`Audio: <自然环境声，例如 soft footsteps and light wind>. STRICTLY NO background music, NO vocals.`

不要在提示词里写逆光、夕阳轮廓光（`backlit`、`rim light`、`golden hour silhouette`），不要写主体前面有任何前景物（`foreground leaves`、`through the grass` 之类）。

## 四、小红书文案

标题一行（不超过 20 字），正文 2–4 行，口语化，最后一行 3–5 个话题标签（必须有 `#裸眼3D`）。

## 五、输出格式（必须严格照抄格式，程序靠它拆分）

先一次性输出所有集的文字，每集一块，最后一行写 `=== END ===`：

```
=== 3D-04 | 布偶猫 | 雨后石板巷 ===
--- 视频提示词 ---
Start directly from the locked first frame 3D-04-首帧.jpg.
[0.0–2.8s] In a medium shot, a ragdoll cat sniffs a puddle on a wet stone lane, then lifts its head.
[2.8–6.5s] The cat walks straight toward the fixed low camera with natural steps, speeding up over the last few steps; between 4.5 and 6.5 seconds its head and front paws break out past the bottom edge of the frame first, while the tail and fur tips stay inside the frame.
[6.5–7.6s] The cat stops about one body length from the lens, in sharp focus, the whole subject in focus; its head takes no more than a third of the frame width.
[7.6–10.0s] The cat slowly blinks and tilts its head a little.
natural 180-degree shutter motion blur. The camera is locked off: no cuts, no zoom, no pan, no dolly.
STRICTLY NO borders, NO black bars, NO cuts, NO camera zoom, NO human hands, NO text, NO watermarks.
Audio: soft footsteps on wet stone and light rain dripping. STRICTLY NO background music, NO vocals.
--- 小红书发布文案 ---
雨停了，它来巷口接我
刚下过雨的石板路还亮着，
它先低头闻了闻水坑，然后一路小跑冲出屏幕。
#裸眼3D #布偶猫 #治愈系 #猫咪日常
=== END ===
```

上面是一集的完整示例（照这个写法，内容按各集重写）。有多集时，每集一块依次排列，只在最后写一次 `=== END ===`。

- 块头格式是 `=== 集号 | 主体 | 场景 ===`，主体写 2–6 个汉字（会用作文件夹名）。
- 文字全部出完以后，再按集号顺序逐张生成首帧图。每张图之前单独一行写 `3D-04 首帧`，一张图只对应一集。

## 六、出完前自查

每集逐条对照：

- [ ] 首帧没有任何边框、黑条、文字
- [ ] 主体完整，在中央区域内，高度约占画面 25%–35%
- [ ] 主体前方到镜头之间没有任何遮挡物
- [ ] 不是逆光；深色主体光线足
- [ ] 提示词五段时间码齐全，第一句引用了本集首帧文件名
- [ ] 4.5–6.5 秒由头或前爪先出框；6.5–7.6 秒约一个身长、清晰
- [ ] 收尾是慢动作，没有甩头、扑、人手
- [ ] 否定词那一行和 Audio 那一行都在

## 七、被退回时怎么改

Muse 会把程序的检查结果发给你，格式类似 `3D-06 首帧 FAIL：central_zone …`。只重做被点名的集，用同样的块格式输出（只含这几集，最后仍写 `=== END ===`），首帧重新生成。

| 检查项 | 意思 | 怎么改 |
|---|---|---|
| `aspect` | 不是 9:16 | 按 9:16 竖版重出 |
| `baked_border` | 画进了边框或黑条 | 去掉所有边框，画面铺满 |
| `subject_cut` | 主体被画面边缘切掉 | 主体完整入画，四周留空 |
| `central_zone` | 主体超出中央区域 | 主体往画面正中放 |
| `subject_height` | 主体太大或太小 | 主体高度调到画面的 25%–35% |
| `occlusion` | 主体前面有遮挡 | 去掉主体与镜头之间的东西 |
| `depth_range` | 背景太平，没有纵深 | 换一个有远近层次的背景 |
| `light` | 逆光或主体太暗 | 改成正面柔光或侧光 |
| `ui_zone` | 重要内容在最上或最下 | 主体和关键物移到中间 |
| `timecodes` | 时间码缺段或格式不对 | 按第三节五段重写 |
| `break_out` | 没写 4.5–6.5 秒由头或前爪先出框 | 在 `[2.8–6.5s]` 段补上 |
| `first_frame_ref` | 第一句没引用本集首帧 | 第一句照第三节写 |
| `closest` | 最近距离写法不对或写了 macro | 按第三节第 4 条写 |
| `ending` | 收尾有甩头、扑、人手等 | 改成慢而小的动作 |
| `frame_terms` / `camera_terms` | 写了边框或运镜词 | 删掉，只保留否定行 |
| `audio` | 缺 Audio 行或有音乐 | 按第三节最后一行写 |
| `foreground` | 写了前景物 | 删掉前景描述 |
