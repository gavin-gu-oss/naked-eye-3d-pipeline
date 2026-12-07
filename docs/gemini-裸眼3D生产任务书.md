# 裸眼 3D 首帧与提示词生产任务书（OutFrame-GG v4.25 · 猫咪出圈系列）

> 这份文件是发给 Gemini 的。Muse 在 Gemini 网页版（任务模式，模型 Gemini 4 Neon，思考等级 High）里上传本文件，再附一句"本次：3D-04 到 3D-05，出场猫依次为：……"。角色卡你直接在已连接的云盘里看（位置见第一节）。
> 本任务书和《小红书运营总规范》V5.1 第四节一致；两者冲突时以本任务书为准（它比 V5.1 新，且由程序自动检查）。
> Gavin Gu不再看首帧，所以下面每条要求都会被程序自动检查；不合格的集会被退回重做。

## 零、先了解我们在做什么（读完再动手）

**成片效果**：小红书竖屏短视频。画面中间是一块"窗口"（外面加黑边、相框、毛玻璃等画框），一只小猫从远处走向镜头，走到近处时头和前爪越过画框下沿，看起来像从手机屏幕里走了出来。画框样式（手机屏、黑边宽银幕、倾斜相片卡）由程序按集号自动选，你不用管，这就是"裸眼 3D 出框"。

**一集是怎么做出来的**：

```
你（Gemini）出：首帧图 + 英文视频提示词 + 文案
        ↓
Muse 用首帧 + 提示词生成 10 秒原片（一镜到底；20 秒精品版另走 Google Flow）
        ↓
我们的程序：把猫从画面里抠出来 → 加画框 → 在出框时刻把动物叠到画框上面 → 质量检查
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
| 收尾慢慢凑近镜头、能听到呼吸声和呼噜声 | 系列的收尾是"吸猫"：离你很近，能听见它的呼吸。7.6 秒以后可以一直凑到猫脸铺满整个屏幕；但 7.6 秒以前画框必须露着，出框的立体感靠的是前面这段 |
| 收尾动作要慢、不能碰镜头 | 快速甩头会拖出残影；舔或碰镜头会让画面失焦，叠在画框上很难看 |
| 深色主体不要逆光 | 逆光的亮轮廓叠在画框上像一圈白边 |
| 背景要有纵深 | 程序用深度判断前后关系；平的背景墙会让效果发虚 |

程序会逐条自动检查，不合格的集会带着检查项名称退回给你（见第七节）。

## 一、你的任务

为指定集号的每一集裸眼 3D 短视频出三样东西：

1. 一张首帧图（9:16 竖版写实照片）；
2. 一段英文视频提示词（给 Muse 生成 10 秒原片用）；
3. 一份中文小红书发布文案。

**每集用哪只猫由系列排班决定，Muse 的消息里按集号逐集写明，严格照做，不要换猫、不要调换顺序**（程序导入时会核对，猫不对的集会被退回）。系列阵容：主角三花猫、黑白奶牛猫，客串橘白虎斑猫（主客串）、海豹双色布偶猫、英短金渐层。对外（标题、正文、标签、文件夹名）只写品种名，不写猫名。场景每集都换，用真实的中国城市或居家实景：街巷、公园、木栈道、阳台、书桌、窗台、雪地等轮换。

| 品种名 | 锁定短语（提示词里逐字照抄，一个词都不改） |
|---|---|
| 三花猫 | `a 5-month-old calico kitten with a white base coat, an orange patch on the viewer's left and a black patch on the viewer's right of the face, a symmetrical white blaze down the nose, honey-amber eye rims` |
| 黑白奶牛猫 | `a 5-month-old black-and-white tuxedo kitten with a symmetrical black mask, a white inverted-V blaze, a solid black back and tail, four white paws, bright yellow-green eye rims` |
| 海豹双色布偶猫 | `a 5-month-old seal bicolor Ragdoll kitten with a creamy white long fluffy coat, a symmetrical seal-brown mask and ears with a white inverted-V on the face, a fluffy dark brown tail, sapphire-blue eye rims` |
| 英短金渐层 | `a 5-month-old golden shaded British Shorthair kitten (ny12) with a creamy pale-gold plush coat, no dark tabby stripes on the forehead, a round chubby face, emerald-green eye rims` |
| 橘白虎斑猫 | `a 5-month-old orange-and-white tabby kitten with soft warm apricot-orange (not neon) head, ears, back and ringed tail, a clear "M" mark on the forehead, horizontal tabby stripes on the back, large white areas on the muzzle, a thin white line up the nose bridge, white chin, chest, belly and four white paws, pink nose, warm copper eye rims, no black fur anywhere, the roundest and chubbiest kitten` |
| 银虎斑加白缅因猫 | `a 5-month-old silver classic tabby-and-white Maine Coon kitten with a silver-grey classic tabby coat, a big fluffy pure-white ruff, white paws, lynx tufts on the ear tips, a big fluffy tail, warm light green-amber eye rims, the largest kitten with a gentle look` |

**角色卡在云盘里，你自己打开看**，每只猫一张角色卡、一张写实参考图：

| 品种名 | 角色卡（云盘 `小喵创作社-角色/角色卡-V4.2/`） | 写实参考图（云盘 `小喵创作社-角色/单角色参考图/`） |
|---|---|---|
| 三花猫 | `01-tangdou-角色卡.jpg` | `tangdou/写实.png` |
| 黑白奶牛猫 | `02-modian-角色卡.jpg` | `modian/写实.png` |
| 海豹双色布偶猫 | `03-naifu-角色卡.jpg` | `naifu/写实.png` |
| 英短金渐层 | `04-jinbao-角色卡.jpg` | `jinbao/写实.png` |
| 橘白虎斑猫 | `05-juzi-角色卡.jpg` | `juzi/写实.png` |
| 银虎斑加白缅因猫 | `06-songbing-角色卡.jpg` | `songbing/写实.png` |

锁定短语后面紧跟这句共用尾句（也逐字照抄）：`4-to-6-month-old kitten proportions, large glossy dark pupils filling most of the eye with clear white catchlights, a gentle 5-degree head tilt, soft upturned mouth corners, no collar, no clothes, no accessories.`

## 二、首帧标准

- **出图前先打开本集猫的角色卡和写实参考图**（位置见第一节），对照着出图，花色、斑纹、眼色逐项对上；不凭文字臆造，不把带排版文字的角色卡当首帧。
- 9:16 全屏写实摄影，像手机或相机实拍：真实毛发细绒、自然光、不过饱和、不像棚拍。任何边框、黑条、白边、手机框、圆角、文字、水印都不能画进去。
- 4–6 个月奶猫的圆润比例，水润的大黑瞳配清晰眼神光，温柔微歪头。不要呆滞、凶相、龇牙、攻击姿态。零项圈、零衣物、零配饰。
- 只有一只猫，完整入画（尾巴、耳朵、胡须都算），站或坐在中景。
- 猫整体落在画面中央区域：左右 20%–80%，上下 30%–65%。
- 猫的高度占画面高度 25%–35%（超过 50% 一定不合格），头顶留足空间。
- 正面或四分之三侧面朝向镜头；不要侧身横拖尾巴。
- 猫前方有一条走向镜头的空通路。猫和镜头之间不能有树叶、花草、栏杆、玻璃、桌角、细绳等任何东西，这些只能在猫后面或旁边。不能有人手入画。
- 柔和的正面光或侧光。深色毛的猫（黑白奶牛猫）不能用强逆光或夕阳轮廓光。
- 猫和背景的颜色、明暗要拉开：橘白虎斑不放在橘红落叶堆前，奶牛猫不放在黑白格纹前。
- 背景要有纵深（路面向远处延伸，前、中、远三层），猫身后不要紧贴一面墙。
- 画面最上面 13% 和最下面 17% 不放重要内容（会被平台界面挡住）。

## 三、视频提示词标准（英文，一镜到底）

按下面的顺序逐段写。**正面描述为主**：要什么就直接写什么；**不要写任何框的名字**（`black bars`、`Polaroid frame`、`border` 之类，写了反而容易被画出来），统一用 `full-bleed edge-to-edge image`。

1. **头部**（照抄，只改集号）：`Single unbroken 10-second live-action shot, vertical 9:16 full-bleed edge-to-edge image, static locked-off tripod at the kitten's eye level, no camera movement, no zoom. Start directly from the locked first frame 3D-XX-首帧.jpg.`
2. **质感**：一句真实拍摄锚点，例如 `Handheld-phone realism, natural light, real fur texture, natural grain.`
3. **主体**：`Subject:` + 该猫的锁定短语 + 共用尾句 + 初始位置。
4. **场景**：真实场景；道具写死数量、颜色、位置（例：`exactly one yellow ginkgo leaf on the ground`）。
5. **节拍**（时间码必须写成 `[0.0–2.8s]` 这种格式，每拍只有一个主动作，写连续的身体动作，不写结果）：
   - `[0.0–2.8s]` 中景起势：一个小互动（嗅一下、抬头看、跨过门槛）。
   - `[2.8–6.5s]` 径直走向镜头，步子自然、有重量感，最后几步加快；**4.5–6.5 秒之间由头或前爪先越过画面下方的窗口边线**，尾巴和毛尖不能更早碰到边缘。
   - `[6.5–7.6s]` 停在离镜头约一个身长的位置，写上 `about one body length from the lens, in sharp focus, the whole kitten in focus; focus stays on the kitten`。头不超过画面宽度的三分之一。不要写 `macro`、`fills the frame`、`extreme close-up`。
   - `[7.6–10.0s]` **吸猫收尾**（v4.27 起可以铺满屏幕）：慢慢凑近镜头嗅一嗅，一直凑到猫脸铺满整个屏幕，写成 `The kitten slowly leans in toward the lens and sniffs the air in front of it, until its face fills the whole screen edge to edge; nose closest to the lens, eyes in sharp focus.` 眼睛必须清楚，不能糊成一片。可以配一个慢眨眼或轻歪头。不能舔镜头、碰镜头，不能甩头、扑、跳、后退、快速挥爪；静止不超过 1.5 秒。最后写 `natural 180-degree shutter motion blur.`
6. **声音**：`Audio: <环境声>; from 6.5s close, soft kitten breathing; from 7.6s gentle, steady purring close to the mic, no background music, no vocals.` 呼吸声和呼噜声是这个系列的收尾标配，**必须写，漏写会被判不合格退回**；环境声放轻（例如 `quiet paw steps and faint wind`）。
7. **Avoid 行**（照抄，放最后一行）：`Avoid: text, watermark, human hands, collar, clothes, extra limbs`

不要写逆光、夕阳轮廓光（`backlit`、`rim light`、`golden hour silhouette`），不要写主体前面有前景物（`foreground leaves`、`through the grass` 之类）。

## 四、小红书文案（按总规范 V5.1 第五节）

- **3 个备选标题**，每个 6–14 字（硬上限 18 字），角度各不相同（例如 1 个观看指令或悬念、1 个第一人称情绪、1 个反差）。3 个里最多 1 个用"谁懂啊、救命、治愈系、绝绝子"这类网感词。不写"时间、地点、品种、做了什么"的播报体，不剧透结尾。裸眼 3D 的示范：`手机拿近点，第7秒差点摸到它`、`差点以为它真要跳出屏幕了`。
- **正文** 0–15 字，可以留空。只写半句随口吐槽，例如 `看到最后真吓我一跳`。不复述画面，不写互动提问。
- **标签** 4–6 个：2 个品种或猫类大词，再加 2–4 个情绪、场景或玩法热词，必须有 `#裸眼3D`。不出现猫名和站外引流词。

## 五、输出格式（必须严格照抄格式，程序靠它拆分）

先一次性输出所有集的文字，每集一块，最后一行写 `=== END ===`：

```
=== 3D-04 | 三花猫 | 银杏石板巷 ===
--- 视频提示词 ---
Single unbroken 10-second live-action shot, vertical 9:16 full-bleed edge-to-edge image, static locked-off tripod at the kitten's eye level, no camera movement, no zoom. Start directly from the locked first frame 3D-04-首帧.jpg.
Handheld-phone realism, natural afternoon light, real fur texture, natural grain.
Subject: a 5-month-old calico kitten with a white base coat, an orange patch on the viewer's left and a black patch on the viewer's right of the face, a symmetrical white blaze down the nose, honey-amber eye rims. 4-to-6-month-old kitten proportions, large glossy dark pupils filling most of the eye with clear white catchlights, a gentle 5-degree head tilt, soft upturned mouth corners, no collar, no clothes, no accessories. The kitten sits in the mid-ground of a stone lane that recedes into the distance.
Scene: a quiet stone lane in an old Shanghai neighbourhood, grey brick walls on both sides set back from the path, exactly one yellow ginkgo leaf on the ground in front of the kitten.
[0.0–2.8s] The kitten lowers its head and sniffs the ginkgo leaf, then looks up at the lens.
[2.8–6.5s] The kitten walks straight toward the lens with natural weight, speeding up over the last few steps; between 4.5 and 6.5 seconds its head and front paws cross the lower window edge first, while the tail and fur tips stay back.
[6.5–7.6s] The kitten stops about one body length from the lens, in sharp focus, the whole kitten in focus; focus stays on the kitten; its head takes no more than a third of the frame width.
[7.6–10.0s] The kitten slowly leans in toward the lens and sniffs the air in front of it, until its face fills the whole screen edge to edge; nose closest to the lens, eyes in sharp focus. It slowly blinks once. natural 180-degree shutter motion blur.
Audio: quiet paw steps on stone and faint wind; from 6.5s close, soft kitten breathing; from 7.6s gentle, steady purring close to the mic, no background music, no vocals.
Avoid: text, watermark, human hands, collar, clothes, extra limbs
--- 小红书发布文案 ---
标题备选：
1. 手机拿近点，第7秒差点摸到它
2. 它刚刚是不是想钻出来
3. 差点以为它真要跳出屏幕了
正文：看到最后真吓我一跳
标签：#裸眼3D #三花猫 #小奶猫 #猫咪日常 #治愈
=== END ===
```

上面是一集的完整示例（照这个写法，内容按各集重写）。有多集时，每集一块依次排列，只在最后写一次 `=== END ===`。

- 块头格式是 `=== 集号 | 品种名 | 场景 ===`，品种名用上面表里的写法（会用作文件夹名），不写猫名。
- 文字全部出完以后，再按集号顺序逐张生成首帧图。每张图之前单独一行写 `3D-04 首帧`，一张图只对应一集。

## 六、出完前自查

每集逐条对照：

- [ ] 每集的猫和 Muse 消息里该集写的一致，花色眼色和角色卡对上
- [ ] 首帧没有任何边框、黑条、文字、项圈、人手
- [ ] 猫完整，在中央区域内，高度约占画面 25%–35%
- [ ] 猫前方到镜头之间没有任何遮挡物
- [ ] 不是逆光；深色猫光线足；猫和背景颜色拉开
- [ ] 提示词头部照抄并引用了本集首帧；锁定短语和共用尾句逐字照抄
- [ ] 四段时间码齐全；4.5–6.5 秒由头或前爪先出框；6.5–7.6 秒约一个身长、清晰
- [ ] 收尾是慢慢凑近嗅一嗅，可以凑到铺满屏幕，眼睛清楚；不碰镜头，没有甩头、扑、后退
- [ ] 6.5–7.6 秒仍停在约一个身长的位置，头不超过画面宽度三分之一（画框在 7.6 秒前要露着）
- [ ] Audio 行写了 6.5 秒起的呼吸声和 7.6 秒起的呼噜声
- [ ] 提示词里没有任何框的名字；Audio 行和 Avoid 行都在
- [ ] 3 个备选标题、正文 ≤15 字、4–6 个标签，没有猫名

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
| `timecodes` | 时间码缺段或格式不对 | 按第三节第 5 条重写四段节拍 |
| `break_out` | 没写 4.5–6.5 秒由头或前爪先出框 | 在 `[2.8–6.5s]` 段补上 |
| `first_frame_ref` | 头部没引用本集首帧 | 头部照第三节第 1 条抄 |
| `closest` | 最近距离写法不对或写了 macro | 按第三节第 5 条 `[6.5–7.6s]` 写 |
| `ending` | 收尾有甩头、扑，或舔、碰镜头 | 改成第三节的"吸猫收尾"写法 |
| `purr_audio` | Audio 行没写呼吸声、呼噜声 | 按第三节第 6 条补上 |
| `frame_terms` / `camera_terms` | 写了框的名字、文字、变焦、剪切或人手 | 删掉；不想要的东西只放在 Avoid 行 |
| `audio` | 缺 Audio 行或没写 no background music | 按第三节第 6 条写 |
| `foreground` | 写了前景物 | 删掉前景描述 |
