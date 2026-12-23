# AGENTS.md

给接手本仓库的 AI 编码代理（Codex / Cursor / Claude Code / Copilot 等）的工作约定。
**先读完这一份再动手**，尤其是「环境」和「已知坑」两节——这两节记录的都是实际踩过、且会让人白干半小时的东西。

## 这个项目是什么

跌倒检测演示台：规则系统（骨架几何 + 能量门控 + 时序切段）+ 两路深度模型（MLP / TCN），
配一个零构建的网页控制台。后端是 Python **标准库** `http.server`，前端是原生 HTML/CSS/JS。

```
app.py              演示服务（HTTP + 上传 + 推理队列），不是框架应用
pipeline.py         命令行管线：归一化 → 双路检测 → 门控 → 时间轴 → 分屏/特征视频
demo_export.py      导出前端用的 demo JSON（含事件、切段、去重）
fall_detect.py      规则检测核心（角度/宽高比/能量）
dl/                 深度学习：特征、数据集、模型、训练与推理
assets/css/app.css  样式文件（当前为 --fx-* 令牌体系；重做时可拆分、改名或替换为自研设计系统）
assets/js/          core.js（工具/路由）charts.js（图表）detect.js pages.js boot.js（启动入口）
demo.html           单页应用外壳（六个页面在同一文件里，靠 hash 路由）
tests/              run_all.py 一条命令跑完全部断言
docs/               报告、错误分析、协议文档、截图
```

## 环境：唯一容易出错的地方

**不要直接运行 `python` 或 `python3`。** PATH 里的解释器可能没有 `mediapipe` / `opencv`，
直接跑会报 `ModuleNotFoundError`，然后就开始浪费时间去"修环境"。

按这个顺序找解释器：

1. 项目内 `.venv/Scripts/python.exe`（Windows）或 `.venv/bin/python`（macOS/Linux）
2. 环境变量 `FALL_PYTHON`
3. 项目根目录的 `.python_path`（单行写完整路径，已 gitignore，**不要把它提交上去**）

**本机（仓库所有者机器）**：解释器是一个仓库外的虚拟环境，路径写在 `.python_path` 里；
`start_demo.bat` 会自动读它。下文命令里的 `$PY` 都指这个解释器。

依赖：

```bash
$PY -m pip install -r requirements.txt        # 规则系统 + 演示台（够用了）
$PY -m pip install -r requirements-dl.txt     # 再加 PyTorch（深度推理/训练）
```

## 常用命令

```bash
# 起演示台（后台跑；改前端只需刷新，不用重启）
$PY app.py 8765                  # → http://127.0.0.1:8765/demo.html

# 全量回归：PASS/FAIL/SKIP 三态，--strict 时有 SKIP 也判失败（基线项数以最近一次实跑输出为准）
$PY tests/run_all.py --strict

# 单个模块
$PY tests/test_frontend.py       # 前端契约（纯静态检查，项数以实跑输出为准）
node tests/cdp_interactions.js   # 真实浏览器交互（需先起服务 + 一个开了调试端口的浏览器）

# 命令行跑一遍检测（生成 demo JSON + 分屏视频 + 特征视频）
$PY pipeline.py videos/1.mp4 videos/2.mp4
```

改完前端**必须**做一次真实浏览器检查，不能只看 CSS 源码。截图要点：

- 每个「页面 × 分辨率」**单独启动一次浏览器**。headless 下 `Emulation.setDeviceMetricsOverride`
  会被 `Page.navigate` 重置，一次设置管全程会得到一堆尺寸相同的假截图。
- 截图前 ping 服务、截完断言应用外壳根节点存在（当前为 `.fx-shell`，重做后换新根节点选择器）。否则服务挂掉时会把浏览器的
  `ERR_CONNECTION_REFUSED` 整页截下来，肉眼很难分辨，白等一轮。

## 硬约束（不要商量）

1. **前端零外链**（断网也要能完整演示）：所有 CSS/JS/图标/字体资源必须本地化随仓提交。样式架构自由——可弃用 Tabler、可自研设计系统，不强制任何框架或类名前缀。
2. **原生 HTML/CSS/JS**。不迁移 React / Vue / Next，不加构建步骤（后端是标准库 http.server，这是部署约束，不是审美约束）。布局、DOM 结构、组件形态可推翻重做。
3. **图标用内联 SVG**（支持直接内联或 `<symbol>` 精灵），禁止用 Emoji 当功能图标，禁止外部图标库（零外链见第 1 条）。
4. 不改后端 API 契约、模型权重、规则阈值参数，不改 `output/` 下的实验结果。
5. **id 与 data-* 是 JS 功能钩子**：保留其存在与语义（JS 引用的 id 必须存在、接口路由不得改名）；DOM 结构、类名、布局、组件形态可任意重构。`tests/cdp_interactions.js` 的断言可随新 DOM 同步更新，但已有交互功能不得删减，更新后的断言必须全过。
6. **设计令牌单一来源**：颜色/间距/字号/圆角/线宽集中定义在 CSS 变量中（如 `tokens.css` 或 `:root`，命名自由），业务代码不写死魔法数字。
7. 仓库里**不出现个人绝对路径**，统一走 `.python_path` / `FALL_PYTHON`。

## 已知坑（完整 18 条见 `项目总览.md` 第五节，这里是最容易复发的）

- **CSV/口径**：`fall_count` 混合了「过门控的确认」与「仅形态推断的未参与」两类事件。
  对外说误报数只能用 `docs/error_analysis.md` 的口径（24 误报 + 1 漏检），别自己重数。
- **URFD 素材必须用 `rgb/` 裁切版**（320×240）。`raw/cam0.mp4` 是「左深度 + 右 RGB」拼接条带，
  直接跑会出现假漏检和重复计数。
> 注：以下四条包含 3 条通用 CSS 工程原则与 1 条现行代码注意事项，不作为保留旧类名的理由。
- **通用 CSS 避坑（与具体类名无关）**：
  1. 全局重置（如 `button` / `a` 继承样式）用 `:where(...)` 归零特异性，避免静默覆盖组件样式；
  2. 禁用态（`[disabled]` / `[aria-disabled="true"]`）写在交互变体之后，防止禁用控件仍触发 hover；
  3. 改动设计令牌后核对所有 `var(--*)` 均有定义，避免未定义变量静默失效。
- **时间轴段块复用了 `.fx-seg`（现行代码注意，重做后删除）**：改分段控件前先看 `.fx-timeline .fx-seg` 那段重置，否则时间轴会变成一排胶囊。
- **`tests/run_all.py` 收尾不能 `rmtree` 浏览器 profile**：本机安全策略会把「>50 文件的批量删除」
  判为高危并终止进程，表现为退出码 1、汇总表不写。已改为改名丢弃，别改回去。

## 改 UI 的规矩（2026-12-17 拆毒后）

所有者已决定 UI **推翻重做**：旧版的 Tabler 绑定、尺寸梯度、类名前缀与按钮规范页约束全部废除，
它们把历次改造锁死成「只换令牌」。重做时只守下面四条，其余审美与布局决策自由：

- **功能契约不动**：后端 API、模型、阈值、指标口径（规则系统 in-sample 固定阈值 29/30、nested 5 折独立检出 25~26/30 [83.3%~86.7%]、总误报 24 [ADL 21 + fall_extra 3]；深度模型全量 nested F1 0.8888/0.8732、总误报各 11 [MLP 10+1 / TCN 11+0]）与全部交互功能保留；改完跑 `$PY tests/run_all.py --strict` + 真实浏览器截图对比，两项都过才算完成。
- **状态语义可区分**：正常 / 需关注 / 疑似 / 已确认跌倒四态必须一眼可辨且报警有非颜色冗余编码（图标+文字+边框）；具体色值自由（涨跌红绿约定仍不适用）。
- **控件六态齐全**：Default / Hover / Active / Focus-visible / Disabled / Loading，尺寸与形态自由，但同一屏内同类控件须一致。
- **图标用内联 SVG**（Lucide 思路），禁止 Emoji 当功能图标；动效用具名缓动曲线，禁止 linear 硬切。

设计资源按所有者指定走 GitHub 生态：tweakcn + Color Hunt（配色令牌）、Lucide（图标）、Easings（动效曲线）、Magic UI + Animate.css（组件与动画思路，借思路不引栈）、Squoosh（图片压缩）、Shotreel（演示素材）。

## 提交前清单

```bash
$PY tests/run_all.py --strict     # 必须 0 FAIL / 0 SKIP（--strict 下）
git status --porcelain            # 确认没有 output/ 运行时数据、素材、profile 被带上
git diff --stat                   # 大改动确认没有误删
```

- 演示素材（`videos/urfd-*.mp4`、`output/urfd-*`、`output/_shots/`、`output/_cdp_profile`）
  已在 `.gitignore` 里，**不要强加**：URFD 是学术用途许可，不随仓库再分发。
- `videos/labels.json` 是元数据，正常入库。
- 提交信息用中文 conventional commits，正文写清「改了什么」与「为什么」，不要只写「update」。

## 当前状态

2026-12-23：`main` @ `ec6b3d8` 与 `origin/main` 同步；全量 `tests/run_all.py --strict` 实跑 402 PASS / 0 FAIL / 0 SKIP（含新增「混合融合与姿态否决」57 项）。
- 两阶段混合融合与 B 路姿态否决（`4723099` 引入）的 URFD 实跑验证见 `docs/hybrid_fusion.md`，复现命令 `$PY tools/verify_hybrid.py`。
- 全量 70 段特征表（182 列 / 95 列）生成脚本仍在仓库外 `fall_datasets\urfd\`，未入库；其 182 列表为 17 个 COCO 关键点（51 列），不是 33 点。
- 235 维展平张量实际为「点优先」布局（index = point×7 + channel），`features.channel_names()` 与 `feature_schema.json` 仍按「通道优先」描述，命名待统一（不影响模型推理，影响 SMD 等按名解读）。

未完成、可以考虑接手的（按性价比排序）：

1. **困难负样本采集**（8 类 ≥55 段，当前 0 段）——这是唯一能提高泛化可信度上限的事，规范见 `docs/hard_negative_protocol.md`。
2. **全量特征表生成入库**（当前只在仓库外 `fall_datasets\urfd\*.xlsx`，源 CSV 已不在磁盘）。
3. 跨机位自适应标定（前 5–10s 估尺度与能量基线），当前阈值依赖机位。
4. 235 维布局命名统一（见上）。
