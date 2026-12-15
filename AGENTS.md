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
assets/css/app.css  唯一的样式文件，含 --fx-* 设计 token 与全部控件
assets/js/          core.js（工具/路由/图表）detect.js pages.js charts.js
demo.html           单页应用外壳（六个页面在同一文件里，靠 hash 路由）
tests/              run_all.py 一条命令跑完全部断言
docs/               报告、错误分析、控件规范页、截图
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

# 全量回归：PASS/FAIL/SKIP 三态，--strict 时有 SKIP 也判失败
$PY tests/run_all.py --strict    # 当前基线 356 项全过，退出码 0

# 单个模块
$PY tests/test_frontend.py       # 前端契约（66 项，纯静态检查）
node tests/cdp_interactions.js   # 真实浏览器交互（需先起服务 + 一个开了调试端口的浏览器）

# 命令行跑一遍检测（生成 demo JSON + 分屏视频 + 特征视频）
$PY pipeline.py videos/1.mp4 videos/2.mp4
```

改完前端**必须**做一次真实浏览器检查，不能只看 CSS 源码。截图要点：

- 每个「页面 × 分辨率」**单独启动一次浏览器**。headless 下 `Emulation.setDeviceMetricsOverride`
  会被 `Page.navigate` 重置，一次设置管全程会得到一堆尺寸相同的假截图。
- 截图前 ping 服务、截完断言 `.fx-shell` 存在。否则服务挂掉时会把浏览器的
  `ERR_CONNECTION_REFUSED` 整页截下来，肉眼很难分辨，白等一轮。

## 硬约束（不要商量）

1. **保留 Tabler 1.0.0 本地副本**（`assets/vendor/tabler/`）。不引 Tailwind/Bootstrap CDN。
2. **原生 HTML/CSS/JS**。不迁移 React / Vue / Next，不加构建步骤，不加 UI 框架。
3. **前端零外链**：断网也要能完整演示。图标用内联 SVG 精灵，**禁止用 Emoji 当功能图标**。
4. 不改后端 API 契约、模型权重、规则阈值参数，不改 `output/` 下的实验结果。
5. 不改 HTML 的 `id`、`data-*`、JS 选择器，不删任何已有交互功能。
   `tests/cdp_interactions.js` 有 61 项真实浏览器断言，一改就红。
6. 类名统一 `fx-` 前缀；颜色/间距/字号走 `app.css` 里的 CSS 变量，不写死新的魔法数字。
7. 仓库里**不出现个人绝对路径**，统一走 `.python_path` / `FALL_PYTHON`。

## 已知坑（完整 18 条见 `项目总览.md` 第五节，这里是最容易复发的）

- **CSV/口径**：`fall_count` 混合了「过门控的确认」与「仅形态推断的未参与」两类事件。
  对外说误报数只能用 `docs/error_analysis.md` 的口径（24 误报 + 1 漏检），别自己重数。
- **URFD 素材必须用 `rgb/` 裁切版**（320×240）。`raw/cam0.mp4` 是「左深度 + 右 RGB」拼接条带，
  直接跑会出现假漏检和重复计数。
- **CSS 特异性会静默吃掉设计系统**：`.fx-app button { font: inherit }` 会盖掉 `.fx-btn` 的字号；
  `.fx-app a { color }` 会把 `<a class="fx-btn">` 染成链接蓝。所有重置用 `:where(.fx-app)` 归零特异性。
- **控件状态位必须写在变体之后**：`.fx-btn.is-ghost` 写在 `[disabled]` 后面且同特异性，
  会让禁用按钮照样 hover 亮起来。
- **引用不存在的 CSS 变量不报错，只失效**：`--fx-r-md` 曾引用过却从未定义，圆角一直渲染成 0。
  改样式前先做 `var(--x)` 与定义集合的差集。
- **时间轴段块复用了 `.fx-seg`**：改分段控件前先看 `.fx-timeline .fx-seg` 那段重置，否则时间轴会变成一排胶囊。
- **`tests/run_all.py` 收尾不能 `rmtree` 浏览器 profile**：本机安全策略会把「>50 文件的批量删除」
  判为高危并终止进程，表现为退出码 1、汇总表不写。已改为改名丢弃，别改回去。

## 改 UI 的规矩

- 控件规范页 `docs/button_variants.html`（**不进演示台导航**）列出全部变体与改造前对照，
  改之前对着看，改完补上新增变体。
- 尺寸梯度：Large 40 / Default 36 / Small 32 / Icon 36·32；输入框、下拉与按钮同高。
- 语义四类：`is-primary`（一屏最多一个）/ 默认次级 / `is-ghost`（行内次要）/ `is-danger`（删除类）。
- 六态齐全：Default / Hover / Active / Focus-visible / Disabled / Loading。
  - Disabled 不用整体 `opacity`（底色 + 文字 + 描边同时降级，形状仍可辨）；幽灵按钮禁用时不铺灰底。
  - Loading 用文字透明占位，保证宽度不变，不要因为转圈把一排按钮挤动。
- 颜色语义固定：正常绿 / 需关注黄 / 疑似橙 / 已确认跌倒红。**涨跌红绿约定不适用本项目**（这里不是行情）。
- 改完必须：`$PY tests/run_all.py --strict` + 真实浏览器截图对比，两项都过才算完成。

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

`main` 与 `origin/main` 同步，工作区干净；全量测试 356 PASS / 0 FAIL / 0 SKIP。

未完成、可以考虑接手的（按性价比排序）：

1. **困难负样本采集**（8 类 ≥55 段）——这是唯一能提高泛化可信度上限的事，规范见 `docs/hard_negative_protocol.md`。
2. 跨机位自适应标定（前 5–10s 估尺度与能量基线），当前阈值依赖机位。
3. 概览页 6 张 KPI 卡在 1440 宽下每格约 180px，长标签要折三行；属布局密度问题，未动。
