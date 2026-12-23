# 基于人体姿态估计与时序特征融合的跌倒检测系统

**Human Pose Estimation and Temporal Feature Fusion for Fall Detection**

![Python](https://img.shields.io/badge/Python-3.12-206bc4?style=flat-square)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose%2033pt-166534?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-MOG2%20%2B%20Energy-0f172a?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-MLP%20%2F%20TCN%20CPU-991b1b?style=flat-square)
![WCAG](https://img.shields.io/badge/UI%20Contrast-WCAG%20AA%2FAAA-166534?style=flat-square)

输入一段监控视频，输出「何时发生了跌倒 + 凭什么这么判」。判据由三部分组成：
MediaPipe 骨架形态（A 路）、MOG2 前景几何（B 路）、帧差运动能量门控（C 路），
可选叠加 MLP / 因果 TCN 做三分类（正常 / 跌倒 / 主动躺下）。全部在 CPU 上运行。

项目想解决的核心问题不是「检测到有人躺下」，而是 **「跌倒」与「自己躺下」在几何形态上完全一样，
怎么把它们分开**。

![分屏对照](assets/preview_1.jpg)

> 左：原始监控画面 · 右：MediaPipe 33 关键点骨架（按身体部位语义着色）+ 前景框 + 运动热力图 + 宽高比标尺

### 系统架构与数据流

![系统架构与数据流](docs/architecture.svg)

---

## 核心结果（每条都带数据范围与口径）

| 任务 | 数据 / 口径 | 结果 | 出处 |
|---|---|---|---|
| 规则系统 · 检出（**独立验证**） | URFD 70 段，按视频 5 折嵌套；阈值每折只在训练集上选 | **25~26/30 = 83.3%~86.7%**（4 seed） | `docs/rule_nested_validation.md` |
| 规则系统 · 检出（in-sample 参照） | 同上，生产固定阈值（参数曾在该数据上搜索） | 29/30 = 96.7% | `docs/rule_ablation.md` ⑥ |
| 规则系统 · 误报 | 同上（两列拆账） | ADL 误报序列 **16/40（40%）**；ADL 误报事件 **21** 次 + `fall_extra` **3** 次 = 总计 **24** 次 | 同上 |
| 加入能量门控的收益 | 同口径消融 | 误报序列 30/40 → 16/40（**−46.7%**），ADL 误报事件 50 → 21，`fall_extra` 3 → 3（总 53 → 24，**−54.7%**），召回不变 | 同上 |
| MLP · 窗口级 | URFD 全量，1.0s 窗，nested | Macro-F1 **0.8888**（95% CI 0.843~0.924） | `docs/dl_results.md` §8 |
| TCN · 窗口级 | 同上 | Macro-F1 **0.8732**（0.819~0.917） | 同上 |
| 深度模型 · 事件级 | URFD 全量，nested（同口径拆两列） | 召回 29/30；ADL 误报 **10**（MLP）/ **11**（TCN）次，`fall_extra` **1**（MLP）/ **0**（TCN）次（总误报各 **11** 次） | `dl/evaluate.py` 重算 |
| 验收子集（10 段） | nested | MLP **0.8806** / TCN **0.9144**（152 窗口，CI ±0.1） | `acceptance/` |
| 现场演示（2.mp4） | 真实权重推理 | 规则 1.08s 报警；MLP/TCN 1.20s 报警 | `docs/screenshots/07` |

**三条不可省略的口径说明**：① `nested` 是可信口径，`outer` 的测试折参与早停选轮、指标偏乐观；
② 10 段验收子集是「姿态率 ≥97%」的筛选子集，**不能与全量互推**；③ 窗口级与事件级是两套指标，
不能混着写；④ **阈值的 96.7% 是 in-sample 参照**——把阈值选择关进训练折后，同一套判定链的
独立检出是 83.3%~86.7%，两者必须同时出现，不能只引前者。
TCN 在 CI 上与 MLP 重叠，**没有证据表明时序结构带来增益**。

## 能力边界（哪些是库、哪些是自己写的）

| 能力 | 来源 |
|---|---|
| 人体关键点检测 | MediaPipe Pose（库，未训练） |
| 前景分割 | OpenCV MOG2（库，参数调过） |
| 形态翻转 + 持续 + 前置证据判定、能量门控的特征定义与阈值、235 维特征表示 | **自研** |
| MLP / 因果 TCN 结构（常规结构，工程细节为主） | **自研** |
| ST-GCN | 参考开源实现的图卷积思路，**实验性、未部署**（F1 明显更差） |
| Web 服务 / 六页仪表盘 / SVG 图表 | **自研**（Tabler 提供 CSS 基座） |

> 阈值（1.25 / 2.48 / 0.235）来自 URFD 网格搜索 + 两段课内视频不退化这两道约束，
> **属于对自有数据的拟合，不是理论推导**——这一点在 `docs/energy_gate.md` 与审计报告里都写明了。

## 30 秒跑起来

```bash
pip install -r requirements.txt          # 规则系统：只依赖 opencv / mediapipe / numpy
python app.py 8765                       # 浏览器打开 http://127.0.0.1:8765/demo.html
```

深度模式需要另外两步（权重不入库）：

```bash
pip install -r requirements-dl.txt       # 追加 torch
# 从 Release 下载 fall-detection-models-nested-v1.zip → 解压到 acceptance/models_nested/
python -m dl.registry                    # 自检：五折权重是否齐全、维度是否匹配
```

只需命令行复现规则系统结论：`python -m fall_detect videos/2.mp4`。
完整验收：`python tests/run_all.py --strict`（356 项，自动起临时服务与无头浏览器）。

系统架构与数据流：`docs/architecture.svg`。面试向的审计与问答：`docs/interview_audit.md`、`docs/interview_prep.md`（39 问）。

---

<details>
<summary><strong>展开完整技术文档（检测结果、事件口径、算法与模型细节、错误分析、演示台截图与文档索引）</strong></summary>

## 检测结果

| 视频 | 规格 | 时长 | 门控确认跌倒次数 | 检出时刻 | 生效路线 | 能量门控 |
|---|---|---|---|---|---|---|
| `1.mp4`（后倒） | 640×480 · 30fps | 3.03s | **1** | 2.03s | B 路（背景建模几何） | 通过（ratio 2.78 / drop 0.084） |
| `2.mp4`（前扑） | 640×480 · 25fps | 2.00s | **1** | 1.08s | A 路（姿态形态翻转） | 通过（ratio 6.04 / drop 0.020） |

两段视频恰好各由一路独立命中，这也是双路设计的初衷——**没有哪一路是万能的，但它们叠起来能互相兜住**。

### 事件口径：`gate`、`fall_count` 与统计字段

演示台导出 JSON（`output/demo/<视频>.json`）中每条事件带 `gate` 字段，三种取值含义不同：

| gate 取值 | 含义 | 所在数组 | 是否计入 `fall_count` |
|---|---|---|---|
| `通过` | 融合检测（A/B 路原始事件融合成的簇）通过能量门控 | `events` | 是 |
| `否决` | 融合检测被能量门控否决，保留为「疑似跌倒」 | `rejected` | 否 |
| `未参与` | 纯形态候选：倒地子段没有归属的原始/融合事件，由形态规则补出（`rule="morphology"`、`cluster=null`），未经过门控判定 | `events` | **是** |

`fall_count` 保留为兼容字段，定义是 **`len(events)`**。**它是导出的事件条数，不是真实动作次数**：
既包含门控确认事件，也包含 `gate="未参与"` 的形态候选；还可能是同一连续动作被切成多段后的多条（本修复不做动作级去重）。
因此 `fall_count` **不能直接等同于经门控确认的跌倒次数，更不能等同于实际跌倒动作次数**。

建议统一记录以下五项统计字段（定义如下，数值可由现有检测/导出结果复算；本轮不新增 JSON 字段、不改 UI）：

| 指标 | 定义 | 说明 |
|---|---|---|
| `raw_event_count` | 融合前原始事件总数（A 路 `ev_a` + B 路 `ev_b`） | 即 `raw_all` 长度 |
| `cluster_count` | 融合簇总数（`kept` + `rejected` 的簇数） | 按簇 `id` 去重后的单位 |
| `confirmed_fall_count` | `events` 中 `gate="通过"` 的条数 | 门控确认的事件数（事件级，仍非动作级） |
| `morphology_candidate_count` | `events` 中 `gate="未参与"` 的条数（`rule="morphology"`） | 纯形态候选 |
| `rejected_count` | `rejected` 的条数（`gate="否决"`） | 门控否决保留项 |

关系：`fall_count = confirmed_fall_count + morphology_candidate_count`。8 段素材的逐视频计数见 `docs/event_link_diff.md`。
示例：`urfd-adl-34-cam0` 的 `fall_count=3` 全部是 `gate="未参与"` 形态候选（`confirmed_fall_count=0`、`rejected_count=2`）；`urfd-fall-06-cam0` 的 `fall_count=2` 中 `confirmed_fall_count=1`、`morphology_candidate_count=1`。

### Commit 1 修复范围与已知限制

- **本次修复范围**：原始事件与融合簇的关联（改用事件 `id` / 帧索引，去掉浮点时间戳匹配）、消除原始事件被相邻倒地子段重复借用、统一门控语义（通过 / 否决 / 未参与）与 fail-closed 导出。
- **已知限制**：Commit 1 **不代表已完成真实动作级去重**。若同一次连续动作被切为多个形态段、或原始事件相隔超过融合窗而成为多个簇，仍会导出多条事件；`fall_count` 不是动作次数。本轮未引入未经验证的时间窗合并，也未修改检测阈值。
- 实例（人工审核联系表见 `docs/event_link_diff.md`）：`fall-06` 画面为一次连续跌倒动作，导出 `fall_count=2`（1.30s 门控通过 + 0.73s 形态候选）；`adl-34` 画面为一次连续主动下蹲/躺下动作，导出 `fall_count=3`（3 条形态候选、0 条门控确认）。两者都是事件级结果，不等同动作级计数。

结论由 `tests/test_regression.py` 的 **16 项回归检查**锁定：任何改动只要让这两段视频的结论变化，测试即失败。

---

## 特性

- **三种检测模式**：规则系统 / MLP / TCN，网页里可切换。深度模式调用真实权重做五折集成推理，
  不是把历史结果贴到页面上。
- **免训练（规则路径）**：全部判据是几何规则 + 一个物理量门控，没有权重文件，开箱即用。
- **双路互补**：A 路看骨架形态，B 路看前景包围盒几何；任一路成立即计数，两路结果在 1.0s 内合并去重。
- **第三路能量门控**：形态判据分不清「跌倒」与「主动躺下」，帧差运动能量负责把两者分开。URFD 实测误报序列 30/40 → 16/40。
- **通用输入**：任意分辨率 / 帧率 / 编码的视频，进管线先归一化成 H.264 + 长边 ≤1280，浏览器可直接播放。
- **可视化闭环**：分屏对照视频、骨骼特征特写、逐帧状态机、事件日志、动作时间轴，一键生成。
- **可解释**：每个事件都带「触发路线 + 宽高比 + 髋部高度 + 躯干角 + 能量证据」，不是黑箱分数；被门控否决的事件也会保留并标注原因。
- **本地演示台**：拖拽上传新视频 → **规则系统自动处理**（出事件、曲线、标注视频）；
  深度模型需在页面上手动点「立即推理」，且只对当前选中视频生效；Excel 是验收 10 段的交付物，
  **不是每次上传都会自动生成**。

---

## 详细安装（环境 / 权重 / 启动 / 界面）

### 1. 环境

**依赖分三层，按需要装**（都实测过的组合，版本见各文件头注）：

| 文件 | 内容 | 装完能做什么 |
|---|---|---|
| `requirements.txt` | mediapipe / opencv / numpy / pillow / matplotlib | **规则检测 + 演示台**开箱可用 |
| `requirements-dl.txt` | torch（CPU）+ scikit-learn | MLP / TCN 推理与训练 |
| `requirements-acceptance.txt` | openpyxl（+ sklearn） | Excel 导出与验收一致性测试 |

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt                    # 先装基础
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 只用 CPU，别装 CUDA 版
pip install -r requirements-dl.txt -r requirements-acceptance.txt
```

> 国内网络加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 可提速；
> torch 那一行**保持官方 CPU 源**，清华源不提供 `+cpu` 变体。

**ffmpeg 是硬依赖**（归一化、抽帧、转 H.264），先装好并确认 `ffmpeg -version` 能跑：

| 平台 | 安装 |
|---|---|
| Windows | `winget install Gyan.FFmpeg` 或下载 [gyan.dev 构建](https://www.gyan.dev/ffmpeg/builds/) 后加入 PATH |
| macOS | `brew install ffmpeg` |
| Ubuntu / Debian | `sudo apt install ffmpeg` |

> `mediapipe` 对 numpy 2.x 兼容性不佳，`requirements.txt` 已锁 `<2.0`。
> 缺 ffmpeg 时管线会直接抛出带安装提示的错误，不会静默失败。
> 只装 `requirements.txt` 时，演示台的 MLP/TCN 按钮会自动置灰并说明原因（不会假装能跑）。

### 2. 模型权重（只有深度学习模式需要）

权重不入库（`*.pt` / `*.npz` 在 `.gitignore` 里），两种方式二选一：

**A. 下载（推荐）** — 从 [Release models-v1](https://github.com/lilwhich/fall-detection/releases/tag/models-v1) 取
`fall-detection-models-nested-v1.zip`（**优先这个**，nested 口径）。校验与解压的完整命令见
[「模型权重下载」](#模型权重下载) 一节；只跑规则系统可以不下载权重。

**B. 自己训（约 1 分钟，需 URFD 数据）**：

```bash
python -m dl.acceptance                       # 10 段逐帧指标
python -m dl.train --cv nested --seqs acceptance/seqs_accept10.txt          # MLP
python -m dl.train --cv nested --model tcn --seqs acceptance/seqs_accept10.txt  # TCN
```

两套权重的区别：`models_nested/` 是 nested 口径（内层验证折选轮次，外层测试折只在最后评一次），
`models/` 是旧的 outer 口径（测试折参与早停，**指标偏乐观**）。注册表优先用 `models_nested/`。

### 3. 启动演示台

| 平台 | 命令 |
|---|---|
| Windows | 双击 `start_demo.bat` |
| macOS / Linux | `./start_demo.sh` |
| 手动 | `python app.py 8765` 后访问 `http://127.0.0.1:8765/demo.html` |

启动脚本按「项目内 `.venv` → 环境变量 `FALL_PYTHON` → 项目根目录 `.python_path` → PATH 中的 `python` → `py -3`」的顺序找解释器。
若你的解释器不在 PATH 且不在项目内，可设 `FALL_PYTHON`，或在项目根目录建一个 `.python_path`（单行写解释器完整路径，已被 `.gitignore` 忽略，不会入库）。

演示台是一套**六页监控仪表盘**（左侧导航 + 顶栏 + 主内容区）：
**系统总览 / 视频检测 / 数据集管理 / 模型中心 / 实验分析 / 系统设置**。
把视频拖进页面即走规则系统自动处理；在「视频检测」页右侧把「检测算法」切到 **MLP** 或 **TCN**
并点「立即推理」，
三分类概率、窗口信息、单窗耗时与报警事件都来自真实前向计算（不是贴历史结果）。

界面基于 Tabler 1.0.0（Bootstrap 5 体系，MIT）本地化静态资源，**演示时不依赖任何外网 CDN**；
组件层为自建的 `fx-` 前缀设计系统，原生 HTML/CSS/JS，无构建步骤、无前端框架。

| 页面 | 内容 |
|---|---|
| 系统总览 | 运行状态、累计处理视频、规则系统检出事件、当前模型、平均处理帧率、单窗耗时；最近视频/作业/事件、模型摘要、运行环境 |
| 视频检测 | **顶部素材选择条**（缩略图 + 真值标签 + 来源说明，下拉选择，带预览）；左侧监控画面 + 动作时间轴 + 骨骼特征视图（65%），右侧算法切换、三分类概率、实时指标、事件列表（35%）；下方四条第帧指标曲线（带游标与悬停读数）、概率曲线、事件日志 |
| 数据集管理 | 10 段验收视频清单（可筛选）、1841 行逐帧指标的**前端分页表**（每页 50 行、表头固定、横向滚动；完整 CSV/Excel 可下载）、Excel/CSV 下载 |
| 模型中心 | MLP / TCN / ST-GCN 的结构、输入维度、参数量、权重状态、单窗耗时；ST-GCN 明确标注「实验性 · 未部署」 |
| 实验分析 | Macro-F1 条形对比（含 95% CI）、混淆矩阵、事件级指标、11 条实验档案 |
| 系统设置 | Python / 平台 / 线程、依赖版本、10 项依赖自检（含 FFmpeg / 权重状态）、8 条路径存在性、规则参数（只读） |

也可用 URL 直接进某页，演示时省去点击：

```
http://127.0.0.1:8765/demo.html#detect     # 视频检测工作台
http://127.0.0.1:8765/demo.html#experiments  # 实验分析
http://127.0.0.1:8765/demo.html#settings     # 系统设置（依赖自检）
```

#### 演示素材（8 段，自带真实标签）

视频库里的素材都带**人工登记的真实标签**（`videos/labels.json`，与模型输出无关，不参与判定）。
选素材的入口是**页面顶部的一条选择器**：收起时显示当前视频的缩略图、名称与真值/时长，右侧一行说明
（真实标签 · 来源 · 实测结论）；展开后每项带缩略图、「跌倒 / 日常活动」小标签与检出次数，选完自动收起。
放在顶部是因为素材到 8 段后，右侧长列表要滚动才看得全。选这批素材是为了覆盖
**干净命中 / 重复报 / 提前误报 / 被门控挡住的误报** 四种情况，而不是只摆成功案例：

| 素材 | 真实标签 | 规则系统 | MLP / TCN | 用来看什么 |
|---|---|---|---|---|
| `1.mp4` | 跌倒 | 1 次 @2.03s | — | 课内近景后倒；姿态覆盖率 34.1%，演示「输入不可信」熔断 |
| `2.mp4` | 跌倒 | 1 次 @1.08s | 各 1 次 | 课内近景前扑；姿态 100%，深度模式可正常出概率 |
| `urfd-fall-06-cam0` | 跌倒 | 1 次 @1.30s | 各 1 次 | 干净案例：规则与两个深度模型结论一致 |
| `urfd-fall-09-cam0` | 跌倒 | 2 次确认 +1 条形态推断 | 各 1 次 | 一次跌倒被 A/B 两路各报一次（4.17s / 5.73s，隔 1.56s 超出 1.0s 融合窗） |
| `urfd-fall-03-cam0` | 跌倒 | 3 次确认 | 各 1 次 | 5.97s 真阳性 + 3.13s/4.77s 两次**提前误报**（`error_analysis` 记为 `fall_extra`） |
| `urfd-fall-20-cam0` | 跌倒 | 1 次 @1.60s | 各 1 次 | 低能量慢速倒地（峰值 1.48）仍检出，说明门控没把它误杀 |
| `urfd-adl-34-cam0` | 日常活动 | 0 次确认（2 条形态推断） | 0 次 | 主动躺下、能量 10.15（本批最高）：门控挡住了 |
| `urfd-adl-35-cam0` | 日常活动 | 1 次误报 @0.73s +2 条形态推断 | 0 次 | 9.33s 多次主动躺下：规则报了一次，两个深度模型都不报 |

两点口径说明（列表里也照此显示，避免读错）：

- **「N 次」与「+N 待核」分开显示**：过能量门控的算确认事件，仅由形态段推断、没被 A/B 检测器触发的记为待核，
  两者都计入 `fall_count`。演示时以「确认」数为准，与 `docs/error_analysis.md` 的事件口径一致。
- 真值为跌倒但 `fall_count = 0` 时显示黄色**「未检出」**，不写「无事件」，避免把漏检当成阴性结果。

这批事件与 `docs/error_analysis.md` 能逐条对上，说明演示台不是另算一套：`fall-03` 的 3.13s / 4.77s
被记为 `fall_extra`，`adl-35` 的 0.73s 被记为一条 ADL 误报，`adl-34` 与 `fall-06` / `fall-20` 没有误报记录，
`fall-09` 的两次报都在同一 GT 窗口内，属**重复报**而非误报（该表只统计误报与漏检，不统计重复）。

素材来源：`1.mp4`/`2.mp4` 为课程实测录像；`urfd-*` 取自公开数据集 **URFD**（University of Rzeszow,
Fall Detection Dataset，学术研究用途），已按官方标注登记为 `fall-*` = 跌倒、`adl-*` = 日常活动。

**口径提醒**：这 6 段 URFD 素材全部取自 `acceptance/` 的 10 段验收子集，而该子集在 nested 交叉验证里
参与过训练折，所以演示效果好**不等于**泛化能力 —— 泛化结论只看全量 70 段（MLP 0.8888 / TCN 0.8732，
见「深度学习」一节），以及 `docs/error_analysis.md` 里 24 个误报 + 1 个漏检的逐条归因。

素材不入库（第三方数据集不随仓库分发，`.gitignore` 已忽略 `videos/urfd-*.mp4` 与其产物，
但 `videos/labels.json` 照常入库）。取回 URFD 后一条命令即可复现这 6 段：

```bash
for s in fall-06-cam0 fall-09-cam0 fall-03-cam0 fall-20-cam0 adl-34-cam0 adl-35-cam0; do
  cp "$FALL_URFD/raw/$s.mp4" "videos/urfd-$s.mp4"
done
python pipeline.py --dl mlp,tcn videos/urfd-*.mp4   # 约 2 分钟，生成 demo JSON / 分屏 / 特征特写
```

未拷入时演示台只显示 `1.mp4`、`2.mp4` 两段，界面与交互完全一样。

### 4. 界面一览

> 以下截图均由脚本在真实服务上渲染（Edge headless，1440 宽窗口），不是设计稿。

| 系统总览 | 视频检测工作台 |
|---|---|
| ![总览](docs/screenshots/01_overview.png) | ![检测](docs/screenshots/02_detect.png) |
| **数据集管理** | **模型中心** |
| ![数据集](docs/screenshots/03_dataset.png) | ![模型](docs/screenshots/04_models.png) |
| **实验分析** | **系统设置** |
| ![实验](docs/screenshots/05_experiments.png) | ![设置](docs/screenshots/06_settings.png) |

TCN 模式下的真实推理结果（`#detect,tcn,2`：5 个窗口、概率 0.479/0.047/0.474、单窗 32 ms）：

![TCN 概率曲线](docs/screenshots/07_detect_tcn.png)

窄屏（900px）下侧边栏收为抽屉、检测页转单列；1920 宽下内容区最大化：

| 900px 窄窗 | 1920×1080 |
|---|---|
| ![窄窗](docs/screenshots/08_detect_narrow.png) | ![1920](docs/screenshots/09_overview_1920.png) |

**设计约束**（都写进了 `tests/test_frontend.py`，不是口头承诺）：

- 浅色主界面 + 深色监控区；状态色固定为 正常绿 / 需关注黄 / 疑似跌倒橙 / 已确认跌倒红
- 组件类名统一 `fx-` 前缀，不覆写 Tabler / Bootstrap 原生类；颜色、间距、字号全部走 CSS 变量
- 图标为内联 SVG（Tabler Icons，MIT），**不用 Emoji 或符号充当功能图标**
- 前端零外链：Tabler CSS 与许可证已放进 `assets/vendor/tabler/`，断网也能正常演示
- 图表为自绘 SVG（无 ECharts 依赖）：坐标轴带单位与刻度、阈值虚线、事件竖线、
  时间游标跟随播放、悬停显示该时刻数值

#### 按钮与控件规范

控件层只有一套尺寸与状态梯度，全部收敛在 `assets/css/app.css` 的 `--fx-ctl-*` 与
`--fx-t-*` token 上；页面里不再出现各自写死的 `height: 26px / 30px`。

| 类型 | 高度 | 用途 | 典型 |
|---|---:|---|---|
| Large | 40px | 页面级主操作 | 首屏 CTA（当前仅规范预留） |
| Default | 36px | 顶栏、卡片头、工具栏 | 添加视频、扫描、下载、输入框、下拉 |
| Small | 32px | 表格内、紧凑工具条 | 分页、视频控制、卡片内次要操作 |
| Icon | 36 / 32px | 纯图标操作 | 侧栏开关、删除、刷新 |
| Segmented | 36 / 40px | 互斥选项组 | 模型切换（`is-lg` 40）、视图切换、实验子集 |

四类语义（`.fx-btn` + 修饰类）：

| 类 | 用途 | 表现 |
|---|---|---|
| `is-primary` | 一屏内唯一的主操作 | 品牌蓝底白字，hover 加深、active 更深 + 内阴影 |
| （默认） | 普通操作 | 白底 + `--fx-line-2` 描边 + 1px 轻阴影 |
| `is-ghost` | 行内次要操作 | 透明底，hover 浮出浅灰，**不是「看起来像文字」的裸按钮** |
| `is-danger` | 删除、清除 | 白底 + 浅红描边 + 红字，hover 浅红底，绝不与普通按钮同形 |

字号只有两档：控件正文 13px、紧凑控件 12px（此前混着 11.5 / 12 / 12.5 / 13 五档）；
圆角三档：控件 8、小件 6、分段控件外 10 / 内 7；图标只有 16 / 14。

状态矩阵：Default / Hover / Active / Focus-visible / Disabled / Loading 六态齐全。
三个刻意的取舍——**Disabled 不用整体 opacity**（底色、文字、描边同时降级，形状仍可辨；
幽灵按钮禁用时反而不铺底色，否则「不可用」比「可用」更重），**主按钮禁用仍是降饱和的蓝**
（读得出「这是主操作，只是暂时不可用」），**Loading 用文字透明占位**（宽度不变，不会因为转圈把一排按钮挤动）。
`prefers-reduced-motion: reduce` 与 `pointer: coarse`（触屏放大到 40/44px）都有对应分支。

分段控件（`.fx-seg`）走「浅灰底板 + 白底选中 + 品牌描边 + 轻阴影」，两档高度：
默认 36px（选项 28、12px，与同级按钮齐平）、`is-lg` 40px（选项 32、13px，用于模型切换器）；
`is-block` 让选项等宽；权重缺失不是「未选中」——虚线底纹 + 红点 + `help` 光标，点击仍会给出缺失原因。
深色监控工作站（`.fx-mon`）用四档明度（画布 / 状态条 / 控制栏 / 浮层）代替描边堆叠，
分割线全场只留 3 处；控件用 `.fx-mon .fx-btn` 与 `.fx-seg.is-dark` 走暗色阶梯，播放键用 `is-mon-primary` 突出。

三条与特异性有关、容易复发的问题，已经用断言锁住：

- **重置不能压掉控件自身的字号**：`.fx-app button { font: inherit }` 会盖过 `.fx-btn` 的
  `font-size`，导致同为 `fx-btn-sm` 的 `<button>` 是 13px、`<a>` 是 12px。重置改为
  `:where(.fx-app)` 零特异性，1 条规则解决，不留覆盖补丁。
- **禁用位必须排在变体之后**：`.fx-btn.is-ghost` 的透明底曾盖掉 `[disabled]` 的灰底，
  分页首/末页看起来与可用项一样、hover 还会亮起来。现在顺序是「变体 → 状态位」。
- **`<a class="fx-btn">` 不该被染成链接蓝**：下载按钮是次要操作，不是可点链接，
  链接默认色同样降到零特异性后交给控件类决定。

人工核对页：`docs/button_variants.html`（本地打开即可看全部变体与改造前对照，
**不进入演示台导航**）。控件状态由浏览器测试锁定（`tests/cdp_interactions.js` 第 6 组，
强制 `:hover` / `:focus-visible` 后读计算样式，21 项断言）。

![按钮变体](docs/screenshots/11_button_variants.png)

改造前后逐项对照（同一视口、同一裁剪、2× 像素密度）：

![控件改造前后](docs/screenshots/12_control_before_after.png)

### 5. 只跑命令行

```bash
# 完整管线：归一化 → 双路检测 → 能量门控 → 时间轴 → 分屏视频 → 海报
python pipeline.py videos/1.mp4 videos/2.mp4

# 管线 + 深度推理（mlp,tcn 任选）
python pipeline.py --dl tcn videos/2.mp4

# 只要检测结论（含双路明细、融合事件、门控否决事件）
python fall_detect.py videos/1.mp4

# 单模型在视频/缓存序列上推理
python -m dl.predict --run acceptance/models_nested/tcn --video videos/2.mp4

# 测试：一条命令跑完整验收（自动起临时服务与无头浏览器，汇总成一份报告）
python tests/run_all.py --strict

# 也可以单跑某一套（--strict 时「有关键项跳过」会非 0 退出）
python tests/test_regression.py    # 规则系统
python tests/test_dl.py            # 数据层与模型结构
python tests/test_acceptance.py    # 验收交付数据
python tests/test_inference.py     # 深度推理链路
python tests/test_frontend.py      # 前端契约
node tests/cdp_interactions.js     # 浏览器真实点击 + 推理闭环（需 Edge/Chrome）
```

结果统一落在 `output/`，`results.json` 是汇总，`output/demo/*.json` 是逐帧轨迹与分段
（含 `events` / `rejected` / `gate` 三个门控字段，深度模式另有 `dl.{mlp,tcn}` 推理块）。
每次处理的记录追加到 `output/inference_log.jsonl`。

---

## 目录结构

```
.
├── app.py                # 本地演示服务（ThreadingHTTPServer + 任务队列，Range/拖拽上传，三种模式）
├── demo.html             # 六页仪表盘骨架（原生 HTML，无构建步骤）
├── assets/
│   ├── css/app.css       # fx- 前缀设计系统（色彩/字号/间距/组件）
│   ├── js/core.js        # 状态、HTTP、提示、路由、侧边栏
│   ├── js/charts.js      # 轻量 SVG 图表（坐标轴/阈值/事件/游标/悬停）
│   ├── js/detect.js      # 视频检测工作台（上传/同步/时间轴/三模式）
│   ├── js/pages.js       # 总览 / 数据集 / 模型 / 实验 / 设置
│   ├── js/boot.js        # 启动序列与深链接
│   └── vendor/tabler/    # Tabler 1.0.0 CSS + MIT LICENSE（本地化）
├── fall_detect.py        # 核心算法：A/B 双路 + B2 兜底 + 融合 + 能量门控；detect() 是唯一判定入口
├── demo_export.py        # 逐帧动作标签、分段、事件时间对齐、门控证据导出
├── make_sidebyside.py    # 分屏合成、骨架/前景框/热力图/标尺渲染
├── pipeline.py           # 通用管线（唯一对外入口 process(path, cb, dl_models)）
├── feature_schema.json   # 三层特征规范：原始骨架 / 235 维模型输入 / 26 列 Excel 展示
├── dl/                   # 深度学习：数据管线、模型、训练、评测、推理
│   ├── data/             #   pose_extract（与训练同参）/ features（235 维因果特征）/ window（按秒建窗）
│   ├── models/           #   tcn.py（TCN + MLP）/ stgcn.py / norm.py（严格因果归一化）
│   ├── registry.py       #   模型注册表：权重发现、配置核验、五折集成
│   ├── infer.py          #   视频推理：一次提特征、批量前向、按秒合并事件
│   ├── train.py          #   分组交叉验证（--cv nested / outer）
│   ├── evaluate.py       #   统一指标 + 序列级 bootstrap CI
│   └── predict.py        #   命令行单序列推理
├── acceptance/           # 10 段验收交付：Excel、逐帧 CSV、manifest、两套 5 折权重
├── tests/                # 八套测试，共 356 项；run_all.py 是总入口
│   ├── harness.py        #   PASS/FAIL/SKIP 三态骨架 + 报告（output/test_report.d/*.json）
│   ├── run_all.py        #   总入口：七个脚本 + 浏览器交互，汇总 output/test_report.json
│   ├── test_regression.py#   规则系统 16 项（两段课内视频结论与门控参数）
│   ├── test_dl.py        #   数据层与模型结构 37 项（合成序列 / URFD / torch 三层）
│   ├── test_acceptance.py#   验收交付数据 40 项（行数、时间戳、标签、折隔离、Excel）
│   ├── test_inference.py #   深度推理 63 项（建窗、因果、缺失点、可信度门、HTTP 端到端）
│   ├── test_rule_tools.py#   规则工具链 18 项（完整性、指标函数、CFG 复原、清单校验）
│   ├── test_frontend.py  #   前端契约 66 项（DOM id、接口、类名前缀、无外链）
│   └── cdp_interactions.js#  浏览器交互 69 项（真实点击 + 推理闭环 + 异常降级）
├── tools/
│   ├── rule_ablation.py  # 13 组模块消融（完整性门：缺序列/缺能量/帧数不一致即拒绝出结论）
│   ├── rule_nested.py    # 阈值嵌套验证（外层按视频 5 折，内层选阈值，外层只评一次）
│   ├── error_analysis.py # 逐事件错误分析 → output/error_analysis.csv + docs/error_analysis.md
│   └── check_hard_negatives.py # 困难负样本清单校验（规范见 docs/hard_negative_protocol.md）
├── start_demo.bat/.sh    # 一键启动脚本
├── videos/               # 输入视频 + labels.json（素材真实标签与来源，人工登记）
├── output/               # 标注视频、分屏视频、特征特写、曲线图、海报、结果 JSON、推理日志
└── docs/                 # 架构图、实验报告、审计与面试材料、能量门控设计、深度学习结果、界面截图
```

> **判定入口唯一**：规则路径下，命令行、演示台、上传处理三条路径都调用 `fall_detect.detect()`，
> 保证同一段视频在任何入口下结论完全一致。深度路径只有一个入口 `dl.infer.infer_video()`，
> 它复用训练侧的 `dl/data/pose_extract.py` 与 `dl/data/features.py`，不另写一套预处理。

---

## 判定原理

![系统架构与数据流](docs/architecture.svg)

跌倒的本质是**形态从「高瘦」翻转为「矮胖」并且停住**。整条判定链被拆成五道关卡，逐帧串联，任何一环不过就丢弃本帧：

| 环节 | 判据 | 具体数值 | 不通过时 |
|---|---|---|---|
| ① 形态越界 | 包围盒宽高比 `asp = 宽 / 高` | `asp > 1.25` | `1.10~1.25` 只登记不立案，退回 `<1.10` 撤销 |
| ② 时间持续 | 越界需连续成立 | `≥ 5 帧`（30fps ≈ 0.17s，25fps ≈ 0.20s） | 撤销，视为抖动/翻身 |
| ③ 因果前置 | 回看 1.5s 是否有直立证据 | `min(asp) < 1.10` 或髋部抬升 `> 0.06` | 不计，排除「一开始就躺着」 |
| ④ 双路去重 | 与另一路检出时刻的距离 | `< 1.0s` 合并为同一次 | 记为独立事件 |
| ⑤ 能量门控 | 帧差能量峰值比 / 前景质心下沉 | `ratio ≥ 2.48` **或** `drop ≥ 0.235` | 否决，标为「疑似倒地（门控否决）」 |

**三路特征来源**

- **A 路（姿态）**：MediaPipe Pose 33 关键点 → 骨架包围盒宽高比、髋部归一化高度、躯干倾角。小目标场景先放大 2 倍再推理。
- **B 路（前景）**：MOG2 背景建模（`history=500` 防吸收静止人体、`varThreshold=20`）→ 前景包围盒宽高比、面积占比、质心下沉量。前景丢失时沿用旧框最多 15 帧。
- **B2 兜底**：仅当 A、B 两路都没有检出时启用（`asp>1.18` 持续 0.5s + 面积偏离 >40% + 质心下沉 >0.04），用来救低帧率漏检。
- **C 路（能量）**：帧差运动能量，只做「确认」不做「定罪」——它不区分变化来自人、影子还是光照。

完整参数表见 `fall_detect.py` 顶部的 `CFG`，每一项都带注释。

---

## 帧差运动能量（重点研究方向）

> 这是目前最有潜力的一条线：**它不依赖姿态模型，也不需要背景建模，只比两帧灰度的差**，
> 却能在形态越界前约 0.4s 就察觉到异常，并且能区分形态上完全相同的「跌倒」与「主动躺下」。

### 定义

```python
g = GaussianBlur(resize(gray, (320, 240)), (5, 5))
E = mean(|g[i] - g[i-1]|)          # 逐像素差取绝对值后求平均
```

单位是「灰度级 / 帧」。画面固定压到 320×240，所以**跨分辨率可比**——换 720p 还是 1080p，能量量级不变（宽高比判据做不到这一点）。

### 实测量级

| 数值区间 | 画面在发生什么 | 本仓库实测 |
|---|---|---|
| 0.00–0.10 | 完全静止：冻帧、黑屏、全遮挡 | 第 0 帧（无前一帧） |
| 0.15–0.35 | 静止场景，仅传感器噪声 | 1.mp4 前 0.8s（0.20–0.30） |
| 0.35–0.70 | 小动作：缓慢移动、肢体局部摆动 | 1.mp4 人入画后 0.41–0.57 |
| 0.70–1.40 | 正常步行、摆臂、转身 | 2.mp4 大半时间（0.85–1.33） |
| 1.40–2.50 | 快速下坠、剧烈挣扎、近景大幅动作 | 2.mp4 峰值 **1.91 @ 0.64s** |

### 门控特征

在事件时刻 `t` 处提取：

| 特征 | 定义 | 物理含义 |
|---|---|---|
| `base` | `t-3.0s ~ t-1.0s` 能量中位数 | 场景基线（走动、噪声） |
| `peak` | `t-1.0s ~ t+0.3s` 能量最大值 | 动作剧烈程度 |
| `ratio` | `peak / base` | **峰值比**，跨场景最稳的量 |
| `width` | 能量高于 `(base+peak)/2` 的时长 | 尖峰宽度 |
| `settle` | `t+0.8s ~ t+2.0s` 中位数 / `peak` | 落地后是否静止 |
| `drop` | `t-1.0s ~ t+0.3s` 内 B 路质心 y 极差 | 身体下沉幅度 |

### 为什么需要它

形态判据只能回答「人躺下了」，但「躺下」有两种：

| 情形 | 形态 | 是否算跌倒 |
|---|---|---|
| 跌倒 | 横躺 | 是 |
| 主动躺下（上床、躺沙发、坐地躺平） | 横躺 | 否 |

在 URFD 上实测：40 段日常活动里有 16 段官方标注含「躺地」帧，其中 15 段被形态判据判成跌倒——这是误报的主要来源。

### 阈值怎么定的

在 URFD（30 段跌倒 / 16 段主动躺下 / 15 段 B 路误报）上实测：

| 特征 | 跌倒 | 主动躺下 | B 路误报 | 单阈值区分「跌倒 vs 主动躺下」 |
|---|---|---|---|---|
| `ratio` | 5.99 | 1.26 | 2.35 | **97.8%**（≥ 2.48） |
| `drop` | 0.42 | 0.12 | 0.17 | 91.3%（≥ 0.235） |
| `settle` | 0.00 | 0.48 | 0.40 | 93.5%（< 0.171） |

最终规则取 **`ratio ≥ 2.48 OR drop ≥ 0.235`**。

**为什么不是 3.0**：`ratio ≥ 3.0` 在 URFD 上误报更少（15/40 vs 16/40），但会**误杀课内视频 1.mp4**（实测 ratio = 2.78）。2.48 正是「跌倒 vs 主动躺下」的最优单阈值，1.mp4 的 2.78 落在其上方。

> **阈值必须同时通过「数据集指标」与「既有正确结果」两道检验**，这是本项目的核心约束。
> 改阈值要同步三处：`fall_detect.CFG`、`docs/energy_gate.md`、`tests/test_regression.py`。

### 效果（URFD 全量，70 段）

| 配置 | 跌倒检出 | ADL 误报序列 | 误报事件 |
|---|---|---|---|
| 无门控 | 29/30 = 96.7% | 30/40 = 75.0% | 53 |
| **ratio ≥ 2.48 OR drop ≥ 0.235** | **29/30 = 96.7%** | **16/40 = 40.0%** | 24 |

检出率不变，误报序列减少 47%。两段课内视频结论不变。

### 三个反直觉结论

1. **能量高 ≠ 跌倒**。2.mp4 走路时就有 1.3，比 1.mp4 真跌倒那一刻（0.39）高 3 倍。
2. **能量低 ≠ 安全**。落地瞬间速度已衰减，能量反而塌下去；拿绝对能量当判据会漏掉 1.mp4。
3. **它能提前 0.44s 报警**。2.mp4 能量峰值在 0.64s，宽高比越界在 1.08s——能量是「先兆」，形态是「结论」。

### 其他用途

| 用途 | 代码位置 | 说明 |
|---|---|---|
| 倒地标签迟滞解锁 | `demo_export.py` | 必须 `asp<1.05` **且** `E>0.5` 连续 6 帧才允许退出「倒地」，防止躺着不动时骨架抖动导致标签乱跳 |
| 运动热力图 | `make_sidebyside.py` | 仅 `diff>16` 的像素着色（低于当噪声丢弃），×3 增益套 HOT 色表，42% 叠加 |
| 特征曲线第 4 栏 | `fall_detect.py` | 能量曲线 + 门控否决事件灰线标注 |
| 界面实时数值 | `demo.html` | 归一化到 1.2 的细条，表示画面活跃度 |

### Roadmap

- [x] 双路 A/B 特征 + 融合去重
- [x] B2 低帧率兜底
- [x] **C 路：能量门控落地**（`ratio ≥ 2.48 OR drop ≥ 0.235`，误报序列 −47%）
- [x] 回归测试锁定（16 项）+ 门控设计文档 + 跨机位标定流程
- [ ] **预警通道**——能量 3 帧内突增 50% 且 >1.0 时先亮黄灯「疑似下坠」，形态确认后转红，呈现「先怀疑、后确认」的两段式反应
- [ ] 阈值自动标定——用视频前 1s 的直立形态反推场景基准，代替写死的 1.10/1.25

---

## 规则系统模块消融（URFD 70 段）

> 复现：`python tools/rule_ablation.py`（复用缓存的逐帧几何量 + 生产代码的判定函数，秒级出表）
> 完整 13 组配置与解读见 [`docs/rule_ablation.md`](docs/rule_ablation.md)。

| # | 配置 | 跌倒检出 | ADL 误报序列 | 误报事件 |
|---|---|---|---|---|
| ① | A 路单跑（仅姿态几何） | 17/30 (56.7%) | 10/40 | 11 |
| ② | B 路单跑（仅前景框） | 29/30 (96.7%) | 28/40 | 48 |
| ④ | A+B 双路融合 | 29/30 (96.7%) | 30/40 | 53 |
| ⑥ | 全链 · 门控 ratio OR drop（现行） | **29/30** | **16/40** | **24** |
| ⑦ | 门控仅 ratio ≥ 2.48 | 26/30 | 14/40 | 19 |
| ⑨ | 门控 ratio AND drop | 25/30 | 8/40 | 11 |
| ⑬ | 去掉两类前置证据 | 11/30 | 8/40 | 8 |

**三个反直觉结论**（都在上表里，不是推测）：

1. **门控是唯一真正压住误报的模块**：−46.7% 的误报序列、−54.7% 的误报事件，召回一个没丢；
2. **双路融合本身不降误报**（④ 的 30/40 比 ② 的 28/40 还高）——它买的是召回稳定性与
   「两段课内视频各由不同路线命中」的兜底，不是精度；
3. **A 路单跑召回只有 56.7%**：320×240 远景下姿态不可靠，「姿态路线更强」是错觉；
   A 路的价值在近景（`2.mp4` 由它命中）。

`OR` 而不是 `AND` 也是取舍：AND 能把误报压到 11 次，但召回掉到 25/30。取 OR 意味着
**宁可误报、不可漏报**，与阈值 2.48 的决策逻辑一致（详见 `docs/energy_gate.md`）。

---

## 机器学习验证（URFD）

门控规则是手写阈值。为了验证它能否被学习模型替代，项目在 URFD 上构建了两张特征表并训练分类器。
这部分代码与数据不在本仓库内，属于研究侧产物；此处只列结论。

### 特征工程

逐帧宽表按「一视频一表、每帧一行、每列一个特征」组织：**11936 行 × 182 列**。

- 17 个 COCO 关键点（鼻尖、双眼、双耳、双肩、双肘、双腕、双髋、双膝、双踝）的 x / y / visibility（51 列）+ 21 个几何量（躯干长、四肢长、肩宽、髋宽、头部与脚踝高度等）
- 补充关节角、身体比例、位置与离地距离、归一化速度、0.5s / 1.0s 滚动统计
- 前缀约定：`meta_*` 元信息（不入模）、`label_*` 标签、`feat_*` 可入模特征
- **滚动窗口全部因果**（只看过去，不偷看未来）；缺失留空不插值（缺失本身也是信息）
- 交叉验证折号按序列划分，防止同段视频跨训练/测试集泄漏

### 帧级分类器（任务 = 「是否躺地」）

> 口径提醒：官方标注里 16 段 ADL 也含躺地帧，判为躺地是**正确行为**。帧级任务不是跌倒检测。

169 列可入模特征，11544 有标签帧（正样本 20.6%），按序列分组 5 折，阈值固定 0.5。

| 模型 | 精确率 | 召回率 | F1 | AUC |
|---|---|---|---|---|
| 随机森林 | 0.940 | 0.918 | **0.9286** | 0.9808 |
| 梯度提升树 | 0.925 | 0.912 | 0.9187 | **0.9861** |
| 逻辑回归 | 0.900 | 0.880 | 0.8903 | 0.9833 |
| 规则基线（宽高比 ≥ 1.25） | 0.919 | 0.348 | 0.5049 | 0.7388 |

F1 相对规则基线提升 **+0.424**。特征重要性前 8 名里 6 个是滚动统计量——**时序上下文 > 单帧坐标**。

### 事件级分类器（区分「跌倒 / 主动躺下 / B 路误报」）

88 事件 / 59 序列，正样本 35。特征 41 列 = 原有 16 + 新增 25（能量形状 11 / 形态动力学 10 / 局部可靠性 4）。

| 模型 | 精确率 | 召回率 | F1 | AUC | 误报 | 漏检 |
|---|---|---|---|---|---|---|
| 逻辑回归 | 0.941 | 0.914 | **0.9275** | 0.9714 | 2 | 3 |
| 随机森林 | 0.968 | 0.857 | 0.9091 | **0.9768** | 1 | 5 |
| 梯度提升树 | 0.909 | 0.857 | 0.8824 | 0.9752 | 3 | 5 |
| 决策树（深度 3） | 0.758 | 0.714 | 0.7353 | 0.8321 | 8 | 10 |
| 门控规则（阈值折内重选，**公平**） | 0.639 | 0.657 | 0.6479 | 0.7563 | 13 | 12 |
| 现行门控（固定 2.48/0.235，**乐观偏差**） | 0.571 | 0.914 | 0.7033 | 0.7563 | 24 | 3 |

**规则对比必须分两种口径**：折内重选阈值是公平对比；固定生产阈值是全量调参结果，F1 虚高约 0.055。
规则阈值本身不稳定——5 折选出的 ratio 从 1.40 到 2.80、drop 从 0.200 到 0.325，且全选 `and`（生产用 `or`）。

三分类（随机森林）宏 F1 0.9005，**主动躺下被误判为跌倒 0 次**（19/22 判对，3 个判成 B 路误报）。
这是能量路线最核心的结论。

**新发现**：新增特征「落地后静止时长」单特征判别力 **0.9578**，超过原最强特征「能量峰值比」0.9504。

| 特征 | 跌倒 | 主动躺下 |
|---|---|---|
| 能量基线 | 0.425（事前较安静） | 0.671（事前在走动） |
| 能量上升 / 回落时长 | 0.733 s / 0.333 s（有清晰尖峰） | 0 / 0（无尖峰） |
| 落地后静止时长 | 0.467 s（仍有残余动作） | 2.000 s（彻底静止） |

---

## 深度学习（TCN / ST-GCN）

在既有骨架数据上补了两个时序模型，与规则系统、树模型同口径对比。**不替换规则引擎**，可单独开关。

- **输入**：`cache/kp` 的 33 关键点（x/y/可见度）+ 因果一阶速度（vx/vy）+ 髋中心相对坐标（nx/ny）
  （rich 模式 7 通道；`full` 模式另有二阶 ax/ay 与 speed，共 10 通道，**当前权重未使用**）
- **窗口**：按秒切（推荐 1.0 s，主对比另含 2.0 s / 3.0 s，步长 0.25 s），**先按视频序列分折，再切窗**
- **因果性**：时间卷积只在左侧填充、取末帧输出、逐时刻 LayerNorm（不用 GroupNorm，它会在时间维统计）

> **表一：数据集 = URFD 全量 70 段（30 跌倒 + 40 日常活动）；口径 = `outer`（历史，见下方说明）。**
> 1.0 s 窗为 988 个窗口；2.0 s 窗为 786 个（跌倒片段太短，部分段切不出窗口）；两者不可直接比较。

| 方案 | 事件级 F1 | 跌倒召回 | 误报事件 | 主动躺下→跌倒 | 单窗推理 |
|---|---|---|---|---|---|
| **MLP 1.0 s** | 0.879 | **0.967**（29/30） | 7 | 5.8% | 0.37 ms || MLP 2.0 s | **0.881** | 0.867（26/30） | **3** | 3.1% | 0.37 ms |
| TCN 2.0 s | 0.825 | 0.867（26/30） | 7 | 6.7% | 1.78 ms |
| ST-GCN 2.0 s | 0.696 | 0.800（24/30） | 15 | 19.0% | 8.80 ms |
| 规则系统（现行） | 0.703 | 0.967（29/30） | 24 | **0 次** | — |

> 上表为 **`outer` 口径**（外层测试折参与早停选轮）。用 `--cv nested` 在 988 窗口重跑 1.0 s 窗后，按统一事件级口径（分母固定为全部 30 段跌倒序列，误报拆为「ADL 误报 / `fall_extra`」两列）重算：
> **MLP Macro-F1 0.8888（CI 0.843~0.924）、TCN 0.8732（CI 0.819~0.917）**，事件级仍各检出 29/30；
> 同口径对比规则系统（ADL 误报 **21** + `fall_extra` **3** = 总计 **24**）：
> MLP 为 ADL 误报 **10** + `fall_extra` **1** = 总计 **11**；TCN 为 ADL 误报 **11** + `fall_extra` **0** = 总计 **11**。
> 明细见 `docs/dl_results.md` 第八节。

**推荐配置是 MLP + 1.0 s 窗口**：召回与规则系统固定阈值参照相同（29/30），同口径下 ADL 误报由 21 次降至 10 次、`fall_extra` 由 3 次降至 1 次（总误报 24 → 11 次），
报警延迟 0.37~0.43 s。2.0 s 只在「宁少报不多报」时使用；3.0 s 不可用——
URFD 多数跌倒片段不足 3 s，30 段里只有 17 段能切出窗口，事件级召回会崩到 0.400。

**结论（必须如实说）**：同等召回下，同口径总误报事件由 24 次（21 ADL + 3 `fall_extra`）降至 11 次（MLP：10 ADL + 1 `fall_extra`；TCN：11 ADL + 0 `fall_extra`），这是深度模型的真实收益；
但**时序结构没带来增益**（nested 下 MLP 0.8888 略高于 TCN 0.8732，置信区间大幅重叠，
等价于「没有证据表明有增益」），
ST-GCN 显著更差（指标确认；至于「骨架图对躺下 vs 跌倒后躺着的空间模式不敏感」这一解释，
属分析假设，未单独消融验证）。
「主动躺下不误判」这一项，规则系统仍是 0 次，深度模型是 3.1%~19%——**没有超过规则系统**。

```bash
P=python    # 换成你装了依赖的解释器（需 mediapipe / torch）
$P -m dl.train --model mlp --win 2.0 --stride 0.25 --epochs 80 --tag full2s
$P -m dl.compare --tag full2s     # 汇总对比表
$P -m dl.predict --run acceptance/models_nested/tcn --video videos/2.mp4
$P tests/test_dl.py               # 37 项（合成序列 / URFD / 模型结构三层）
```

细节见 [`docs/dl_guide.md`](docs/dl_guide.md) 与 [`docs/dl_results.md`](docs/dl_results.md)。
两阶段混合融合（规则 + B 路姿态否决 + MLP/TCN 语义复核）的机制与 URFD 实跑验证见 [`docs/hybrid_fusion.md`](docs/hybrid_fusion.md)，复现命令 `$P tools/verify_hybrid.py`。

### 网页里的深度推理（真实前向，但属离线分析）

演示台的 MLP/TCN 模式走这条链路，每次都是真实前向（**整段视频离线分析**，
不是摄像头实时流式检测）：

```
视频上传 → 整段抽关键点 → 逐窗口概率推理 → 视频级跌倒事件 → 页面展示
```

```
视频 → MediaPipe Pose(conf 0.3 + 小目标放大) → 235 维因果特征 → 按秒建窗
     → 五折权重各自归一化后前向 → 概率平均 → 三分类概率 → 按秒合并事件
```

| 环节 | 实现 | 与训练一致性的保证 |
|---|---|---|
| 姿态提取 | `dl/data/pose_extract.py` | 与训练同参（complexity=1, conf 0.3, `pose_scale_for` 放大） |
| 特征 | `dl/data/features.py` | 同一函数，rich 模式 235 维 |
| 归一化 | 每折自己的 `fold*_norm.npz` | mu/sd 来自该折训练数据，推理时原样加载 |
| 建窗 | `dl/infer.window_index` | 按秒换算帧，25/30fps 时间跨度一致 |
| 事件 | `dl/infer.merge_events` | 间隔按秒（0.5 s），不按固定帧数 |
| 性能 | 整段只算一次特征，窗口整批前向 | 不重复计算（单窗 0.3~6 ms，纯 CPU） |

实测（`videos/2.mp4`，25 fps，人工目视跌倒起点 ≈0.85 s）：

| 模式 | 首次报警 | 相对起点延迟 | 峰值概率 | 事件数 |
|---|---|---|---|---|
| 规则系统 | 1.08 s | +0.23 s | — | 1 |
| MLP（nested 权重） | 1.20 s | +0.35 s | 0.731 | 1 |
| TCN（nested 权重） | 1.20 s | +0.35 s | 0.838 | 1 |

> 旧 outer 权重在 TCN 上给到 0.96 s（+0.11 s），但那是测试折参与早停选出来的模型；
> 换成 nested 口径后略保守，这是**如实的结果**，未做任何阈值调优来美化。

---

## 验收交付（10 段视频 · 逐帧指标 · 模型训练）

面向课程验收的一整套可运行产物：10 段视频的逐帧指标、Excel 数据表、MLP/TCN 训练结果、
以及现场演示入口。**全部数字来自真实运行**，脚本可重跑。

### 交付物清单

| 文件 | 内容 |
|---|---|
| `acceptance/acceptance_delivery.xlsx` | **8 个工作表**：说明 / 视频信息 / 逐帧特征（1841 行） / 指标定义（含「是否入模」与「模型输入去向」） / 模型训练结果 / 逐窗预测 / 规则系统对照 / 曲线示例 |
| `acceptance/frames_acceptance.csv` | 逐帧特征原始表，1841 行 × 26 列（带视频编号、帧号、时间戳、真实标签） |
| `acceptance/videos_summary.csv` | 每段视频的类别、帧数、时长、姿态率、各标签帧数 |
| `acceptance/manifest.json` | 视频清单 + 指标定义（机器可读），演示台读它 |
| `acceptance/experiments_archive.json` | 全部真实实验指标（含 nested / outer 两种口径、全量与子集），模型实验页读它 |
| `acceptance/models_nested/{mlp,tcn}/` | **nested 口径**的 5 折权重与归一化参数（演示台优先使用） |
| `acceptance/models/{mlp,tcn}/` | **outer 口径**的历史权重，保留供追溯（指标偏乐观） |
| `feature_schema.json` | 三层特征映射：原始骨架（T,33,3）/ 模型输入 235 维 / Excel 26 列 |
| `docs/acceptance_report.md` | 模型评价报告：数据标签来源、训练设置、结果、失败案例、局限 |
| `docs/audit_v2.md` | 工程审计：模块状态表、维度对齐、早停泄漏证据与修复、修改清单 |

### 模型权重下载

`.pt` 与 `.npz` 属二进制产物，不纳入版本库（`.gitignore` 已排除），
从 Release 取回后放进 `acceptance/`。**规则系统不需要权重**，不下载也能跑。

| 项 | 值 |
|---|---|
| 下载页 | https://github.com/lilwhich/fall-detection/releases/tag/models-v1 |
| **优先下载** | `fall-detection-models-nested-v1.zip` → 解压到 `acceptance/models_nested/` |
| 历史版本（可选） | `fall-detection-models-v1.zip` → 解压到 `acceptance/models/`，**只用于复现旧结果**，指标偏乐观 |
| 校验文件 | `SHA256SUMS.txt`（与两个 zip 同页） |
| nested 包 SHA-256 | `f6efc918fce7f928509a27760be05fd9bc73a35ba206229a6cc4ae845f613deb` |

> 该 SHA-256 取自 Release 发布记录（权重不入库，仓库内没有可比对的副本）。
> 下载后请按下面的命令自行校验，**不一致就不要用来跑推理**。

**校验（Windows）**：

```powershell
Get-FileHash .\fall-detection-models-nested-v1.zip -Algorithm SHA256 | Format-List
# 应输出上面的 f6efc918...；也可用 certutil -hashfile <文件> SHA256
```

**校验（macOS / Linux）**：

```bash
sha256sum fall-detection-models-nested-v1.zip      # macOS 用 shasum -a 256
```

**解压（Windows PowerShell）**：

```powershell
Expand-Archive .\fall-detection-models-nested-v1.zip -DestinationPath .
# 解压后确认：acceptance\models_nested\mlp\fold0.pt ... fold4_norm.npz
```

**解压（macOS / Linux）**：

```bash
unzip fall-detection-models-nested-v1.zip -d .
```

**解压后必须自检**（这一步会告诉你目录放对没有，不用靠猜）：

```bash
python -m dl.registry
```

预期每个可用模型一行 `OK  MLP state=ok 折=5 权重集=nested…`。
每个模型目录应含 10 个权重文件（`fold0..4.pt` + `fold0..4_norm.npz`），
外加 `metrics.json` / `folds.jsonl` / `SOURCE.txt` 等元数据。

**放错目录时的排查**：

| 现象 | 原因 | 处理 |
|---|---|---|
| `python -m dl.registry` 显示 `missing` | 解压出来的是 `models_nested\`，不是 `acceptance\models_nested\` | 把 `models_nested` 整个移到 `acceptance\` 下 |
| 页面 MLP/TCN 按钮置灰，提示「维度不符」 | 权重与当前特征层版本不匹配（`metrics.json` 里 `in_dim` ≠ 235） | 换用 Release 里的包，或按第 2 节 B 重训 |
| 页面提示「缺少第 2 折的权重」 | zip 解压不完整 | 重新解压；注意别把 `fold2.pt` 解到别的目录 |
| 上传视频报「视频校验失败」 | 缺少 ffmpeg / ffprobe，或不在 PATH | 装 FFmpeg 后重启服务；`/api/system` 的「FFmpeg / ffprobe」一项会显示状态 |

替代方案（不下载）：用
`python -m dl.train --cv nested --seqs acceptance/seqs_accept10.txt` 重训，
纯 CPU 约 1 分钟，但需先准备 URFD 数据。

### 10 段视频与标签来源

5 折 ×（1 跌倒 + 1 日常活动）= `fall-20/06/02/03/09` 与 `adl-35/31/32/33/34`（均 cam0）。
**逐帧标签全部来自 URFD 官方 CSV**（-1 跌倒前 / 0 倒地过程 / 1 倒地后），
无标注帧显式记 -2，未用任何模型预测代替真实标签。
选段规则写在 `dl/acceptance.py` 的 `ACCEPT` 常量里：姿态检出率 ≥97%、ADL 均含主动躺下帧。

### 训练与划分（nested 口径）

- **外层**按原始视频分组 5 折，每折 2 段，同一视频的帧绝不跨训练/测试集
- **内层**从外层训练折里轮转出一折当验证，用它选轮次与早停
- 用选定轮数在**完整外层训练折**重训，最后只在测试折评估一次
- 归一化 mu/sd、类别权重全部只由训练数据估计；报警判据固定 `argmax == fall`

> **数据集 = 验收子集 10 段（152 个 1.0 s 窗口）；口径 = `nested`。**
> 左边四列是**窗口级**指标（每 1 s 一个窗口判一次），"事件级"列才是**视频级**跌倒事件，两者不可混谈。

| 模型 | 窗口级 Macro-F1 | 95% CI | 跌倒召回 | 主动躺下→跌倒 | 事件级（5 段跌倒） | 参数 | 单窗推理 |
|---|---|---|---|---|---|---|---|
| MLP | 0.8806 | 0.750~0.983 | 0.978 | **0.0%** | 5/5 检出，0 误报，延迟 0.63 s | 60,675 | **0.27 ms** |
| TCN | **0.9144** | 0.815~0.987 | 0.913 | **0.0%** | 5/5 检出，0 误报，延迟 **0.20 s** | 115,267 | 1.61 ms |
| 规则系统（对照） | — | — | 5/5 | — | 5/5 检出，**6 个误报事件**（3 段 ADL） | — | — |

**与旧版数字的差异（必须说明）**：旧版用 outer 口径（外层测试折参与早停选轮），
给出 MLP 0.9672 / TCN 0.9737。改为 nested 后为 0.8806 / 0.9144，差 6~9 个百分点。
但这**不代表全量模型的偏差也有这么大**：同一 MLP、同一 1.0 s 窗，全量 70 段
outer 0.9109 → nested **0.8888**，只降 0.022（TCN nested 0.8732）。
原因是子集每折只有 8 段训练视频、152 个窗口，内层选轮噪声极大，早停几乎等于在测试折上挑轮次；
全量每折 56 段 / 988 窗口，泄漏的收益被摊薄。**小样本会放大早停偏差**，这一点写进了报告。
两套数字都保留在 `acceptance/experiments_archive.json` 与「模型实验」页，带 `cv` 字段标注来源。

> **口径提醒**：这 10 段每折仅 2 段视频，152 个窗口的 95% CI 宽约 ±0.12（大于两模型差值 0.03），
> 因此「TCN 更好」在统计上不成立，只能说没有证据表明二者有显著差异；也**不能把 0.88 当作
> 模型在全量上的水平**（全量 nested 为 MLP 0.8888 / TCN 0.8732，988 窗口，CI 约 ±0.04）。

### 现场演示流程

```bash
start_demo.bat          # Windows 双击；macOS/Linux: ./start_demo.sh
# 浏览器打开 http://127.0.0.1:8765/demo.html
```

六个页面按顺序讲：

1. **系统总览** — 系统状态、累计处理视频、规则系统检出事件、当前模型、平均处理帧率、单窗耗时；
   下方是最近处理的视频（带封面）、最近检测记录、最近跌倒事件（点击直接跳到该时刻）、
   模型性能摘要与运行环境（Python / 依赖 / 路径）
2. **视频检测** — 左侧监控画面 + 动作时间轴（点击跳转、事件标记）+ 骨骼特征视图；
   右侧「检测算法」切 Rule / MLP / TCN，切到深度模型后显示 Normal / Fall / Intentional Lying
   三分类概率、窗口数、阈值、姿态检出率与单窗耗时，实时状态大字变成**该窗口的模型预测类别**；
   再往下是四条逐帧曲线（宽高比 / 髋高 / 躯干角 / 运动能量，带游标与悬停读数）、
   三分类概率曲线（含报警区间）、可点击定位的事件日志
3. **数据集管理** — 10 段验收视频（可按序列名搜索、按类别筛选）+ 1841 行逐帧指标分页表
   （50 行/页、表头固定、横向滚动）+ Excel / 逐帧 CSV / 汇总 CSV 下载
4. **模型中心** — MLP / TCN / ST-GCN 的结构、输入维度、参数量、权重状态、单窗耗时；
   **ST-GCN 明确标注「实验性 · 未部署」**，并写出它差在哪里
5. **实验分析** — Macro-F1 条形对比（含 95% CI）、混淆矩阵、事件级指标、11 条实验档案，
   **nested 与 outer 两种口径分开标注**，可切换「验收子集 / URFD 全量」
6. **系统设置** — Python / 平台 / 线程、7 个依赖版本、10 项依赖自检（含 FFmpeg）、8 条路径存在性、
   规则参数（只读，取值实时读 `fall_detect.CFG`）

演示时可直接用 URL 跳到指定页与模式：`#detect,tcn,2`（检测页 + TCN + 第 2 段视频）、
`#experiments`、`#dataset`。

界面截图见 `docs/screenshots/`（9 张，均取自实际启动的服务）。

分辨率实测（用 CDP 设视口后逐页量 `scrollWidth - clientWidth`，不是凭肉眼判断）：

| 视口 | 六页横向溢出 | 侧边栏 | 检测页视频高度 |
|---|---|---|---|
| 1920×1080 | 0 | 常驻（sticky） | 540 px |
| 1440×900 | 0 | 常驻 | 450 px |
| 1366×768 | 0 | 常驻 | 384 px |
| 1280×720 | 0 | 常驻 | 360 px |
| 900×780 | 0 | 收为抽屉（汉堡键出现） | 390 px（单列） |

> 唯一"越界"的是数据集页宽表内部单元格，它在 `.fx-table-wrap` 的横向滚动容器里，属预期行为。

### 复现命令

```bash
P=python    # 需已安装 requirements.txt + requirements-dl.txt + requirements-acceptance.txt
$P -m dl.acceptance                                          # 逐帧指标 → acceptance/
$P -m dl.train --cv nested --model mlp --win 1.0 --stride 0.25 --epochs 80 --patience 12 \
   --seqs acceptance/seqs_accept10.txt --tag accept10nested
$P -m dl.train --cv nested --model tcn --win 1.0 --stride 0.25 --epochs 80 --patience 12 \
   --seqs acceptance/seqs_accept10.txt --tag accept10nested
$P -m dl.build_acceptance_xlsx                               # 生成 Excel
$P -m dl.build_feature_schema                                # 生成 feature_schema.json
$P -m dl.build_experiments_archive                           # 汇总实验指标
$P tools/rule_ablation.py                                     # 规则系统 13 组消融（需 FALL_URFD）
$P tools/rule_nested.py                                       # 阈值嵌套验证（约 8 秒）
$P tools/error_analysis.py                                    # 逐事件错误分析
$P tests/run_all.py --strict                                  # 全量 356 项，一条命令
```

真实浏览器回归（需要本机有 Edge 或 Chrome，会自己起临时服务与无头浏览器）：

```bash
$P tests/run_all.py --strict          # 会自动串起这一层，不用手动开浏览器
# 也可以单独跑（自己已有服务在 8765 时）：
node tests/cdp_interactions.js        # 69 项：交互 + 推理闭环 + 异常降级
```

四组覆盖：

| 组 | 内容 |
|---|---|
| 页面交互 | 逐帧表首屏 50 行与翻页、按视频/类别筛选、播放按钮、上一/下一事件跳转、时间轴点击跳转 |
| 推理闭环 | 选 2.mp4 → 切 MLP / TCN → 点「立即推理」→ 校验 `/api/infer` 请求、任务完成、三分类概率和为 1、概率曲线有真实折点、事件数与后端任务一致 |
| 结果一致性 | 切回规则系统后概率区清空、大字状态与报警徽标不残留旧模型结论 |
| 异常与边界 | 连点三次只提交一次、推理中忙碌态、快速切换、0.4 s 片段（真实上传）提示无法推理、权重缺失时按钮禁用并回落规则系统 |

> 只有「权重缺失」这一条用 Fetch 域模拟 `/api/models` 的返回（用来验证 UI 降级），
> 用例名里写明「模拟」，不涉及任何推理数值。其余全部用真实权重与真实视频。
> 脚本支持 `FD_BASE` / `FD_CDP` / `FD_REPORT` 环境变量，交付包内可复跑。

> `--cv outer` 仍保留，用于复现历史结果；新实验一律用 `--cv nested`（默认值）。
> 不加 `--cv` 时目录名里会带 `nested`，与历史 `outer` 结果天然分开，不会互相覆盖。

---

## 通用性验证

| 测试 | 输入 | 结果 |
|---|---|---|
| 换分辨率 / 长宽比 | 2.mp4 重编码为 1280×720 · 24fps · 16:9 带黑边 | 1 次跌倒 @1.21s，与原片 1.08s 相差 0.13s |
| 多次跌倒 | 三段跌倒拼接视频 | 1.08 / 4.24 / 7.32 全部命中，无漏无重 |
| 负样本 | 只站着、开场即躺、静态墙面、纯噪声 | **0 误报** |
| 低帧率 | 1.mp4 降采样至 15fps | A/B 均漏（asp 仅到 1.24），由 **B2 兜底**补报 2.07s |
| 时刻稳定性 | 上述所有变体 | 抖动 +0.05 ~ +0.13s（帧网格量化导致，`t = 帧号 / fps`） |
| 公开数据集 | URFD 70 段全量 | 检出 29/30 = 96.7%，ADL 误报 16/40 = 40.0% |
| 界面分辨率 | 1920×1080 / 1440×900 / 1366×768 / 1280×720 / 900 窄窗 | 均无横向溢出；≤1023px 侧边栏收为抽屉，检测页转单列 |
| 前端契约 | 86 个 DOM id 引用 / 14 条接口路由 / 66 项断言 | 全部通过（`tests/test_frontend.py`） |
| 浏览器交互 | 分页 / 筛选 / 播放 / 事件跳转 / 时间轴 / 模式切换 / **MLP·TCN 真实推理闭环** / 异常降级 | **69 项全部通过**（`tests/cdp_interactions.js`，CDP 驱动无头 Edge） |
| 全量验收 | 七个脚本 + 浏览器交互，共 356 项断言 | `python tests/run_all.py --strict` → **PASS / 0 FAIL / 0 SKIP**（退出码 0） |

---

## 已知局限

- **跨机位迁移是真实风险**：能量阈值不是普适常量。URFD 是俯拍远景（`drop` 中位数 0.42），课内视频是近景（1.mp4 的 `drop` 仅 0.084）。**1.mp4 在 URFD 的特征空间里与误报样本高度相似**，当前阈值是「两个机位都能过」的折中。换新摄像头需按 `docs/energy_gate.md` 第 5 节重新标定。
- **深度模型的跨机位更脆弱**：`1.mp4` 的 MediaPipe 姿态检出率仅 **34%**（前 2 秒完全无姿态），
  235 维输入有大段空缺，模型输出不可信。演示台会显示「⚠ 姿态输入不足」——**这时的「未报警」
  应读作「输入不足，结论无效」，而不是「没有跌倒」**。
- **极端俯视机位**：摄像头接近垂直向下时，站立与躺倒的包围盒都接近正方形，宽高比失去区分度。
- **远距离小目标**：人体像素高度低于约 60px 时，MediaPipe 关键点大量丢失，A 路几乎失效，只能依赖 B 路。
- **多人场景**：当前 B 路对前景连通域取最大者，多人交叉时会跟丢目标，尚未做多目标跟踪。
- **长时间静止躺卧**：符合「不重复计数」的设计，但无法区分「昏迷未动」与「已经躺着的人」，这也是 ③ 关卡只做一次性回溯、不做持续监测的原因。
- **形态阈值为实验室场景标定**：绿垫、固定机位、单人。换真实场景建议先跑阈值自动标定（见 Roadmap）。
- **事件级分类器样本量小**：88 事件 / 59 序列，指标置信区间宽；逻辑回归 F1 0.928 与随机森林 0.909 的差距在此样本量下不具统计显著性。
- **演示台是离线分析，不是实时流**：先把整段视频的关键点抽完，再按因果窗口滑窗推理。
  因果性保证的是「第 t 个窗口不看 t 之后的帧」，不等于摄像头实时流式处理。

---

## 文档

- [`docs/report.docx`](docs/report.docx) —— 实验报告：方法、参数、结果、互补性分析、URFD 验证、两个分类器、局限
- [`docs/audit_v2.md`](docs/audit_v2.md) —— **工程审计报告**：逐模块状态表、235 与 26 的维度关系、
  早停泄漏的证据与修复、修改清单与验证方式
- [`docs/acceptance_report.md`](docs/acceptance_report.md) —— 验收交付的模型评价报告：10 段视频的标签来源、训练设置、逐折结果、失败案例、局限
- [`docs/dl_results.md`](docs/dl_results.md) —— 全量 70 段的 TCN / ST-GCN / MLP 对比与窗口消融
- [`docs/dl_guide.md`](docs/dl_guide.md) —— 深度学习模块的命令速查
- [`docs/cross_camera.md`](docs/cross_camera.md) —— 跨机位零样本验证与域偏移分析
- [`docs/energy_gate.md`](docs/energy_gate.md) —— 能量门控设计说明、阈值由来、跨机位局限、换机位标定流程
- [`docs/report_material.md`](docs/report_material.md) —— 报告写作素材与数据底稿
- [`docs/architecture.svg`](docs/architecture.svg) —— 系统架构与数据流图（三路特征 → 判定链 → 门控 → 双路径）
- [`docs/rule_ablation.md`](docs/rule_ablation.md) —— **规则系统 13 组模块消融**（`python tools/rule_ablation.py` 秒级复现）
- [`docs/rule_nested_validation.md`](docs/rule_nested_validation.md) —— **阈值嵌套验证**：固定阈值 96.7% → 独立估计 83.3%~86.7%
- [`docs/error_analysis.md`](docs/error_analysis.md) —— 逐事件错误分析（24 个误报 / 1 个漏检，按原因分类，机器不确定的标「待人工复核」）
- [`docs/hard_negative_protocol.md`](docs/hard_negative_protocol.md) —— 困难负样本采集与标注规范（**尚未采集**，附清单校验工具）
- [`docs/interview_audit.md`](docs/interview_audit.md) —— **面试官视角审计报告**：P0~P3 问题清单、追问链、能力归属
- [`docs/interview_prep.md`](docs/interview_prep.md) —— 简历项目经历（标准 / 精简）与 39 道技术追问
- [`feature_schema.json`](feature_schema.json) —— 三层特征映射（机器可读，评审可直接核对）

</details>

## 参考

- [MediaPipe Pose](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker) —— 33 关键点检测
- [OpenCV MOG2](https://docs.opencv.org/4.x/d7/d7a/video_1_1BackgroundSubtractorMOG2.html) —— 混合高斯背景建模
- [UR Fall Detection Dataset](https://fenix.ur.edu.pl/~mkepski/ds/uf.html) —— 30 段跌倒 + 40 段日常活动，CC BY-NC-SA 4.0

---

<sub>计算机视觉课程任务 · 单机 CPU 可复现 · 演示台与全部产物均在仓库内</sub>
