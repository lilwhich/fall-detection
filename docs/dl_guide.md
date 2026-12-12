# 深度学习模块使用说明（TCN / ST-GCN）

> 代码位置：`1202\dl\`；数据源：`fall_datasets\urfd\cache\kp\`（33 关键点）+ 官方逐帧标注。
> 本模块**不改动**规则引擎 `fall_detect.py`，两者可并行运行、可单独开关。

## 一、环境

| 项 | 要求 |
|---|---|
| 解释器 | `C:\Users\l\Desktop\mediapipe\.venv\Scripts\python.exe`（Python 3.12） |
| 关键依赖 | torch **2.15.0+cpu**、numpy 1.26.4、scikit-learn 1.9.1、mediapipe 0.10.21 |
| 硬件 | 纯 CPU 即可（实测 24 逻辑核，单窗推理 0.4~4 ms） |

> PATH 里的 `python` 没装 mediapipe / torch，必须写全路径调用。

## 二、数据管线

```
cache/kp/*.json（33 点 + 可见度 + 逐帧 ok）
        │  pose_source.load_sequence()      读标签（官方 CSV，-1/0/1，缺失记 -2）
        ▼
features.node_tensor()  (T, C, 33)          x/y/vis/vx/vy/nx/ny，全因果
features.flat_tensor()  (T, 33C+4)          给 TCN / MLP
        │  window.build_index()
        ▼
按秒建窗（默认 2.0s / 步长 0.25s），仅用 [t-W+1, t]，先按序列分折再切窗
```

三类标签的推导方式（见 `docs/p0_audit.md` 第三节）：

| 类别 | 规则 | 帧数 |
|---|---|---|
| normal | 标签 `-1` | 7452 |
| fall | `fall` 序列 且 标签 ∈ {0,1} | 1803 |
| intentional_lying | `adl` 序列 且 标签 `1` | 1470 |
| 不参与训练 | 无标注（392 帧）；`adl` 的 `0` 段（含起身，语义不纯） | — |

## 三、训练

```bash
P=python    # 换成装了依赖的解释器；URFD 路径用 FALL_URFD 环境变量指定
cd <项目根目录>

# TCN（时序卷积）
$P -m dl.train --model tcn  --win 2.0 --stride 0.25 --epochs 80 --tag full2s

# MLP（无时序对照，窗口内 mean+std 池化）
$P -m dl.train --model mlp  --win 2.0 --stride 0.25 --epochs 80 --tag full2s

# ST-GCN（骨架图卷积，时间维因果）
$P -m dl.train --model stgcn --win 2.0 --stride 0.25 --epochs 30 --patience 5 --tag full2s

# 冒烟（单折、3 轮）
$P -m dl.train --model tcn --folds 0 --epochs 3
```

产出目录 `fall_datasets\urfd\dl_out\<时间>_<模型>_win<w>_s<步长>_<模式><tag>\`：

| 文件 | 内容 |
|---|---|
| `metrics.json` | 全量指标：各类 P/R/F1、混淆矩阵、bootstrap 置信区间、事件级检出、参数、推理耗时 |
| `oof.csv` | 各窗口的 OOF 概率（可直接算置信区间/画 ROC） |
| `fold<k>.pt` / `fold<k>_norm.npz` | 模型权重 + 该折的归一化参数 |
| `history.json` / `folds.jsonl` | 训练曲线 / 逐折结果（中断也保得住已完成折） |

**防泄漏约定**：归一化统计量、类别权重、early-stop 判据全部只用训练折；
折按**原始视频序列**划分（沿用 `meta_fold`，70 段 × 5 折 = 14/折），窗口不跨序列。

## 四、对比与评估

```bash
$P -m dl.compare --tag full2s          # 汇总 dl_out 下所有已完成运行
$P -m dl.compare --win 2.0 --stride 0.25
```

输出统一表格（Markdown + `dl_out\compare.csv`），列含：
Macro-F1 及其 95% CI、准确率、跌倒 P/R/F1、主动躺下→跌倒比例、
序列级检出、ADL 误报次数、报警延迟、参数量、单窗推理耗时。

> **FA/h 的适用性**：URFD 的 40 段 ADL 合计只有约 5 分钟，外推到「次/小时」噪声极大。
> 报告里以「70 段中误报 N 次」为主口径，FA/h 仅作参考并标注时长基数。

## 五、在线推理

**网页端（推荐，真实权重、五折集成）**

```bash
python app.py 8765        # 打开 http://127.0.0.1:8765/demo.html#detect,tcn,2
```

「视频检测」页右侧可切 规则 / MLP / TCN。切换后若该视频还没跑过这个模型，
面板会给出「▶ 立即推理」按钮，点击后走 `POST /api/infer`，几秒内出结果。

**命令行**

```bash
# 统一注册表：自动挑 nested 权重、核验 235 维、五折集成
$P -c "from dl import registry; print(registry.REGISTRY.status())"

# 视频端到端（内部调 pose_extract，与训练同参数）
$P -m dl.predict --run acceptance/models_nested/tcn --video videos/2.mp4

# 从已抽好的关键点缓存（最快，用于验证模型行为）
$P -m dl.predict --run acceptance/models_nested/tcn --seq fall-01-cam0

# 整条管线跑一次，含深度推理（结果写进 output/demo/<name>.json 的 dl 字段）
$P pipeline.py --dl mlp,tcn videos/2.mp4
```

**Python API**

```python
from dl import infer
r = infer.infer_video("videos/2.mp4", model="tcn")
print(r["events"], r["pose_rate"], r["ms_per_window"])
# r 里还有 probs / std（折间分歧）/ times / pose_cov / warn_pose
```

关键点缓存默认写到 `output/_kpcache/`（不进数据集目录，避免被 `pose_source` 当成新序列）。
窗口每次只取 `[end-W+1, end]`，与训练口径一致；事件间隔按**秒**合并（0.5 s），
25 fps 与 30 fps 语义相同。

> 注意：这是「整段视频先抽完关键点再滑窗」，属离线分析，不是摄像头实时流式处理。

## 六、因果性保证

- 时间卷积只在**左侧填充**；模型取**最后一帧**输出，不做全局时间池化。
- 归一化用 `TimeLayerNorm` / `NodeTimeNorm`（逐时刻沿通道归一化），
  **不用** GroupNorm / BatchNorm——它们会在时间维统计，导致未来帧影响当前输出。
- 自动化测试：`tests/test_dl.py` 第 8 项，把序列从 60 帧延长到 100 帧（后半段换成随机值），
  校验前 60 帧的 logits 不变（实测差 < 1e-6）。

## 七、测试

```bash
$P tests/test_dl.py          # 35 项：合成序列 / URFD / 模型结构
$P tests/test_regression.py  # 原有回归测试，必须同时保持全绿
```
