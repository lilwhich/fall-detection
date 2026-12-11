# 模型版本记录（验收交付）

本目录存放 10 段子集训练出的权重，与 `acceptance/` 下的逐帧特征、Excel 一一对应。
所有模型均为**冻结产物**，交付后不再训练。

## 训练配置（两者唯一差别是模型结构）

| 项 | 值 |
|---|---|
| 数据 | 10 段 URFD cam0（5 跌倒 / 5 日常活动），1841 帧，见 `../videos_summary.csv` |
| 输入 | 235 维逐帧特征（rich：33 点 × x/y/vis/vx/vy/nx/ny + 4 个全局量） |
| 窗口 | 1.0 s，步长 0.25 s，按秒换算帧数（30 fps → 30 帧窗、8 帧步长） |
| 折划分 | **按原始视频分组** 5 折，每折 2 段（1 跌倒 + 1 ADL），同视频帧不跨集 |
| 归一化 | 每折独立的 mu/sd，只在训练折上估计（`fold{k}_norm.npz`） |
| 类别权重 | 按训练折样本数反比 |
| 优化 | AdamW，lr 1e-3，wd 1e-4，bs 32，early stopping（patience 12），固定种子 100+k |
| 报警判据 | `argmax == fall`，阈值固定 0.5，**未在测试集上调过** |

## 权重清单

| 目录 | 模型 | 参数量 | 单窗推理 | Macro-F1 | 来源运行 |
|---|---|---|---|---|---|
| `mlp/` | MLP（窗口内 mean+std 池化 + 2 层全连接） | 60,675 | 0.27 ms | 0.9672 | 见 `mlp/SOURCE.txt` |
| `tcn/` | 因果 TCN（dilations 1/2/4/8，逐时刻 LayerNorm） | 115,267 | 1.61 ms | 0.9737 | 见 `tcn/SOURCE.txt` |

每个目录含 `fold0..4.pt`（权重）、`fold0..4_norm.npz`（该折归一化参数）、
`metrics.json`（完整指标）与 `oof.csv`（跨折拼接的逐窗预测）。

## 加载方式

```python
import torch, json, numpy as np
from dl.models import MLP, TCN

run = "acceptance/models/mlp"
cfg = json.load(open(f"{run}/metrics.json", encoding="utf-8"))["config"]
ck = torch.load(f"{run}/fold0.pt", map_location="cpu")
model = MLP(ck["in_dim"], 3, hidden=cfg["ch"] * 2, drop=0.3)
model.load_state_dict(ck["state"]); model.eval()
z = np.load(f"{run}/fold0_norm.npz")      # mu / sd
```

或直接用现成入口：

```bash
python -m dl.predict --run acceptance/models/mlp --video <你的视频.mp4> --win 1.0
```

## 口径警告

这 10 段是「姿态检出率≥97%」的可用性筛选子集，指标偏乐观，**不可与全量 70 段的
MLP F1 0.881 / TCN 0.825 直接比较**。全量结果见 `../../docs/dl_results.md`。
