# 模型版本记录（验收交付）

两套权重并存，**除「选轮方式」外训练配置完全相同**，均为冻结产物：

| 目录 | 口径 | 选轮方式 | Macro-F1（验收子集 10 段） |
|---|---|---|---|
| `models_nested/` | **nested（可信，演示台优先使用）** | 内层验证折选轮 → 完整训练折重训 → 测试折只评一次 | MLP **0.8806** / TCN **0.9144** |
| `models/` | outer（历史，指标偏乐观） | 外层测试折直接参与早停选轮 | MLP 0.9672 / TCN 0.9737 |

两套差 6~9 个百分点，正是「测试折参与早停」的偏差量级。详见
[`../../docs/audit_v2.md`](../../docs/audit_v2.md) 第三节与 `../experiments_archive.json`。

## 训练配置（两者唯一差别是选轮与模型结构）

| 项 | 值 |
|---|---|
| 数据 | 10 段 URFD cam0（5 跌倒 / 5 日常活动），1841 帧，见 `../videos_summary.csv` |
| 输入 | 235 维逐帧特征（rich：33 点 × x/y/vis/vx/vy/nx/ny + 4 个全局量） |
| 窗口 | 1.0 s，步长 0.25 s，按秒换算帧数（30 fps → 30 帧窗、8 帧步长） |
| 折划分 | **按原始视频分组** 5 折，每折 2 段（1 跌倒 + 1 ADL），同视频帧不跨集 |
| 归一化 | 每折独立的 mu/sd，只在训练折上估计（`fold{k}_norm.npz`） |
| 类别权重 | 按训练折样本数反比 |
| 优化 | AdamW，lr 1e-3，wd 1e-4，bs 32，固定种子 |
| 报警判据 | `argmax == fall`，阈值固定 0.5，**未在测试集上调过** |

## 权重清单

| 目录 | 模型 | 参数量 | 单窗推理 | 来源运行 |
|---|---|---|---|---|
| `models_nested/mlp/`、`models/mlp/` | MLP（窗口内 mean+std 池化 + 2 层全连接） | 60,675 | 0.27 ms | 见各 `SOURCE.txt` |
| `models_nested/tcn/`、`models/tcn/` | 因果 TCN（dilations 1/2/4/8，逐时刻 LayerNorm） | 115,267 | 1.61 ms | 见各 `SOURCE.txt` |

每个目录含 `fold0..4.pt`（权重）、`fold0..4_norm.npz`（该折归一化参数）、
`metrics.json`（完整指标）与 `oof.csv`（跨折拼接的逐窗预测）。
`.pt` / `.npz` 不入库，从 Release 下载或重训，见根目录 README「模型权重下载」。

## 加载方式

推荐用统一注册表（自动挑 nested、核验维度、五折集成）：

```python
from dl import registry
registry.REGISTRY.status()          # {'tcn': {'state': 'ok', 'weights_set': 'models_nested', ...}}
ens = registry.REGISTRY.load("tcn") # 不可用会抛错并说明原因，不静默降级
```

或手动加载单折：

```python
import torch, json, numpy as np
from dl.models import TCN

run = "acceptance/models_nested/tcn"
cfg = json.load(open(f"{run}/metrics.json", encoding="utf-8"))["config"]
ck = torch.load(f"{run}/fold0.pt", map_location="cpu")
model = TCN(ck["in_dim"], 3, ch=cfg["ch"], drop=cfg["drop"])
model.load_state_dict(ck["state"]); model.eval()
z = np.load(f"{run}/fold0_norm.npz")      # mu / sd
```

命令行：

```bash
python -m dl.predict --run acceptance/models_nested/tcn --video <你的视频.mp4>
```

## 口径警告

这 10 段是「姿态检出率≥97%」的可用性筛选子集，每折仅 2 段视频，指标方差大于全量，
**不可与全量 70 段（nested 口径 MLP 0.8888 / TCN 0.8732，988 窗口）直接比较**。
本目录是 **outer** 口径的历史权重（指标偏乐观），可信权重在 `../models_nested/`。
全量结果与两种口径的差值分析见 `../../docs/dl_results.md` 第八节。
