# 两阶段混合融合与 B 路姿态否决（验证记录）

- 日期：2026-12-23
- 版本：`main` @ `ec6b3d8`（功能由 `4723099` 引入）
- 数据：URFD 全量 70 段（30 跌倒 + 40 ADL），`rgb/*.mp4` 320×240 裁切版
- 复现：`<venv>/python.exe tools/verify_hybrid.py`（约 2 分钟，6 进程）

---

## 一、机制

| 步骤 | 位置 | 作用 |
|---|---|---|
| 1. 高召回候选 | `fall_detect.detect()` | A 路骨架 + B 路 MOG2 前景 + `b_pose_veto` 否决 + C 路能量门控（阈值未改） |
| 2. B 路姿态否决 | `fall_detect.filter_b_with_pose()` | 事件段内 A 路覆盖 ≥0.80 且宽高比 <0.60、躯干倾角 <25°，且 B 路质心不高于 A 路髋部 → 否决 B 路候选 |
| 3. 语义复核 | `dl/fusion.py:fuse_rule_and_dl()` | 对每个规则事件在 ±1.0 s 内取 DL 窗口最大概率：`0.6·p_fall(MLP) + 0.4·p_fall(TCN)`；≥0.50 确认，<0.50 否决 |
| 4. 兜底 | 同上 | 整段姿态检出率 <0.65 → `fallback_low_pose`；事件附近无 DL 窗口 → `fallback_no_dl`；两种兜底均保留规则事件 |

参数默认值：`w_mlp=0.6`、`p_thr=0.50`、`margin_sec=1.0`、`min_pose_rate=0.65`（`dl/fusion.py` 模块常量）。

---

## 二、验证结果

口径：事件级，与 `dl/evaluate.py` 一致。跌倒分母固定 30；`fall_extra` = 跌倒序列上落在
`[onset-1s, onset+2s]` 之外的事件（onset = 官方标注首个 0 帧）；总误报 = ADL 误报 + `fall_extra`；
`Precision = TP/(TP+FP)`，`F1 = 2TP/(2TP+FP+FN)`。融合复核使用 `acceptance/models_full_nested` 的
冻结 nested OOF 概率（988 窗，1.0 s 窗 / 0.25 s 步长，折外预测）。

| 系统 | 检出 | ADL 误报 | fall_extra | 总误报 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| 规则系统 · v2.1.0 冻结口径（`docs/dl_results.md` §8） | 29/30 | 21 | 3 | 24 | — | — | — |
| 规则系统 · HEAD（含 `b_pose_veto`） | 29/30 | 13 | 0 | 13 | 0.6905 | 0.9667 | 0.8056 |
| 混合融合 · HEAD（规则 + DL 复核） | 28/30 | 1 | 0 | 1 | 0.9655 | 0.9333 | 0.9492 |

- `dl/fusion.py` 文档字符串声明的 `TP=28/30、FP=1（ADL 1/40，fall_extra 0）、Precision 0.966、F1 0.949` 与本次实跑一致。
- 规则系统：`b_pose_veto` 在 15 段序列上否决 19 个 B 路候选（fall-03 2 个、fall-09 1 个、fall-17 1 个；其余 12 段 ADL 共 15 个）；相对冻结口径总误报 24 → 13，检出不变（29/30）。
- 混合融合：规则 44 个事件中 13 个被 DL 否决（`dl_vetoed`），30 个确认（`dl_confirmed`），1 个兜底保留（`fallback_low_pose`：fall-19-cam0，姿态检出率 0.56）。
- 混合融合漏检 2 段：fall-21-cam0（规则本身无事件）、fall-13-cam0（规则事件 2.23 s 被 DL 以 0.0004 否决）。
- 混合融合唯一误报：adl-37-cam0 9.17 s（规则误报，DL 复核概率 0.8514 确认）。
- `fall-03` 现场口径：HEAD 下 1 个事件（5.97 s，真阳性），3.13 s / 4.77 s 两个 B 路候选已被 `b_pose_veto` 否决。

---

## 三、新机位（`output/demo/*.json`，HEAD）

| 视频 | pose_rate | 融合判定 | 结果 |
|---|---|---|---|
| `1.mp4` | 0.4835 | `fallback_low_pose` | 深度模型 `trusted=false`；规则 B 路事件 2.03 s 保留 |
| `2.mp4` | 1.0000 | `dl_confirmed`（0.9864） | 规则事件 1.08 s 经 MLP/TCN 复核保留 |

---

## 四、口径与局限

1. 规则阈值（`CFG`）是在 URFD 全量上固定下来的 in-sample 参数，本页规则与融合结果沿用同一口径，不是独立验证；规则系统的独立验证见 `docs/rule_nested_validation.md`。
2. 融合复核概率来自冻结 nested 模型的折外预测（OOF），未重新训练、未调阈值；本页不改变 `docs/dl_results.md` 中 v2.1.0 冻结指标。
3. 新机位只有 2 段课内跌倒视频，无 ADL 负样本；`1.mp4` 姿态检出率 48.4% 仍低于 50% 可信阈值，不能据此推断跨机位误报率。
4. 困难负样本尚未采集（`docs/hard_negatives.csv` 仅示例行），见 `docs/hard_negative_protocol.md`。
