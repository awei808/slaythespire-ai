# v3 课程小成本训练测试（2026-12-14）

## 设置

- 基座：`runs/v2_archive_10m/best.pt`（step 8,126,464；标准 combat test **41.74%**，val **41.42%**）。
- 课程数据：`synthetic_single_card_relic_v3.jsonl` + 弃牌/小刀/毒三份 `synthetic_synergy_*_v3.jsonl`，共 128 场。
- 混合：标准 `combat_cards_46m_mix.jsonl` 原 train/val/test 不变；v3 场景复制 16 份（2,048 行，**train 行占 3.7%**），只进 train。
- 训练：`train_combat.py`，1.5M 步，`--lr 3e-5`，`--n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304`，`--seed-copies 1`，seed 20261214。
- 负对照：同一基座，v3 复制 64 份（8,192 行，**train 行占 13.5%**），2M 步，`--lr 5e-5`。

## 结果

| run | v3 train 占比 | 步数 | val 0.5M | val 1M | val 1.5M | test best | test weights |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v2_archive_10m/best.pt`（基座） | 0 | 8.13M | — | 41.42* | — | **41.74** | — |
| `v3_low_1p5m` | 3.7% | 1.5M | 41.23 | 41.58 | **41.84** | **42.27** | **42.27** |
| `v3_low_1p5m_seed2` | 3.7% | 1.5M | 41.00 | 41.31 | 40.70 | **41.40** | **41.24** |
| `v3_curriculum_2m`（负对照） | 13.5% | 2.0M | 40.82 | 41.31 | 40.79 | 41.67 | 41.20 |

\* 基座 val 41.42 取自 `v2_archive_10m/log.jsonl` 的 8.13M eval；test 41.74 取自标准 test 日志。

低比例 run 的标准 test：

- `pass4` **0.4226503（42.27%）**、win **78.42%**、HP 损失 **17.49**；
- act1 **47.17%** / act2 **27.46%** / act3 **36.53%** / act4 **18.25%**；
- 按房间：MONSTER **54.16%** / ELITE **18.92%** / BOSS **12.34%**。

## 复现结果（seed 20261215）

同一基座、同一 3.7% 混合、同一 1.5M 配置，只换训练 seed：

- 标准 test best **41.40%**（`v3_low_1p5m_seed2/best.pt`，step 1,048,576）；weights **41.24%**；
- val 41.00 → 41.31 → 40.70，1M 后回落；
- 两次 seed 的 test best 为 **42.27 / 41.40**，均值 **41.84**，只比基座 41.74 高 0.10pp。

**结论：42.27% 不能复现为稳定 ≥42%。** 单 seed 点估计过线，但第二个 seed 回落到 41.40，说明低比例 v3 训练在当前数据/配置下的增益在噪声量级内。

## 判读

- seed1 **42.27%**（比基座 +0.53pp）是单 seed 点估计；seed2 **41.40%**（−0.34pp），两次均值 41.84%（+0.10pp，基本持平）。**不能宣称稳定达到 combat pass4 ≥42%。**
- 高比例 v3（13.5%）2M 为 41.67%，也低于基座；说明 128 场合成课程不能大量重复，低比例轻度塑形也只是噪声级。
- **余量很小**：42.27 只比阈值高 0.27pp，6,852 场标准 test 的采样噪声约 0.6pp；两 seed 差异 0.87pp，已经大于课程增益。
- 课程敏感性审计显示 **53/128 场偏松**（单卡 31%、遗物 59%、联动 46%），随机/去焦点策略仍能 0–2 战损；这会让“正确用牌”的信号变弱，可能是复现不稳定的原因之一。详见 [敏感性报告](curriculum_v3_sensitivity_2026-12-14.md)。
- 这是 combat test，不是整局 B1k/D；v3 牌组全升级、固定普通遭遇、脚本选种，不能把这些数字当作自然 A20 牌组胜率。

## 产物

- `runs/v3_low_1p5m/best.pt`、`weights.pt`（step 1,572,864）
- `runs/v3_low_1p5m/log.jsonl`
- `runs/v3_low_1p5m_test_best.log`、`runs/v3_low_1p5m_test_weights.log`
- `runs/v3_low_1p5m_seed2/best.pt`、`weights.pt`（best step 1,048,576）
- `runs/v3_low_1p5m_seed2_test_best.log`、`runs/v3_low_1p5m_seed2_test_weights.log`
- `runs/v3_curriculum_2m/`（负对照，best step 1,048,576）
- 混合构建：`sts-lightspeed-toolkit/tools/build_v3_training_mix.py`
- 远端数据：`/workspace/data/sts_human/combat_v3_low_mix.jsonl`（本地可用 builder 重建）

## 复现

```powershell
cd D:\slaythespire-ai
.\sts-lightspeed-toolkit\.venv\Scripts\python.exe .\sts-lightspeed-toolkit\tools\build_v3_training_mix.py `
  --mix data\sts_human\combat_cards_46m_mix.jsonl `
  --split data\sts_human\combat_cards_46m_split.json `
  --v3-dir data\sts_human `
  --out-data data\sts_human\combat_v3_low_mix.jsonl `
  --out-split data\sts_human\combat_v3_low_split.json --copies 16
```

训练与 test 命令见远端 `runs/v3_low_1p5m.log` 和 `runs/v3_low_1p5m_test_best.log`。
