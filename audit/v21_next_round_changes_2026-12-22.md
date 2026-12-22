# v2.1 下一轮训练配置变更与可行性评估（2026-12-22）

> 本文记录 2026-12-22 按用户指示完成的下一轮配置/代码变更与已有对局数据评估：终局牌组奖励、延迟收益目标屏分层干预、敌人退火缩放 5/6→9/10，以及状态文档同步。正式整局基线仍是 **Reward2 Stage2**（`runs/v2_reward2_a20_20m/weights.pt`，B1k 17.320 / D 17.787）；reward 刷牌 A/B（P0）已于 2026-12-22 在 3080 Ti 收尾（见 [P0 A/B 收尾记录](v21_p0_reward_ab_completion_2026-12-22.md)）。当前总状态见 [PROGRESS.md](../PROGRESS.md)。

## 1. 终局牌组奖励参数

`examples/silent_a20/config_v21_full.json` 新增以下终局项（`config_v21_full_cards_progress.json` 同步加入，仅保留 `r_cards_need_progress: true` 这一差异）。按用户同日后续决定，五个键在初版参数基础上**统一乘以 1.5**（`config_v21_full.json` SHA256 `e32d8691…`，`config_v21_full_cards_progress.json` SHA256 `9893ae2e…`）：

| 配置键 | 值（×1.5 后） | 触发时机与含义 |
|---|---:|---|
| `r_deck_strike` | `-0.0225` | 每局结束时，最终牌组中每张未升级打击 |
| `r_deck_strike_up` | `-0.03` | 最终牌组中每张升级后的打击 |
| `r_deck_defend` | `+0.0075` | 最终牌组中每张未升级防御 |
| `r_deck_defend_up` | `+0.015` | 最终牌组中每张升级后的防御 |
| `r_deck_upgraded` | `+0.0075` | 最终牌组中每张升级后的牌（含升级后的打击/防御） |

实现方式：`bindings/sts_rl/rewards.py` 的 `RewardConfig.compute` 新增可选 `final_obs`，`StsVecEnv.step` 仅在启用这些权重时传入完整最终观测；奖励只对 `won | lost`（真正的游戏结束，不含 `truncated`）在终局支付一次，从最终观测的 `deck` 块读取（最多 96 张，raw id + 1 与升级标志），按四种颜色的基础打击/防御 raw id 统计。

按字面规则，升级后的打击为 `r_deck_strike_up + r_deck_upgraded = -0.03 + 0.0075 = -0.0225`，与未升级打击 `-0.0225` 相同；升级防御为 `+0.015 + 0.0075 = +0.0225`（未升级为 `+0.0075`）。也就是说：删除打击仍得 `+0.0225`，删除防御失去 `+0.0075`（升级防御失去 `+0.0225`）；升级打击相对不升级持平、相对升级其他牌少 `+0.0075`。如果后续希望更强地惩罚“升级打击”，需要调整 `r_deck_upgraded` 对升级打击的叠加方式或加大 `r_deck_strike_up` 的负值。

## 2. 已有对局数据评估

统计口径：人类为当前 830 局 `human_runs_silent_a20.jsonl` 的 `master_deck`；模型为 D300 greedy 行为评估的完整 `deck`；升级判定使用牌名末尾的 `+`/`+1`。表中数值为每局均值。

| 数据 | 局数 | 打击（未升级/升级） | 防御（未升级/升级） | 升级牌数 | 终局奖励均值 |
|---|---:|---:|---:|---:|---:|
| 人类 `all_830` | 830 | 2.00 (1.72/0.28) | 3.86 (3.29/0.57) | 11.67 | **+0.0738** |
| 人类 `wins_430` | 430 | 1.11 (0.81/0.30) | 3.53 (2.87/0.66) | 15.43 | **+0.1199** |
| 人类 `losses_400` | 400 | 2.94 (2.69/0.25) | 4.22 (3.74/0.47) | 7.62 | +0.0243 |
| Reward2 Stage2 D300 | 300 | 4.50 (4.24/0.26) | 4.19 (3.90/0.29) | 1.55 | **−0.0581** |
| R D300 | 300 | 4.55 (4.27/0.28) | 4.12 (3.82/0.30) | 1.56 | −0.0597 |
| 1D seed1 D300 | 300 | 4.48 (4.19/0.29) | 4.08 (3.79/0.29) | 1.45 | −0.0593 |
| 1D seed2 D300 | 300 | 4.05 (3.86/0.19) | 4.36 (4.08/0.28) | 1.51 | −0.0464 |
| 1D seed2 对齐 5M D300 | 300 | 4.04 (3.73/0.32) | 4.42 (4.09/0.33) | 1.72 | −0.0449 |

可行性与判断：

- **方向与数据一致**：模型最终牌组平均多约 2.5 张打击、少约 10 张升级牌，因此 ×1.5 后终局奖励约为 −0.058，人类 `all_830` 约 +0.074，差约 0.132/局；奖励会压低多打击、抬高升级牌，与“少留打击、鼓励敲牌”的目标一致，且放大后仍属温和塑形。
- **防御项本身较弱**：人类与模型的最终防御数量已经接近（3.86 vs 4.19），×1.5 后终局防御贡献两侧都约为 +0.033；`+0.0075`/`+0.015` 对“早期删防御”的约束仍较轻，主要改善来自打击惩罚（模型约 −0.103 vs 人类约 −0.047）和升级奖励（模型约 +0.012 vs 人类约 +0.088）。因此该调整预计首先改善“升级少/留打击多”，对“删防御”的抑制有限；需在下一轮观察营火升级、删防御与最终牌组指标，必要时再单独加强防御项。
- **强度温和**：×1.5 后终局项均值差约 0.13，相对现有每局数点级别的总回报占比仍然很小；且只在终局支付，信用分配只通过末端回报传播（其中牌组在观测中可见，价值函数可直接学习），预计是温和塑形而非立刻大幅改变行为，符合“避免坍缩和过分干预”的目标，但不能只靠它解决所有 OOC 行为。
- **升级打击的实际净额**：按字面叠加规则，升级打击的终局净值为 −0.0225（与不升级相同），升级其他牌为 +0.0075，即升级打击只是少拿 +0.0075 的机会收益，并非额外更差；若下一轮发现模型仍偏好升级打击，应显式调整该项。

## 3. 延迟收益目标屏分层干预

在 `tools/train_attn_bc.py`（仅更新 `DeckAttention` 的离线加权 BC）中按用户指定分组：

| 强度 | 卡牌（英文实现名 → 官方简中名） | 默认权重 |
|---|---|---:|
| 中强度 | `Tactician`（战术大师）、`Acrobatics`（杂技）、`Footwork`（灵动步法） | `--medium-weight 3.0` |
| 低强度 | `Well-Laid Plans`（计划妥当）、`Terror`（恐怖）、`Noxious Fumes`（毒雾）、`Backflip`（后空翻）、`Catalyst`（催化剂）、`Wraith Form`（幽魂形态） | `--low-weight 1.5` |
| 不干预 | 其余牌 | `--other-card-weight 1.0` |

- 跳过屏仍由单独的 `--skip-weight` 控制，默认沿用上一轮 R 的 `4.0`（跳过不是“牌”，不列入“其余牌不干预”）。
- 原目标列表中的 `Prepared`、`Tools of the Trade`、`Burst`、`Grand Finale` 按“其余牌不干预”退出加权目标集。
- 用户未给出“中/低强度”的具体数值；本轮将 `3.0 / 1.5 / 1.0 / skip 4.0` 作为可调默认值写入脚本与帮助，后续可直接用 CLI 参数调整，不需要改代码。

## 4. 敌人退火缩放：5/6 → 9/10

- `sim/src/combat/Monster.cpp` 的 `scaledStat`、`scaleHpForModifier` 以及两处攻击伤害缩放由 `×5/6`（约 −16.7%）改为 `×9/10`（−10%）；敌人攻击、最大/当前 HP、格挡、治疗、独立召唤物统一按同一比例缩放。毒/心脏等非攻击伤害不缩放，缩放顺序和派生值只缩放一次的逻辑保持不变。
- 退火概率表不变：早期 40% 的新局触发 `modifier=1`，30M–100M 线性降到 20%，100M 后保持 20%；评估恒为 vanilla。
- `sim/CORE_VERSION` 更新为 `f456349+combat-scenario+action-facts+enemy-modifier+derived-fix+modifier-9-10`，已重编译并同步 `build/core/Release/` 产物；按当前 core 重新生成 `combat_v21_archive*` 的 split/core 元数据（`combat_v21_archive_v31.jsonl` 内容 SHA256 不变，split 更新），`data/sts_human/final_2020_11_30/v21_inputs_manifest.json` 已同步校验。真机回放回归使用 `runs/play_2026-12-21_reward2_greedy/runs/000000001_silent_f06_6QMJVKAP1QLL.json`，`--delay 0` 结果 `result: exact, 112 steps compared, 0 differ`。

## 5. 验证记录与文件

- `verify/reward_check.py`：新增终局牌组奖励正反例（仅 `won|lost` 支付；无 `final_obs` 不支付；未升级/升级打击、防御与升级牌分别计分）；通过 `reward check: OK`。
- `verify/architecture_check.py`：修改器缩放与派生值检查更新为 `9/10`；通过 `architecture check: OK`。
- `verify/data_pipeline_check.py`：锁定配置新增终局奖励键（×1.5 值）检查、18 个输入文件 hash manifest 校验、archive core 检查；通过 `data pipeline check: OK`。
- 其他：`build/core/Release/sts_env_check.exe check 200 20 silent` 通过；`train.py --selftest` 通过；局部真实 `StsVecEnv` 终局奖励冒烟通过。
- 文档同步：`PROGRESS.md`、`AGENTS.md`、`OPERATIONS.md`、`audit/README.md` 已更新到 2026-12-22 状态；reward 刷牌 A/B 结果和第二次 seed 等继续按用户安排在下一轮处理，当前不采用 `r_cards_need_progress=true`。

## 6. 下一轮建议顺序

1. **reward 刷牌 A/B（P0）已收尾**：两 seed + D300/B1k/D1599 判定 `progress` 不优于 `base`，保持 `r_cards_need_progress=false`；见 [P0 A/B 收尾记录](v21_p0_reward_ab_completion_2026-12-22.md)。下一轮不再采用 `config_v21_full_cards_progress.json`。
2. 使用更新后的 `config_v21_full.json`（含终局牌组奖励）与 `DeckAttention` 分层目标屏加权进行下一轮训练/评估，观察升级数、最终防御/打击数量、skip、目标牌聚合与平均战损；不要用硬 mask、战斗 merge 或 KL 战斗训练。
3. 保持锁定规则：正式 `config_v21*` 新训练带 `--seed-file`，训练前核对 config/core/seed fingerprint 与 hash manifest。
