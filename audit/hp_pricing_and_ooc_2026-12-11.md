# HP 定价、战斗专训收口与 OOC 诊断（2026-12-11）

> **历史快照**：本文中的人类统计和旧训练结论来自当时版本、旧 `A20runs.json` / `fights_a20.jsonl` 或旧 checkpoint，只描述当时实验，不能作为当前人类行为基线。当前卡牌、营火、路线、商店、遗物、HP 与战斗参考以 [`human_data_830_stats_2026-12-19.md`](human_data_830_stats_2026-12-19.md) 为准。

> 本轮从“证明战斗专训能否迁移”开始，最终得到三项否定证据和一项正结果：**战斗专训与 OOC 硬规则均失败；HP 提价在 5M 内有效但随即饱和；OOC 诊断显示模型系统性拒绝延迟收益卡，且 `CARD_FACTS` 对这些卡的编码是残缺的。** 当前最佳整局模型改为 `hp10@51M`；下一步是 CardFacts 增补（暂缓，先调研外部实现）。

## 结论

1. **战斗专训线停止。** 用 `eval.py --combat-weights` 做混合路由（战斗内用 `strat_cont10m/best.pt`、战斗外用 46M）在 B1k 上 **−0.369 [−0.713, −0.025]**；只让 act1 战斗用 specialist 为 **−0.390 [−0.709, −0.071]**；把战斗内药水决策换回 baseline 也只回到 **−0.260 [−0.580, +0.060]**。OOC 行为完整保留（skip 7.79% vs 7.68%、upgrades 0.656 vs 0.668），所以这次不是 merge 的 OOC 漂移，而是 specialist 的 act1 Boss 策略本身接近抛硬币：救回 73 局、葬送 104 局；act2+ 战斗基本中性（−0.04）。**不再 merge、不再做 KL/OOC 战斗训练。**
2. **OOC 硬规则失败。** 营火 HP≥50% 强制 SMITH：−1.104 [−1.34, −0.86]；HP≥35%：−1.634；再加人类卡 top-1 硬 mask：−3.854。升级数确实从 0.67 升到 1.01–1.05，但每多一次升级掉 1.1–1.6 层。**0.54 升级/局是 HP 短缺的结果，不是免费杠杆；人类卡硬先验不适配当前弱牌组。**
3. **HP 定价 A/B 成功但饱和。** 从 46M 续训 5M（`r_hp_by_act` act1 0.4→1.0，2.5×）：B1k **+0.627 [+0.130, +1.124]**、D **+0.837 [+0.452, +1.221]**。再续 5M 到 56.2M：B1k +0.340、D +0.603；56M 对 51M 直接 paired 为 **−0.287 [−0.786, +0.212] / −0.233 [−0.626, +0.159]**（不显著，点估计略负），行为回退（skip 5.0%→6.7%、upgrades 0.74→0.61）。**保留 hp10@51M 为新基线，56M 不采用。**
4. **HP 提价没有改善每战伤害。** act1 monster 5.36→5.18、elite 25.14→25.16、boss 38.48→38.64；收益来自 fights/局 8.95→9.31、turns/局 31.45→32.19、skip 7.7%→5.0%、upgrades 0.67→0.74、deck 22.2→22.8。**它买到的是资源/节奏，不是战斗执行。**
5. **OOC 诊断：系统性拒绝延迟收益卡。** hp10@51M 7,605 局 vs 人类 Silent A20 1,557 局心脏胜局：Footwork 0.7% vs 77.5%、Catalyst 0.0% vs 76.5%、Well-Laid Plans 0.0% vs 58.6%、Backflip 0.2% vs 56.6%、Acrobatics 0.2% vs 49.0%；同时 Predator 97.7% vs 31.8%、Dash 100% vs 41.6%、Glass Knife 94.5% vs 18.3%。营火升级占比 4% vs 80%；删牌 Defend 0.80 > Strike 0.45（人类相反）；act1 精英 1.37 vs 2.09、事件 2.13 vs 2.60、普通战 6.32 vs 4.82；药水 0.242/层 vs 0.082。
6. **根因分层。** `CARD_FACTS` 是 60 列手工数值表（`sim/include/constants/CardFacts.h`，2×371×60）。Footwork/Predator/Backflip 等编码完整，模型仍拒绝 → 主要是长周期价值学不出来；Catalyst（只有 `magic=1, special=1`，升级不区分）、Well-Laid Plans（`magic=1/2`，`retain=0`）、Blade Dance（`magic=3/4`，无小刀伤害）则是**输入残缺 + 短视叠加**。

## 1. 混合路由 B1k（0 训练诊断）

`eval.py` 新增 `--combat-weights`（战斗内用另一份权重）、`--combat-acts`、`--combat-potions`。A20 greedy，同一 1,000 个 B seed，chunk 100。

| 变体 | floor | paired delta | 95% CI | act1 死亡 | 到 act2+ | skip | upgrades |
|---|---:|---:|---|---:|---:|---:|---:|
| 46M baseline | 16.099 | — | — | 651 | 345 | 7.68% | 0.668 |
| 战斗内全用 specialist | 15.730 | **−0.369** | **[−0.713, −0.025]** | 682 | 318 | 7.79% | 0.656 |
| 只 act1 用 specialist | 15.709 | −0.390 | [−0.709, −0.071] | 681 | 316 | 7.80% | 0.676 |
| specialist + baseline 药水 | 15.839 | −0.260 | [−0.580, +0.060] | 674 | 326 | 7.86% | 0.688 |

按 baseline 进展拆分（全量 hybrid）：baseline 死在 act1 → hybrid 进 act2 **73 局，+10.30 层/局**；baseline 进 act2 → hybrid 死在 act1 **104 局，−9.59 层/局**；两边都进 act2 245 局，−0.04；act1→act1 578 局，−0.20。药水换回 baseline 后变为 66 / 89 / 260。**结论：act2+ 战斗中性，损失集中在 act1 Boss（104 个回退中 71 个死在 Boss）；药水只解释约 30%。**

## 2. OOC 规则 A/B（0 训练诊断）

`eval.py` 新增 `--ooc-hp`（HP≥阈值且 SMITH 可选时屏蔽 REST）、`--ooc-bc/--ooc-top/--ooc-no-cards`（人类卡 BC 硬 mask）。同一 B1k。

| 变体 | floor | delta | 95% CI | upgrades/局 | skip | deck | act1 死亡 | 到 act2+ |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| 46M baseline | 16.099 | — | — | 0.67 | 7.7% | 22.2 | 651 | 345 |
| HP≥50% 强制 SMITH | 14.99 | −1.104 | [−1.34, −0.86] | 1.01 | 7.7% | 21.6 | 737 | 263 |
| HP≥35% 强制 SMITH | 14.46 | −1.634 | [−1.90, −1.37] | 1.05 | 7.6% | 21.2 | 791 | 209 |
| HP≥35% + 人类卡 top-1 | 12.24 | −3.854 | [−4.27, −3.44] | 0.70 | 24.6% | 18.9 | 878 | 122 |

阳性对照：`--ooc-hp 0`（所有营火强制 SMITH）在 20 seeds 上 upgrades 0.65→1.10、floor 16.20→15.05，证明规则生效。

## 3. HP 定价 A/B

变体：`config_hp10.json`，与默认 `config.json` 逐键对比**只改** `r_hp_by_act`：`[0.4, 0.15, 0.05, 0.0] → [1.0, 0.4, 0.15, 0.05]`；`r_human_hp 0.2`、`r_heal_scale 0.5`、BC prior 0.02 等不变。`VARIANT.json` / `VARIANT_CONT5M.json` 记录在运行目录。

| 评估集 | 46M | hp10@51M（5M） | hp10@56M（10M） |
|---|---:|---:|---:|
| B1k（1,000） | 16.099 | **16.726** | 16.439 |
| D（1,599 held-out） | 15.965 | **16.802** | 16.568 |

| 对比 | B1k delta [95% CI] | D delta [95% CI] |
|---|---|---|
| 51M vs 46M | **+0.627 [+0.130, +1.124]** | **+0.837 [+0.452, +1.221]** |
| 56M vs 46M | +0.340 [−0.150, +0.830] | +0.603 [+0.205, +1.002] |
| 56M vs 51M | −0.287 [−0.786, +0.212] | −0.233 [−0.626, +0.159] |

训练：从 46M `train_state.pt`（46,006,272）`--resume`，目标 51,006,272，实际停在 51,118,080；再续到 56,118,080，实际 56,229,888；2048 envs、rollout 64、compact、no graphs、micro 1024、modifier、BC prior 0.02、W every 4。`train_config.json` 与 `weights.pt["training"]` 均确认 `r_hp_by_act [1.0,0.4,0.15,0.05]`。

机制：每战伤害不变（见结论 4），收益来自更多战斗/回合/抓牌/升级；56M 行为回退后增益缩小，说明 **HP 杠杆在 5M 内见顶**。

## 4. OOC 诊断（hp10@51M vs 人类胜局）

口径：人类 `data/sts_human/A20runs.json` 的 **1,557 局 Silent A20 心脏胜局**；模型 hp10@51M 前 5M 归档 **7,605 局真实 A20**（modifier=0、无 start/thin）。卡牌偏好按“非 skip 奖励屏”条件化（两边平均 1/3）。诊断脚本 `pack/ooc_diag.py`，结果 `pack/ooc_diag.json`。

- **抓牌**：人类 top picks：Backflip 6%、Acrobatics 5%、Piercing Wail 5%、Catalyst 4%、Footwork 4%、Noxious Fumes 3%、Well-Laid Plans 2%；模型：Blade Dance 7%、Poisoned Stab 6%、Quick Slash 6%、Dagger Spray 6%、Cloak and Dagger 5%、Flying Knee 5%、Slice 4%。逐卡条件 pick 率见上表（结论 5）。
- **营火**：模型 smith 0.08/局（占营火 4%）、rest 2.03/局；人类 smith 6.59/局（80%）、rest 1.61/局。模型 smith 目标 Defend 65% / Strike 9% / Survivor 6%；人类 Neutralize 7% / Footwork 6% / Catalyst 6% / Noxious Fumes 6% / Acrobatics 5% / Well-Laid Plans 5%。
- **删牌**：模型 1.42/局（Defend 0.80、Strike 0.45）；人类 3.25/局（Strike 1.66、Defend 0.47）。
- **路线（act1 完成局）**：模型 M 6.32 / E 1.37 / R 2.72 / $ 1.31 / ? 2.13 / T 1.15；人类 M 4.82 / E 2.09 / R 3.08 / $ 1.18 / ? 2.60 / T 1.23。模型多打 1.5 场小怪，少 0.7 个精英、0.5 个事件。
- **药水**：0.242 瓶/层 vs 0.082。

skip 率 6.0% vs 37.2% **不是目标**：硬套人类 skip 的 A/B 掉了 3.85 层；问题是抓哪些卡，不是抓多少。

## 5. CardFacts 编码现状

`CARD_FACTS` 由 `sim/include/constants/CardFacts.h` 生成，形状 `2 × 371 × 60`（基础/升级 × 卡牌 × 事实），在 `agent.py::card_facts()` 中按列归一化后与 32 维可学习 card embedding 拼接。模型不读卡牌文字。

| 卡 | 非零事实 | 评价 |
|---|---|---|
| Strike | damage 6/9, cost 1, attack, basic, targets_enemy, hits 1 | 完整 |
| Footwork | cost 1, power, uncommon, self_Dexterity 2/3, magic 2/3 | 完整 |
| Predator | damage 15/20, cost 2, attack, uncommon, targets_enemy, self_DrawCardNextTurn 2 | 完整 |
| Backflip | cost 1, skill, uncommon, block 5/8, draw 2 | 完整 |
| Catalyst | cost 1, skill, uncommon, exhaust, **magic 1, special 1（基础/升级相同）** | **缺倍率，升级不区分** |
| Well-Laid Plans | cost 1, power, uncommon, **magic 1/2，retain=0** | **缺“保留 N 张”语义** |
| Blade Dance | cost 1, skill, uncommon, **special 1, magic 3/4** | **缺小刀伤害** |
| Burst | 类似，只有 special/magic | 缺“下张技能两次” |

因此下一步分两条：**(a) 补 CardFacts**（改模拟器核心表，需 `CORE_VERSION`、重编译、旧存档重生成、真机回放回归）；**(b) 卡牌文本/关键词编码**。用户当前先调研外部实现，暂不启动。

## 6. 产物与复现

- 新基线：`runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights_51m_best.pt`（step 51,118,080；等同 `milestones/w0051M.pt`）。
- 训练目录：`runs/silent_a20_next_3080ti_cards_50m_hp10_5m/`，含 `VARIANT.json`、`VARIANT_CONT5M.json`、`train_config.json`、`console.log`、`console_cont5m.log`、`log.jsonl`。
- 评估目录：`runs/eval_B1k_46m`、`eval_D_46m`、`eval_B1k_hp10`、`eval_D_hp10`、`eval_B1k_hp10_10m`、`eval_D_hp10_10m`、`eval_B1k_hybrid_strat10m`、`eval_B1k_hybrid_act1`、`eval_B1k_hybrid_basepot`、`eval_B1k_ooc50/ooc35/ooc35cards`。
- 汇总：`runs/b1k_hp10_summary.json`、`runs/d_hp10_summary.json`、`runs/b1k_hp10_10m_summary.json`、`runs/d_hp10_10m_summary.json`、`runs/b1k_hybrid_summary.json`、`runs/b1k_hybrid_act1_summary.json`、`runs/b1k_hybrid_basepot_summary.json`；本地 `pack/ooc_diag.json`。
- 代码/配置：`examples/silent_a20/eval.py` 新增 `--combat-weights/--combat-acts/--combat-potions/--ooc-hp/--ooc-bc/--ooc-top/--ooc-no-cards`（默认关闭，原行为不变）；`examples/silent_a20/config_hp10.json`。
- 典型命令：

```bash
# hybrid B1k
python examples/silent_a20/eval.py --weights runs/silent_a20_next_3080ti_cards_50m/weights.pt \
  --combat-weights runs/silent_a20_combat_cards_46m_strat_cont10m/best.pt \
  --name hybrid_strat10m_B1k --ascensions 20 --modes greedy \
  --seed-file ../data/sts_human/fullrun_seeds_train_1k.txt --out runs/eval_B1k_hybrid_strat10m --device cuda
# hp10 续训
python examples/silent_a20/train.py --out runs/silent_a20_next_3080ti_cards_50m_hp10_5m \
  --config examples/silent_a20/config_hp10.json --resume --steps 51006272 ...
```

## 相关实现

- `sts-lightspeed-toolkit/examples/silent_a20/eval.py`（混合路由与 OOC 规则参数）
- `sts-lightspeed-toolkit/examples/silent_a20/config_hp10.json`
- `sts-lightspeed-toolkit/sim/include/constants/CardFacts.h`
- `sts-lightspeed-toolkit/examples/silent_a20/agent.py`（`card_facts()`、`ObsEncoder`）
- `pack/ooc_diag.py`、`pack/ooc_diag.json`
