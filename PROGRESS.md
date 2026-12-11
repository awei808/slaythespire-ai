# 项目进度：静默猎手 A20 Transformer

最后更新：2026-12-11

> 当前状态唯一入口。完整实验时间线见 [历史进度档案](audit/progress_history.md)；本轮 HP 定价、战斗专训收口与 OOC 诊断见 [HP 定价与 OOC 报告](audit/hp_pricing_and_ooc_2026-12-11.md)；战斗专项的历史方案见 [A20 战斗专项方案](audit/combat_training_next_steps_2026-12-10.md)。

## 当前结论

- **当前最佳 A20 整局模型是 `hp10@51M`**（`runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights_51m_best.pt`，step 51,118,080，= `milestones/w0051M.pt`）。配置为默认 `config.json` 的单一变体：`r_hp_by_act [0.4,0.15,0.05,0] → [1.0,0.4,0.15,0.05]`，其余不变（`r_human_hp 0.2`、`r_heal_scale 0.5`、BC prior 0.02、W every 4）。
- **HP 定价 A/B 结果**：B1k 1,000 seeds **16.726 vs 16.099（+0.627，95% CI [+0.130,+1.124]）**；D 1,599 held-out **16.802 vs 15.965（+0.837，[+0.452,+1.221]）**。act1 死亡 651→627（B1k）/ 1,071→986（D），act2+ 到达 345→365 / 523→609。
- **HP 杠杆在 5M 内饱和**：从 51.1M 再续 5M 到 56.2M，B1k +0.340、D +0.603；56M 对 51M 直接 paired 为 **−0.287 [−0.786,+0.212] / −0.233 [−0.626,+0.159]**（不显著，点估计略负），行为回退（skip 5.0%→6.7%、upgrades 0.74→0.61）。**56M 不采用，保留 51M。**
- **机制**：HP 提价没有降低每战伤害（act1 monster 5.36→5.18、elite 25.14→25.16、boss 38.48→38.64）；收益来自 fights/局 8.95→9.31、turns/局 31.45→32.19、skip 7.7%→5.0%、upgrades 0.67→0.74、deck 22.2→22.8。它买到的是资源/节奏，不是战斗执行。
- **战斗专训线停止。** 混合路由（战斗内 specialist、局外 46M）B1k **−0.369 [−0.713,−0.025]**；只 act1 路由 −0.390；药水换回 baseline −0.260 [−0.580,+0.060]。OOC 行为完整保留（skip 7.79% vs 7.68%、upgrades 0.656 vs 0.668），失败来自 specialist 的 act1 Boss 策略接近抛硬币（救回 73 局、葬送 104 局），act2+ 中性（−0.04）。**不 merge、不做 KL/OOC 战斗训练。**
- **OOC 硬规则失败。** 营火 HP≥50% 强制 SMITH **−1.104 [−1.34,−0.86]**；HP≥35% **−1.634**；再加人类卡 top-1 硬 mask **−3.854**。升级数从 0.67 升到 1.01–1.05，但每多一次升级掉 1.1–1.6 层；0.54 升级/局是 HP 短缺的结果，不是免费杠杆。
- **OOC 诊断**（hp10@51M 7,605 局 vs 人类 Silent A20 1,557 局心脏胜局）：模型系统性拒绝延迟收益卡——Footwork 0.7% vs 77.5%、Catalyst 0.0% vs 76.5%、Well-Laid Plans 0.0% vs 58.6%、Backflip 0.2% vs 56.6%、Acrobatics 0.2% vs 49.0%；同时超配即时攻击——Predator 97.7% vs 31.8%、Dash 100% vs 41.6%、Glass Knife 94.5% vs 18.3%。营火升级占比 4% vs 80%；删牌 Defend 0.80 > Strike 0.45（人类相反）；act1 精英 1.37 vs 2.09、事件 2.13 vs 2.60、普通战 6.32 vs 4.82；药水 0.242/层 vs 0.082。
- **根因分层**：`CARD_FACTS` 是 60 列手工数值表（`sim/include/constants/CardFacts.h`，2×371×60）。Footwork/Predator/Backflip 编码完整仍被拒绝 → 主要是长周期价值学不出来；Catalyst（`magic=1, special=1`，升级不区分）、Well-Laid Plans（`magic=1/2`，`retain=0`）、Blade Dance（`magic=3/4`，无小刀伤害）则是输入残缺 + 短视叠加。
- 旧 46M run 仍是上一基线：A20 从 25M 起平台，45.09M greedy 12.15 / sampled 11.82，100 局零胜；其完整历史见 [历史进度档案](audit/progress_history.md)。旧 3080 Ti 100M（替换前无 HP 默认配置）已作废。

## 下一步：CardFacts 增补（暂缓，先调研外部实现）

用户决定走“给 `CARD_FACTS` 增加缺失事实”这条路，但**暂不启动**，先找相关项目是否已有实现可参考。待办清单：

1. 增补事实列/取值：Catalyst 的毒倍率（2/3，且升级可区分）、Well-Laid Plans 的保留张数、Blade Dance/Shiv 的伤害、Burst 的“下张技能两次”、以及其它 `special`/`magic` 折叠掉的条件效果。
2. 评估是否改为卡牌文本/关键词编码（与现有 60 列数值特征并存或替换）。
3. 若改 `sim/include/constants/CardFacts.h`：按 AGENTS.md 约束更新 `sim/CORE_VERSION`、重编译并同步 `build/core/Release/`、重生成旧存档，做真机回放回归与 `verify/compact_check.py` / `static_check.py`。
4. 改完后从 `hp10@51M` 起步做小预算 A/B：先 B1k 快筛，再用 D 1,599 + 777/10777 确认；同时检查 Footwork/Catalyst/Well-Laid Plans 等卡的 pick 率是否真的上升。

在此之前**不要**继续 HP 加权、战斗 merge、KL 战斗训练或硬 OOC 规则——这四条都已被本轮数据否掉。

## 近期里程碑

| 日期 | 结果 | 详细记录 |
|---|---|---|
| 2026-12-11 | **HP 定价 5M：B1k +0.627、D +0.837，新基线 hp10@51M** | [HP 定价与 OOC 报告](audit/hp_pricing_and_ooc_2026-12-11.md) |
| 2026-12-11 | HP 续训 5M 到 56.2M：无增量（56 vs 51 −0.287/−0.233），饱和，保留 51M | 同上 |
| 2026-12-11 | 混合路由 B1k −0.369、OOC 硬规则 −1.10 ~ −3.85；战斗专训线与硬 OOC 规则停止 | 同上 |
| 2026-12-11 | OOC 诊断：拒绝 Footwork/Catalyst/Well-Laid Plans 等延迟收益卡；营火升级 4% vs 80%；`CARD_FACTS` 对部分卡残缺 | 同上 |
| 2026-12-11 | 分层 2M + 续训 2M：test pass4 0.4822、HP 15.05；ELITE .2590 / BOSS .1710，均优于 5M；+4 gate 仍不过 | [战斗专项方案 2.11](audit/combat_training_next_steps_2026-12-10.md#211-分层--固定种子-2m2026-12-11-启动) |
| 2026-12-11 | 5M 战斗专训 test pass4 0.4835 vs 0.4550（+2.85pt），增益仅 act1 普通战；ELITE/BOSS 未改善 | [战斗专项方案 2.10](audit/combat_training_next_steps_2026-12-10.md#210-5m-正式训练结果2026-12-11) |
| 2026-12-11 | 战斗 +4/pass4/完整评估、seed-disjoint 混数据、B/D 整局种子文件就绪；46M 基线 pass4 0.455 | [战斗专项方案](audit/combat_training_next_steps_2026-12-10.md) |
| 2026-12-10 | 新默认配置 A20 run 停在 46.79M；最终可恢复 checkpoint 46.01M | [历史进度档案](audit/progress_history.md) |
| 2026-12-10 | 3080 Ti 旧默认配置 100M run 作废 | [旧 run 报告](audit/3080ti_100m_training_2026-12-10.md) |
| 2026-12-09 | UCloud 4090 全功能基准 4,653 步/秒 | [4090 基准](audit/ucloud_4090_benchmark_2026-12-09.md) |

## 项目约束速查

- 训练只从公开 observation 决策；不得把 seed、RNG 计数器或隐藏抽牌顺序输入模型。
- 改模拟器核心必须更新 `sim/CORE_VERSION`、重编译、同步运行产物，并重生成旧存档后做真机回放回归；训练期间不要改核心或另开 GPU 训练。
- `RunningNorm` 只在每轮 PPO 更新之后更新。新训练使用默认 `config.json`；`--config` 只用于明确 A/B，并在 run 目录记录变体。
- 环境构建、训练命令、显存调参与检查清单见 [操作手册](OPERATIONS.md)；稳定工作规则见 [AGENTS.md](AGENTS.md)。

## 文档入口

- [审计与实验报告索引](audit/README.md)
- [HP 定价与 OOC 报告（当前）](audit/hp_pricing_and_ooc_2026-12-11.md)
- [当前战斗专项方案（已收口）](audit/combat_training_next_steps_2026-12-10.md)
- [历史进度时间线](audit/progress_history.md)
- [历史架构设计草案](PLAN.md)
