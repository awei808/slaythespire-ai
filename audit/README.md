# 文档导航

> 阅读顺序：先看“权威入口”中的当前状态、数据和训练记录；“审计与实验报告”包含可复核的实验结果；标为历史记录、历史专题或外部参考的文件保留原始证据，但不能覆盖当前入口中的结论。

## 状态分类

- **当前权威**：可用于当前人类统计、数据配置和训练状态的唯一入口。
- **当前训练记录**：记录已完成或暂停的当前训练，不自动等同于晋升基线。
- **实验记录**：保留特定 checkpoint、奖励或评估协议下的结果，不能跨配置外推。
- **历史归档**：保留旧版本数据或旧方案的原始数字，只用于复盘，不能作为当前人类基线。
- **外部参考**：第三方项目、规则或实现的研究材料，不是本项目的当前状态。

## 权威入口

| 文档 | 用途 | 当前性 |
|---|---|---|
| [`../AGENTS.md`](../AGENTS.md) | 项目结构与稳定硬性约束 | 稳定规则入口 |
| [`../OPERATIONS.md`](../OPERATIONS.md) | 环境构建、命令、训练记录和硬件操作 | 操作手册 |
| [`../PROGRESS.md`](../PROGRESS.md) | 当前基线、训练状态、下一步 | 当前实验状态唯一入口 |
| [`data_pipeline_v21_2026-12-16.md`](data_pipeline_v21_2026-12-16.md) | 人类数据版本审计、数据管线修复、v2.1 archive 补量、锁定配置与验收 | **当前数据/配置入口**；旧 `A20runs`/`fights_a20` 退出，新 830 局/7,704 场，archive_v31 570,547 行 |
| [`human_data_830_stats_2026-12-19.md`](human_data_830_stats_2026-12-19.md) | 从当前 830 局自动重算的卡牌、skip、营火、删牌、路线、商店、遗物、HP 与战斗参考 | **当前人类统计唯一入口**；`all_830` 是总体行为，`wins_430` 只用于胜者参考 |
| [`v21_training_2026-12-17.md`](v21_training_2026-12-17.md) | v2.1 锁定训练第一轮：阶段1A/1B/1C/1D、DeckAttention-only R、B1k/D复评、暂停与权重回收 | 上一轮训练记录；实例已停止并归档，权重在 `runs/v21_2026-12-17_weights/` |
| [`../PLAN.md`](../PLAN.md) | 2026-12-08 新架构方案的原始设计 | 历史设计记录，不是待执行计划 |
| [`combat_training_next_steps_2026-12-10.md`](combat_training_next_steps_2026-12-10.md) | 战斗专项方案 | 已收口（2026-12-11），仅作历史方案 |
| [`v2_retraining_plan_2026-12-12.md`](v2_retraining_plan_2026-12-12.md) | v2 重训六步计划、CardFacts v2/选择头、单卡课程、搜索 pilot、Reward2 课程、扩展数据分层、B1k/D 复评与 AMD tree-k=1 对照 | 历史执行记录（2026-12-12）；当前数据/配置锁定见 `data_pipeline_v21_2026-12-16.md` |
| [`card_teacher_2026-12-13.md`](card_teacher_2026-12-13.md) | 卡牌奖励教师方案 1/2/3 设计、β 扫描、离线蒸馏、单卡/搜索课程复核 | 方案 1 判负、方案 2 floor 15.00 不采用；方案 3 只登记 |
| [`capacity_review_2026-12-13.md`](capacity_review_2026-12-13.md) | 与 Apotheosis/AlphaDefect/SpireNet/Amber Eye 的容量与数据规模对比 | 结论：暂不增容，4.4M 不是当前瓶颈 |
| [`hp_pricing_and_ooc_2026-12-11.md`](hp_pricing_and_ooc_2026-12-11.md) | HP 定价、战斗专训收口、OOC 诊断与下一步 | 上一基线（现第二，hp10@51M）与 OOC 诊断 |
| [`SESSION_FINDINGS_2026-12-11.md`](SESSION_FINDINGS_2026-12-11.md) | 五次查证会话的总汇总：设计机制→RL 难点、无限/截断、棱镜碎片、参考项目、效果表、训练量 | 查证结论索引；专题细节见下 |
| [`references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md`](references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md) | Apotheosis / Amber Eye 全资料、卡牌效果表编码、训练量 | 外部实现调研入口 |
| [`silent_card_pick_rates_2026-12-11.md`](silent_card_pick_rates_2026-12-11.md) | 当前 830 局静默猎手卡牌抓取率、skip 与逐卡重点 | 旧 1,557 局表已替换；完整机器可读表在 `data/sts_human/final_2020_11_30/human_stats_830.json` |
| [`progress_history.md`](progress_history.md) | 项目实验时间线 1.1–1.28 | 历史记录；当前状态请看 `PROGRESS.md` |
| [`long_fights_and_truncation_2026-12-07.md`](long_fights_and_truncation_2026-12-07.md) | 长战斗、循环和截断分析 | 历史专题核查 |
| [`prismatic_shard_audit_2026-12-07.md`](prismatic_shard_audit_2026-12-07.md) | 棱镜碎片规则、模拟器和归档核查 | 历史专题核查 |

## 审计与实验报告

| 报告 | 主题 | 使用时注意 |
|---|---|---|
| [`act1_behavior_2026-12-12.md`](act1_behavior_2026-12-12.md) | 第一幕 Boss 前：各牌抓取率、火堆睡觉/升级、删牌、能力牌、商店购买，830 局人类 vs 历史模型 checkpoint | 人类侧已重算为 all_830；模型行是历史对照，详细当前人类统计见 `human_data_830_stats_2026-12-19.md` |
| [`v2_retraining_plan_2026-12-12.md`](v2_retraining_plan_2026-12-12.md) | v2 架构、单卡/遗物课程、搜索 pilot、100M 全局长训、Reward2 课程、扩展数据分层、B1k/D 复评、AMD tree-k=1 对照 | 历史执行记录；Reward2 Stage2 B1k/D 17.320/17.787 仍是当前最佳整局基线；后续补量与锁定见 `data_pipeline_v21_2026-12-16.md` |
| [`data_pipeline_v21_2026-12-16.md`](data_pipeline_v21_2026-12-16.md) | 2020-11-30 数据边界审计、人类参考修复、当前 core 547,093 场 AI bank、570,547 行 archive_v31、锁定配置和子代理验收 | **当前数据/配置入口**；旧 `A20runs` 13,211 场退出，旧种子 + AI 半人类方案否证 |
| [`v21_training_2026-12-17.md`](v21_training_2026-12-17.md) | v2.1 训练第一轮全过程：全局长训2M×2、战斗1.5M→5M、卡牌教师/DeckAttention-only、R的D300与B1k/D复评、5M扩训暂停点、本地权重清单 | **上一轮训练记录**；当前整局基线仍 Reward2 Stage2 17.320/17.787；D300门禁 R 已通过但未晋升 |
| [`v21_1d_eval_and_p0_2026-12-20.md`](v21_1d_eval_and_p0_2026-12-20.md) | 阶段 1D 复评（D300 + B1k/D）、seed2 5M 对齐补训、P0 修复（--ooc mask、resume fingerprint、input hash manifest、强制 seed-file、cycle10 seed）与 reward A/B | 历史复评记录（2026-12-20）；1D/seed2 5M 未过 OOC 门禁；reward A/B 后续已在 2026-12-22 收尾，见下条 |
| [`v21_p0_reward_ab_completion_2026-12-22.md`](v21_p0_reward_ab_completion_2026-12-22.md) | P0 reward 刷牌 A/B 收尾：四臂 2M×2 + D300/B1k/D1599 配对、刷牌指标与配置哈希 | **当前 P0 结论**；progress 不采用，保持 `r_cards_need_progress=false`；正式基线仍 Reward2 Stage2 |
| [`v21_combat_aux_and_mechanic_curriculum_2026-12-22.md`](v21_combat_aux_and_mechanic_curriculum_2026-12-22.md) | 战斗辅助头（受击伤害 + 战后 HP，人类 7,704 场战前标签）与 10 机制 × 2 场单机制敌人课程、验证门禁与训练接入 | 2026-12-23 8M/20M 整局训练已接入辅助头；单机制课程已进入 2026-12-24 战斗分支混合实验；20/20 场景 tight；`combat_aux_check` / `curriculum_mechanics_check` 通过 |
| [`v21_aux_deck_8m_2026-12-23.md`](v21_aux_deck_8m_2026-12-23.md) | 终局牌组奖励 + 战斗辅助头的 8M ×2seed 整局训练：D300/B1k/D1599、4M vs 8M、OOC 行为与门禁 | 8M 阶段结果；后被 20M 续训超过；见下两条 |
| [`v21_ablation_2026-12-23.md`](v21_ablation_2026-12-23.md) | 4M ×2seed 单变量消融：终局牌组奖励单开 vs 战斗辅助头单开（从 Reward2 Stage2 初始化），D300/B1k/D1599 与行为 | 辅助头是 4M held-out 增益主要来源（aux-only B1k +0.368）；terminal-only 整局中性（D1599 −0.059）；不单独晋升任一单开臂 |
| [`v21_20m_extension_2026-12-24.md`](v21_20m_extension_2026-12-24.md) | 8M→20M 续训两 seed：B1k/D1599 配对、D300 行为与步数曲线、门禁判定 | **当前最佳整局权重/新版本性能基线**：D1599 均值 18.920、B1k 18.335，升级牌 2.06、skip 8.30%、旧 10 目标 8.14%、战损 11.530；严格 OOC 目标牌 <10% 仍待改善 |
| [`v21_start_bundles_2026-12-26.md`](v21_start_bundles_2026-12-26.md) | 训练初始牌组随机组合（start_bundles, share 1.0）：四组卡牌、seed 选择与绑定/配置/验证/抓取率记录 | 训练局随机加一组组合，评估保持真实牌组；配置 hash `a43e…`；未改 core；20M 基线仍为旧配置训练权重 |
| [`v21_mech_mix_combat_2026-12-24.md`](v21_mech_mix_combat_2026-12-24.md) | 构造对局混合战斗实验：单机制课程 10,000 行（1.72%）混入战斗 archive，2 seeds×1.5M，标准 combat test 与整局 D300/B1k/D1599 迁移 | **不采用**：test pass4 26.199% vs control 26.268%（−0.069pp）；D300 7.597 vs 7.893、B1k −0.173、D1599 −0.141 均更差；构造场景混合未带来收益 |
| [`v21_next_round_changes_2026-12-22.md`](v21_next_round_changes_2026-12-22.md) | 2026-12-22 下一轮配置变更与评估：终局牌组奖励（×1.5）、延迟收益目标屏分档干预、敌人退火 5/6→9/10、core/archive/manifest 重建与真机回放 | **当前下一轮配置记录**；P0 reward 刷牌 A/B 已另于 2026-12-22 收尾，正式基线仍 Reward2 Stage2 |
| [`ai_selfplay_reflection_2026-12-21.md`](ai_selfplay_reflection_2026-12-21.md) | AI 本人（无权重）实打多局 A20 的记录、复盘与训练理论：血量影子价值、机制条件化、延迟收益、营火辅助目标、地图观测缺口 | 单样本定性证据；对局可 `sts_rl.replay` 重放，文件在 `sts-lightspeed-toolkit/runs/ai_play/` |
| [`card_teacher_2026-12-13.md`](card_teacher_2026-12-13.md) | 卡牌奖励教师方案、当前 `human_bc_final` 指标与 DeckAttention-only 实验 | 当前教师指标来自新 830 局；旧教师蒸馏结果保留为历史实验 |
| [`curriculum_v3_2026-12-14.md`](curriculum_v3_2026-12-14.md) | v3 手工单卡/遗物/弃牌/小刀/毒课程：牌组设计、raw ID 契约、CPU 脚本验证 | 128/128 胜、109 零战损、全部 ≤3、128/128 焦点通过；已用于 1.5M 小成本训练 |
| [`v3_curriculum_training_2026-12-14.md`](v3_curriculum_training_2026-12-14.md) | v3 课程小成本训练：3.7% v3 1.5M 两个 seed vs 13.5% 2M 负对照；标准 combat test | seed1 **42.27%**、seed2 **41.40%**，均值 41.84%（基座 41.74）；未稳定 ≥42 |
| [`curriculum_v3_sensitivity_2026-12-14.md`](curriculum_v3_sensitivity_2026-12-14.md) | v3 课程“走错一步”敏感性：随机/去焦点策略 vs 脚本线 | 53/128 偏松（单卡 31%、遗物 59%、联动 46%）；需 v3.1 收紧 |
| [`curriculum_v31_2026-12-14.md`](curriculum_v31_2026-12-14.md) | v3.1 精瘦牌组收紧：105 场；正确线/随机/去 focus 对照 | 105/105 正确线、88 零战损、全部 ≤3；tight 105/105；严格 67/105；遗物 7/17 |
| [`v31_reward_ab_2026-12-14.md`](v31_reward_ab_2026-12-14.md) | v3.1 奖励 A/B：当前奖励 vs 逼最小战损（cost3/margin0/hp_penalty5），2 seeds | 控制 41.45% → min-loss 42.69%（margin4，+1.24pp）；平均 HP 仅 −0.17 |
| [`capacity_review_2026-12-13.md`](capacity_review_2026-12-13.md) | 同类项目容量/数据规模对比与扩容门槛 | 4.4M 不是瓶颈；旧 4.34M 战斗 50.28%；暂不增容 |
| [`hp_pricing_and_ooc_2026-12-11.md`](hp_pricing_and_ooc_2026-12-11.md) | HP 定价 A/B、混合路由、OOC 规则与诊断 | **上一基线（现第二）hp10@51M**；战斗专训与硬 OOC 规则已否证；OOC/CardFacts 缺口 |
| [`sim_audit_2026-12-05.md`](sim_audit_2026-12-05.md) | 模拟器机制、遗物、事件和能力对拍 | 模拟器正确性参考 |
| [`ucloud_4090_benchmark_2026-12-09.md`](ucloud_4090_benchmark_2026-12-09.md) | Linux/4090 训练吞吐与环境 | 性能参考，不代表当前 run 状态 |
| [`3080ti_100m_training_2026-12-10.md`](3080ti_100m_training_2026-12-10.md) | 旧默认奖励下的 100M 训练结果 | **该 run 已作废**，仅保留历史事实；不能作为新配置基线或热启动来源 |
| [`deck_and_play_analysis_2026-12-10.md`](deck_and_play_analysis_2026-12-10.md) | 旧 100M 权重牌组与出牌行为 | 数据仍是该权重的有效描述，但不代表当前默认奖励训练行为 |
| [`sts_rl_difficulty_analysis_2026-12-07.md`](sts_rl_difficulty_analysis_2026-12-07.md) | 训练难点与历史方向建议 | 2026-12-07 研究快照，专题细节已拆分 |

## 状态判定规则

- 当前 step、完成/停止状态、有效 checkpoint 和下一步，以根目录 `PROGRESS.md` 的“当前结论”为准。
- `AGENTS.md` 中的当前状态用于快速提示；如果与 `PROGRESS.md` 不一致，以后者为准并及时同步。
- 报告中即使包含详细的性能或策略数字，也只适用于其标注的 checkpoint、奖励配置和评估协议。作废 run 的数字不应外推为当前模型表现。
