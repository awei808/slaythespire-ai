# 文档导航

## 权威入口

| 文档 | 用途 | 当前性 |
|---|---|---|
| [`../AGENTS.md`](../AGENTS.md) | 项目结构与稳定硬性约束 | 稳定规则入口 |
| [`../OPERATIONS.md`](../OPERATIONS.md) | 环境构建、命令、训练记录和硬件操作 | 操作手册 |
| [`../PROGRESS.md`](../PROGRESS.md) | 当前基线、训练状态、下一步 | 当前实验状态唯一入口 |
| [`data_pipeline_v21_2026-12-16.md`](data_pipeline_v21_2026-12-16.md) | 人类数据版本审计、数据管线修复、v2.1 archive 补量、锁定配置与验收 | **当前数据/配置入口**；旧 `A20runs`/`fights_a20` 退出，新 830 局/7,704 场，archive_v31 570,547 行 |
| [`../PLAN.md`](../PLAN.md) | 2026-12-08 新架构方案的原始设计 | 历史设计记录，不是待执行计划 |
| [`combat_training_next_steps_2026-12-10.md`](combat_training_next_steps_2026-12-10.md) | 战斗专项方案 | 已收口（2026-12-11），仅作历史方案 |
| [`v2_retraining_plan_2026-12-12.md`](v2_retraining_plan_2026-12-12.md) | v2 重训六步计划、CardFacts v2/选择头、单卡课程、搜索 pilot、Reward2 课程、扩展数据分层、B1k/D 复评与 AMD tree-k=1 对照 | 历史执行记录（2026-12-12）；当前数据/配置锁定见 `data_pipeline_v21_2026-12-16.md` |
| [`card_teacher_2026-12-13.md`](card_teacher_2026-12-13.md) | 卡牌奖励教师方案 1/2/3 设计、β 扫描、离线蒸馏、单卡/搜索课程复核 | 方案 1 判负、方案 2 floor 15.00 不采用；方案 3 只登记 |
| [`capacity_review_2026-12-13.md`](capacity_review_2026-12-13.md) | 与 Apotheosis/AlphaDefect/SpireNet/Amber Eye 的容量与数据规模对比 | 结论：暂不增容，4.4M 不是当前瓶颈 |
| [`hp_pricing_and_ooc_2026-12-11.md`](hp_pricing_and_ooc_2026-12-11.md) | HP 定价、战斗专训收口、OOC 诊断与下一步 | 上一基线（现第二，hp10@51M）与 OOC 诊断 |
| [`SESSION_FINDINGS_2026-12-11.md`](SESSION_FINDINGS_2026-12-11.md) | 五次查证会话的总汇总：设计机制→RL 难点、无限/截断、棱镜碎片、参考项目、效果表、训练量 | 查证结论索引；专题细节见下 |
| [`references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md`](references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md) | Apotheosis / Amber Eye 全资料、卡牌效果表编码、训练量 | 外部实现调研入口 |
| [`silent_card_pick_rates_2026-12-11.md`](silent_card_pick_rates_2026-12-11.md) | 静默 75 张卡牌抓取率：全程口径 + 第一幕 Boss 前公平口径（含逐张对照） | 与 `ooc_diag.json` 口径不同；公平口径见第 5 节 |
| [`progress_history.md`](progress_history.md) | 项目实验时间线 1.1–1.28 | 历史记录；当前状态请看 `PROGRESS.md` |
| [`long_fights_and_truncation_2026-12-07.md`](long_fights_and_truncation_2026-12-07.md) | 长战斗、循环和截断分析 | 历史专题核查 |
| [`prismatic_shard_audit_2026-12-07.md`](prismatic_shard_audit_2026-12-07.md) | 棱镜碎片规则、模拟器和归档核查 | 历史专题核查 |

## 审计与实验报告

| 报告 | 主题 | 使用时注意 |
|---|---|---|
| [`act1_behavior_2026-12-12.md`](act1_behavior_2026-12-12.md) | 第一幕 Boss 前：各牌抓取率、火堆睡觉/升级、删牌、能力牌、商店购买，v2 40M / 51M vs 人类 | 行为诊断；人类为 A20 心脏胜局，模型为 300 个 held-out D 种子；人类无逐次出牌数据 |
| [`v2_retraining_plan_2026-12-12.md`](v2_retraining_plan_2026-12-12.md) | v2 架构、单卡/遗物课程、搜索 pilot、100M 全局长训、Reward2 课程、扩展数据分层、B1k/D 复评、AMD tree-k=1 对照 | 历史执行记录；Reward2 Stage2 B1k/D 17.320/17.787 仍是当前最佳整局基线；后续补量与锁定见 `data_pipeline_v21_2026-12-16.md` |
| [`data_pipeline_v21_2026-12-16.md`](data_pipeline_v21_2026-12-16.md) | 2020-11-30 数据边界审计、人类参考修复、当前 core 547,093 场 AI bank、570,547 行 archive_v31、锁定配置和子代理验收 | **当前数据/配置入口**；旧 `A20runs` 13,211 场退出，旧种子 + AI 半人类方案否证 |
| [`card_teacher_2026-12-13.md`](card_teacher_2026-12-13.md) | 卡牌奖励教师三方案与执行：β 扫描、19,999 屏离线蒸馏、单卡 id bug 复核、搜索标签 | 方案 1 判负；方案 2 目标牌起来但 floor 15.00 低于 Stage2 17.44，不采用；方案 3 暂不执行 |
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
