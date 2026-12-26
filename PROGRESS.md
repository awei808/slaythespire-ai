# 项目进度：静默猎手 A20 Transformer

最后更新：2026-12-26

> 当前状态唯一入口。当前人类行为和参考统计见 [当前人类参考与行为基线](audit/human_data_830_stats_2026-12-19.md)；人类数据版本审计与 v2.1 补量见 [数据管线与 v2.1 补量报告](audit/data_pipeline_v21_2026-12-16.md)；2026-12-17 v2.1 首轮训练见 [v2.1 训练记录](audit/v21_training_2026-12-17.md)；2026-12-20 阶段 1D 复评与 P0 见 [1D 复评与 P0 记录](audit/v21_1d_eval_and_p0_2026-12-20.md)；2026-12-21 自对弈复盘见 [AI 自对弈复盘](audit/ai_selfplay_reflection_2026-12-21.md)；2026-12-22 下一轮配置变更与评估见 [下一轮配置变更](audit/v21_next_round_changes_2026-12-22.md)；2026-12-22 P0 reward 刷牌 A/B 收尾见 [P0 A/B 收尾记录](audit/v21_p0_reward_ab_completion_2026-12-22.md)；2026-12-22 战斗辅助头与单机制敌人课程见 [战斗辅助头与机制课程](audit/v21_combat_aux_and_mechanic_curriculum_2026-12-22.md)；2026-12-23 8M × 2seed 整局结果见 [8M 结果记录](audit/v21_aux_deck_8m_2026-12-23.md)；2026-12-23 单变量消融见 [消融记录](audit/v21_ablation_2026-12-23.md)；2026-12-24 20M 续训见 [20M 记录](audit/v21_20m_extension_2026-12-24.md)；2026-12-26 训练初始牌组随机组合见 [start bundle 记录](audit/v21_start_bundles_2026-12-26.md)；历史实验见 [审计与实验报告索引](audit/README.md)。

## 当前结论

- **人类数据版本口径已清理（2026-12-16）**：旧 `A20runs.json`（7,155 局，96.7% 为 `2020-07-30` build）及其派生 `fights_a20.jsonl`（13,211 场）属于 2020-11-30 玩法更新前的版本，已退出新训练；新导入 `final_2020_11_30` 的 830 局静默猎手 A20/7,704 场全部 `build_version >= 2020-11-30`（2022-12-18 462 局/4,447 场，其余 368 局为后续兼容 build），430 胜/400 负。详见 [数据管线与 v2.1 补量报告](audit/data_pipeline_v21_2026-12-16.md)。
- **v2.1 数据与配置（2026-12-17 首轮训练 → 2026-12-20 复评 → 2026-12-22 下一轮更新）**：`combat_v21_archive_v31.jsonl` 570,547 行（当前 core AI 547,093 + human 7,704 + v3.1 15,750），split 460,434/55,062/55,051，run_seed 分组无交叉；fullrun seeds 13,913/1,719 与 archive split 对齐。`config_v21_combat.json` 保持 v3.1 min-loss（cost3/margin0/penalty5，lr3e-5，基座 `v2_archive_10m/best.pt`）。`config_v21_full.json` 于 2026-12-22 加入终局牌组奖励 `r_deck_strike=-0.0225 / r_deck_strike_up=-0.03 / r_deck_defend=+0.0075 / r_deck_defend_up=+0.015 / r_deck_upgraded=+0.0075（初版参数统一 ×1.5）`（每局结束按最终牌组中打击/防御及升级牌数量计算一次，当时 SHA256 `ffd0c266…`，20M 权重按该版本训练）；2026-12-26 更新为 SHA256 `a43e5ecf…`，新增训练 `start_bundles` 四组随机初始牌组组合与 `start_bundle_share=1.0`；`config_v21_full_cards_progress.json` 同步为仅 `r_cards_need_progress: true` 的单变量变体（SHA256 `9a99e4ec…`）。`train.py`/`train_combat.py` 仍默认加载锁定配置并记录 SHA256，`--resume` 拒绝配置漂移。`human_bc_final` 已用新 830 局与修复后的特征重训（card test top1 56.9%）。详情见 [数据管线](audit/data_pipeline_v21_2026-12-16.md)、[v2.1 训练记录](audit/v21_training_2026-12-17.md)、[1D 复评与 P0](audit/v21_1d_eval_and_p0_2026-12-20.md) 与 [下一轮配置变更](audit/v21_next_round_changes_2026-12-22.md)。
- **阶段 1D 复评（2026-12-20）未过 OOC 门禁，不晋升**：seed1（5,111,808 步）D300 floor 17.60、目标牌聚合 7.8%、平均战损 11.774/战；seed2（4,063,232 步）floor 17.74、目标 9.2%、战损 12.072；seed2 对齐续训到 5,111,808 步后 floor **18.23**、skip 9.23%、upgrades 0.980、目标聚合仍 7.4%、平均战损 11.793（基线 11.627），目标牌聚合 <10% 且战损不降反升；D 17.965 配对 +0.178（95% CI −0.246..+0.603）虽点估计高于 17.787，但未过 OOC 门禁，按预注册规则不晋升。Reward2 Stage2 随后成为正式整局基线（2026-12-24 被 20M 续训超过，见下）。
- **下一轮配置变更（2026-12-22）**：延迟收益目标屏加权只在 `tools/train_attn_bc.py` 的 `DeckAttention` 离线 BC 中分档：中强度=战术大师/杂技/灵动步法（`--medium-weight 3.0`），低强度=计划妥当/恐怖/毒雾/后空翻/催化剂/幽魂形态（`--low-weight 1.5`），其余牌不干预（`--other-card-weight 1.0`），skip 权重默认 4.0。敌人训练退火缩放由 `×5/6` 改为 **`×9/10`（−10%）**，触发概率表不变；`sim/CORE_VERSION` 升至 `f456349+combat-scenario+action-facts+enemy-modifier+derived-fix+modifier-9-10`，核心已重编译并同步 `build/core/Release/`，archive split/输入 manifest 已按新 core 重新校验，真机回放 112 步 0 差异。详见 [下一轮配置变更](audit/v21_next_round_changes_2026-12-22.md)。
- **战斗辅助头与单机制敌人课程（2026-12-22 已补齐，待训练）**：`EmbedAgent` 新增 `combat_heads`（受击伤害预测目标来自公开意图/格挡，战后 HP 预测来自当前人类 7,704 场战斗数据 `combat_aux_human_v21.npz`），`train.py` 通过 `aux_dmg_weight=0.02 / aux_hp_weight=0.02` 与多任务 PPO 联合训练，`--combat-aux-data` 默认读取；`tools/build_mechanic_curriculum.py` 生成 10 机制 × 2 场 `synthetic_mechanic_v1.jsonl`，`verify/curriculum_mechanics_check.py` 验证 20/20 正确线 ≤3 HP、20/20 机制出现、20/20 tight；`tools/build_mechanic_mix.py` 可只向 train 混入课程。验证脚本 `combat_aux_check.py` 通过，旧 Reward2 权重可兼容初始化新头。详见 [战斗辅助头与机制课程](audit/v21_combat_aux_and_mechanic_curriculum_2026-12-22.md)。
- **8M × 2seed 整局训练（2026-12-23 UTC 完成，2026-12-24 汇总）**：从 Reward2 Stage2 初始化，使用 `config_v21_full.json`（终局牌组奖励 ×1.5 + `combat_heads=true`、辅助权重 0.02/0.02）、`--no-modifier`、`--micro 2048 --token-budget 393216`、cycle10 seed，两个 seed 各跑到 8,126,464 步（约 91 分钟/个）。**性能门禁通过**：D1599 两 seed 为 **18.246 / 18.191**（均值 **18.219**，vs Reward2 Stage2 17.787；相对 P0 旧配置 2M 同 seed 配对 **+0.301，95% CI [+0.012,+0.591]**）；B1k **17.988 / 17.542**（均值 **17.765**，vs 17.320；相对 P0 配对 **+0.386，95% CI [+0.037,+0.735]**）；D300 均值 **17.843** vs P0 17.138。**严格 OOC 门禁未完全通过**：旧 10 张目标牌抓取率 6.84% vs P0 6.38%（仍低于 ≥10% 目标），skip 7.70% vs 8.42%（略低于 8–15% 区间），最终牌组升级牌数 1.56 vs 1.45、平均战损 11.648 vs 11.661 基本持平/略好；4M milestone D300 均值 17.957 略高于 8M 17.843。**结论：8M 当时保留为最强候选；随后由 20M 续训超过（见下）**。详见 [8M 结果记录](audit/v21_aux_deck_8m_2026-12-23.md)。
- **8M → 20M 续训（2026-12-24 UTC 完成，当前最佳整局权重）**：两 seed 从 8M `train_state.pt` 以 `--resume --steps 20000000` 续训到 20,054,016 步（同 `config_v21_full.json`/seed-file/指纹，`--no-modifier`）。**D1599 两 seed 18.931 / 18.910（均值 18.920）**：相对 8M 18.219 **+0.702（95% CI +0.397..+1.007）**，相对 P0 旧配置 2M 对照 17.917 **+1.003（+0.709..+1.298）**，相对 Reward2 Stage2 17.787 **+1.133**。**B1k 18.570 / 18.100（均值 18.335）**：相对 8M 17.765 **+0.570（+0.191..+0.949）**，相对 P0 **+0.956（+0.578..+1.334）**，相对 Reward2 **+1.015**。D300 均值 **18.913**（8M 17.843、P0 17.138），仍 0 胜。行为明显改善：skip 8.30%、升级事件/局 1.447（8M 0.960、P0 0.855）、最终升级牌数 2.062（1.563/1.453）、旧 10 目标牌 8.14%（6.84%/6.38%，仍 <10%）、平均战损 11.530（11.648/11.661）、最终打击 4.242（4.487/4.590）、每局出牌 179.35（166.47/159.45）。**按预注册门禁通过（性能、skip 8–15%、升级上升、目标牌提升、平均战损不升高），20M 成为当前最佳整局权重/新版本性能基线；Reward2 Stage2 退居上一基线。严格 OOC 旧 10 目标牌 ≥10% 仍差约 1.86pp**。详见 [20M 续训记录](audit/v21_20m_extension_2026-12-24.md)。单变量消融（4M：aux-only B1k +0.368 显著、D1599 +0.149；terminal-only D1599 −0.059 中性）见 [消融记录](audit/v21_ablation_2026-12-23.md)。
- **训练初始牌组随机组合（2026-12-26）**：`config_v21_full.json` 更新（SHA256 `a43e5ecf…`）新增训练 `start_bundles` 四组：杂技+战术大师+本能反应、灵动步法+残影、华丽收场+后空翻、催化剂+致命毒药+毒雾；`start_bundle_share=1.0`，即每个训练局用独立 seed 盐等概率选一组追加到初始牌组（未升级），与既有 `start_share`/`thin_share`/`modifier_share` 独立且不改其行为；评估仍为真实初始牌组。实现仅改绑定层 `sim/bindings/sts_env.cpp` 与 `bindings/sts_rl/vec.py`/`train.py`（未改 core，`CORE_VERSION` 不变）；`start_cards` 照旧记录，bundle 训练局不进 archive/RunStats，训练日志在 `real` 为空时回退汇总可用 episodes。配置指纹新增 `start_bundles/start_bundle_ids/start_bundle_share`；`verify/start_bundle_check.py`、`verify/data_pipeline_check.py`、`train.py --selftest`、`fork_check.py`、`train.py --smoke` 与旧 run replay（`reproduces: yes`）均通过。**20M 权重仍是旧配置 `ffd0c266…` 训练所得，新配置下 `--resume` 旧 run 会因配置哈希不同被拒绝**；详见 [start bundle 记录](audit/v21_start_bundles_2026-12-26.md)。
- **构造对局混合战斗实验（2026-12-24，不采用）**：将单机制课程 20 场 ×500=10,000 行（占 archive 全部行 1.72%、占 train 2.13%，只进 train，val/test 不变）混入 `combat_v21_archive_v31`，从 `v2_archive_10m/best.pt` 训练 1.5M ×2 seeds（seed 20261215/20261221，base `control` 同 seed 对照）。**无收益且整局迁移变差**：标准 combat test pass4 `mech500` 26.199% vs control 26.268%（mix−control −0.069pp，逐 seed −0.294/+0.156pp），win −0.102pp、平均战损 +0.0315；整局迁移 D300 floor 7.597 vs 7.893；B1k 7.301 vs 7.473（配对 −0.173，95% CI −0.247..−0.098）；D1599 7.407 vs 7.548（−0.141，−0.197..−0.085），两指标两 seed 全为负。**不采用该混合配方，也不合并战斗权重**；详见 [构造对局混合报告](audit/v21_mech_mix_combat_2026-12-24.md)。
- **reward 刷牌 A/B（P0，2026-12-22 已完成）**：两个 seed 共四个 2,097,152 步 run 与 D300/B1k/D1599 评估全部收齐。progress−base 的 D1599 配对差为 seed1 **−0.051**、seed2 **−0.343**，合并 **−0.197（95% CI −0.476..+0.081）**；B1k 合并 **−0.218（95% CI −0.557..+0.121）**；仅 D300 小样本方向相反（+0.427，CI 跨 0）。progress 两 seed 均值出牌更多（每局 165.28 vs 159.45、每战 16.65 vs 16.42、每回合 4.646 vs 4.628），没有刷牌减少证据。**不采用 `r_cards_need_progress=true`，保持 `false`；P0 关闭**。详见 [P0 A/B 收尾记录](audit/v21_p0_reward_ab_completion_2026-12-22.md)。
- **旧版本种子 + AI 半人类方案不采用**：旧 `A20runs` 96% 为 `2020-07-30`；60 个旧 Silent A20 胜局 seed 在 V2.3.4 模拟器抽测仅 18/60 匹配旧涅奥选项，且旧人类选择因牌值更新过期，AI 自主步骤只能算 self-play 而非人类监督；补量改用当前 core 模拟器 AI bank 与新人类数据。
- **v2 重训线进行中**：新架构（CardFacts v2 87 列 + 辅助选择头）+ 单卡/遗物课程 + 从零训练；旧 46M/51M 只作基线，不 init、不 merge、不做 KL。
- **整局 B1k/D 口径已补，Reward2 Stage2 成为新最佳**：v2 40M B1k **15.067** / D **15.523**，对 hp10@51M 配对 **−1.659 [−2.207,−1.108] / −1.279 [−1.694,−0.852]**，确实更低；但 **Reward2 Stage2 B1k 17.320 / D 17.787**，配对 **+0.594 [+0.028,+1.165] / +0.985 [+0.556,+1.426]**，**超过旧 51M（16.726/16.802）**。此前 13.89 vs 16.726 是 100 局训练 eval 与 B1k/D raw greedy 的口径差，不是整局真实差距。
- **单卡 fair 旧数据与 v3 课程**：旧 fair test 128 行中 96 行是遗物场景、仅 2 张卡，72.7% 不代表卡牌理解；后来把 raw 索引改成 `i+1` 又造成 raw/obs 错位，已回退。**v3 手工课程已生成 128 场**（35 张卡 ×2 + 17 个遗物 ×2 + 弃牌/小刀/毒各 8），CPU 脚本 **128/128 胜、109 零战损、全部 ≤3、128/128 焦点通过**；报告见 [v3 课程](audit/curriculum_v3_2026-12-14.md)。小成本训练 seed1 `runs/v3_low_1p5m` 标准 combat test **42.27%**（基座 41.74），但 seed2 复现 **41.40%**，均值 **41.84%**，**未稳定达到 ≥42%**；高比例 13.5% 负对照 41.67%。**敏感性审计 53/128 偏松**（单卡 31%、遗物 59%、联动 46%），随机/去焦点仍能 0–2 战损；扩量前需 v3.1 收紧容错。
- **v3.1 收紧课程与奖励 A/B**：105 场（35 张卡 + 7 个遗物 + 弃牌/小刀/毒各 8）；正确线 **105/105 胜、88 零战损、全部 ≤3、焦点 105/105**；任务口径 tight **105/105**，严格“随机全坏 + 对照坏” **67/105**。2 seed A/B（标准 test 统一 margin 4）：对照 best 均值 **41.45%**，逼最小战损 **42.69%**，**+1.24pp**；win 不变，平均 HP 17.51→17.34，0 战损 13.7%→14.2%，HP≤3 25.2%→26.2%；strict margin0 26.0%→42.7%。**课程本身控制组低于基座，增益归因奖励改动**；平均 HP 只小幅下降，存在“压 pass4 线”而非全面最小战损。
- **混合续训 15M**：标准 mix train 52,635 场 + fair 1,152 场；官方 test `pass4` **36.4% → 37.7%**，val **39.2%**；扩展 archive 数据 10M source + 2M act_room 到 **41.74%**，距 42% 差 0.26pp。
- **第 2 步搜索仍弱**：v2 pilot gate 全 act **2/10**、act1/2 **0/10**；旧 46M 分层（48.22%）50 场标签 **11/50**、act1/2 **6/50**，mean search HP 22.1/31.5，仍远未达到低战损；标签（scenario/actions/candidates）已生成，但暂不作为高质量示范数据。
- **v2 40M 全局长训已早停**：`runs/silent_a20_v2_100m`（3080 Ti，tree-k=4），从 `runs/v2_fair_mix_15m/weights.pt` init，100M 封顶；40,370,176 步早停，A20 平台 ~12.3。B1k/D **15.067/15.523**，低于旧 51M；40M 原始 checkpoint 不采用。
- **v2 全局长训 20M–40M 趋势与早停**：A20 greedy eval floor 5M **7.96** → 10M **9.75** → 15M **10.67** → 20M **11.76** → 25M **12.74** → 30M **12.02** → 35M **12.11** → 40M **12.27**；A0 greedy 23.51 → 25.76。A20 在 **12–12.7 平台** 20M 步，40M 仍 ≤12.5，按预注册规则在 **40,370,176 步早停**；仍 0 胜。最终 `weights.pt` step 40,370,176，`milestones/w0010M–w0040M` 均已保存。v2 全局长训**未超过 51M 基线**（51M B1k floor 16.726 / D 16.802），不采用。
- **AMD tree-k=1 对照已到 10.09M 并取回权重**：`runs/silent_a20_v2_100m_notree_amd`（Radeon Cloud，ROCm 7.2，48GB）改用 `--out /tmp` + `--milestone-every 10485760` 后续跑；A20 greedy 5M **8.11** → 10.09M **8.92**；权重/日志已下载，实例可销毁。硬件（ROCm vs CUDA）仍是混杂因素，不能单独归因给 tree-k。
- **第一幕人类行为已按当前 830 局重算（2026-12-19）**：all_830 共 7,599 个第一幕 Boss 前奖励屏，skip **14.6%**；升级 **2.42/局**、休息 **0.44/局**、删牌 **0.44/局**、能力牌抓取 **0.78/局**。这些数字包含 430 胜/400 负并按实际到达机会计数；430 胜局只用于 HP reference。模型与人类的详细逐卡、路线、商店和战斗参考见 [当前人类参考与行为基线](audit/human_data_830_stats_2026-12-19.md) 和 [第一幕行为分析](audit/act1_behavior_2026-12-12.md)，旧 1,557 局/25.6% skip 仅作历史记录。
- **WLP/能力牌 RETAIN 课程已完成但未过 gate**：672 fair 场景 + 353 脚本 RETAIN 屏；3M 战斗课程 val `pass4` **0.609–0.625**、HP 10.8（人类 6.75），5M 全局长训 A20 **12.07**，RETAIN probe **17/20 仍 slot 0**；WLP 线已停止。卡牌奖励教师方案 1 判负、方案 2 蒸馏后 floor 15.00 低于 Stage2 17.44，均不采用；下一步只考虑 0.02–0.05 低权重软标签 A/B（方案 3 暂不执行）。
- **Reward2 对局课程**：`config_v2_reward2.json` 把 `r_cards` 0.004→**0.008**、`r_cards_need_progress` true→**false**、`r_heal_scale` 0.5→**0**。Stage 1 `runs/v2_reward2_mod_10m`（10.09M）A20 greedy **13.08**、skip **10.4%**、A0 **27.75**；Stage 2 `runs/v2_reward2_a20_20m`（20.05M）A20 greedy **13.89**、A0 **29.10**，仍 0 胜；但 raw B1k/D **17.320/17.787**（配对 **+0.594/+0.985**）**超过旧 51M**，成为新最佳整局基线。权重已本地备份 `runs/v2_reward2_a20_20m/weights.pt`。100 局训练 eval 不能与 B1k/D 混比；营火升级/延迟收益牌仍未修复。
- **上一最佳（现第二）整局基线是 hp10@51M**（`runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights_51m_best.pt`）：B1k 1,000 seeds **16.726 vs 16.099（+0.627，[+0.130,+1.124]）**；D 1,599 held-out **16.802 vs 15.965（+0.837，[+0.452,+1.221]）**。从 51.1M 再续 5M 到 56.2M 无增量（56 vs 51 **−0.287/−0.233**，不显著且行为回退），56M 不采用；Reward2 Stage2 已超过它（17.320/17.787）。
- **战斗专训混合路由 B1k −0.369**；营火/人类卡硬规则 **−1.10 ~ −3.85**；两条线均已停止。不要继续 HP 加权、战斗 merge、KL 战斗训练或硬 OOC 规则。
- **OOC 诊断**：模型系统性拒绝灵动步法／催化剂／计划妥当等延迟收益卡（0–0.7% vs 人类 58–78%），营火升级占比 4% vs 人类 80%；`CARD_FACTS` 对催化剂／计划妥当／刀刃之舞编码残缺。v2 已补 27 列特殊效果事实。
- 旧 46M run 仍是更早基线：45.09M greedy 12.15 / sampled 11.82，100 局零胜；旧 3080 Ti 100M（无 HP 默认配置）已作废。历史见 [历史进度档案](audit/progress_history.md)。

## 当前下一步：2026-12-26 状态与后续

1. **当前基准**：20M 续训（`runs/v21_2026-12-23_20m/`，两 seed）性能与行为门禁通过，记录为当前最佳整局权重/新版本性能基线；Reward2 Stage2（B1k 17.320 / D 17.787）保留为上一版本对照。20M 的旧 10 目标牌抓取率仍为 8.14%（<10% 理想线），OOC 尚未完全解决，不要据此加硬 OOC mask/战斗 merge/KL。
2. **单变量消融结论（4M）**：战斗辅助头是 B1k/D1599 增益的主要来源（aux-only B1k +0.368 显著、D1599 +0.149）；终局牌组奖励单开在 4M 对 held-out 近中性（D1599 −0.059，CI 跨 0）。不单独晋升任一单开臂；20M 组合仍是最佳。
3. **构造对局混合实验（2026-12-24 完成，不采用）**：`mech500`（+10,000 行单机制课程，1.72%）vs control（1.5M×2 seeds，从 `v2_archive_10m/best.pt`）在标准 combat test 略负（pass4 26.199% vs 26.268%，−0.069pp），整局迁移 D300/B1k/D1599 一致变差（B1k −0.173、D1599 −0.141，CI 均不跨 0）；**不采用、不 merge**。单 seed 5% `mech1500` 标准 test pass4 26.105%（control s15 26.470%）、D300 floor 7.530（control s15 7.757），5% 同样无收益；数据/脚本保留供后续改配方重测（见 [报告](audit/v21_mech_mix_combat_2026-12-24.md)）。
4. **独立 A 目标屏分档 BC 暂缓**：当前远端/本地缺少 `card_select_teacher_full_v21` 完整选择屏数据（仅有旧 `card_select_teacher_2k` 等），需先重建/补齐数据后才能跑；不伪造结果。
5. **下一轮全局长训配置已更新（2026-12-26）**：`config_v21_full.json`/`config_v21_full_cards_progress.json` 已加入四组训练初始牌组随机组合，`start_bundle_share=1.0`；评估保持真实初始牌组。下一次训练直接使用新 hash `a43e5ecf…`；若需对旧 20M 做精确 resume/对照，需保留旧配置 `ffd0c266…`，不要混用 fingerprint。
6. **规则不变**：`r_cards_need_progress=false`；日常全局长训不开 `--modifier`；正式 `config_v21*` 新训练继续带 `--seed-file` 并核对 fingerprint/manifest；当前合法新人类数据仍仅 830 局/7,704 场，不得混入旧 `A20runs` 或 AI 自主选择。

## 历史执行记录：v2 六步计划（2026-12-12）

| 步骤 | 内容 | 状态 |
|---|---|---|
| 0 | 完善 CardFacts、增加辅助选择头、v2 配置 | 完成 |
| 1 | 单卡/单遗物特殊对局，训练模型理解单卡/遗物 | fair 版旧数据已复核；**v3 手工课程 128 场全部通过 CPU gate**，尚未训练；精英版保留 |
| 2 | 搜索低战损胜局，训练抽牌/能量/格挡/buff/debuff/弃牌/保留 | 50 场标签完成，gate **11/50**、act1/2 **6/50**，质量不足；暂不作为示范数据 |
| 3 | 搜索无限局，训练卡牌/遗物联动 | 未开始，排在 2 之后 |
| 4 | 全局长训，10M checkpoint，早停，封顶 100M | **已早停（40.37M）**：B1k/D **15.067/15.523**，未超过 51M；AMD tree-k=1 已到 10.09M 并取回 |
| 5 | 按第 4 步结果做针对性训练 | **Reward2 Stage2 B1k/D 17.320/17.787 新最佳**；WLP 3M 未过 gate 已停止；卡牌奖励教师方案 2 蒸馏完成但 floor 15.00 低于 Stage2，不采用 |

判读与执行顺序：

1. 每 10M 看 A20 eval（floor、win、act1 死亡、skip、upgrades、deck）；连续平台或退化就早停，不要机械跑满 100M。
2. 候选 checkpoint 用 **B1k + D 1,599** paired 复评；B1k 是训练 seed，D 才是 held-out。只有超过旧 51M 的 **16.726 / 16.802** 才算 v2 全局长训成功。
3. 若战斗仍弱（`pass4` <42%）：回到 fair/标准 mix 课程，或提高 act2–4/精英/Boss 采样权重；搜索数据继续暂缓。
4. 若 OOC 仍弱：先做计划妥当的 RETAIN 课程 + 脚本续跑标签，修保留子策略；选择头数据随后扩充，不要只加 CardFacts。
5. 若整局 floor 不动：优先检查 skip/抓牌/营火行为，而不是继续加步数。
6. **AMD tree-k=1 对照受阻**：实例 `/workspace` 卷被训练写入拖死，当前无有效训练；重建后改用 `--out /tmp`（或关闭 episode 归档）+ `--milestone-every 10485760`，再在相同 step 比较 A20 eval（floor/win/skip/upgrades）。硬件差异（ROCm vs CUDA）作为混杂因素记录，不单独归因给 tree-k。

## 近期里程碑

| 日期 | 结果 | 详细记录 |
|---|---|---|
| 2026-12-22 | **战斗辅助头与单机制敌人课程**：受击伤害/战后 HP 两辅助头（人类 7,704 场战前标签），10 机制 × 2 场课程 20/20 tight；`combat_aux_check`、`curriculum_mechanics_check` 通过 | [战斗辅助头与机制课程](audit/v21_combat_aux_and_mechanic_curriculum_2026-12-22.md) |
| 2026-12-22 | **P0 reward 刷牌 A/B 收尾（3080 Ti）**：补齐 seed2 两臂 2M×2 + D300/B1k/D1599；progress 合并 D1599 −0.197（CI −0.476..+0.081）、B1k −0.218，出牌未减少；不采用 progress，保持 `r_cards_need_progress=false` | [P0 A/B 收尾](audit/v21_p0_reward_ab_completion_2026-12-22.md) |
| 2026-12-22 | **下一轮配置与文档同步**：`config_v21_full.json` 新增终局牌组奖励（×1.5）并更新 hash；`train_attn_bc.py` 实现中/低强度延迟收益目标屏加权；敌人退火缩放 5/6→9/10，rebuild core + 重生成 archive split/manifest + 真机回放 112 步 0 差异 | [下一轮配置变更](audit/v21_next_round_changes_2026-12-22.md) |
| 2026-12-21 | **AI 无权重自对弈复盘**：5 局实战记录与理论整理；提出血量影子价值、机制条件化、营火/战斗辅助头、延迟收益目标屏扩展和机制敌人课程优先级 | [AI 自对弈复盘](audit/ai_selfplay_reflection_2026-12-21.md) |
| 2026-12-20 | **阶段 1D 复评与 P0**：1D/seed2 5M 均未过 OOC 门禁；P0 修复（OOC mask、fingerprint、输入 manifest、强制 seed-file、cycle10）；reward 刷牌 A/B 启动，第一对结果混合、第二 seed 因实例故障未完成 | [1D 复评与 P0 记录](audit/v21_1d_eval_and_p0_2026-12-20.md) |
| 2026-12-17 | **v2.1 锁定训练第一轮（已暂停）**：阶段1A OOC全局长训失败；战斗5M archive pass4 46.7%但整局迁移−5层；DeckAttention-only R 过D300门禁（floor17.51/skip8.62%/目标聚合11.8%）但D−0.098不晋升；从R初始化5M×2，seed1完成5,111,808步、seed2 STOP于4,063,232步。全部权重/日志回收到本地 | [v2.1 训练记录](audit/v21_training_2026-12-17.md) |
| 2026-12-16 | **人类数据版本审计与 v2.1 补量**：旧 `A20runs`/`fights_a20` 退出；新 830 局/7,704 场；archive_v31 570,547 行；fullrun seeds 13,913/1,719；锁定配置与子代理验收 PASS | [数据管线与 v2.1 补量报告](audit/data_pipeline_v21_2026-12-16.md) |
| 2026-12-15 | **基础数据修复**：修复遗物时间线、楼层/Act 边界、raw/obs 与卡牌 variant 边界；修复 `1613595178.run` 遗物获取数据；重建 `human_bc_final` | [数据管线与 v2.1 补量报告](audit/data_pipeline_v21_2026-12-16.md) |
| 2026-12-14 | **v3 手工课程完成**：128 场（35 卡×2 + 17 遗物×2 + 弃牌/小刀/毒各 8），CPU 脚本 128/128 胜、109 零战损、全部 ≤3、128/128 焦点通过 | [v3 课程报告](audit/curriculum_v3_2026-12-14.md) |
| 2026-12-14 | **v3 小成本训练**：seed1 `v3_low_1p5m` test **42.27%**，seed2 复现 **41.40%**，均值 41.84%（基座 41.74），未稳定 ≥42；13.5% 负对照 41.67% | [训练测试报告](audit/v3_curriculum_training_2026-12-14.md) |
| 2026-12-14 | **v3 敏感性审计**：53/128 偏松（单卡 31%、遗物 59%、联动 46%），随机/去焦点仍能 0–2 战损；需 v3.1 收紧 | [敏感性报告](audit/curriculum_v3_sensitivity_2026-12-14.md) |
| 2026-12-14 | **v3.1 收紧课程**：105 场；正确线 105/105、88 零战损、全部 ≤3；任务口径 tight 105/105，严格 67/105；遗物保留 7/17 | [v3.1 报告](audit/curriculum_v31_2026-12-14.md) |
| 2026-12-14 | **v3.1 奖励 A/B**：control best 均值 41.45%，min-loss 42.69%（margin4，+1.24pp）；win 不变，平均 HP 17.51→17.34；strict margin0 26.0→42.7 | [A/B 报告](audit/v31_reward_ab_2026-12-14.md) |
| 2026-12-13 | **B1k/D 复评**：v2 40M **15.067/15.523**（低于 51M）；Reward2 Stage2 **17.320/17.787**，配对 +0.594/+0.985，成为新最佳 | [卡牌教师报告](audit/card_teacher_2026-12-13.md) |
| 2026-12-13 | **卡牌教师方案 1/2**：β sweep 0.1/0.3 未移动目标卡；蒸馏移动了计划妥当/催化剂等，但 floor **15.00** 低于 Stage2 17.44，不采用 | [卡牌教师报告](audit/card_teacher_2026-12-13.md) |
| 2026-12-13 | **搜索标签 50 场**：旧 46M 分层 checkpoint gate **11/50**、act1/2 **6/50**，mean search HP 22.1/31.5；质量不足 | [卡牌教师报告](audit/card_teacher_2026-12-13.md) |
| 2026-12-13 | **扩展数据 255,318 场**：10M source + 2M act_room 最佳 test **41.74%**，仍差 0.26pp 到 42；数据规模有增益 | [v2 重训计划](audit/v2_retraining_plan_2026-12-12.md) |
| 2026-12-13 | **容量评审**：4.4M 不是瓶颈，旧 4.34M 战斗可达 50.28%；暂不增容 | [容量评审](audit/capacity_review_2026-12-13.md) |
| 2026-12-13 | **AMD tree-k=1 10.09M**：A20 greedy 5M 8.11 → 10.09M 8.92；权重/日志已取回 | [v2 计划 4b](audit/v2_retraining_plan_2026-12-12.md#4b-amd-对照tree-k1启动后实例卡死待重建) |
| 2026-12-12 | **v2 全局长训启动**：`runs/silent_a20_v2_100m`，v2 战斗模型 init，100M 封顶、10M checkpoint、5M eval | [v2 重训计划](audit/v2_retraining_plan_2026-12-12.md) |
| 2026-12-12 | **v2 全局长训 20M**：A20 greedy floor 11.76（5M 7.96 / 10M 9.75 / 15M 10.67），A0 23.51；仍 0 胜，未平台 | [v2 重训计划](audit/v2_retraining_plan_2026-12-12.md) |
| 2026-12-12 | **v2 全局长训 30M**：A20 greedy 12.02（25M 12.74、20M 11.76），A0 24.81；A20 约 12 平台，A0 仍升 | 同上 |
| 2026-12-12 | **v2 全局长训 40M 早停**：A20 greedy 12.27（20M–40M 平台 11.76–12.74），A0 25.76；最终 step 40,370,176；未超过 51M | [v2 重训计划](audit/v2_retraining_plan_2026-12-12.md) |
| 2026-12-12 | **第一幕行为诊断**：skip 3–5% vs 25.6%；升级 0.10/0.05 vs 2.50；删防御 vs 删打击；能力抓取 0.09/0.17 vs 0.75；商店买攻击 | [第一幕行为分析](audit/act1_behavior_2026-12-12.md) |
| 2026-12-12 | **Reward2 对局课程启动**：`r_cards` 0.008、`r_cards_need_progress` false、`r_heal_scale` 0；10M modifier + 20M A20，init v2 40M | [v2 计划 4c](audit/v2_retraining_plan_2026-12-12.md#4c-reward2-对局课程运行中) |
| 2026-12-12 | **Reward2 Stage 1 完成**：A20 greedy 13.08（v2 40M 12.27），skip 10.4%（6.6%），upgrades 0.47；A0 27.75；Stage 2 已接续 | 同上 |
| 2026-12-12 | **WLP/能力牌 RETAIN 课程/标签**：672 场景、353 脚本 RETAIN 屏、553 合并屏；`train.py` 支持 RETAIN + `--select-bc`；3M 战斗 + 5M 全程排队 | [v2 计划 4d](audit/v2_retraining_plan_2026-12-12.md#4d-计划妥当能力牌-retain-课程与脚本标签已生成排队) |
| 2026-12-12 | **Reward2 Stage 2 完成**：A20 greedy 13.89（v2 40M 12.27），A0 29.10，仍 0 胜；WLP 3M 战斗课程已启动 | [v2 计划 4c](audit/v2_retraining_plan_2026-12-12.md#4c-reward2-对局课程运行中) |
| 2026-12-12 | **WLP 3M 战斗课程完成**：val win 100%、pass4 0.609–0.625、HP 10.8 vs 人类 6.75；邪教徒 0.81–0.875、大颚虫 0.54；5M 全程运行中 | [v2 计划 4d](audit/v2_retraining_plan_2026-12-12.md#4d-计划妥当能力牌-retain-课程与脚本标签已生成排队) |
| 2026-12-12 | 发现 milestone 判定 bug：`--milestone-every 10000000` 永不命中；已手动备份 `w0010M.pt`（10.6M），watcher 守护 20M+ | 同上 |
| 2026-12-12 | **AMD tree-k=1 对照启动后实例卡死**：`/workspace` 卷被训练写入拖死，进程停止，待重建；smoke 2,360–2,388 sps | [v2 重训计划 4b](audit/v2_retraining_plan_2026-12-12.md#4b-amd-对照tree-k1启动后实例卡死待重建) |
| 2026-12-12 | v2 fair mix 15M：官方 test pass4 **37.7%**、val 39.2%；仍低于 46M 45.5% | 同上 |
| 2026-12-12 | v2 fair mix 5M：官方 test pass4 **36.4%** | 同上 |
| 2026-12-12 | v2 fair 单卡 2M：旧数据合成 test pass4 **72.7%**（后经复核 test 以遗物为主；`i+1` 修正造成 raw/obs 错位，已回退） | 同上 |
| 2026-12-12 | v2 架构落地：CardFacts v2（27 列 × 30 卡，87 列）、选择头、`config_v2.json` | 同上 |
| 2026-12-12 | 搜索 pilot：全 act gate **2/10**、act1/2 **0/10**，暂缓第 2 步 | 同上 |
| 2026-12-11 | **HP 定价 5M：B1k +0.627、D +0.837，新基线 hp10@51M** | [HP 定价与 OOC 报告](audit/hp_pricing_and_ooc_2026-12-11.md) |
| 2026-12-11 | HP 续训 5M 到 56.2M：无增量（56 vs 51 −0.287/−0.233），保留 51M | 同上 |
| 2026-12-11 | 混合路由 B1k −0.369、OOC 硬规则 −1.10 ~ −3.85；战斗专训线与硬 OOC 规则停止 | 同上 |
| 2026-12-11 | OOC 诊断：拒绝灵动步法／催化剂／计划妥当；营火升级 4% vs 80%；`CARD_FACTS` 部分卡残缺 | 同上 |
| 2026-12-11 | 分层 2M + 续训 2M：test pass4 0.4822、HP 15.05；ELITE .2590 / BOSS .1710 | [战斗专项方案 2.11](audit/combat_training_next_steps_2026-12-10.md#211-分层--固定种子-2m2026-12-11-启动) |
| 2026-12-11 | 5M 战斗专训 test pass4 0.4835 vs 0.4550（+2.85pt），增益仅 act1 普通战 | [战斗专项方案 2.10](audit/combat_training_next_steps_2026-12-10.md#210-5m-正式训练结果2026-12-11) |
| 2026-12-10 | 新默认配置 A20 run 停在 46.79M；最终可恢复 checkpoint 46.01M | [历史进度档案](audit/progress_history.md) |
| 2026-12-09 | UCloud 4090 全功能基准 4,653 步/秒 | [4090 基准](audit/ucloud_4090_benchmark_2026-12-09.md) |

## 项目约束速查

- 训练只从公开 observation 决策；不得把 seed、RNG 计数器或隐藏抽牌顺序输入模型。
- 改模拟器核心必须更新 `sim/CORE_VERSION`、重编译、同步运行产物，并重生成旧存档后做真机回放回归；训练期间不要改核心或另开 GPU 训练。
- `RunningNorm` 只在每轮 PPO 更新之后更新。当前 v2.1 正式整局训练默认使用 `config_v21_full.json`（`train.py` 自动加载；`--config ''` 仅回退历史 `config.json` 基线）；战斗专项默认使用 `config_v21_combat.json`；`--config` 仅用于明确 A/B，并在 run 目录记录变体。
- 环境构建、训练命令、显存调参与检查清单见 [操作手册](OPERATIONS.md)；稳定工作规则见 [AGENTS.md](AGENTS.md)。

## 文档入口

- [审计与实验报告索引](audit/README.md)
- [v2.1 下一轮配置变更与评估（2026-12-22）](audit/v21_next_round_changes_2026-12-22.md)
- [P0 reward 刷牌 A/B 收尾记录（2026-12-22）](audit/v21_p0_reward_ab_completion_2026-12-22.md)
- [战斗辅助头与单机制敌人课程（2026-12-22）](audit/v21_combat_aux_and_mechanic_curriculum_2026-12-22.md)
- [当前人类参考与行为基线（830局重算）](audit/human_data_830_stats_2026-12-19.md)
- [数据管线与 v2.1 补量报告（当前）](audit/data_pipeline_v21_2026-12-16.md)
- [v2 重训计划（历史执行记录）](audit/v2_retraining_plan_2026-12-12.md)
- [卡牌奖励教师实验（方案 1/2）](audit/card_teacher_2026-12-13.md)
- [v3 手工单卡/遗物/联动课程](audit/curriculum_v3_2026-12-14.md)
- [v3 课程小成本训练测试](audit/v3_curriculum_training_2026-12-14.md)
- [v3 课程敏感性审计](audit/curriculum_v3_sensitivity_2026-12-14.md)
- [v3.1 收紧课程](audit/curriculum_v31_2026-12-14.md)
- [v3.1 奖励 A/B](audit/v31_reward_ab_2026-12-14.md)
- [容量评审](audit/capacity_review_2026-12-13.md)
- [HP 定价与 OOC 报告（上一基线）](audit/hp_pricing_and_ooc_2026-12-11.md)
- [战斗专项方案（已收口）](audit/combat_training_next_steps_2026-12-10.md)
- [历史进度时间线](audit/progress_history.md)
- [历史架构设计草案](PLAN.md)
