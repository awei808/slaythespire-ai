# 项目进度：静默猎手 A20 Transformer

最后更新：2026-12-12

> 当前状态唯一入口。v2 重训计划、数据与执行细节见 [v2 重训计划](audit/v2_retraining_plan_2026-12-12.md)；上一基线（hp10@51M）与 OOC 诊断见 [HP 定价与 OOC 报告](audit/hp_pricing_and_ooc_2026-12-11.md)；完整实验时间线见 [历史进度档案](audit/progress_history.md)。

## 当前结论

- **v2 重训线进行中**：新架构（CardFacts v2 87 列 + 辅助选择头）+ 单卡/遗物课程 + 从零训练；旧 46M/51M 只作基线，不 init、不 merge、不做 KL。
- **单卡 fair 课程可学**：1,152 场（35 张卡 + 17 个遗物 × 普通遭遇 × 16 seeds），2M 预训练合成 test `pass4` **72.7%**；同一模型在标准 mix test 只有 30.7%。
- **混合续训 15M**：标准 mix train 52,635 场 + fair 1,152 场；官方 test `pass4` **36.4% → 37.7%**，val **39.2%**；仍低于旧 46M 基线的 45.5%。
- **第 2 步搜索 pilot 暂缓**：低人类战损场景 1-ply 搜索 gate 全 act **2/10**、act1/2 **0/10**；按预注册规则，combat `pass4` ≥42% 才恢复搜索数据生成。
- **v2 全局长训运行中**：`runs/silent_a20_v2_100m`（3080 Ti，tree-k=4），从 `runs/v2_fair_mix_15m/weights.pt` init，`config_v2.json` + 选择头辅助数据，100M 封顶、每 10M checkpoint、每 5M eval、可早停。
- **v2 全局长训 20M–40M 趋势与早停**：A20 greedy eval floor 5M **7.96** → 10M **9.75** → 15M **10.67** → 20M **11.76** → 25M **12.74** → 30M **12.02** → 35M **12.11** → 40M **12.27**；A0 greedy 23.51 → 25.76。A20 在 **12–12.7 平台** 20M 步，40M 仍 ≤12.5，按预注册规则在 **40,370,176 步早停**；仍 0 胜。最终 `weights.pt` step 40,370,176，`milestones/w0010M–w0040M` 均已保存。v2 全局长训**未超过 51M 基线**（51M B1k floor 16.726 / D 16.802），不采用。
- **AMD tree-k=1 对照受阻**：`runs/silent_a20_v2_100m_notree_amd`（Radeon Cloud，ROCm 7.2，48GB）启动后，训练写入 `episodes.jsonl` 把实例 `/workspace` 卷拖死；Jupyter API/内核/`tail` 全部超时，进程已停止，**当前 AMD 侧没有有效训练**。smoke 曾达 2,360–2,388 步/秒。重建实例后应改用 `--out /tmp`（或关闭 episode 归档）并 `--milestone-every 10485760`。硬件不同（ROCm vs CUDA），即使跑通也不是纯 tree-k 因果对照。
- **第一幕行为诊断（v2 40M / 51M vs 人类心脏胜局）**：模型 skip **3.1–4.8%** vs 人类 **25.6%**；营火升级 **0.10/0.05 次/局** vs 人类 **2.50**（升级占比 4%/2% vs 84%）；删牌 0.38/0.49 vs 0.72，且模型删防御、人类删打击；能力牌抓取 0.09/0.17 vs 0.75；商店买攻击，人类买能力/遗物；第一幕普通战 6.46/6.29 vs 4.82、精英 1.41/1.33 vs 2.09。**v2 40M 没有修复 OOC 估值**，行为与 51M 同型，部分延迟收益卡更差。
- **WLP/能力牌 RETAIN 课程与脚本标签**：`tools/retain_curriculum.py` 生成 **672 个 fair 场景**和 **353 个脚本 RETAIN 屏**；`train.py` 接受 RETAIN 标签，新增 `--select-bc` 对策略 logits 做脚本标签 cross-entropy；CPU smoke 通过（`select_bc_loss` 1.04→0.40）。合并数据集 `runs/card_select_wlp_discard` = 200 DISCARD + 353 RETAIN。**3M 战斗课程完成**：val win 100%、`pass4` **0.609–0.625**、HP 损失 10.8（人类 6.75）；邪教徒 0.81–0.875、大颚虫 0.54；最佳 `best.pt` 在 2.1M（0.625）。**5M 全局长训运行中**（reward2 + `--select-bc 0.1`），之后自动 RETAIN probe。**缺口**：全局长训的卡牌奖励仍不会主动抓计划妥当/能力牌。
- **Reward2 对局课程**：`config_v2_reward2.json` 把 `r_cards` 0.004→**0.008**、`r_cards_need_progress` true→**false**（出牌即计奖）、`r_heal_scale` 0.5→**0**（取消回血奖励）。**Stage 1 完成（10.09M）**：A20 greedy **13.08**（v2 40M 12.27）、skip **10.4%**（6.6%）、upgrades 0.47（0.41）、deck 19.94；A0 greedy **27.75**（25.76）。行为上 skip 8.4%/6.3%（仍远低于人类 25.6%），营火升级 **0.05/局、2%**（无改善），毒雾 30.2%、余像 30% 上升，但灵动步法/催化剂/计划妥当/爆发/杂技/战术大师仍 **0%**，商店仍以攻击为主。**奖励 shaping 单独不足以修 OOC 估值**；**Stage 2 完成（20.05M）**：A20 greedy **13.89**（5.1M 13.43 / 10.1M 12.70 / 15.1M 13.06）、A0 **29.10**；skip 8–9%、upgrades 0.6、deck 20.8；仍 0 胜。相对 v2 40M **+1.62** A20 floor，但远低于 51M（B1k 16.726）；营火升级/延迟收益牌仍未修复。**WLP 3M 战斗课程已启动**（672 场景，train/val/test 528/64/80）。
- **上一最佳整局基线仍是 hp10@51M**（`runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights_51m_best.pt`）：B1k 1,000 seeds **16.726 vs 16.099（+0.627，[+0.130,+1.124]）**；D 1,599 held-out **16.802 vs 15.965（+0.837，[+0.452,+1.221]）**。从 51.1M 再续 5M 到 56.2M 无增量（56 vs 51 **−0.287/−0.233**，不显著且行为回退），56M 不采用。
- **战斗专训混合路由 B1k −0.369**；营火/人类卡硬规则 **−1.10 ~ −3.85**；两条线均已停止。不要继续 HP 加权、战斗 merge、KL 战斗训练或硬 OOC 规则。
- **OOC 诊断**：模型系统性拒绝灵动步法／催化剂／计划妥当等延迟收益卡（0–0.7% vs 人类 58–78%），营火升级占比 4% vs 人类 80%；`CARD_FACTS` 对催化剂／计划妥当／刀刃之舞编码残缺。v2 已补 27 列特殊效果事实。
- 旧 46M run 仍是更早基线：45.09M greedy 12.15 / sampled 11.82，100 局零胜；旧 3080 Ti 100M（无 HP 默认配置）已作废。历史见 [历史进度档案](audit/progress_history.md)。

## 下一步：v2 六步计划

| 步骤 | 内容 | 状态 |
|---|---|---|
| 0 | 完善 CardFacts、增加辅助选择头、v2 配置 | 完成 |
| 1 | 单卡/单遗物特殊对局，训练模型理解单卡/遗物 | 完成 fair 版；精英版保留 |
| 2 | 搜索低战损胜局，训练抽牌/能量/格挡/buff/debuff/弃牌/保留 | pilot 完成，暂缓到 combat pass4 ≥42% |
| 3 | 搜索无限局，训练卡牌/遗物联动 | 未开始，排在 2 之后 |
| 4 | 全局长训，10M checkpoint，早停，封顶 100M | **已早停（40.37M）**：A20 平台 ~12.3，未超过 51M；AMD tree-k=1 对照受阻 |
| 5 | 按第 4 步结果做针对性训练 | **Reward2 Stage 2 + WLP RETAIN 课程排队**：Stage 2 后自动跑 3M 战斗课程 + 5M 全局长训；看 WLP 抓取/保留与 floor |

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
| 2026-12-12 | v2 fair 单卡 2M：合成 test pass4 **72.7%**，标准 mix test 30.7% | 同上 |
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
- `RunningNorm` 只在每轮 PPO 更新之后更新。新训练使用默认 `config.json`；v2 使用 `config_v2.json` 并在 run 目录记录变体；`--config` 只用于明确 A/B。
- 环境构建、训练命令、显存调参与检查清单见 [操作手册](OPERATIONS.md)；稳定工作规则见 [AGENTS.md](AGENTS.md)。

## 文档入口

- [审计与实验报告索引](audit/README.md)
- [v2 重训计划（当前）](audit/v2_retraining_plan_2026-12-12.md)
- [HP 定价与 OOC 报告（上一基线）](audit/hp_pricing_and_ooc_2026-12-11.md)
- [战斗专项方案（已收口）](audit/combat_training_next_steps_2026-12-10.md)
- [历史进度时间线](audit/progress_history.md)
- [历史架构设计草案](PLAN.md)
