# 项目进度：静默猎手 A20 Transformer

最后更新：2026-12-11

> 当前状态唯一入口。完整实验时间线见 [历史进度档案](audit/progress_history.md)；当前训练建议见 [A20 战斗专项方案](audit/combat_training_next_steps_2026-12-10.md)。

## 当前结论

- 3080 Ti 新默认配置 A20 训练已按用户决定在 **46,792,704 步完成并停止**，不再补齐计划中的剩余步数。最后 checkpoint 为 **46,006,272 步**，产物位于 `sts-lightspeed-toolkit/runs/silent_a20_next_3080ti_cards_50m/`。
- 本轮使用当前默认奖励配置，包含 HP、遗物、卡牌、无进展和人类 HP shaping，启用 modifier、BC prior 0.02、W。实际配置以 checkpoint `training` 字段为准。
- 最新固定评估发生在 **45,088,768 步**，每档 100 局：A20 sampled/greedy **11.82/12.15**，A0 **24.88/25.91**，均 0 胜。该评估使用训练协议中的 BC prior，不是最终 checkpoint 的 raw 复评。
- 旧 3080 Ti 100M run 使用替换前无 HP 的默认配置，已作废；只保留为历史记录，不作为基线或热启动来源。详见 [报告](audit/3080ti_100m_training_2026-12-10.md)。

## 下一步：A20 战斗专项

1. **1M 诊断**（`runs/silent_a20_combat_cards_46m_probe`）：test `pass4` **0.4739** vs 基线 0.4550（+1.88pt），HP 15.72 vs 15.94。增益集中在普通战；ELITE/BOSS 没有改善，act3/4 略退化。
2. **5M 正式训练已完成**（`runs/silent_a20_combat_cards_46m_5m`，2026-12-11 03:15–03:46 UTC，3.1k sps）：val `pass4` 1M 0.4598 → 2M 0.4618 → 3M 0.4700 → 4M 0.4770 → 5M **0.4808**；HP 15.81 → 15.44。
3. 5M test 6,852：`pass4` **0.48351**，HP **15.596**，win 0.8125；act1 **0.5312**（4,814）/ act2 **0.3311**（743）/ act3 **0.4554**（1,010）/ act4 **0.1754**（285）；MONSTER **0.6144** / ELITE **0.2338** / BOSS **0.1414**。整体比 46M test 基线 +2.85pt / −0.34 HP，比 1M probe +0.96pt；增益几乎全在 act1 普通战，精英/Boss 未改善（点估计略低于基线，按样本量未达显著）。
4. **按预注册 gate，5M 不通过**：+4 门槛要求整体 ≤9.46 HP（当前 15.60），`pass4` 要 70–80%（当前 48.4%）。**不 merge 回 46M，不启动 B 整局阶段**。下一层是 act×房型加权/分层采样（尤其 ELITE/BOSS 和 act2–4）与固定 RNG seed + 1–2M 早停，而不是继续拉长训练或再加 HP 惩罚。
5. **分层 + 续训已完成**：2M `strat2m` best.pt test **0.47534 / HP 15.386**（ELITE .2576、BOSS .1658、act3 .4960、act4 .2281）；从该 best 续训 2M（seed 20261212）后 **best.pt test 0.48219 / HP 15.047 / win .8294**，act1 .5137 / act2 .3311 / act3 .5139 / act4 .2316，MONSTER .6001 / ELITE .2590 / BOSS .1710。对比 5M（0.48351 / 15.596 / ELITE .2338 / BOSS .1414）：整体仅 −0.13pt，但 HP、win、act3/4、精英/Boss 全部更好；**当前最佳候选是 `runs/silent_a20_combat_cards_46m_strat2m_cont/best.pt`**。+4 gate 仍未过（15.05 vs 9.46，pass4 48.2%），暂不 merge；若做 B 整局，先跑 B1k paired 诊断。
6. **5M 续训完成，新最佳**（`runs/silent_a20_combat_cards_46m_strat_cont5m`，seed 20261213）：val best 4.06M .4826；test **0.49168 / HP 14.788 / win .8363**，act1 .5214 / act2 .3553 / act3 .5248 / act4 .2281，MONSTER .6093 / ELITE **.2719** / BOSS **.1761**。对比旧 5M（0.48351 / HP 15.596 / ELITE .2338 / BOSS .1414）：整体 +0.82pt、HP −0.81、act3 +6.9pt、ELITE +3.8pt、BOSS +3.5pt。+4 gate 仍未过（14.79 vs 9.46，pass4 49.2%）。
7. **10M 量级续训完成/早停**（`runs/silent_a20_combat_cards_46m_strat_cont10m`，seed 20261214）：val best 相对 1.048M `.48706`，之后 4 次无改善，早停于相对 3.01M（绝对链约 10.5M 步）。**best.pt test 0.50277 / HP 14.526 / win .8339**：act1 .5320 / act2 .3647 / act3 .5307 / act4 .2702；MONSTER .6204 / ELITE **.2827** / BOSS **.1877**。对比上一 5M best（0.49168 / 14.788 / ELITE .2719 / BOSS .1761）：整体 **+1.11pt**、HP −0.26，几乎所有分桶改善。**单场指标上的最佳候选**。
8. **B1k 整局 paired 诊断失败，不 merge**：同一 1,000 个 B seed、A20 greedy，46M baseline mean floor **16.099** vs merged 10M best **15.429**，paired delta **−0.670**，95% CI **[−1.119, −0.221]**；296 好 / 364 差 / 340 持平。merged 的 act1 死亡 693 vs 651，act2 到达 302 vs 345，skip 率 **2.9% vs 7.7%**（更倾向抓牌）。连训练 seed 都退化，说明单场 PPO 权重直接替换会破坏整局 OOC/抓牌策略。
9. **融合权重整局续训 5M 已测试**（`runs/silent_a20_next_3080ti_cards_50m_strat10m_merge5m_20261211`，resume 46M 后到 51.1M）：B1k paired 46M baseline **16.099** vs fused **16.214**，delta **+0.115**，95% CI **[−0.398, +0.628]**，375 好 / 370 差 / 255 持平；act1 死亡 664 vs 651，act2 332 vs 345，skip 6.4% vs 7.7%。5M 全局长训把 −0.67 层修回到**与 46M 无统计差异**，但没有正收益；因此 46M 仍是主模型，fused 权重只作为“融合修复”证据保留。

**战斗专项工具/数据已就绪（2026-12-11）**：`combat_env.py`/`train_combat.py` 已有绝对 HP、`pass4`、按 act/room/encounter 分组和逐场完整 held-out 评估（`--split-json`）；46M 场景库为 536,545 场，混数据 66,055 场（80/20，seed-disjoint，train/val/test seed 交集 0）。46M 同一 test split 的基线：`pass4 0.45549`、HP 15.918 vs 人类 5.463；act1 0.4821（4,814）/ act2 0.3378（743）/ act3 0.4842（1,010）/ act4 0.2105（285）；MONSTER 0.5683 / ELITE 0.2424 / BOSS 0.1568。5M 相对基线只在 act1 +4.9pt、MONSTER +4.6pt；act2/3/4 与 ELITE/BOSS 点估计均未改善（降幅在各自样本量下未达显著）。B/D 整局种子文件已生成：B 14,674（B-only 约 2.3M 步上限）、D 1,599；5M 需 `--cycle-to`。工具与数据细节见战斗专项方案 2.4–2.10。seed pool / `--seed-file` / 保留 Adam 的 merge 工具已通过端到端测试（绑定重编译、replay `reproduces: yes`）；旧 combat checkpoint 与当前 obs 不兼容。仍有缺口：elite/Boss 加权采样、act/encounter 分层、turns/truncation 的完整分桶报告；评估通过前不把单场指标当最终效果。

## 近期里程碑

| 日期 | 结果 | 详细记录 |
|---|---|---|
| 2026-12-11 | 分层 2M + 续训 2M：test pass4 0.4822、HP 15.05；ELITE .2590 / BOSS .1710 / act3 .5139 / act4 .2316，均优于 5M；+4 gate 仍不过 | [战斗专项方案 2.11](audit/combat_training_next_steps_2026-12-10.md#211-分层--固定种子-2m2026-12-11-启动) |
| 2026-12-11 | 5M 战斗专训 test pass4 0.4835 vs 0.4550（+2.85pt），增益仅 act1 普通战；ELITE/BOSS 未改善，gate 不通过，暂不 merge | [战斗专项方案 2.10](audit/combat_training_next_steps_2026-12-10.md#210-5m-正式训练结果2026-12-11) |
| 2026-12-11 | 战斗 +4/pass4/完整评估、seed-disjoint 混数据、B/D 整局种子文件就绪；46M 基线 pass4 0.455 | [战斗专项方案](audit/combat_training_next_steps_2026-12-10.md) |
| 2026-12-10 | 新默认配置 A20 run 停在 46.79M；最终可恢复 checkpoint 46.01M | [历史进度档案](audit/progress_history.md) |
| 2026-12-10 | 3080 Ti 旧默认配置 100M run 作废 | [旧 run 报告](audit/3080ti_100m_training_2026-12-10.md) |
| 2026-12-09 | UCloud 4090 全功能基准 4,653 步/秒 | [4090 基准](audit/ucloud_4090_benchmark_2026-12-09.md) |
| 2026-12-07 | 首轮战斗专项表明 AI 自身场景比人类后期牌组更匹配，但固定场景存在过拟合 | [历史进度 1.17](audit/progress_history.md#117-战斗专项场景接口人类战前状态与战斗-ppo-2026-12-07) |

## 项目约束速查

- 训练只从公开 observation 决策；不得把 seed、RNG 计数器或隐藏抽牌顺序输入模型。
- 改模拟器核心必须更新 `sim/CORE_VERSION`、重编译、同步运行产物，并重生成旧存档后做真机回放回归；训练期间不要改核心或另开 GPU 训练。
- `RunningNorm` 只在每轮 PPO 更新之后更新。新训练使用默认 `config.json`，启动前和 checkpoint 中核对实际 `r_*` 配置。
- 环境构建、训练命令、显存调参与检查清单见 [操作手册](OPERATIONS.md)；稳定工作规则见 [AGENTS.md](AGENTS.md)。

## 文档入口

- [审计与实验报告索引](audit/README.md)
- [当前战斗专项方案](audit/combat_training_next_steps_2026-12-10.md)
- [历史进度时间线](audit/progress_history.md)
- [历史架构设计草案](PLAN.md)
