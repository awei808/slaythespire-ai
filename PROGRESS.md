# 项目进度：静默猎手 A20 Transformer

最后更新：2026-12-11

> 当前状态唯一入口。完整实验时间线见 [历史进度档案](audit/progress_history.md)；当前训练建议见 [A20 战斗专项方案](audit/combat_training_next_steps_2026-12-10.md)。

## 当前结论

- 3080 Ti 新默认配置 A20 训练已按用户决定在 **46,792,704 步完成并停止**，不再补齐计划中的剩余步数。最后 checkpoint 为 **46,006,272 步**，产物位于 `sts-lightspeed-toolkit/runs/silent_a20_next_3080ti_cards_50m/`。
- 本轮使用当前默认奖励配置，包含 HP、遗物、卡牌、无进展和人类 HP shaping，启用 modifier、BC prior 0.02、W。实际配置以 checkpoint `training` 字段为准。
- 最新固定评估发生在 **45,088,768 步**，每档 100 局：A20 sampled/greedy **11.82/12.15**，A0 **24.88/25.91**，均 0 胜。该评估使用训练协议中的 BC prior，不是最终 checkpoint 的 raw 复评。
- 旧 3080 Ti 100M run 使用替换前无 HP 的默认配置，已作废；只保留为历史记录，不作为基线或热启动来源。详见 [报告](audit/3080ti_100m_training_2026-12-10.md)。

## 下一步：A20 战斗专项

1. 以本轮 checkpoint 为起点，优先从本轮归档提取真实 vanilla A20 模型战前场景；先核对 act、普通/精英/Boss、encounter 和 run 覆盖。
2. 补足逐场完成的 held-out 战斗评估和绝对 HP / `pass4` 指标，再做 **0.5–1M 步诊断**。
3. 当前 HP 门槛为净 HP 损失不高于同 encounter/act 人类均值 + **4 HP/战**。药水不设门槛，只记录使用量；单场奖励仍保留小药水成本。
4. 诊断通过后再安排 **5–10M 步**正式训练。A20 全局固定种子评估用于最终 gate；777/10777 与全新 held-out D 不得进入训练。翻旧种子做整局再训练只作为 training-set 曲线，不代表泛化。

**战斗专项工具/数据已就绪（2026-12-11）**：`combat_env.py`/`train_combat.py` 已有绝对 HP、`pass4`、按 act/room/encounter 分组和逐场完整 held-out 评估（`--split-json`）；46M 场景库为 536,545 场，混数据 66,055 场（80/20，seed-disjoint，train/val/test seed 交集 0）。46M 在新 test 6,852 场的基线：`pass4 0.455`，act1 0.483 / act2 0.338 / act3 0.480 / act4 0.207；MONSTER 0.568 / ELITE 0.240 / BOSS 0.158，HP 损失 15.94 vs 人类 5.46。B/D 整局种子文件已生成：B 14,674（B-only 约 2.3M 步上限）、D 1,599；5M 需 `--cycle-to`。工具与数据细节见战斗专项方案 2.4–2.7。seed pool / `--seed-file` / 保留 Adam 的 merge 工具已通过端到端测试（绑定重编译、replay `reproduces: yes`）；旧 combat checkpoint 与当前 obs 不兼容，必须从 46M 重新做 combat 专训。仍有缺口：act/encounter 加权、药水/truncation 的完整报告；评估通过前不把单场指标当最终效果。

## 近期里程碑

| 日期 | 结果 | 详细记录 |
|---|---|---|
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
