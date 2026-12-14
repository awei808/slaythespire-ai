# AGENTS.md — 工作区约定

本仓库用于训练《杀戮尖塔 1》静默猎手 A20 Transformer Agent。当前状态和下一步见 [PROGRESS.md](PROGRESS.md)；命令、构建和硬件操作见 [OPERATIONS.md](OPERATIONS.md)；实验报告索引见 [audit/README.md](audit/README.md)；怪物／遗物／卡牌中英文对照与强制中文化规则见 [GLOSSARY.md](GLOSSARY.md)。

## 工作区结构

| 路径 | 内容 |
|---|---|
| `sts-lightspeed-toolkit/sim/` | C++ 模拟器；核心版本记录在 `sim/CORE_VERSION` |
| `sts-lightspeed-toolkit/bindings/sts_rl/` | VecEnv、奖励、回放和环境检查 |
| `sts-lightspeed-toolkit/examples/silent_a20/` | Agent、整局训练器、战斗专项工具 |
| `sts-lightspeed-toolkit/verify/` | 模拟器、分叉、紧凑 token、静态路径、奖励和战斗场景检查 |
| `sts-lightspeed-toolkit/runs/` | 训练与评估产物 |
| `data/sts_human/` | SlayTheData 人类 A20 数据及派生战斗场景 |
| `audit/` | 研究、审查和实验报告 |
| `truth/` | 真机副本、profile、mods；禁止删除 |
| `.git-backup/` | 合并前 toolkit/sim 的 git 与 bundle；禁止删除 |
| `GLOSSARY.md` | 怪物／遗物／卡牌中英文对照表；结论中的名称必须按此中文化 |

## 不可违反的约束

1. **不要删除 `.workbuddy/`、`truth/` 或 `.git-backup/`。**
2. **改模拟器核心**（`sim/src/`、`sim/include/`）后，更新 `sim/CORE_VERSION`、重编译并同步 `build/core/Release/` 产物；旧核心存档需重生成，再做真机回放回归。
3. **只改绑定层**（`sim/bindings/sts_env.cpp`）时，重编译并同步 pyd；旧存档仍有效，但需用 `python -m sts_rl.replay` 确认 `reproduces: yes`。
4. **训练期间不要改模拟器核心，也不要并行启动第二个 GPU 训练进程。** 显存有限，核心版本变化会使同一 run 的存档不一致。
5. **模型输入只能使用公开 observation。** 不加入 seed、RNG 计数器或隐藏抽牌堆顺序；搜索通过 chance node 处理随机性。
6. Agent 中的 `no_unpick()` 必须保留，避免零成本重复勾选导致卡死。
7. `RunningNorm` 只在一个 PPO iteration 更新完成后更新统计量；采样途中更新会让新旧 logp 使用不同归一化。
8. **正式整局训练用默认 `config.json`。** 启动前核对 `r_hp_by_act` 等配置键，训练后以 `weights.pt["training"]` 核实实际配置；`--config` 仅用于明确 A/B，并在 run 目录记录变体。
9. 评估只使用 `log.jsonl` 中带 `eval` 的行；按 `asc` 区分 A0/A20。带 start-card/thin 处理的训练对局不等于真实初始牌组胜率。
10. 模型前向有改动时运行 `verify/compact_check.py` 和 `verify/static_check.py`； sim 或绑定改动还要按本文件第 2、3 条做回归。
11. **每轮结论中出现的怪物、遗物、卡牌名一律按 [GLOSSARY.md](GLOSSARY.md) 换成简体中文。** 以游戏官方简中译名为准（如 `Footwork`→灵动步法、`Well-Laid Plans`→计划妥当、`The Champ`→第一勇士）；不得音译或自造译名。代码标识符／日志原文用反引号保留原样，但同一句的叙述性名称仍用中文；未收录名称先核实并补录词表再使用。

## 关键已确认事实

- Neow 惩罚实现为 `curHp -= curHp / 10 * 3`；模拟器能力求值顺序已通过真机实测确认，不要重复按错误假设修改。
- `Env` 是纯值类型，`VecEnv.fork` 拷贝相互独立；`verify/fork_check.py` 守护 `(seed, actions)` 可重放不变量。
- `control 20` 的 `FAIL` 是故意注入泄漏的对照；以末尾 `control 2: caught` 为判定。正常 `check` 应为 OK。
- 真机回放依赖 Steam、ModTheSpire、BaseMod 和 CommunicationMod；Fast Mode 保持开启。测试用 `--delay 0`。
- 新训练配置基准、历史硬件测量和 CUDA Graphs 细节请查 [OPERATIONS.md](OPERATIONS.md) 与 [PROGRESS.md](PROGRESS.md)，不要把历史基准当当前 run 状态。

## 当前状态

v2 重训线进行中：新架构 **CardFacts v2（87 列）+ 辅助选择头**，旧 46M/51M 只作基线，不 init、不 merge、不做 KL。单卡 fair 旧数据 test 以遗物为主（旧 72.7% 不代表卡牌理解）；后来按 observation 把 raw 索引改成 `i+1` 又造成 raw/obs 错位，现已回退。**v3 手工课程已生成 128 场**：CPU 脚本 **128/128 胜、109 零战损、全部 ≤3、128/128 焦点通过**；小成本训练 seed1 `runs/v3_low_1p5m` 标准 combat test **42.27%**（基座 41.74），seed2 复现 **41.40%**，均值 **41.84%**，**未稳定达到 ≥42%**；高比例 13.5% 负对照 41.67%。**敏感性审计 53/128 偏松**（单卡 31%、遗物 59%、联动 46%），随机/去焦点仍能 0–2 战损；扩量前需 v3.1 收紧容错。**v3.1 已收紧到 105 场**：正确线 105/105、88 零战损、全部 ≤3；任务口径 tight 105/105，严格“随机全坏+对照坏” 67/105；遗物保留 7/17。v3.1 奖励 A/B（margin4）：控制 best 均值 41.45%，逼最小战损 42.69%（+1.24pp）；win 不变，平均 HP 17.51→17.34，0 战损 13.7%→14.2%，HP≤3 25.2%→26.2%；strict margin0 26.0%→42.7%。课程本身控制组低于基座，增益归因奖励；平均 HP 仅小幅下降，存在“压 pass4 线”而非全面最小战损。v2 15M 标准 test **37.7%**，扩展 archive 数据 10M source + 2M act_room 到 **41.74%**。**v2 40M 已早停**（40,370,176 步，A20 12.27）；B1k/D **15.067/15.523**，低于旧 51M。**Reward2 Stage2**（从 40M 续训 30M）B1k/D **17.320/17.787**，配对 **+0.594/+0.985**，超过旧 51M，成为新最佳。低战损搜索 v2 pilot 2/10、act1/2 0/10；旧 46M 分层 50 场 **11/50**、act1/2 **6/50**，仍弱。AMD tree-k=1 已跑到 **10.09M**（A20 8.92，5M 8.11），权重/日志已取回；实例可销毁，ROCm/CUDA 差异仍为混杂因素。

Reward2 对局课程已完成：`config_v2_reward2.json` 把 `r_cards` 0.004→0.008、`r_cards_need_progress` true→false、`r_heal_scale` 0.5→0；Stage 1 `runs/v2_reward2_mod_10m`（10M，modifier）→ Stage 2 `runs/v2_reward2_a20_20m`（20M，纯 A20）。Stage 2 raw B1k/D **17.320/17.787**，是新最佳整局基线；100 局训练 eval 13.89 不能与 B1k/D 混比。

**WLP/能力牌 RETAIN 课程已完成但未过 gate**：3M 战斗课程 val `pass4` 0.609–0.625；5M 全局 A20 12.07、RETAIN probe 17/20 仍 slot 0，WLP 线已停止；卡牌奖励教师方案 1 判负、方案 2 蒸馏 floor 15.00 低于 Stage2，均不采用，下一步只考虑 0.02–0.05 低权重软标签 A/B（方案 3 暂不执行）。

上一最佳（现第二）整局基线是 **hp10@51M**（`runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights_51m_best.pt`，51,118,080 步；默认 config 只改 `r_hp_by_act [1.0,0.4,0.15,0.05]`）：B1k **+0.627 [+0.130,+1.124]**、D 1,599 **+0.837 [+0.452,+1.221]**；56.2M 续训无增量（−0.287/−0.233），56M 不采用；Reward2 Stage2 已超过它（17.320/17.787）。战斗专训混合路由 B1k **−0.369**、营火/人类卡硬规则 **−1.10 ~ −3.85**，两条线均已停止。OOC 诊断显示模型拒绝灵动步法／催化剂／计划妥当等延迟收益卡（0–0.7% vs 人类 58–78%），营火升级 4% vs 80%，且旧 `CARD_FACTS` 对催化剂／计划妥当／刀刃之舞编码残缺。完整口径见 [PROGRESS.md](PROGRESS.md) 与 [v2 重训计划](audit/v2_retraining_plan_2026-12-12.md)；不要继续 HP 加权、战斗 merge、KL 战斗训练或硬 OOC 规则。
