# AGENTS.md — 工作区约定

本仓库用于训练《杀戮尖塔 1》静默猎手 A20 Transformer Agent。当前状态和下一步见 [PROGRESS.md](PROGRESS.md)；命令、构建和硬件操作见 [OPERATIONS.md](OPERATIONS.md)；实验报告索引见 [audit/README.md](audit/README.md)。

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

## 关键已确认事实

- Neow 惩罚实现为 `curHp -= curHp / 10 * 3`；模拟器能力求值顺序已通过真机实测确认，不要重复按错误假设修改。
- `Env` 是纯值类型，`VecEnv.fork` 拷贝相互独立；`verify/fork_check.py` 守护 `(seed, actions)` 可重放不变量。
- `control 20` 的 `FAIL` 是故意注入泄漏的对照；以末尾 `control 2: caught` 为判定。正常 `check` 应为 OK。
- 真机回放依赖 Steam、ModTheSpire、BaseMod 和 CommunicationMod；Fast Mode 保持开启。测试用 `--delay 0`。
- 新训练配置基准、历史硬件测量和 CUDA Graphs 细节请查 [OPERATIONS.md](OPERATIONS.md) 与 [PROGRESS.md](PROGRESS.md)，不要把历史基准当当前 run 状态。

## 当前状态

3080 Ti 新默认配置 A20 run 已停止于 **46,792,704 步**；最后 checkpoint 为 **46,006,272 步**。A20 战斗专项单场 test 已提升到 **0.50277 / HP 14.526**（10M 量级 best，`runs/silent_a20_combat_cards_46m_strat_cont10m/best.pt`）；直接 merge 后 B1k mean floor 16.099→15.429（delta −0.670）。把 merged state **继续整局训练 5M** 后，B1k 回到 **16.214 vs 16.099**（delta **+0.115**，95% CI [−0.398,+0.628]，375/370/255），统计上无差异但没有正收益。因此 46M 仍是主模型，fused 权重只作为“融合修复”证据；不 merge、不启动 B 长训。下一步需引入整局 OOC/BC prior、W head 或带 KL 约束的部分层 merge。完整口径见 [PROGRESS.md](PROGRESS.md) 和 [战斗专项方案 2.14](audit/combat_training_next_steps_2026-12-10.md)。
