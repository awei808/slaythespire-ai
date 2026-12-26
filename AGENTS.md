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
| `data/sts_human/` | 2020-11-30 后导入的人类 A20 数据及派生战斗场景；旧 `A20runs.json` 已废弃 |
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
8. **配置锁定（2026-12-16；P0 补强 2026-12-20）：** v2.1 正式整局训练默认使用 `examples/silent_a20/config_v21_full.json`（`train.py` 自动加载；`--config ''` 仅回退历史 `config.json` 基线）；战斗专项训练默认使用 `config_v21_combat.json`（`train_combat.py` 自动加载）。启动前核对配置键/参考数据，训练后以 `weights.pt["training"]` 与 `train_config.json` 核实实际配置；`--config` 仅用于明确 A/B，并在 run 目录记录变体。正式 `config_v21*` 新训练必须带 `--seed-file`（锁定 B/cycle10 文件并记录 SHA）；`--resume` 检查 `train_config.json["fingerprint"]`（config/core/asc/seed/tree/bc/ooc/select/card_extra hash）并拒绝漂移；`--ooc` mask 在 rollout/update 间保持一致（`verify/ooc_rollout_check.py`）；输入/数据/config/reference hash 由 `v21_inputs_manifest.json` 与 `verify/data_pipeline_check.py` 守护。
9. 评估只使用 `log.jsonl` 中带 `eval` 的行；按 `asc` 区分 A0/A20。带 start-card/thin 处理的训练对局不等于真实初始牌组胜率。
10. 模型前向有改动时运行 `verify/compact_check.py` 和 `verify/static_check.py`；数据/配置改动运行 `verify/data_pipeline_check.py`；OOC mask / rollout 改动运行 `verify/ooc_check.py` 与 `verify/ooc_rollout_check.py`； sim 或绑定改动还要按本文件第 2、3 条做回归。
11. **每轮结论中出现的怪物、遗物、卡牌名一律按 [GLOSSARY.md](GLOSSARY.md) 换成简体中文。** 以游戏官方简中译名为准（如 `Footwork`→灵动步法、`Well-Laid Plans`→计划妥当、`The Champ`→第一勇士）；不得音译或自造译名。代码标识符／日志原文用反引号保留原样，但同一句的叙述性名称仍用中文；未收录名称先核实并补录词表再使用。

## 关键已确认事实

- Neow 惩罚实现为 `curHp -= curHp / 10 * 3`；模拟器能力求值顺序已通过真机实测确认，不要重复按错误假设修改。
- `Env` 是纯值类型，`VecEnv.fork` 拷贝相互独立；`verify/fork_check.py` 守护 `(seed, actions)` 可重放不变量。
- `control 20` 的 `FAIL` 是故意注入泄漏的对照；以末尾 `control 2: caught` 为判定。正常 `check` 应为 OK。
- 真机回放依赖 Steam、ModTheSpire、BaseMod 和 CommunicationMod；Fast Mode 保持开启。测试用 `--delay 0`。
- 新训练配置基准、历史硬件测量和 CUDA Graphs 细节请查 [OPERATIONS.md](OPERATIONS.md) 与 [PROGRESS.md](PROGRESS.md)，不要把历史基准当当前 run 状态。

## 当前状态

- **人类数据口径（2026-12-19）**：旧 `A20runs.json`（7,155 局，96.7% 为 `2020-07-30` build）及其派生 `fights_a20.jsonl`（13,211 场）已退出新训练；`data/sts_human/final_2020_11_30` 的 830 局静默猎手 A20 / 7,704 场战斗全部 `build_version >= 2020-11-30`（430 胜/400 负；2022-12-18 462 局/4,447 场，其余 368 局为后续兼容 build）。当前行为、卡牌、营火、路线、商店和战斗统计唯一入口是 [当前人类参考与行为基线](audit/human_data_830_stats_2026-12-19.md)；其中 `all_830` 用于总体行为，`wins_430` 只用于胜者 HP/战斗参考。`human_bc_final` 已用新 830 局与修复后的特征重训。旧 `runs/human_bc` 与旧人类参考仅作历史对照。
- **v2.1 数据与配置（2026-12-17 首轮训练 → 2026-12-20 复评 → 2026-12-22 下一轮更新）**：`combat_v21_archive_v31.jsonl` 570,547 行（当前 core AI 547,093 + human 7,704 + v3.1 15,750），split 460,434/55,062/55,051，run_seed 分组无交叉；`fullrun_seeds_v21_train/heldout` 13,913/1,719 与 archive split 对齐。`config_v21_combat.json` 保持 v3.1 min-loss（cost3/margin0/penalty5、lr3e-5、基座 `runs/v2_archive_10m/best.pt`）。`config_v21_full.json` 于 2026-12-22 加入终局牌组奖励 `r_deck_strike`/`r_deck_strike_up`/`r_deck_defend`/`r_deck_defend_up`/`r_deck_upgraded`（初版参数统一 ×1.5）及对应 `RewardConfig` 终局计算（当时 SHA256 `ffd0c266…`，20M 权重按该版本训练）；2026-12-26 更新为 SHA256 `a43e5ecf…`，新增训练初始牌组随机组合 `start_bundles`（四组：杂技+战术大师+本能反应、灵动步法+残影、华丽收场+后空翻、催化剂+致命毒药+毒雾）与 `start_bundle_share=1.0`（每训练局按 seed 随机选一组追加，评估保持真实牌组；既有 start_share/thin_share 不变；仅改绑定层+Python 配置，未改 core）；`config_v21_full_cards_progress.json` 为仅 `r_cards_need_progress=true` 的同步单变量变体（SHA256 `9a99e4ec…`）。`train.py`/`train_combat.py` 默认加载锁定配置并记录 SHA256；`--resume` 拒绝配置漂移；正式 `config_v21*` 新训练必须带 `--seed-file`。阶段 1D/seed2 5M 复评未过 OOC 门禁；P0 reward 刷牌 A/B 已于 2026-12-22 收尾（progress 不采用，保持 `r_cards_need_progress=false`）；2026-12-22 已补战斗辅助头（`combat_heads`, `aux_dmg_weight/aux_hp_weight=0.02`，人类战斗辅助数据 `combat_aux_human_v21.npz`）与单机制敌人课程（10 机制 × 2 场 `synthetic_mechanic_v1.jsonl`，20/20 tight）。2026-12-23 已用该配置完成 8M ×2seed 整局训练（`--no-modifier --micro 2048 --token-budget 393216`）：D1599 均值 18.219 / B1k 17.765，均超过 Reward2 Stage2 17.787/17.320；但当时旧 10 目标牌聚合 6.84% 仍低。2026-12-24 两 seed 从 8M 续训到 20M 后 D1599 18.920 / B1k 18.335，升级牌数 2.06、旧 10 目标 8.14%、skip 8.30%、平均战损 11.530；按预注册门禁（性能过 17.787、skip 8–15%、升级与目标牌提升、战损不升）**20M 成为当前最佳整局权重/新版本性能基线**（旧 Reward2 Stage2 保留对照）；严格 OOC 目标牌 <10% 仍待改善。战斗分支单机制课程混合实验（mech500，1.72%，2 seeds×1.5M）无收益且整局迁移一致变差（标准 test −0.07pp，D300 7.60 vs 7.89），不采用、不 merge。详见 [PROGRESS.md](PROGRESS.md)。训练轮记录与权重见 [v2.1 训练记录](audit/v21_training_2026-12-17.md)、[1D 复评与 P0](audit/v21_1d_eval_and_p0_2026-12-20.md)、[下一轮配置变更](audit/v21_next_round_changes_2026-12-22.md)、[P0 A/B 收尾](audit/v21_p0_reward_ab_completion_2026-12-22.md)、[战斗辅助头与机制课程](audit/v21_combat_aux_and_mechanic_curriculum_2026-12-22.md)、[8M 结果记录](audit/v21_aux_deck_8m_2026-12-23.md)、[4M 单变量消融](audit/v21_ablation_2026-12-23.md)、[20M 续训记录](audit/v21_20m_extension_2026-12-24.md)、[start bundle 记录](audit/v21_start_bundles_2026-12-26.md)，权重/日志在本地 `sts-lightspeed-toolkit/runs/v21_2026-12-17_weights/`、`runs/v21_2026-12-22_3080ti/`、`runs/v21_2026-12-23_8m/` 与 `runs/v21_2026-12-23_20m/`。
- **模型基线**：旧 46M/51M 只作基线，不 init、不 merge、不做 KL；**当前最佳整局权重/新版本性能基线为 2026-12-24 的 20M 续训两 seed 权重**（`runs/v21_2026-12-23_20m/`，B1k 均值 18.335 / D1599 均值 18.920，升级牌 2.06、skip 8.30%、旧 10 目标 8.14%、平均战损 11.530；预注册门禁通过）；上一基线 Reward2 Stage2（`runs/v2_reward2_a20_20m/weights.pt`，B1k/D 17.320/17.787）保留对照；OOC 目标牌绝对水平仍偏低（8.14% <10%）；v3.1 奖励 A/B min-loss pass4 42.69%（+1.24pp）。2026-12-17 战斗专项 5M archive `pass4` 46.69/46.73% 但整局迁移/混合路由不采用；DeckAttention-only R 过 D300 但 D 17.689 <17.787 未晋升；阶段 1D 及 seed2 5M 对齐复评未过 OOC 门禁（最佳 floor 18.23 但目标聚合 7.4%、平均战损 11.793 高于基线），均不晋升。2026-12-22 已更新终局牌组奖励、延迟收益目标屏分档加权（`tools/train_attn_bc.py`：战术大师/杂技/灵动步法中强度，计划妥当/恐怖/毒雾/后空翻/催化剂/幽魂形态低强度，其余不干预）与敌人退火缩放 9/10（原 5/6），`sim/CORE_VERSION` 已更新并重编译同步。详细数字与下一步见 [PROGRESS.md](PROGRESS.md)、[v2.1 训练记录](audit/v21_training_2026-12-17.md)、[1D 复评与 P0](audit/v21_1d_eval_and_p0_2026-12-20.md)、[下一轮配置变更](audit/v21_next_round_changes_2026-12-22.md)；不要继续 HP 加权、战斗 merge、KL 战斗训练或硬 OOC 规则。
- **补量限制**：当前合法新人类数据仅 830 局/7,704 场；旧版种子 + AI 半人类方案已否证（旧 60 seed 抽测仅 18/60 匹配 V2.3.4 涅奥选项，旧选择过期，AI 步骤不算人类标签）。补量依赖当前 core AI archive、v3.1 课程及后续合法自对弈/搜索标签；不得把 AI 自主选择混入 human BC/reference/评估集。
