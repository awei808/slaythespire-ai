# 人类数据版本审计、数据管线修复与 v2.1 补量（2026-12-16）

> 本文记录 2026-12-15 至 12-16 的数据审计、补量、配置锁定与子代理验收结果。
> 当前训练状态与下一步以 [PROGRESS.md](../PROGRESS.md) 为准；操作命令见 [OPERATIONS.md](../OPERATIONS.md)。当前人类行为、卡牌、营火、路线、商店和战斗参考的重算结果以 [当前人类参考与行为基线](human_data_830_stats_2026-12-19.md) 为准；本报告只负责数据版本、派生场景和锁定配置。

## 1. 结论摘要

- **旧人类数据退出训练**：`data/sts_human/A20runs.json` 共 7,155 局，其中 6,916 局（96.7%）是 `2020-07-30` build，其余为更早版本；派生 `fights_a20.jsonl` 的 13,211 场静默战斗全部来自 2020-11-30 玩法更新之前的版本，`combat_cards_46m_mix.jsonl` 与旧 archive 的 human 部分仍是这套旧数据。
- **新导入的 830 局全部 >= 2020-11-30**：`data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl` 为 830 局（430 胜/400 负），全部 `build_version >= 2020-11-30`；其中 2022-12-18（V2.3.4）462 局、其余 368 局是更晚的兼容 build。重建战斗场景 **7,704 场**（825/830 局有战斗，丢弃 `deck_ambiguous` 11,637、`not_combat_room` 258、`multi_or_floor` 58）。
- **构建了 v2.1 大数据集**：`combat_v21_archive_v31.jsonl` 共 **570,547 行** = 当前 core AI **547,093** + human **7,704** + v3.1 课程 **15,750**（105×150）；`combat_v21_archive.jsonl` 为 554,797 行。按 run_seed 分组切分 train/val/test = **460,434 / 55,062 / 55,051**，无 seed 交叉。
- **锁定配置并加运行期防漂移**：`config_v21_full.json`（v2 架构 + Reward2 + 新人类参考）为 `train.py` 默认配置；`config_v21_combat.json`（v3.1 min-loss 奖励、`lr 3e-5`、指向 archive_v31）为 `train_combat.py` 默认配置；`train.py --resume` 发现 model/training/reward 漂移会拒绝启动。
- **子代理验收最终 PASS**。首轮快审发现的旧 bank 参考值不一致、旧 core bank 混入、文档缺 `--ai-core` 三项阻塞已修复并复审通过。

## 2. 数据版本审计

### 2.1 旧 A20runs / fights_a20

| 项 | 结果 |
|---|---|
| `A20runs.json` | 7,155 局；build 2020-07-30 6,916、2020-11-10 163、2020-01-14 34 等 |
| 静默 A20 心脏胜局 | 1,591 局（清洗后 1,557） |
| `fights_a20.jsonl` | 13,211 场 / 1,346 runs；act1 仅 283，act3 8,472，act4 2,405 |
| 结论 | 玩法 update 之前的数据，且字段缺 `relic_stats` / `shop_contents` 等；不再进入新训练，旧模型/旧人类参考只作历史对照 |

### 2.2 新导入的 830 局

| build_version | 局数 | 胜局 | 重建战斗场数 |
|---|---:|---:|---:|
| 2022-12-18 | 462 | 236 | 4,447 |
| 2020-12-22 | 163 | 92 | 1,469 |
| 2022-03-07 | 118 | 57 | 1,089 |
| 2022-10-04 | 59 | 30 | 502 |
| 2022-12-01 | 19 | 9 | 123 |
| 2022-02-27 | 6 | 4 | 58 |
| 2020-12-13 | 3 | 2 | 16 |
| **合计** | **830** | **430** | **7,704** |

- 所有 830 局和 7,704 场战斗均满足 `build_version >= 2020-11-30`；`fights_silent_a20.jsonl` 每行带 `build_version`。
- 此前缺少 `relic_stats` 的记录已调查：`1613595178.run`（p0）缺 `relic_stats` 是原文件字段本身缺失，已从种子/记录还原 `counters` 与 `obtain_stats`（commit `1098998`）；6 条 `path_taken/path_per_floor` 不一致记录均来自 `baalorlord/p2` 的 mod profile（Downfall 等角色），不入正式原版规则处理。
- `human_bc_final` 已用新 830 局与修复后的特征重训：卡牌 test top1 56.86% / top3 94.72%，路线 top1 50.68%，营火 top1 75.36%。行为统计另见 [当前人类参考与行为基线](human_data_830_stats_2026-12-19.md)：`all_830` 用于总体行为，`wins_430` 只用于胜者 HP/战斗参考。

### 2.3 旧版种子 + AI 半人类方案结论

- 旧 `A20runs.json` 96% 是 `2020-07-30` build，距 2020-11-30 玩法更新 4 个月；抽样 60 个旧版 Silent A20 胜局 seed，在 V2.3.4 模拟器重置后仅 **18/60** 匹配旧记录对应的涅奥选项（`THREE_ENEMY_KILL` 12/54）。
- 即便开局匹配，旧人类抓牌/路线选择基于旧版牌值，平衡更新后已过期；AI 自主选择步骤产生的轨迹只能标记为 `ai/self-play`，不能混入 human BC/teacher/评估。
- 因此本次补量采用“当前 core 模拟器 AI 历史 bank + 新 2020-11-30 后人类数据”，不使用旧种子伪人类标签。旧 extra AI banks（`ai_fights_extra/`）保留在数据目录但**不进入锁定 archive**。

## 3. 数据管线修复与补量

### 3.1 代码修复

- `examples/silent_a20/human_fights.py`：战斗行增加 `build_version`；修复遗物时间线与楼层/角色边界（见 `c567f91`）。
- `examples/silent_a20/ai_fights.py`：修复 AI episode 中 `Strike`/`Defend` 显示名解析为静默猎手 `Strike_G`/`Defend_G`（此前会导致 episode 全部 `deck` 丢弃）；重提取当前 core AI bank `ai_fights_46m_full_v21.jsonl`（547,093 场，使用重建后的 830/430 人类参考，最大参考差 0）。
- `tools/mix_combat_data.py`：新增 `--min-build` 校验与 `human_builds` 报告。
- `tools/build_v3_training_mix.py`：追加课程行时保留原 split 的 `run_seeds/source/act/room/inputs/output` 元数据。
- `tools/build_v21_archive.py`：新增大 archive 构建器；支持多 AI bank（要求每个 bank 配 `--ai-core`）、按 act 保留/抽样、run offset 防碰撞、按 `run_seed` 分组 80/10/10、AI 行写入 `ai_bank` 溯源。
- `verify/data_pipeline_check.py`：校验 human build_version、mix/archive split、run_seed 不交叉、v31 只在 train、AI `ai_bank/core`、AI core 必须等于 `sim/CORE_VERSION`、fullrun seed 与 archive split 对齐、锁定配置数值。

### 3.2 锁定配置

- `examples/silent_a20/config_v21_full.json`
  - v2 架构：`card_extra=card_facts_extra_v2.npy`、`select_head=true`、4 层/256
  - Reward2：`r_cards=0.008`、`r_cards_need_progress=false`、`r_heal_scale=0`
  - `r_human_hp=0.2`，`r_human_hp_by_floor` 与 `human_reference_a20_final.json` 56 个值完全一致
  - `train.py` 默认加载此文件；`--config ''` 才回退旧 `config.json`；`--resume` 拒绝 model/training/reward 配置漂移；保存 `train_config.json`（含 config SHA256）
  - 修复 `--milestone-every` 阈值判定（此前 `step % 10M == 0` 永不命中）
- `examples/silent_a20/config_v21_combat.json`
  - 数据 `combat_v21_archive_v31.jsonl` + split；基座 `runs/v2_archive_10m/best.pt`
  - v3.1 最小战损奖励：`cost_weight=3.0`、`hp_margin=0.0`、`hp_penalty=5.0`、`win_bonus=1.0`、`potion_weight=0.2`
  - `lr=3e-5`、`steps=1,500,000`、`epochs=3`、`minibatch=8192`、`n_envs=2048`、`rollout=64`、`micro=1024`、`token_budget=98304`、`seed_copies=1`、`seed=20261215`、`stratify=none`
  - `train_combat.py` 默认加载并保存 `train_config.json`（config SHA256/args/training）；`--config ''` 保留 legacy CLI 默认

### 3.3 archive 与 split 统计

| 数据集 | 行数 | 组成 |
|---|---:|---|
| `combat_v21_archive.jsonl` | 554,797 | AI 547,093 + human 7,704 |
| `combat_v21_archive_v31.jsonl` | **570,547** | 上一行 + v3.1 课程 15,750（仅 train） |

- split：train **460,434** / val **55,062** / test **55,051**
- act 分布：1/2/3/4 = **512,445 / 52,631 / 4,472 / 999**
- source：AI 547,093（当前 core `f456349+combat-scenario+action-facts+enemy-modifier+derived-fix`）、human 7,704、v3.1 15,750
- fullrun seed 池：`fullrun_seeds_v21_train.txt` **13,913** / `heldout` **1,719**；B∩D=0，分别覆盖 archive train/test seeds；val 不进入 B/D
- 小 mix 仍保留：`combat_v21_mix.jsonl` 64,200 行、`combat_v21_mix_v31.jsonl` 66,195 行

## 4. 验证与验收

已运行并通过：

- `verify/data_pipeline_check.py`：`data pipeline check: OK`（570,547 行、7,704 human、15,750 v31；fullrun 13,913/1,719 aligned）
- `verify/name_id_check.py`：830×57 楼层边界、830/830 终态遗物、路径对齐
- `verify/reward_check.py`：OK
- `verify/combat_check.py`：OK
- `examples/silent_a20/train.py --selftest`：OK
- `train_combat.py --steps 0 --n-envs 64` CPU smoke：锁定配置/523k 规模旧版本加载通过；新 archive 570k 规模配置路径已校验存在
- `git diff --check`：OK

子代理验收：

- 第一轮完整审查初判 FAIL，指出 fullrun seed 与 archive split 不一致、AI 行缺少 bank/core 溯源；已修复并复审 **PASS**。
- 快速验收指出旧 46M bank 使用旧 human reference、旧 core extra banks 混入、文档缺 `--ai-core`；已改为重提取当前 core bank、仅使用该 bank 与 human、补齐 `OPERATIONS.md`，复审 **PASS**。

## 5. 剩余风险

- archive 以 act1/act2 为主（act1 90%），act3/4 只有 4,472/999 行，主要来自 human；锁定 combat 配置 `stratify=none`。后续若做 act3/4 专项评估，应启用 `act_room` 分层或补充对应场景。
- fullrun B-only seed 池约支持 2.22M 步；若显式使用 `--seed-file` 跑长训练，需 `--cycle-to` 或补更多 seed（否则 trainer 的 fallback schedule 接管）。
- 5 个旧 core extra banks 仍留在 `data/sts_human/final_2020_11_30/ai_fights_extra/`，但不在锁定 archive 内，仅作可选历史数据。
- 本次未启动新的训练 run；旧模型（46M/51M）与新 v2.1 配置尚未做配对复评，新基线门槛仍是 Reward2 Stage2 的 B1k 17.320 / D 17.787。

## 6. 相关提交与文件

- `3e40da5`：human-bc 商店遗物/药水名不进卡牌词表
- `1d3d087`：raw-id、遗物 alias、卡牌 variant 边界审计
- `c567f91`：遗物时间线规范、楼层/角色/课程配置边界
- `1098998`：`1613595178.run` 遗物获取数据还原
- `9eefb50`：v2.1 archive 补量与训练配置锁定
- 配置：`sts-lightspeed-toolkit/examples/silent_a20/config_v21_full.json`、`config_v21_combat.json`
- 数据：`data/sts_human/final_2020_11_30/`（fights、mix、archive、seed 池、manifest）
- 校验：`sts-lightspeed-toolkit/verify/data_pipeline_check.py`
