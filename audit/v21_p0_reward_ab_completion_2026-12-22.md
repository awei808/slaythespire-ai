# P0 reward 刷牌 A/B 收尾记录（2026-12-22，3080 Ti）

> 本文记录 2026-12-22 在 RTX 3080 Ti 12 GB 云服务器上补完 P0「reward 刷牌风险单变量 A/B」的 seed2 训练、D300 行为评估、B1k 与 D1599 配对评估及结论。正式整局基线仍是 **Reward2 Stage2**（`runs/v2_reward2_a20_20m/weights.pt`，B1k 17.320 / D 17.787）；当前总状态见 [PROGRESS.md](../PROGRESS.md)。

## 0. 结论摘要

- **P0 已完成**：四个 2,097,152 步 run（`base` / `progress` × seed `20261220` / `20261221`）及其 D300、B1k、D1599 评估全部收齐；seed1 使用 12-20 AMD 归档，seed2 使用 12-22 3080 Ti 新跑。
- **不采用 `r_cards_need_progress=true`**：D1599 两 seed 均为负（−0.051、−0.343），两 seed 合并平均 **−0.197（95% CI −0.476 .. +0.081）**；B1k 合并平均 **−0.218（95% CI −0.557 .. +0.121）**；仅 D300 的 300 局小样本方向为正（+0.427，CI 跨 0）。
- **没有看到“刷牌减少”证据**：progress 的两 seed 均值反而每局出牌更多（165.28 vs 159.45，+3.7%）、每战出牌 16.65 vs 16.42、每战回合 3.584 vs 3.548、每回合出牌 4.646 vs 4.628；skip 与升级数略升，目标牌聚合 6.79% vs 6.56%。
- **配置保持**：`config_v21_full.json` 的 `r_cards_need_progress` 保持 `false`；`config_v21_full_cards_progress.json` 继续保留为单变量变体供记录，不进入下一轮正式训练。

## 1. 运行协议与输入

- 服务器：RTX 3080 Ti 12 GB（CUDA 12.8，PyTorch 2.9.1+cu128，py312）。训练与评估串行，同一时间仅一个 GPU 进程；训练全程 `--micro 1024 --no-graphs --compact --token-budget 196608 --mem-cap 0.9`，实测约 2,560–2,610 步/秒。
- 为避免与 12-20 seed1 产生配置混杂，P0 使用**原样重建的旧配置字节**（与 seed1 完全相同的配置 SHA256）：
  - base：`config_v21_full_p0base.json`（内容同 12-20 `config_v21_full.json`，SHA256 `91f561d00d892bc57344e2596faf0c1ef900032604dc1159e884fbda220067e7`）
  - progress：`config_v21_full_p0progress.json`（仅 `r_cards_need_progress: true`，SHA256 `8639ba24e3a6e0272d8b2f11cb9e46730693574cc94b21cb98baefece94fe6d0`）
- 初始化权重：Reward2 Stage2 `runs/v2_reward2_a20_20m/weights.pt`，SHA256 `6430e9f4a5af8b21926a97aec3c56116243b2caedcfaf3656c4f3a149b96d19a`。
- 训练 seed 池：`fullrun_seeds_v21_train_cycle10.txt`，139,130 条，SHA256 `c95579cff1be9c330cab3e8420da8070ac214d7615cd52c5db4b2df82fa709c2`；`--seed 20261220/20261221`、`--steps 2000000`、`--eval-every 500000`、`--eval-runs 100`、`--eval-ascensions 0,20`、`--bc-prior 0.02`、`--save-every 500000`、`--milestone-every 10000000`、`--log-every 5`。
- 核心版本：部署了当前 `f456349+combat-scenario+action-facts+enemy-modifier+derived-fix+modifier-9-10` 并在远端重编译；P0 未启用 `--modifier`，所有对局均为 vanilla（modifier=0）。远端 `verify/reward_check.py` 与 `sts_env_check check 200 20 silent` 通过。
- 评测 seed 文件：
  - D300：`d300_seeds.txt`，300 条，SHA256 `28311d316cf05268e6e5f328b53e77514a2851fd4b117b620e33bbf1a1afe626`
  - B1k：`fullrun_seeds_train_1k.txt`，1,000 条，SHA256 `c8bb32e753c0e3f48411a5919d7db57772fea321fb95435a2c8cb17ff566d297`
  - D1599：`fullrun_seeds_heldout.txt`，1,599 条，SHA256 `55803e45d4fd1fc01cf9810f8a99714a28bb2baef0f0c2ae025af45e0b9da657`

### 1.1 训练时长与权重

| 臂 | 训练窗口（UTC） | 步数 | 最终 `weights.pt` SHA256 |
|---|---|---:|---|
| `base_s20261220` | 12-20 AMD 归档 | 2,097,152 | `d9425daecceff1d9b22479aa2172a629059221c060702d18739168e96e617dcf` |
| `progress_s20261220` | 12-20 AMD 归档 | 2,097,152 | `14d76408d6527d3cec8e111f3eff477d5ec72595564e0df2b02028f82fd93bad` |
| `base_s20261221` | 12-22 14:19:32 → 14:36:38 | 2,097,152 | `7b629ec8deef1982c673864b1b75cd7db550fedebedaadcdf81df082ab5be0b4` |
| `progress_s20261221` | 12-22 14:36:38 → 14:54:05 | 2,097,152 | `1e8098efb8a2a2389f4e943326a9b8f46ac166ec9ab219319a12cc0c79f699e4` |

## 2. 行为与评估结果

### 2.1 D300 行为（300 seeds，greedy A20）

| 臂 | floor | skip | upgrades | 目标牌聚合* | 出牌/局 | 出牌/战 | 回合/战 | 出牌/回合 | 长战斗/局 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_s20261220` | 16.96 | 8.06% | 0.810 | 7.12% | 156.29 | 16.17 | 3.50 | 4.619 | 0.000 |
| `progress_s20261220` | 17.60 | 8.42% | 0.863 | 6.72% | 167.60 | 16.81 | 3.63 | 4.630 | 0.000 |
| `base_s20261221` | 17.32 | 8.77% | 0.900 | 6.00% | 162.61 | 16.67 | 3.59 | 4.637 | 0.003 |
| `progress_s20261221` | 17.53 | 9.12% | 0.997 | 6.85% | 162.96 | 16.49 | 3.54 | 4.662 | 0.000 |
| **base 两 seed 均值** | **17.14** | 8.42% | 0.855 | 6.56% | 159.45 | 16.42 | 3.548 | 4.628 | 0.002 |
| **progress 两 seed 均值** | **17.57** | 8.77% | 0.930 | 6.79% | 165.28 | 16.65 | 3.584 | 4.646 | 0.000 |

\* 目标牌聚合按旧 10 张目标牌的“被选次数 / 出现次数”重算；上一轮 12-20 记录使用另一口径，本文只比较本轮同时重算的四个臂。长战斗定义为单场 ≥30 回合。

### 2.2 B1k 与 D1599（greedy A20）

| 臂 | B1k floor | B1k 胜 | D1599 floor | D1599 胜 |
|---|---:|---:|---:|---:|
| `base_s20261220` | 17.430 | 0 | 17.822 | 0 |
| `progress_s20261220` | 16.959 | 0 | 17.771 | 1 |
| `base_s20261221` | 17.328 | 0 | 18.012 | 0 |
| `progress_s20261221` | 17.363 | 0 | 17.669 | 0 |
| **base 两 seed 均值** | **17.379** | 0 | **17.917** | 0 |
| **progress 两 seed 均值** | **17.161** | 0 | **17.720** | 0.5 |

### 2.3 配对差（progress − base）

| 指标 | seed 20261220 | seed 20261221 | 两 seed 合并均值（95% CI） |
|---|---:|---:|---:|
| D300 floor | +0.643 (SE 0.411) | +0.210 (SE 0.472) | +0.427（−0.197 .. +1.051） |
| B1k floor | −0.471 (SE 0.239) | +0.035 (SE 0.257) | −0.218（−0.557 .. +0.121） |
| **D1599 floor** | **−0.051 (SE 0.195)** | **−0.343 (SE 0.207)** | **−0.197（−0.476 .. +0.081）** |

- B1k 与 D1599 均与 Reward2 Stage2 基线对比：base 两 seed 平均略高于基线（B1k +0.059、D +0.130 个均值层），progress 两 seed 平均低于基线（B1k −0.159、D −0.067）；均未达到替换基线要求。
- 只有 `progress_s20261220` 在 D1599 出现 1 胜，其余三个臂 0 胜；单胜不构成统计证据。
- 决定门禁以 D1599 为准：两 seed 均为负且合并 CI 跨 0，结合 B1k 同向偏负与刷牌指标未下降，**没有理由采用 progress**。

## 3. 产物与复现

- 本地归档：`sts-lightspeed-toolkit/runs/v21_2026-12-22_3080ti/ab_reward_cards/`，包含四个臂的 `weights.pt`、`train_config.json`、`log.jsonl`、`meta.json`、`behavior_d300.jsonl`、`eval_B1k/eval_seeds.jsonl`、`eval_D/eval_seeds.jsonl`；seed2 另含 `train_state.pt`。日志与运行脚本在 `runs/v21_2026-12-22_3080ti/logs/`、`scripts/`。
- 远端产物：`/workspace/results/ab_reward_cards/`（同结构）；远端训练/评估脚本 `/workspace/run_p0_seed2.sh`、`/workspace/run_p0_seed2_eval.sh`、`/workspace/run_p0_d1599.sh`。
- 复评命令（D300/B1k/D1599）：
  - `python tools/behavior_eval.py --weights <weights.pt> --seeds-file d300_seeds.txt --out behavior_d300.jsonl --device cuda`
  - `python examples/silent_a20/eval.py --weights <weights.pt> --ascensions 20 --modes greedy --seed-file fullrun_seeds_train_1k.txt --chunk 100 --out eval_B1k --name <arm>`
  - `python examples/silent_a20/eval.py --weights <weights.pt> --ascensions 20 --modes greedy --seed-file fullrun_seeds_heldout.txt --chunk 100 --out eval_D --name <arm>`
- 配置/输入核对：四个 `train_config.json` 的 `fingerprint.config_sha256`、`seed_file_sha256`、`bc_card_sha256`、`bc_campfire_sha256` 均与上述输入一致；base 与 progress 仅 config 路径/哈希不同；seed2 因使用新核心，`fingerprint.core_version` 为 `...modifier-9-10`（modifier=0，不影响 vanilla 行为；seed1 为旧核心字符串）。

## 4. 收尾决定

1. P0「reward 刷牌 A/B」**关闭**：保持 `r_cards_need_progress: false`，不采用 `config_v21_full_cards_progress.json` 的 progress 设置；不将其纳入正式基线。
2. Reward2 Stage2 仍是唯一正式整局基线（B1k 17.320 / D 17.787）。
3. 下一轮继续按 [v2.1 下一轮配置变更](v21_next_round_changes_2026-12-22.md) 执行：终局牌组奖励（×1.5）、延迟收益目标屏分档加权、敌人退火 ×9/10；晋升仍以 D1599 超过 17.787 且 OOC 行为不退化作为门禁。
