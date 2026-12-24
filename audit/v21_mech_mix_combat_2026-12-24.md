# 单机制构造对局混入战斗训练（mech500，1.72%，2026-12-24）

> 2026-12-24 01:03–02:21 UTC 在 RTX 3080 Ti 上完成。目的：按用户要求，把少量被构造的单机制敌人课程场景混入战斗训练，测试标准 combat test 与整局迁移。正式整局基线为 2026-12-24 的 20M 续训权重（D1599 18.920 / B1k 18.335，见 [20M 记录](v21_20m_extension_2026-12-24.md)）；本文为独立战斗分支实验，不 merge 回全局长训。总状态见 [PROGRESS.md](../PROGRESS.md)。

## 0. 结论摘要

- **混合比例与数据**：原 `combat_v21_archive_v31.jsonl` 570,547 行（train 460,434 / val 55,062 / test 55,051）；新增单机制课程 `synthetic_mechanic_v1.jsonl` 20 场 ×500 份 = **10,000 行**，全部只进 train；新 mix 580,547 行，机制场景占全部行 **1.72%**（占 train 行 2.13%），val/test 完全不变。混合后 train runs 从 81,804 增至 91,804。
- **标准 combat test（55,051 场景，test split，greedy）**：
  - 基座 `v2_archive_10m/best.pt`：pass4 **24.897%**，win 81.27%，平均战损 14.945。
  - control（原始 archive，1.5M ×2 seed）：pass4 **26.470% / 26.067%**，均值 **26.268%**。
  - mech500（混入 1.72% 构造对局，1.5M ×2 seed）：pass4 **26.176% / 26.223%**，均值 **26.199%**。
  - **mix − control = −0.069pp**（seed1 −0.294pp，seed2 +0.156pp）；win −0.102pp、平均战损 +0.0315（更差）。**没有观察到构造对局混合的收益**；两臂都因继续训练比基座高约 +1.3pp。
- **整局迁移全面变差**：D300 floor control 7.893 vs mech500 7.597；B1k transfer 7.473 vs 7.301（配对差 **−0.173，95% CI −0.247..−0.098**）；D1599 transfer 7.548 vs 7.407（配对差 **−0.141，95% CI −0.197..−0.085**）。两 seed 的 B1k/D1599 配对差均为负；两者都远低于整局基线 20M 的 18.913，且 mix 反而一致更差。
- **判定**：**明确不采用 1.72% 单机制课程混合配方**：标准 combat test 略负、整局迁移一致变差；无需直接加量，若后续还走构造对局路线必须改场景采样/奖励/比例设计并重新 A/B。单 seed 5.0%（`mech1500`）标准 test pass4 26.105% 仍低于 control 26.470%、D300 floor 7.530 低于 control 7.757，5% 剂量同样无收益（见 §4.2）。

## 1. 构造数据与混合

- 构造场景：`data/sts_human/synthetic_mechanic_v1.jsonl`（20 场 = 10 种敌人机制 ×2；SHA256 `dfda72df…`；每场 hp=55、完整非初始牌组、`human_hp_loss` 为正确线测量值，20/20 tight 门禁通过，见 [战斗辅助头与机制课程](v21_combat_aux_and_mechanic_curriculum_2026-12-22.md)）。
- 混合器：`tools/build_mechanic_mix.py --mix combat_v21_archive_v31.jsonl --split combat_v21_archive_v31_split.json --mechanic synthetic_mechanic_v1.jsonl --copies 500 --out-data combat_v21_archive_v31_mech500.jsonl --out-split combat_v21_archive_v31_mech500_split.json`。
- 输出校验：580,547 行 = 570,547 base + 10,000 mechanic；train runs 91,804；val/test 行数与 run 集不变；新增 10,000 个独立 run id，全部在 train。
- 训练配置：锁定 `config_v21_combat.json`（min-loss：`cost_weight 3.0 / hp_margin 0.0 / hp_penalty 5.0`，lr `3e-5`，n_envs 2048，rollout 64，epochs 3，minibatch 8192，micro 1024，token_budget 98,304，seed_copies 1）；基座 `runs/v2_archive_10m/best.pt`（SHA256 `5849db10…`，step 8,126,464；无 combat_heads、无辅助头）。
- 训练窗口（UTC）：control s20261215 01:11:08–01:21:28；mix s20261215 01:28:46–01:39:07；control s20261221 01:46:20–01:56:38；mix s20261221 02:03:49–02:14:09。每次 1.5M steps（12 个 rollout×2048×64），约 10.2–10.4 分钟，速度约 2.6k steps/s；每个模型后用 `--eval-only` 在完整 55,051 场 test 评估，单次约 7.2 分钟。
- 基座 test 评估：01:03:48–01:11:08 UTC；`eval_base.log`。
- 说明：本轮直接给 mix 增加小比例场景，未改 `stratify`（`none`）、未改奖励/学习率，属于单变量数据混合实验；control 与 mix 同 seed、同基座、同训练步数。

## 2. 标准 combat test 结果（test 55,051 场，greedy）

| 模型 | seed | pass4 | win | hp_loss_abs | zero_loss | hp_le3 |
|---|---:|---:|---:|---:|---:|---:|
| 基座 `v2_archive_10m/best.pt` | — | 24.897% | 81.268% | 14.945 | 11.302% | 23.951% |
| control（原 archive） | 20261215 | 26.470% | 81.646% | 14.534 | 12.216% | 25.836% |
| control（原 archive） | 20261221 | 26.067% | 81.697% | 14.560 | 11.885% | 25.333% |
| **control 均值** | — | **26.268%** | **81.672%** | **14.547** | **12.051%** | **25.584%** |
| mech500（+1.72% 构造） | 20261215 | 26.176% | 81.552% | 14.594 | 11.911% | 25.489% |
| mech500（+1.72% 构造） | 20261221 | 26.223% | 81.588% | 14.562 | 12.047% | 25.662% |
| **mech500 均值** | — | **26.199%** | **81.570%** | **14.578** | **11.979%** | **25.575%** |
| **mix − control** | — | **−0.069pp** | **−0.102pp** | **+0.0315（差）** | **−0.072pp** | **−0.009pp** |

- pass4 逐 seed 差值：−0.294pp（s20261215）、+0.156pp（s20261221）；无一致正向趋势。
- 两个训练臂相对基座均提升约 +1.3–1.4pp（继续 1.5M 的常规训练收益），mix 相对 control 略差；所有 test 场景 55,051 全部覆盖、missing=0。

## 3. 整局迁移 D300（300 seeds，greedy A20）

| 权重 | floor | skip | 升级事件/局 | 最终升级牌 | 最终打击 | 最终防御 | 旧 10 目标抓取率 | 新 9 目标抓取率 | 平均战损 | 每局出牌 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control 两 seed 均值 | 7.893 | 9.92% | 0.433 | 0.438 | 5.000 | 4.432 | 45.56% | 43.10% | 13.094 | 72.15 |
| mech500 两 seed 均值 | 7.597 | 11.07% | 0.430 | 0.428 | 5.000 | 4.400 | 46.85% | 43.85% | 12.950 | 69.08 |
| 20M 全局长训参照 | 18.913 | 8.30% | 1.447 | 2.062 | 4.242 | 4.123 | 8.14% | 23.71% | 11.530 | 179.35 |

- 逐 seed floor：control s20261215 7.757、s20261221 8.030；mech500 7.483 / 7.710。
- 战斗专项模型一进整局即停在 7.5–8.0 层（仍 0 胜），平均出牌仅 69–72，远低于全局长训权重；目标牌抓取率反而高达 45%+，属于早期短局里低质量抓牌，不是 OOC 改善。混合组在 floor、skip、战损、出牌上均未优于 control。
- 该整局迁移结果证明单机制课程不能直接替代全局长训，也不能把战斗 test 的小幅差异外推为整局收益；不持有/不合并这批战斗权重。

## 4. B1k/D1599 整局迁移与高剂量验证

### 4.1 B1k / D1599 整局迁移

| 指标 | control 均值（s15 / s21） | mech500 均值（s15 / s21） | mix − control 配对差（95% CI） |
|---|---:|---:|---:|
| B1k floor（1,000 seeds） | **7.473**（7.261 / 7.685） | **7.301**（7.041 / 7.560） | **−0.173（[−0.247, −0.098]）** |
| D1599 floor（1,599 seeds） | **7.548**（7.345 / 7.751） | **7.407**（7.162 / 7.652） | **−0.141（[−0.197, −0.085]）** |
| 胜局数 | 0 / 0 | 0 / 0 | — |

- 两个指标、两个 seed 的配对差全部为负；加上 D300 floor 7.893→7.597，说明混入 1.72% 构造机制场景不只未提升标准 combat test，还轻微但一致地损害了整局迁移。
- 战斗专项权重整局 floor 仅 7.3–7.9（20M 全局长训 18.92），再次确认不能与全局长训权重合并或替代；本轮不保留这批战斗权重为可部署候选。

### 4.2 单 seed 高剂量（mech1500，5.0%）验证

- 数据：`combat_v21_archive_v31_mech1500.jsonl`（570,547 + 30,000 = 600,547 行，占全部 5.0%；train runs 111,804，val/test 不变）。
- 结果（seed `20261215`，1.5M，02:37:04–02:55:17 UTC）：标准 combat test pass4 **26.105%**（control s15 26.470%、mech500 s15 26.176%），win 81.514%，平均战损 14.589；D300 floor **7.530**（control s15 7.757、mech500 s15 7.483）。**5% 剂量同样没有收益**（pass4 比 control 低 0.365pp，D300 floor 低 0.227）；结合 1.72% 两 seed 与迁移结果，结论不变：当前构造对局混合配方（含剂量 1.72%–5.0%）不采用，不做 2 seed 扩量，后续若重试必须先改场景采样/奖励/配比设计。

## 5. 产物

- 本地结果：`sts-lightspeed-toolkit/runs/v21_20261224_mech_mix/`（base/control/mix 的 test eval 日志、D300 transfer behavior JSONL）。
- 远端：`/workspace/results/v21_20261224_mech_mix/`（4 个训练 run 的 `weights.pt`、train_config、log；test eval 日志在 `/workspace/logs/v21_20261224_mech_mix/`）；远端 `/workspace/results/v21_20261224_mech_transfer/`；数据 `/workspace/data/sts_human/final_2020_11_30/combat_v21_archive_v31_mech500.jsonl`（及更高剂量 `..._mech1500.jsonl`）。
- 脚本：`/workspace/run_v21_2312_mech.sh`、`/workspace/run_v21_2312_mech_transfer.sh`、`/workspace/run_v21_2312_mech1500_one.sh`。
