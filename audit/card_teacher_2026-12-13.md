# 卡牌教师方案与执行记录（2026-12-13）

> 目标：修 OOC 卡牌估值——模型系统性拒绝灵动步法、计划妥当、催化剂、后空翻、杂技、早有准备、必备工具、爆发、战术大师、华丽收场等延迟收益/协同牌（0–0.7% vs 人类 49–78%），同时 skip 远低于人类。方案 3 只登记、不执行；当前执行方案 1 与方案 2。

## 0. 教师证据（人类 BC `runs/human_bc/card.pt`）

在 SlayTheData 1,557 局静默猎手 A20 心脏胜局的 held-out 划分（156 局、4,097 个卡牌屏）上：

| 指标 | 数值 |
|---|---:|
| 4 选 1 top-1（含 skip） | 66.7% |
| top-3 | 97.5% |
| 非 skip 屏 top-1 | 58.9% |
| skip recall / precision | 79.9% / 64.8% |
| 预测 skip vs 人类 | 45.7% vs 37.1% |

结论：教师不是弱模型；此前只是以 `--bc-prior 0.02` 接入，信号被压得过小。教师偏保守（多预测 skip），所以任何强先验都要监控 skip 与 floor。

## 1. 方案 1：人类卡牌 BC 软先验 β 扫描（执行中）

- init：`runs/v2_reward2_a20_20m/weights.pt`（A20 greedy 13.89）
- config：`config_v2_reward2.json`；纯 A20、无 modifier；不加 `--select-data`
- β ∈ {0.1, 0.3, 1.0}，各 2M，每 1M eval 100 局 A0/A20；每个 β 跑完在 300 个 held-out D 种子上 greedy A20 导出 episodes，统计目标卡抓取率、skip、upgrades、floor
- 脚本：`pack/run_cardteacher_sweep.sh`；远端日志 `runs/cardteacher_sweep.log`

预注册判据：目标卡从 0–0.7% 升到 **>10%**，且 A20 floor **≥13.5** → 取最佳 β 续到 5M；floor <13.0 或目标卡仍为 0 → 停 β 线，转方案 2。

初步（β=0.1，300 个 held-out D 种子 greedy A20，与 Stage 2 同口径）：

| 模型 | mean floor | skip | upgrades | 后空翻 | 灵动步法 | 其它目标牌 |
|---|---:|---:|---:|---:|---:|---|
| Stage 2 基线 | 17.44 | 8.51% | 0.893 | 25.6% | 0.0% | 全 0 |
| β=0.1（2M） | 17.59 | 10.83% | 0.957 | 29.0% | 1.0% | 全 0 |
| β=0.3（2M） | 17.92 | 7.98% | 0.850 | 28.3% | 0.0% | 战术大师 1.2%，其余 0 |

**结论：方案 1 判负。** 后空翻不是被 β 从 0 拉起来的——Stage 2 本身已经 25.6%；β=0.1/0.3 只 +3–4pp，floor 17.4–17.9 属噪声级。**灵动步法、计划妥当、催化剂、杂技、早有准备、必备工具、爆发、战术大师、华丽收场仍为 0**。训练内 100 局 eval 也显示 1M 后回落（β=0.1：14.04→12.36；β=0.3：14.21→13.07），软先验不能稳定改变这些牌的估值。β=1.0 已停止，GPU 让给方案 2。

原因判断：固定 logit 先验只把人类教师的偏好叠加到策略 logits 上，策略对这些牌的动作 logit 仍然极低；需要直接对卡牌屏的策略 logits 做监督（方案 2），或者提高教师标签覆盖率（方案 3，暂不执行）。

## 2. 方案 2：卡牌奖励屏离线蒸馏（已实现，待采集/训练）

- 采集器：`tools/collect_card_teacher.py`。用当前策略跑对局，在卡牌奖励屏（恰好 3 张牌 + skip）保存 `obs`、`mask`、seed/floor/act；用人类 BC 教师打 top-1 标签并保留 4 路软分布 `probs`/`slots`。
- 数据集：`runs/card_select_teacher_2k`（Stage 2 + β 最佳 checkpoint，1,000 个 held-out D 种子 × 2 个策略，最多 20,000 屏）。
- 训练接入：`train.py load_select` 已接受 `task="card"`；`--select-data` 训选择头，`--select-bc 0.1` 对策略 logits 在卡牌屏上做 cross-entropy；`--select-every 1`、`--select-batch 256`、`--select-lr 3e-4`。
- 训练：从 Stage 2 init、`config_v2_reward2.json`、`--bc-prior 0.02`、2M；每 1M eval；随后 300 D 行为评估。
- 脚本：`pack/run_cardteacher_distill.sh`；报告工具 `tools/card_teacher_report.py`。

预注册判据（方案 2A，隔离蒸馏）：
1. 目标卡抓取率从 0–0.7% 升到 **>10%**；
2. A20 floor **≥13.5**（Stage 2 13.89，允许 0.4 回退）；
3. skip 落在 **8–15%**，不出现“只 skip 不抓牌”；
4. 通过则 2B：从最佳 β/2A checkpoint、`--select-bc 0.05` 续 5M，再跑 B1k + D；
5. 不通过则回到教师质量/标签（方案 3 或软标签 KL），不要用硬 mask。

### 2M 蒸馏结果（2026-12-12，300 个 held-out D 种子 greedy A20）

| 模型 | mean floor | skip | upgrades | 灵动步法 | 计划妥当 | 催化剂 | 后空翻 | 杂技 | 早有准备 | 必备工具 | 爆发 | 战术大师 | 华丽收场 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 2 基线 | 17.44 | 8.51% | 0.893 | 0 | 0 | 0 | 25.6% | 0 | 0 | 0 | 0 | 0 | 0 |
| 2M 蒸馏（select-bc 0.1） | **15.00** | **1.30%** | **0.427** | 5.3% | **32.3%** | **48.3%** | **72.0%** | **15.2%** | 2.1% | 0 | **40.0%** | **50.7%** | 5.0% |

训练内 100 局 A20 greedy：1M **10.54**、2M **10.9**（Stage 2 13.89）；select-BC loss 8.72→4.56，策略确实在学教师标签。

**判读：行为目标达成，性能代价明显。**
- 计划妥当、催化剂、后空翻、杂技、爆发、战术大师都被教师拉起来了，证明“教师标签 + 卡牌屏蒸馏”这条路本身有效；
- 但 skip 从 8.5% 塌到 1.3%、升级从 0.89 塌到 0.43，300 D 平均 floor 从 17.44 掉到 15.00（−2.44）；训练内 A20 10.9 也低于 Stage 2；
- 绝对 floor 15.0 仍高于预注册的 13.5，但相对 Stage 2 是净损失，**不能按 0.1 的权重继续放大**；
- 下一步应降 BC 权重到 **0.02–0.05**、改用**软标签 KL**、并把 campfire/升级与 skip 行为一起纳入教师，或只在“延迟收益牌”屏幕上做 BC，避免全局过度抓牌。

## 3. 方案 3：人类抓取率软标签 + 规则协同教师（仅登记，暂不执行）

- 做法：以人类条件抓取率（act、牌组构成、HP、floor）作为软目标，叠加手写协同规则：毒系（催化剂/致命毒药/毒雾）、小刀（刀刃之舞/精准/无限刀刃）、抽弃（杂技/早有准备/后空翻/战术大师）、保留（计划妥当）、能力牌优先；只做软标签，不做硬 mask。
- 优点：skip 阈值与协同可解释；不依赖人类完整 observation。
- 暂不执行的原因：规则优先级容易过拟合特定牌组，且与方案 2 使用同一人类教师、边际信息有限；等方案 1/2 结果确认“教师方向对但覆盖不足”后再启用。
- 若启用，预注册：先在小规模屏上验证教师 top-1 与人类一致率 >70%，再进入 2M 蒸馏。

## 4. 方案 4：搜索 / Expert Iteration 卡牌教师（暂缓）

每屏对每张候选牌做短 rollout 打分；成本高、信用分配噪声大，早期 RETAIN 搜索标签已退化。等方案 2/3 把基础抓牌修好后再评估。

## 5. 当前状态与下一步

| 项 | 状态 |
|---|---|
| 方案 1 β 扫描 | **判负**：β=0.1/0.3 目标牌仍为 0；β=1.0 已停 |
| 方案 2 采集 | **完成**：19,999 屏，教师标签已核对 |
| 方案 2 2M 蒸馏 | **完成**：行为目标达成，floor 15.00 vs Stage2 17.44；见 2 节 |
| 方案 3 | **仅本文档登记，暂不执行** |
| 方案 4 | 暂缓 |
| 结果文件 | 本地 `sts-lightspeed-toolkit/runs/v2_cardteacher_distill_2m/`、`..._behavior/`、`card_select_teacher_2k/`；已从 UCloud 取回 |

方案 2 教师标签覆盖率（19,999 屏，skip 13.2%）：灵动步法 94.9%、计划妥当 85.2%、催化剂 89.0%、后空翻 70.2%、杂技 49.9%、爆发 72.9%、战术大师 42.4%、华丽收场 44.2%、早有准备 1.9%、必备工具 24.3%。教师不是瓶颈，先看 2M 蒸馏能否把策略拉过去。

## 6. 单卡/搜索课程复核（2026-12-13，用户提出）

### 6.1 raw id 与 observation id 的错位（原判断已更正）

`start_combat` 的 `deck`/`relics` 使用 **raw 枚举**：`CARD_NAMES[raw]`、`RELIC_NAMES[raw]`（`CARD_NAMES[0]='INVALID'`，`RELIC_NAMES[0]='Akabeko'`）。observation 的 id 是 **raw+1**，`obs.decode` 用 `id-1` 查名称。

- 旧 `single_card_scenarios.py` 用 `CARD = {n: i}` 写 raw，序列化其实正确；但从 observation 回读时，raw 162（`Footwork`）会显示为 `CARD_NAMES[161]='Follow-Up'`，原报告把这误判成“生成的卡低一位”。
- 后来按 observation 改成 `CARD/RELIC = i+1`，`Footwork` 被写成 raw 163（`Force Field`）；observation 回读又显示 `Footwork`，形成“看起来对、实际效果错”的假象。现已回退为 raw 映射。
- `retain_curriculum.py` 的 `CARD = {n: i}` 也是正确 raw；它的 `hand_rows` 用 `cid-1` 读 observation，同样正确。
- `card_effect_probe.py` 把 raw 当 observation（`cid-1`、`index+1`）混用，旧反事实探针结果不可靠。
- `_v2_64` 数据是在 `i+1` 期间生成，不能直接用于训练；更早的 fair test 仍以遗物场景为主。

### 6.2 旧 72.7% 不是卡牌理解测试

旧 fair test split（按 `run` 80/10/10）共 128 行：**96 行是遗物场景、只有 2 张卡（Weave、Perseverance）**；112 场 eval 的 72.7% 主要由遗物/普通战构成，不能证明 35 张卡都学会了。

### 6.3 反事实探针（旧数据）

对 `runs/v2_single_card_fair_2m/best.pt`，把目标牌的两份替换为 Strike，同场景对比（33 个可识别目标、576 场）：

- 总体 `pass4` **0.503（带牌） vs 0.578（空牌）**，平均 HP 16.74 vs 15.45；
- 多数牌为中性/负：Accuracy −0.56、Exhume −0.56、Go for the Eyes −0.50、Recycle −0.50、Burning Pact −0.44、Sword Boomerang −0.44；
- 少数为正：Bite +0.38、Evaluate +0.38、Bludgeon +0.31、Adrenaline +0.25、Burst +0.19。

注意：探针工具存在 raw/observation 混用，且用的是旧数据，**结果不可靠**；不能据此判断模型学不会正确的静默猎手牌，也不能作为 per-card gate。旧 fair test 以遗物为主（6.2），单卡理解需要 v3 课程重新验证。

### 6.4 搜索低战损数据没有进入训练

第 2 步只跑了 pilot（`lowdamage_search.py`，10 场，gate 2/10、act1/2 0/10），按预注册规则暂缓到 combat `pass4` ≥42%；**没有用搜索标签训练过模型**。因此不存在“搜索训练效果”可评估，只有单卡/遗物 fair 课程被训练过，而它的数据是错的。

### 6.5 结论与建议

- 旧 v2 单卡 2M 与混合 15M 的“单卡暴露”不能证明卡牌理解：旧 fair test 以遗物为主，`_v2_64` 又有 raw/obs 错位；单卡/遗物专项训练需要 v3 这样的按 focus 设计牌组 + 实际效果验证。
- 方案 2 不受影响：它从真实环境的卡牌奖励屏采集，使用 observation 的选择 id；当前 20k 屏和教师标签已核对。
- 建议顺序：先看方案 2 的 2M 蒸馏结果；若目标牌抓取率起来，再做“修正版单卡课程”（CPU 数据已生成，GPU 训练排在方案 2 之后），不要用旧单卡数据继续加训。

判读顺序：先看方案 2 的 2M 蒸馏能否把目标牌抓取率抬到 >10% 且 floor 守住 13.5；同时把修正版单卡数据作为后续 combat 课程，而不是继续用旧数据。方案 3 仍只登记，不执行。

### 6.6 修正版单卡课程 2M 小成本测试（2026-12-13）

- 数据：修正 id 后的 1,152 场 fair 单卡/遗物（72 组，train 912 / val 112 / test 128）；`focus=Footwork` 牌组已使用正确的 163 Footwork。
- init：`runs/v2_fair_mix_15m/weights.pt`（标准 combat test pass4 37.7%）；`train_combat.py` 2M，2048×64，seed-copies 4，lr 1e-4。
- 训练：fair val `pass4` 在 262k 达到 **81.25%**（112 场，仍以遗物/少数卡为主），说明修正后的数据本身可学。
- 标准 mix test（6,852 场，`combat_cards_46m_mix.jsonl` + official split）：
  - `best.pt`（step 524,288）：**pass4 38.32%**、win 74.61%、HP loss 19.39；
  - `weights.pt`（step 2,097,152）：**pass4 37.26%**、win 74.78%、HP loss 19.37；
  - 基线 `v2_fair_mix_15m` 为 37.7%。
- 分 act（best）：act1 **44.56%**、act2 **23.96%**、act3 **27.43%**、act4 **9.12%**；ELITE **16.19%**、BOSS **8.74%**、MONSTER **49.81%**。
- 结论：修正 id bug 后 fair 数据可学，但单卡 fair 课程单独加 2M **没有把标准 combat pass4 推到 42%**（38.32% ≈ 基线 37.7%，+0.6pp 在噪声内；最终权重 37.26%）。瓶颈在 act2–4、精英/Boss，不是单纯的 id bug；搜索数据继续暂缓到 pass4 ≥42%。下一步应走 `--stratify act_room` 的分层课程或标准 mix 数据，而不是继续只加单卡 fair 数据。
- 产物本地：`sts-lightspeed-toolkit/runs/v2_single_card_fair_v2_2m/`（best/weights/log）、`runs/v2_single_card_fair_v2_standard_best.log`、`..._standard_weights.log`。

### 6.7 分层 act_room 课程 2M（2026-12-13）

- init：`runs/v2_fair_mix_15m/weights.pt`（标准 test 37.7%）；标准 mix 52,635 train / 6,568 val / 6,852 test；`--stratify act_room`（act2–4/精英/Boss 过采样）；2M，lr 1e-4。
- 标准 mix test：
  - `best.pt`（step 1,048,576）：**pass4 37.43%**、win 75.42%、HP loss 19.16；
  - `weights.pt`（step 2,097,152）：**pass4 37.08%**、win 75.73%、HP loss 19.26；
  - 基线 37.7%。**42% gate 未通过**，分层课程没有带来净提升。
- 分 act（best）：act1 **42.87%**、act2 **26.24%**、act3 **27.72%**、act4 **9.12%**；ELITE **16.12%**、BOSS **8.87%**、MONSTER **48.51%**。
- 对比修正单卡 best 38.32%：分层课程 act2/act3 略升（+2.3/+0.3pp），但 act1 降（44.6→42.9），总体 37.43 < 38.32；两者都低于 42。
- 结论：从 v2 15M（37.7%）出发，2M 的“修正单卡”或“act_room 分层”都只能到 ~37–38%，**v2 战斗线在当前数据/步数下已接近上限**。旧 46M 基线的分层 2M+2M 曾达到 **48.22%**（同一 split），说明“达到 42%”更可能需要换到 46M/51M 战斗基座或更大规模混合训练，而不是继续在 37.7 上做 2M 课程。
- 产物本地：`sts-lightspeed-toolkit/runs/v2_strat_act_room_2m/`（best/weights/log）、`runs/v2_strat_act_room_2m_test_best.log`、`..._test_weights.log`。

### 6.8 10M 混合（人类战斗 2×）+ 2M 分层（2026-12-13）

- 数据：标准 mix + 人类 train 战斗额外 1 份 + 修正 fair，共 77,538 场；train 63,878（AI 42,304、人类 20,662 ≈32.3%、fair 912），val 6,680，test 6,980；标准 combat test 仍用原始 6,852 场。
- Stage A（10M，无分层，init v2 15M）：
  - `best.pt` step 4,063,232：pass4 **37.58%**、win 74.77%、HP 19.21；
  - `weights.pt` step 10,092,544：pass4 **37.83%**、win 75.09%、HP 19.17。
- Stage B（2M `--stratify act_room`，init Stage A best）：
  - `best.pt` step 1,572,864：pass4 **38.50%**、win 75.66%、HP 18.83；
  - `weights.pt` step 2,097,152：pass4 **38.34%**、win 75.77%、HP 18.82；
  - 分 act（best）：act1 **43.60%**、act2 **27.86%**、act3 **29.70%**、act4 **11.23%**；ELITE **16.91%**、BOSS **9.25%**、MONSTER **49.77%**。

**结论：10M 混合 + 人类 2× + 2M 分层把标准 pass4 从 37.7% 抬到 38.50%（+0.8pp），但仍远低于 42%。** v2 15M 战斗线在 12M 追加训练后仍停在 ~38.5%，人类过采样没有突破瓶颈；继续在同一架构/数据上做 2M 课程收益很小。旧 46M 分层 48.22% 仍是唯一已验证过 42% 的 v2-兼容战斗基座；若目标仍是搜索数据 gate，应优先用 46M 分层 checkpoint 生成标签，或换更大规模/不同架构，而不是继续 v2 15M 的短课程。

- 产物本地：`sts-lightspeed-toolkit/runs/v2_mix_human_10m/`、`..._strat2m/`（best/weights/log）、`runs/v2_mix_human_10m_test_{best,weights}.log`、`runs/v2_mix_human_10m_strat2m_test_{best,weights}.log`。
- 数据构建：`sts-lightspeed-toolkit/tools/build_mix_human.py`；组合数据/ split 在 UCloud `/workspace/data/sts_human/combat_mix_human_fair*.jsonl/json`（可由脚本重建）。

## 7. v2 数据规模扩展与分层（2026-12-13，进行中）

### 7.1 新数据

- v2 100M 对局归档 67,156 局 → `ai_fights.py` 重建 **431,452 场 AI 战斗**（act1 400,432 / act2 30,806 / act3 214；act4 0），落在 `/workspace/data/sts_human/ai_fights_v2.jsonl`。
- 为避免 act1 淹没，训练只用 **act2/3 全部 31,020 场 + act1 随机 30,000 场 = 61,020 场**，run id 偏移 +50B，只进 train。
- 修正版单卡/遗物 fair 从 16 seeds 扩到 **64 seeds = 4,608 场**（`synthetic_single_card_relic_fair_v2_64.jsonl`，35 卡 + 17 遗物）。
- 人类 train 战斗复制 1 份（2×，20,662 场）。
- 组合 train **127,634 场**：AI 42,304 + ai_v2 61,020 + 人类 20,662 + fair 3,648；val 7,016；test 7,364（标准 combat test 仍用原始 6,852 场）。
- 构建脚本 `tools/build_mix_expanded.py`；数据/ split 在 UCloud `/workspace/data/sts_human/combat_v2_expanded*`。

### 7.2 分层

- 新增 `--stratify source`（`train_combat.py`）：默认 human 0.30 / AI 0.65 / fair 0.05；用于第一段 10M，避免人类/fair 被 61k v2 AI 稀释。
- 第二段 2M 仍用 `--stratify act_room`（act2–4/精英/Boss）。
- 运行：`runs/v2_expanded_10m`（10M source）→ `runs/v2_expanded_strat2m`（2M act_room）；结束后标准 test 评 best/final。
- 状态：**运行中**（2026-12-13 07:42Z 启动，2,296 sps，预计 90–110 分钟到 Stage A，随后 Stage B）。

### 7.3 大 archive 数据结果（10M source + 2M act_room）

- Stage A（10M，source 30/65/5，255,318 train）：
  - `best.pt` step 8,126,464：**pass4 41.74%**、win 78.53%、HP 17.43；act1 **46.05%** / act2 **27.73%** / act3 **38.22%** / act4 **17.89%**；ELITE 19.71% / BOSS 11.83% / MONSTER 53.25%；
  - `weights.pt` step 10,092,544：pass4 41.11%、win 78.75%、HP 17.34。
- Stage B（2M act_room，从 Stage A best）：
  - `best.pt` step 1,048,576：pass4 **41.58%**、win 78.58%、HP 17.32；act1 45.72 / act2 28.67 / act3 38.12 / act4 17.54；ELITE 19.50 / BOSS 12.85；
  - `weights.pt` step 2,097,152：pass4 41.23%、win 78.88%、HP 17.38。
- **判读**：数据规模 + source/act_room 分层把 v2 标准 pass4 从 **38.50% → 41.74%（+3.24pp）**，距 42% 仅 **0.26pp**（6,852 场的噪声量级）；预注册 gate 仍按点估计未通过，不能宣称过线。Stage B 2M 没有继续提升（41.58/41.23），说明 10M source 阶段已到当前数据/目标的上限。
- 与容量结论一致：**未扩容**，仅靠数据（旧 46M 231k train AI + 人类 2× + fair 64 seeds）和分层就把 v2 推到 41.7%；旧 46M 同容量仍 48.22–50.28%，下一步优先用旧 46M 基座/更多数据，而不是扩参。
- 产物本地：`sts-lightspeed-toolkit/runs/v2_archive_10m/`、`..._strat2m/`（best/weights/log）、`runs/v2_archive_10m_test_{best,weights}.log`、`..._strat2m_test_{best,weights}.log`。

### 7.4 B1k+D 口径复核与搜索标签（2026-12-13）

- **v2 40M**（step 40,370,176）：B1k **15.067** / D **15.523**；对 hp10@51M 配对 **−1.659 [−2.207,−1.108] / −1.279 [−1.694,−0.852]**，确实更低。
- **Reward2 Stage2**（step 20,054,016）：B1k **17.320** / D **17.787**；对 hp10@51M 配对 **+0.594 [+0.028,+1.165] / +0.985 [+0.556,+1.426]**，**超过旧 51M**，成为新最佳整局基线。此前 13.89 vs 16.726 是 100 局训练 eval 与 B1k/D raw greedy 的口径差，不是整局真实差距。
- **搜索标签**（旧 46M 分层 `strat2m_cont/best.pt`，48.22%，top-k 4/turns 2）：全 act 50 场 gate **11/50（22%）**、act1/2 **6/50（12%）**；mean human 0.00、search HP 22.12/31.52。标签含 `scenario`/`actions`/候选分数，已保存为 `runs/lowdamage_labels_46m_strat_50.jsonl`、`...act12_50.jsonl`；仍不足以作为高质量低战损示范，第 2 步继续弱。
- 结论：v2 40M 低，但 Reward2 课程是有效线；容量仍不是当前瓶颈（旧 4.34M combat 50.28%）；下一步优先 Reward2 基线上的数据/目标，而不是扩容。
