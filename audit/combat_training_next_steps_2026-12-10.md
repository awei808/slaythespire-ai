# A20 战斗专项训练：可行性与下一步方案（2026-12-10）

> **历史快照**：本方案及其中的人类战斗伤害数字来自旧数据和当时的训练状态，只描述 2026-12-10 的决策依据，不能作为当前人类战斗或当前训练基线。当前人类战斗参考以 [`human_data_830_stats_2026-12-19.md`](human_data_830_stats_2026-12-19.md) 为准；该数据没有人类逐次出牌动作。

## 结论

**可行，建议开展；先做小预算诊断，再决定正式预算。** 当前新配置 A20 run 已完成至 46,792,704 步，最后 checkpoint 为 46,006,272；最新训练协议评估 A20 greedy 为 12.15 层、100 局零胜。训练归档的真实 vanilla A20 部分显示 act1 平均每战净掉血 9.60 HP，人类胜局约 4.50 HP。这个差距给战斗资源效率微调留下明确目标；整局继续增加少量步数的预期价值较低。

**用户口径（2026-12-10 已确认）**

- HP 阈值暂定 **+4 HP/战**：净 HP 损失 ≤ 人类同一 encounter/act 的均值 + 4；不是 +3，也不是每局总量。
- **放弃药水阈值**：药水只做诊断；单场 reward 仍保留小药水成本（场景里的药水是免费的，完全不罚会诱导每场倒光药水）。
- 人类数据只用“人类战前状态 + `human_hp_loss` 目标”，PPO 只要求战斗 HP 达标；模型自身场景同样口径。
- “翻旧种子重新训练”= 在**战斗专训用过的种子 + 一部分以前用过但未进专训的种子**上做整局训练，观察战斗专训前后 floor；这批种子是 training-set，不是泛化评测。

用当前 46M 归档（modifier=0、真实初始卡组、最后 40k 局）量化：act1 净 HP 损失模型 **9.60/战**、人类 **4.50/战**；+4 → **8.50**，需要再降 **1.10/战（−11.5%）**；按中位数是 6.0 → 5.0（−1.0，−16.7%）。旧 500k 战斗专训的改善量级远小于此，因此 0.5–1M 只做诊断，正式训练按 5–10M 步规划。

战斗专项的目标应是改善“模型自己会遇到的战前状态”下的通关、掉血和资源使用。人类数据没有战斗动作，不能做战斗行为克隆；它只能提供战前状态和战后 HP/药水成本参考。

## 当前可用能力

- `human_fights.py` 可从人类 A20 胜局重建战前场景，已有约 13,211 条。它们覆盖 act1–4，但人类胜局场景的牌组质量和到达楼层远强于当前模型早期状态，单独训练存在明显分布偏移。
- `ai_fights.py` 可从整局 `episodes.jsonl` 还原模型自身战前牌组、遗物、HP 和遭遇，并附上人类同遭遇/幕的平均伤害参考。它过滤 modifier 局、非真实初始卡组和非 A20 局，适合作为本轮主训练场景来源。
- `train_combat.py` 使用与全局模型相同的 `EmbedAgent`；只要 checkpoint 的 `model` 配置与完整 `agent` state dict 匹配，本轮新权重可直接加载。它会新建 Adam optimizer，不是从 `train_state.pt` 续训。
- 单场奖励和全局 `config.json` 的 `r_*` 完全独立。每步默认扣 0.002；战斗结束时奖励为 `cost_weight × (human_cost − player_cost) + win_bonus × (+1 胜 / −1 负)`，另加 `−hp_penalty × max(0, hp_loss_abs − (human_hp_loss_abs + hp_margin)) / before_max`；截断另扣 1。成本是 `hp_loss / max_hp + 0.2 × used_potions`，人类成本按对应参考值计算。不要把整局的 `r_hp_by_act`、`r_cards`、`r_noprog` 或 `r_human_hp` 当成单场训练中生效的奖励。
- `--seed-copies` 默认 2：同一战前状态复制后只变更战斗 RNG seed，增加随机覆盖，不会增加牌组/HP/遗物状态的多样性。数据按 **`run_seed` 组**做 80/10/10 切分，避免同一原始种子经树分叉洩漏到不同集合；没有 act、房型或 encounter 分层。

## 建议的实验流程

### 1. 固定并检查起点

主起点使用本轮 run 的 `weights.pt`（step 46,006,272）。加载前记录 checkpoint 的 `steps`、`ascension`、`modifier`、`model`，确认 state dict 可由当前 `EmbedAgent` 严格加载。若云端另有更晚且属于同一配置的 checkpoint，先确认其真实训练配置和评估，再决定是否替换；旧配置 100M 权重不可用作起点。

### 2. 生成 AI 自身场景并审查覆盖

```bash
python examples/silent_a20/ai_fights.py \
  --episodes runs/silent_a20_next_3080ti_cards_50m/episodes.jsonl \
  --human D:/slaythespire-ai/data/sts_human/A20runs.json \
  --out D:/slaythespire-ai/data/sts_human/ai_fights_cards_46m_full.jsonl

python verify/combat_check.py D:/slaythespire-ai/data/sts_human/ai_fights_cards_46m_full.jsonl
```

先报告样本总数以及按 act、普通/精英/Boss、encounter 和 run 的数量；确认 act1 精英、act1 Boss、act2 前段都够覆盖。当前生成器不做场景加权，训练端按输入行顺序循环；若检查发现稀有关键战斗样本不足或分布失衡，先做数据重采样/分层能力，再开长训。保留现有 `ai_fights_a20.jsonl`，不要覆盖旧实验数据。

### 3. 先做小预算训练诊断

用新 checkpoint、AI 自身场景开始 **0.5–1M 步**诊断，输出到全新目录，例如 `runs/silent_a20_combat_cards_46m_probe/`；保持 `--seed-copies 2`，不启用现成不存在的权重参数。训练前记录按 run 切分后的 train/validation/test 样本构成，并确保固定评估种子不混入训练场景 seed。

`train_combat.py --eval-only` 最初只固定推进环境步数，未完成的战斗不会进入 summary；该缺口已在 2.7 补上，现在每场跑到终止/截断并按 scenario 去重，报告 win、绝对 HP、`pass4`、药水、player/human cost，并按 act、房型和 encounter 分桶。训练期 validation 也使用同一完整评估。

### 4. 用完整局固定种子评估决定是否扩训

将微调前后权重用同一 A20 固定种子集做 paired greedy 全局评估；至少 200 局筛选，候选通过后用 1,000 局确认，并查看 act1 elite/Boss 相关死因和分幕 floor。只有在以下条件都满足时，才进入正式 **5–10M 步**训练：

1. held-out 战斗集按 act/encounter 的净 HP 损失 mean ≤ 人类均值 + 4，且 `≤ human+4` 的通过率 ≥ 70–80%；药水只记录，不设上限；
2. act1 elite/Boss 不退化，turns 不显著变长，截断率不升高；
3. 完整局 A20 floor 不退化，且 act1 生存有对应改善。

若 held-out 单场指标改善、全局表现不动或变差，停止扩大预算，检查训练场景与实际策略分布之间的差异。全局 checkpoint 另存，禁止覆盖主模型和原始训练产物。

> 实际执行记录（2026-12-11）：用户决定先跑 5M 作为正式验证；结果见 2.10，整体提升但精英/Boss 与 act2–4 没有收益，gate 未通过，因此不 merge、不启动 B 整局阶段。

**切分必须按 `run_seed` 组，不能按 episode index/run。** 46M 归档有树分叉：同一原始 `seed` 会对应多个 episode（`run` 不同），按 run 切会让同一个 seed 同时出现在 train 与 test——当前按 run 的切分里 train∩test 有 2,861 个 ai run_seed 重叠。`tools/mix_combat_data.py` 必须加 `--group-by-seed`，切完校验 ai/human 的 `run_seeds` 在 train/val/test 两两无交集；否则“held-out 种子”和整局再训练的前后对比都作废。

### 2.4 已生成的 46M 战斗数据（2026-12-10）

- `data/sts_human/ai_fights_cards_46m_full.jsonl`：536,545 场、81,509 runs（uncapped；`--max-fights 120000` 的文件是 act1 偏置，不要用于混数据）。
- `data/sts_human/combat_cards_46m_mix.jsonl`：66,055 场 = 52,844 AI + 13,211 人类（80/20），39,622 runs；按 **run_seed 组** 80/10/10 切分，train 52,635 / val 6,568 / test 6,852，run 不重叠，ai/human 的 run_seed 三分交集均为 0。
- `data/sts_human/combat_cards_46m_split.json`：run 列表 + 每个 split 的 source/act/room/encounter 统计。
- **覆盖偏差**：mix 的 act1 73.3%、act2 10.2%、act3 12.9%、act4 3.6%；AI 自身几乎到不了 act3（46M run act3 死亡 46、act3 AI 场景只有 178），所以 act3/4 实际由人类胜局场景主导，deck 强度偏高。act3/4 的 gate 要单列，不能把人类 deck 的结果当成模型 deck 的结果。

### 2.5 46M 在 held-out mix 上的战斗基线（2026-12-11）

- 46M checkpoint、seed-disjoint mix 的 test split **6,852 场**、greedy：`pass4` **0.45549**；`hp_loss_abs` **15.918** vs 人类 **5.463**；`win` 0.815；`hp_frac` 0.238；药水 0.003/战。
- 按 act 的 `pass4`：act1 **0.4821**（4,814 场，13.49 vs 5.31）、act2 **0.3378**（743，17.11 vs 5.20）、act3 **0.4842**（1,010，18.80 vs 3.58）、act4 **0.2105**（285，43.69 vs 15.46）。
- 按房型：MONSTER **0.5683**（4,684，8.36 vs 3.55）、ELITE **0.2424**（1,390，27.76 vs 8.00）、BOSS **0.1568**（778，40.26 vs 12.46）。
- 旧 run 切分的 6,605 场基线是 0.466 / 15.69 / 5.73；新 seed-disjoint 集略难，以 0.455 为准。
- 这说明 +4 门槛在 act1 精英/Boss 上差距很大；**Phase 0 的 0.5–1M 只做相对改善诊断，不要求立刻达到 70–80% pass4**；Phase 1（5M）再按 act×房型设门槛，精英/Boss 单列。
- 复核命令（4060 上约 2m38s）：
  `python examples/silent_a20/train_combat.py --data ../data/sts_human/combat_cards_46m_mix.jsonl --split-json ../data/sts_human/combat_cards_46m_split.json --load runs/silent_a20_next_3080ti_cards_50m/weights.pt --out runs/_eval_combat_46m --eval-only --device cuda`
- `train_combat.py` 的旧默认 `--load runs/silent_a20_human/weights.pt` 与当前 obs 不兼容，已改为必填；所有新训练必须显式传 46M checkpoint。

### 2.6 B/D 整局种子文件（2026-12-10）

- `tools/build_fullrun_seed_file.py` 已生成：
  - B：`data/sts_human/fullrun_seeds_train.txt`，**14,674** 个唯一 seed = train-AI 12,059 + train-human 1,065 + 旧 seed 1,550。
  - D：`data/sts_human/fullrun_seeds_heldout.txt`，**1,599** 个 = test-AI 1,441 + test-human 158；B∩D=0，D 与 train/val 也无交集；777 eval seeds 已排除。
- **B-only 预算约 2.325M 步**（14,674 × 平均局长 158.5）。5M 整局训练约需 3.15 万局，FIFO 池会在 ~2.33M 耗尽并回落到未指定 seed；若必须 5M，用 `build_fullrun_seed_file.py --cycle-to 34500`（显式重复 B，约 1.7×），否则按 **2.3M B-only** 规划并监控 `seed_pool_left`。
- `--cycle-to` 默认关闭；不重复 seed 时文件是排序唯一的。

### 2.7 工具就绪（2026-12-11）

- `combat_env.py` / `train_combat.py`：+4 门槛奖励、绝对 HP / `human_hp_loss_abs` / `pass4`、按 act/room/encounter 汇总、逐场完整 held-out 评估、`--split-json`；默认 `--load` 已改为必填（旧 human 默认与当前 obs 不兼容）。
- `bindings/sts_rl/vec.py` + `sim/bindings/sts_env.cpp`：显式 seed pool（FIFO、同 step 多 slot 按 slot 序、无 pool 保持旧行为、1/8 线程一致）；`train.py --seed-file` 支持文本/JSON、SHA 校验、`seed_state`/`seed_file` 存档、`--resume` 精确恢复 pool 游标与 fallback 序列；绑定已重编译并同步 `build/core/Release/`，replay `reproduces: yes`。
- `tools/merge_combat_into_state.py`：把 combat `weights.pt` 的 agent 合并进 46M `train_state.pt`，保留 Adam/opt_w/step/resets/modifier/seed_state；严格检查模型配置、state-dict keys/shapes 和 optimizer；46M 自合并测试通过，`train.py --resume` 可加载。
- `tools/build_fullrun_seed_file.py`：B/D 整局 seed 文件（B 14,674、D 1,599；B∩D=0；777 排除；B-only 约 2.3M 步）。
- **旧 combat checkpoint 不兼容**：`runs/silent_a20_combat_ai_*` 是旧 obs（1761/299 tensors）；merge 工具会拒绝，必须从 46M 当前模型重新做 combat 专训。

### 2.8 B/D 整局测评

- `eval.py` 已支持 `--seed-file`（文本/JSON，覆盖 `--seed-base/--seeds`），meta 记录文件 SHA-256。
- B 有 14,674 个 seed，整份评为 1 万局级太贵；先固定抽 1,000 个 B seed 做战斗专训前后 paired 对比，D 用 1,599 个 test seed（可再抽 1,000）。固定 777 eval 池仍单独跑，绝不进 B/D。
- 示例（B 子集需先生成，例如固定 seed 0 抽 1,000 行）：
  `python examples/silent_a20/eval.py --weights <run>/weights.pt --name <name> --ascensions 20 --modes greedy --seed-file ../data/sts_human/fullrun_seeds_train_1k.txt --out runs/eval_B1k`
  `python examples/silent_a20/eval.py --weights <run>/weights.pt --name <name> --ascensions 20 --modes greedy --seed-file ../data/sts_human/fullrun_seeds_heldout.txt --out runs/eval_D`

### 2.9 1M 诊断结果与 5M 正式训练（2026-12-11）

**1M 诊断**：`runs/silent_a20_combat_cards_46m_probe`，从 46,006,272 checkpoint 起步，mix + seed-disjoint split，+4 HP / 药水成本 0.2，val 每 262k 完整跑到结束。最终 test 6,852 场：

| 指标 | 46M 基线 | 1M 诊断 | 变化 |
|---|---:|---:|---:|
| `pass4` | 0.45505 | **0.47388** | **+1.88pt** |
| `hp_loss_abs` | 15.94 | 15.72 | −0.22 |
| `win` | 0.815 | 0.816 | +0.1pt |
| act1 `pass4` | 0.483 | 0.512 | +2.9pt |
| act2 `pass4` | 0.338 | 0.347 | +0.9pt |
| act3 `pass4` | 0.480 | 0.466 | −1.4pt |
| act4 `pass4` | 0.207 | 0.189 | −1.8pt |
| MONSTER | 0.568 | 0.599 | +3.1pt |
| ELITE | 0.240 | 0.237 | −0.3pt |
| BOSS | 0.158 | 0.143 | −1.5pt |

- 验证集 `pass4` 在 262k/524k/786k/1.048M 为 0.4641/0.4709/0.4756/0.4686，不单调；1M test 的增益集中在 act1 普通战，**精英/Boss 没有改善，act3/4 略退化**。+4 gate 未达到（当前仍比人类均值高约 10.3 HP/战），1M 只证明“可以学、方向部分正确”，不足以作为最终 gate 通过。
- 诊断命令实际配置：`--steps 1000000 --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 --seed-copies 2 --lr 1e-4 --hp-margin 4 --potion-weight 0.2`；`--load runs/silent_a20_next_3080ti_cards_50m/weights.pt`。

**5M 正式训练已启动**：`runs/silent_a20_combat_cards_46m_5m`，PID 78043，启动时间 2026-12-11 03:15 UTC；与诊断相同的 mix/split/+4/药水成本，`--steps 5000000 --eval-every 1000000 --save-every 500000`。前两个 iteration 约 3.1k sps、37s update，预计 25–30 分钟；每 1M 做完整 val，结束时做 test。5M 结果出来前不启动 B 整局阶段，也不改 sim core。

### 2.10 5M 正式训练结果（2026-12-11）

- 训练在 31 分钟内到 5,111,808 步（约 3.1k sps）。val 曲线：1M **0.4598** / 2M **0.4618** / 3M **0.4700** / 4M **0.4770** / 5M **0.4808**；HP 15.81 → 15.44；熵 0.720 → 0.547。
- 5M 权重在 test 6,852 场：`pass4` **0.48351**，`hp_loss_abs` **15.596**，win **0.8125**，potions 0.0025。
- test 分 act：act1 **0.5312**（4,814 场）、act2 **0.3311**（743）、act3 **0.4554**（1,010）、act4 **0.1754**（285）；分房型：MONSTER **0.6144**、ELITE **0.2338**、BOSS **0.1414**。
- 同一 test split 的 46M 基线复核：`pass4` **0.45549**，HP **15.918**；act1 **0.4821**（4,814）/ act2 **0.3378**（743）/ act3 **0.4842**（1,010）/ act4 **0.2105**（285）；MONSTER **0.5683** / ELITE **0.2424** / BOSS **0.1568**。
- 5M 相对基线的变化：act1 **+4.9pt**、act2 **−0.7pt**、act3 **−2.9pt**、act4 **−3.5pt**；MONSTER **+4.6pt**、ELITE **−0.9pt**、BOSS **−1.5pt**。整体 +2.85pt，**全部来自 act1 普通战**；1M probe test 0.47388，5M 只再 +0.96pt。act2–4 与 ELITE/BOSS 的点估计均为负，但按各自样本量（743/1,010/285、1,390/778）未达显著，结论是**没有收益**，不是“显著变差”。
- +4 gate 仍远未达到：整体 15.60 HP 对人类 5.46，要 ≤9.46 才过；`pass4` 48.4% 对目标 70–80%。**按预注册 gate，5M 不通过，不应把该权重 merge 回 46M，也不应直接开始 B 整局阶段。**
- 直接结论：单场 PPO + 现有 mix 能把 act1 普通战继续压低（MONSTER 0.614），但学不到精英/Boss 的 HP 效率；act2–4 覆盖不足和精英/Boss 样本权重是下一层瓶颈，不是再加 HP 惩罚或再拉长训练。下一步应先做 act×房型加权/分层采样，并用固定 RNG seed + 1–2M 早停重跑，确认精英/Boss 不退化后再谈 merge。

### 2.11 分层 + 固定种子 2M（2026-12-11 启动）

5M 的 gate 失败说明继续拉长同一分布没有意义。下一轮改成 **act×房型分层采样 + 固定 RNG seed + val 早停**，预算 2M：

- 代码：`train_combat.py` 新增 `--seed`、`--stratify act_room`、`--target-json`、`--patience`/`--min-delta`/`--min-steps`；每个 PPO iteration 用 `StratifiedSampler` 重采样 2,048 个场景，写 `best.pt`（最佳 val `pass4`）。
- 默认目标：act1 M/E/B = .30/.15/.08，act2 = .08/.08/.05，act3 = .06/.08/.06，act4 = .03/.03；即 act1 53%、act2 21%、act3 20%、act4 6%，MONSTER 44% / ELITE 34% / BOSS 22%。源数据约 75% MONSTER、10% BOSS，目标显著提高精英/Boss 和 act2–4。
- 运行：`runs/silent_a20_combat_cards_46m_strat2m`，`--steps 2000000 --eval-every 250000 --save-every 500000 --patience 4 --min-delta 0.0005 --min-steps 1000000 --seed 20261211`；从 46,006,272 checkpoint 起步。
- 131k smoke 通过：`pass4 0.4552`（1 iteration，符合预期），`tokens 82.6`、`micro_min 11`；重场景（act3/4 人类牌组）使 token budget 切出更小 micro-batch，速度约 2.4k sps，未 OOM。
- 2M 实际 val `pass4`：262k .4569 / 524k .4607 / 786k .4595 / 1.048M .4632 / 1.31M **.4673（best）** / 1.57M .4627 / 1.83M .4647 / 2.097M .4660；HP 15.84 → 15.21。
- **best.pt（1,310,720 步）test 6,852**：`pass4` **0.47534**，HP **15.386**，win **0.8231**；act1 **0.5091** / act2 **0.3230** / act3 **0.4960** / act4 **0.2281**；MONSTER **0.5914** / ELITE **0.2576** / BOSS **0.1658**。
- 对比 46M test 基线（0.4555 / 15.918；ELITE .2424 / BOSS .1568）：整体 **+1.98pt / −0.53 HP**；**ELITE +1.5pt、BOSS +0.9pt、act3 +1.2pt、act4 +1.8pt**，但 act2 −1.5pt、act1 仍低于 5M。对比 5M 的 test（0.4835 / 15.596；ELITE .2338 / BOSS .1414）：2M-best 整体低 0.8pt，但 **HP 更好、精英/Boss 和 act3/4 更好**；方向是对的，只是总量还不够。
- 预注册 +4 gate 仍未通过（15.39 HP vs 9.46，`pass4` 47.5% vs 70–80%），因此仍不 merge。下一轮从 best.pt 继续 2M（新 seed，保持同一 target），验证“更长分层训练”是否能把整体 `pass4` 推过 5M 且保留精英/Boss 收益。
- 续训 `runs/silent_a20_combat_cards_46m_strat2m_cont`（seed 20261212，从 1,310,720 步 best.pt 起）：val 262k .46818 / 524k .46803 / 786k .47031 / 1.048M .47107 / 1.31M .46468 / 1.57M .46498 / 1.83M .47077 / **2.097M .47549（best）**；HP 15.35 → **15.05**。
- **续训 best.pt test 6,852**：`pass4` **0.48219**，HP **15.047**，win **0.8294**；act1 .5137 / act2 .3311 / act3 **.5139** / act4 **.2316**；MONSTER .6001 / ELITE **.2590** / BOSS **.1710**。
- 对比 5M test（0.48351 / 15.596 / win .8125；ELITE .2338 / BOSS .1414）：整体仅 **−0.13pt**，但 HP **−0.55**、win **+1.7pt**、act3 **+5.9pt**、act4 **+5.6pt**、ELITE **+2.5pt**、BOSS **+3.0pt**；代价是 act1 −1.8pt。**分层续训基本在整体持平的条件下修好了 5M 的精英/Boss、act3/4 和 HP 结构。**
- +4 gate 仍未达到（15.05 vs 9.46，`pass4` 48.2% vs 70–80%），所以按预注册 gate 仍不 merge。但当前最佳候选已从 5M 换成 `strat2m_cont/best.pt`；若要做 B 整局，应先做 B1k 小规模 paired 诊断，而不是直接开 2.3M。

### 2.12 从分层续训 best 再跑 5M（2026-12-11 启动）

用户决定从当前最佳 `runs/silent_a20_combat_cards_46m_strat2m_cont/best.pt`（绝对约 3,407,872 步，val `pass4` .47549，test .48219 / HP 15.047）继续战斗专训 5M：

- 输出 `runs/silent_a20_combat_cards_46m_strat_cont5m`；同一 mix/split、同一 act×房型 target、`--hp-margin 4 --potion-weight 0.2`。
- `--steps 5000000 --seed 20261213 --stratify act_room --eval-every 500000 --save-every 1000000 --patience 4 --min-delta 0.0005 --min-steps 2000000`。
- 目标：确认分层收益能否在更长训练下继续提高整体 `pass4`，同时保留 ELITE/BOSS、act3/4 与 HP 优势；最终按 best.pt 做 test，gate 仍以 +4/70–80% 判定。
- 2026-12-11 07:23 UTC 启动；加载 step 2,097,152（相对续训目录），source counts 与 target 正常。
- val：524k .4657 / HP 15.18，1.048M .4695 / HP 15.06，1.57M .4706 / HP 15.08，2.097M .4694，2.62M .4767 / HP 14.93，3.15M .4773 / HP 14.98，3.67M .4802 / HP 14.82，**4.06M .4826（best） / HP 14.85**，ELITE .2244、BOSS .1749、act3 .5072；5M 末 eval .4770，best 保留在 4.06M。
- **5M best.pt test 6,852**：`pass4` **0.49168**，HP **14.788**，win **0.8363**；act1 .5214 / act2 .3553 / act3 **.5248** / act4 **.2281**；MONSTER .6093 / ELITE **.2719** / BOSS **.1761**。
- 对比旧 5M（0.48351 / 15.596 / ELITE .2338 / BOSS .1414）：整体 **+0.82pt**、HP **−0.81**、win **+2.4pt**、act3 **+6.9pt**、ELITE **+3.8pt**、BOSS **+3.5pt**。这是新的最佳。
- +4 gate 仍未过（14.79 vs 9.46，`pass4` 49.2% vs 70–80%），但方向连续正确；从该 5M best 再启动 5M 续训（到 10M 量级，`runs/silent_a20_combat_cards_46m_strat_cont10m`，seed 20261214）。
- **10M 量级续训结果（2026-12-11 08:35 UTC）**：val 在 1.048M 达到 `.48706` 后连续 4 次未改善，早停于相对 3.01M（绝对链约 10.5M 步）；best.pt 保留在相对 1.048M。**best.pt test 6,852：`pass4` 0.50277**，HP **14.526**，win .8339；act1 .5320 / act2 .3647 / act3 .5307 / act4 **.2702**；MONSTER .6204 / ELITE **.2827** / BOSS **.1877**。
- 对比上一 5M best（0.49168 / 14.788 / ELITE .2719 / BOSS .1761）：整体 **+1.11pt**、HP **−0.26**、ELITE +1.1pt、BOSS +1.2pt、act4 +4.2pt，几乎全部分桶都改善。**这是新的最佳候选**。
- +4 gate 仍未达到（14.53 vs 9.46，`pass4` 50.3% vs 70–80%），所以仍不 merge；下一步若要继续，应做 **B1k 整局 paired 诊断**确认 floor，而不是无限加战斗步数。

### 2.13 B1k 整局 paired 诊断（2026-12-11）

用 `fullrun_seeds_train_1k.txt` 的同一 1,000 个 B seed，A20 greedy，paired 比较：

| 指标 | 46M baseline | 10M combat merged | 差 |
|---|---:|---:|---:|
| mean floor | **16.099** | 15.429 | **−0.670** |
| median floor | 16 | 16 | 0 |
| paired floor 95% CI | — | — | **[−1.119, −0.221]** |
| seed 变好/变差/持平 | — | — | 296 / 364 / 340 |
| act1 死亡 | 651 | 693 | +42 |
| act2 到达 | 345 | 302 | −43 |
| skip 率 | 0.0768 | **0.0293** | −4.8pt |
| deck | 22.22 | 22.47 | +0.25 |
| fights | 8.95 | 8.67 | −0.28 |
| turns | 31.45 | 29.62 | −1.83 |
| win | 0 | 0 | 0 |

**结论：B1k paired 失败。** 单场 test 的 `pass4 0.50277` 没有转成整局 floor；merged 权重在训练 seed 上就掉了 0.67 层，且更多死在 act1、更少到达 act2。合并后的 skip 率从 7.7% 降到 2.9%，说明单场战斗微调改变了整局的 OOC/抓牌行为（更倾向抓牌），而不是只改战斗动作。B1k 是训练集，连训练集都退化，不能再用 D/777 解释为泛化问题。

因此：**不 merge、不启动 B 长训**。下一步如果要继续，必须把整局 OOC/BC prior、W head 或全局长策略纳入训练，或做“只合并部分层/加 KL 约束”的 merge，而不是把纯单场 PPO agent 直接替换进 46M。

产物：merged 权重 `runs/silent_a20_next_3080ti_cards_50m_strat10m_merge_20261211/`；baseline/merged 逐 seed 结果 `runs/eval_B1k_46m/eval_seeds.jsonl` 和 `runs/eval_B1k_strat10m/eval_seeds.jsonl`；汇总 `runs/b1k_paired_summary.json`。

### 2.14 融合权重整局续训 5M（2026-12-11 启动）

用户决定先提交文档，然后把 merged 权重当作“融合起点”继续整局训练 5M，观察融合是否会被 PPO 调整好：

- 起点：`runs/silent_a20_next_3080ti_cards_50m_strat10m_merge_20261211/train_state.pt`（agent=10M best，保留 46M Adam/step）。
- 输出：`runs/silent_a20_next_3080ti_cards_50m_strat10m_merge5m_20261211`；`--resume --steps 51,006,272`（绝对目标，5M）。
- 默认 config + 旧 46M 参数：2048 envs、rollout 64、compact、no graphs、token budget 196608、BC prior 0.02、W every 4、modifier、A20、eval A0/A20。
- 训练结束自动用同一 B1k seed 文件跑 `eval_B1k_merged5m`，与 `eval_B1k_46m` paired；若 floor 仍下降，说明 5M 整局 PPO 也救不回这种融合。
- 48.0M 中途 eval（resume 后 2M）：A20 sampled **11.15** / greedy **12.09**，A0 **23.49 / 24.90**；对照 46M 在 45.09M 的 A20 11.82/12.15、A0 24.88/25.91，仍然偏低。
- 50.07M 中途 eval（resume 后 4M）：A20 sampled **12.12** / greedy **12.14**，A0 **24.82 / 25.46**；A20 sampled 已恢复，greedy 与 46M 基本持平。
- **5M 结束后的 B1k paired（同一 1,000 B seed）**：46M baseline mean floor **16.099** vs fused full-run **16.214**，paired delta **+0.115**，95% CI **[−0.398, +0.628]**；375 好 / 370 差 / 255 持平。act1 死亡 664 vs 651，act2 到达 332 vs 345；skip **6.4% vs 7.7%**，deck 22.31 vs 22.22，turns 30.22 vs 31.45，fights 8.99 vs 8.95。
- 结论：5M 全局长训把“直接 merge 后 B1k −0.67 层”修回到与 46M **统计上无差异**（+0.115，CI 跨 0），**但没有正收益**。融合权重不是更好的策略，只是不再崩；46M baseline 仍应作为主模型，fused 权重只作为“融合修复”证据保留。

### 2.15 2026-12-11 收口：混合路由、OOC 规则与 HP 定价

本节之后，战斗专训线停止。完整数据见 [HP 定价与 OOC 报告](hp_pricing_and_ooc_2026-12-11.md)。

- **混合路由 B1k（0 训练）**：战斗内用 `strat_cont10m/best.pt`、局外用 46M，B1k **−0.369 [−0.713,−0.025]**；只 act1 路由 **−0.390**；战斗内药水换回 baseline **−0.260 [−0.580,+0.060]**。OOC 行为完整保留（skip 7.79% vs 7.68%、upgrades 0.656 vs 0.668）→ 失败不是 merge 的 OOC 漂移，而是 specialist 的 act1 Boss 策略接近抛硬币（救回 73 局、葬送 104 局；act2+ 中性 −0.04）。
- **OOC 硬规则 B1k**：营火 HP≥50% 强制 SMITH **−1.104**、HP≥35% **−1.634**、再加人类卡 top-1 硬 mask **−3.854**。升级数升到 1.01–1.05，但每多一次升级掉 1.1–1.6 层；0.54 升级/局是 HP 短缺的结果。
- **HP 定价 A/B**：从 46M 续训 5M，`r_hp_by_act [0.4,0.15,0.05,0]→[1.0,0.4,0.15,0.05]`，B1k **+0.627 [+0.130,+1.124]**、D **+0.837 [+0.452,+1.221]**；再续 5M 无增量（56 vs 51 −0.287/−0.233）。**新基线 `runs/silent_a20_next_3080ti_cards_50m_hp10_5m/weights_51m_best.pt`（51,118,080 步）。**
- **OOC 诊断**：hp10@51M 系统性拒绝延迟收益卡（Footwork 0.7% vs 77.5%、Catalyst 0% vs 76.5%、Well-Laid Plans 0% vs 58.6%），超配即时攻击；营火升级占比 4% vs 80%；`CARD_FACTS` 对 Catalyst/Well-Laid Plans/Blade Dance 编码残缺。
- **判定**：不再 merge、不再做 KL/OOC 战斗训练、不再加 HP 权重、不再用硬 OOC 规则。下一步是 CardFacts 增补（暂缓，先调研外部实现）。

## 旧种子整局再训练（training-set 曲线）

- 在 **B = 战斗专训种子 + 一部分以前用过但未进专训的种子**（`fullrun_seeds_train.txt`，14,674）上，从战斗专训权重做整局 PPO；同一批 B 上 paired 比较战斗专训前后的 floor。B-only 预算约 **2.3M 步**；5M 需 `--cycle-to` 重复 seed 或接受回落到未指定 seed。
- B 是已见种子：这个前后对比只能回答“战斗专训在训练集上把 floor 推了多少”，不能当作泛化结论。
- 必须同时留一组**从未用于任何训练**的 held-out D，并保持固定 eval 池 `run_seed(777, i)`/10777 完全不训练；只有 D/777 也提升，才算真实收益。
- 若 B 涨、D/777 不涨，说明是记忆/过拟合：增加 held-out、模型场景和 RNG 覆盖，而不是继续加 B。

## 需要明确的实现缺口

- 没有 elite/Boss 加权采样，也没有 act/encounter 分层拆分；`ai_fights.py` 输出的频率就是训练中的频率。
- 没有单场 modifier 随机化选项；目前场景默认 vanilla。`seed-copies` 只改变同一场景的 RNG。
- `train_combat.py` 的完整评估已补：`evaluate()` 每场跑到终止/截断并按 scenario 去重；`--eval-only` 可用于 held-out gate。剩余是 act/room 的分层报告与 95% 置信区间。
- `play_hybrid.py` 可做战斗策略与局外策略的抽样混合 sanity check，但要求 CUDA，且不是 `eval.py` 的固定种子 paired 协议；只能辅助观察。
- 单场训练没有整局的 BC prior/OOC 规则，也不会训练 W head 的辅助目标；这不妨碍它作为 combat policy 微调，但须用全局评估判断副作用。
- `combat_env.py` 已记录绝对 HP、`human_hp_loss_abs`、`pass4`，`train_combat.py` 已有 `--hp-margin 4` 门槛惩罚；本轮结论是**门槛本身没有让精英/Boss 改善**，需要场景加权而不是再加一层 HP 奖励。
- 药水阈值虽然放弃，但 `potion_weight`（默认 0.2）应保留为训练成本；建议不要把它设成 0。

## 推荐判断

评估闭环与 +4/pass4 指标已补齐；1M 诊断和 5M 正式验证都已完成（2.9–2.10），**+4 gate 未通过**：整体仍是 15.6 HP vs 人类 5.46，增益只来自 act1 普通战。下一步不应继续拉长训练或再加 HP 惩罚，而是用 **act×房型加权/分层采样**补精英/Boss 和 act2–4，并用固定 RNG seed + 1–2M 早停重跑；B/D 整局阶段等 gate 通过后再启动。场景主体仍用 AI 自身真实 A20 记录，真人场景只作辅助覆盖；精英/Boss 重加权必须由数据/采样机制显式实现，不能通过改 `r_*` 假装实现。旧战斗专项的 14.4–14.5 floor 结果来自旧权重与旧奖励设置，只能作为历史参照。

## 相关实现

- `sts-lightspeed-toolkit/examples/silent_a20/train_combat.py`
- `sts-lightspeed-toolkit/examples/silent_a20/combat_env.py`
- `sts-lightspeed-toolkit/examples/silent_a20/ai_fights.py`
- `sts-lightspeed-toolkit/examples/silent_a20/human_fights.py`
- `sts-lightspeed-toolkit/examples/silent_a20/eval.py`
- `sts-lightspeed-toolkit/verify/combat_check.py`
- `PROGRESS.md` 1.27–1.28
