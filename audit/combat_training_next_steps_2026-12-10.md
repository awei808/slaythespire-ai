# A20 战斗专项训练：可行性与下一步方案（2026-12-10）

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
- 单场奖励和全局 `config.json` 的 `r_*` 完全独立。每步默认扣 0.002；战斗结束时奖励为 `cost_weight × (human_cost − player_cost) + win_bonus × (+1 胜 / −1 负)`；截断另扣 1。成本是 `hp_loss / max_hp + 0.2 × used_potions`，人类成本按对应参考值计算。不要把整局的 `r_hp_by_act`、`r_cards`、`r_noprog` 或 `r_human_hp` 当成单场训练中生效的奖励。
- `--seed-copies` 默认 2：同一战前状态复制后只变更战斗 RNG seed，增加随机覆盖，不会增加牌组/HP/遗物状态的多样性。数据按 run 做固定 80/10/10 切分，避免同一 run 洩漏到不同集合；没有 act、房型或 encounter 分层。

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

当前 `train_combat.py --eval-only` 只固定推进一定环境步数，未完成的战斗不会进入 summary，因此不能作为完整 held-out 战斗评估。先修正或另写评估器，使其逐场运行到终止/截断，并报告 win、HP fraction、药水、player/human cost、turns、截断率；按 act、房型和 encounter 分桶。`train_combat.py` 训练期的 validation 也要确认是否完整覆盖每一场战斗，不能只看均值。

### 4. 用完整局固定种子评估决定是否扩训

将微调前后权重用同一 A20 固定种子集做 paired greedy 全局评估；至少 200 局筛选，候选通过后用 1,000 局确认，并查看 act1 elite/Boss 相关死因和分幕 floor。只有在以下条件都满足时，才进入正式 **5–10M 步**训练：

1. held-out 战斗集按 act/encounter 的净 HP 损失 mean ≤ 人类均值 + 4，且 `≤ human+4` 的通过率 ≥ 70–80%；药水只记录，不设上限；
2. act1 elite/Boss 不退化，turns 不显著变长，截断率不升高；
3. 完整局 A20 floor 不退化，且 act1 生存有对应改善。

若 held-out 单场指标改善、全局表现不动或变差，停止扩大预算，检查训练场景与实际策略分布之间的差异。全局 checkpoint 另存，禁止覆盖主模型和原始训练产物。

**切分必须按 `run_seed` 组，不能按 episode index/run。** 46M 归档有树分叉：同一原始 `seed` 会对应多个 episode（`run` 不同），按 run 切会让同一个 seed 同时出现在 train 与 test——当前按 run 的切分里 train∩test 有 2,861 个 ai run_seed 重叠。`tools/mix_combat_data.py` 必须加 `--group-by-seed`，切完校验 ai/human 的 `run_seeds` 在 train/val/test 两两无交集；否则“held-out 种子”和整局再训练的前后对比都作废。

### 2.4 已生成的 46M 战斗数据（2026-12-10）

- `data/sts_human/ai_fights_cards_46m_full.jsonl`：536,545 场、81,509 runs（uncapped；`--max-fights 120000` 的文件是 act1 偏置，不要用于混数据）。
- `data/sts_human/combat_cards_46m_mix.jsonl`：66,055 场 = 52,844 AI + 13,211 人类（80/20），39,622 runs；按 **run_seed 组** 80/10/10 切分，train 52,635 / val 6,568 / test 6,852，run 不重叠，ai/human 的 run_seed 三分交集均为 0。
- `data/sts_human/combat_cards_46m_split.json`：run 列表 + 每个 split 的 source/act/room/encounter 统计。
- **覆盖偏差**：mix 的 act1 73.3%、act2 10.2%、act3 12.9%、act4 3.6%；AI 自身几乎到不了 act3（46M run act3 死亡 46、act3 AI 场景只有 178），所以 act3/4 实际由人类胜局场景主导，deck 强度偏高。act3/4 的 gate 要单列，不能把人类 deck 的结果当成模型 deck 的结果。

### 2.5 46M 在 held-out mix 上的战斗基线（2026-12-11）

- 46M checkpoint、seed-disjoint mix 的 test split **6,852 场**、greedy：`pass4` **0.455**；`hp_loss_abs` **15.94** vs 人类 **5.46**；`win` 0.815；`hp_frac` 0.238；药水 0.003/战。
- 按 act 的 `pass4`：act1 **0.483**（13.48 vs 5.31）、act2 **0.338**（17.12 vs 5.20）、act3 **0.480**（18.91 vs 3.58）、act4 **0.207**（43.91 vs 15.46）。
- 按房型：MONSTER **0.568**（8.37 vs 3.55）、ELITE **0.240**（27.89 vs 8.00）、BOSS **0.158**（40.22 vs 12.47）。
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

## 旧种子整局再训练（training-set 曲线）

- 在 **B = 战斗专训种子 + 一部分以前用过但未进专训的种子**（`fullrun_seeds_train.txt`，14,674）上，从战斗专训权重做整局 PPO；同一批 B 上 paired 比较战斗专训前后的 floor。B-only 预算约 **2.3M 步**；5M 需 `--cycle-to` 重复 seed 或接受回落到未指定 seed。
- B 是已见种子：这个前后对比只能回答“战斗专训在训练集上把 floor 推了多少”，不能当作泛化结论。
- 必须同时留一组**从未用于任何训练**的 held-out D，并保持固定 eval 池 `run_seed(777, i)`/10777 完全不训练；只有 D/777 也提升，才算真实收益。
- 若 B 涨、D/777 不涨，说明是记忆/过拟合：增加 held-out、模型场景和 RNG 覆盖，而不是继续加 B。

## 需要明确的实现缺口

- 没有 elite/Boss 加权采样，也没有 act/encounter 分层拆分；`ai_fights.py` 输出的频率就是训练中的频率。
- 没有单场 modifier 随机化选项；目前场景默认 vanilla。`seed-copies` 只改变同一场景的 RNG。
- `train_combat.py --eval-only` 不是完整战斗集评估，需补可靠的逐场终止评估后再把 held-out 指标当 gate。
- `play_hybrid.py` 可做战斗策略与局外策略的抽样混合 sanity check，但要求 CUDA，且不是 `eval.py` 的固定种子 paired 协议；只能辅助观察。
- 单场训练没有整局的 BC prior/OOC 规则，也不会训练 W head 的辅助目标；这不妨碍它作为 combat policy 微调，但须用全局评估判断副作用。
- `combat_env.py` 目前 metrics 只存 `hp_loss/max_hp`、药水和 cost，没有绝对 HP、`human_hp_loss` 和 `pass4`；`train_combat.py` 没有 `--hp-margin 4` 门槛项。要按 +4 做 gate/reward，先补 `hp_loss_abs`、`human_hp_loss_abs`、`pass4` 和门槛惩罚。
- 药水阈值虽然放弃，但 `potion_weight`（默认 0.2）应保留为训练成本；建议不要把它设成 0。

## 推荐判断

因此，**先补足评估闭环与 +4/pass4 指标，再从本轮新 checkpoint 做 0.5–1M 诊断；+4 不是宽松门槛（需 −1.1 HP/战）**。场景主体用 AI 自身真实 A20 记录，真人场景可作为辅助覆盖/对照，不作为唯一训练数据；精英/Boss 重加权应由数据/采样机制显式实现，不能通过改 `r_*` 来假装实现。旧战斗专项的 14.4–14.5 floor 结果来自旧权重与旧奖励设置，只能作为历史参照，不是本轮新配置的对照基线。

## 相关实现

- `sts-lightspeed-toolkit/examples/silent_a20/train_combat.py`
- `sts-lightspeed-toolkit/examples/silent_a20/combat_env.py`
- `sts-lightspeed-toolkit/examples/silent_a20/ai_fights.py`
- `sts-lightspeed-toolkit/examples/silent_a20/human_fights.py`
- `sts-lightspeed-toolkit/examples/silent_a20/eval.py`
- `sts-lightspeed-toolkit/verify/combat_check.py`
- `PROGRESS.md` 1.27–1.28
