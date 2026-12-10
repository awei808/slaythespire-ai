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
  --out D:/slaythespire-ai/data/sts_human/ai_fights_cards_46m.jsonl

python verify/combat_check.py D:/slaythespire-ai/data/sts_human/ai_fights_cards_46m.jsonl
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

## 旧种子整局再训练（training-set 曲线）

- 在 **B = 战斗专训种子 + 一部分以前用过但未进专训的种子** 上，从战斗专训权重做整局 PPO；在同一批 B 上 paired 比较战斗专训前后的 floor。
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
