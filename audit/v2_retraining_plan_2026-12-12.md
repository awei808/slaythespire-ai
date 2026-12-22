# v2 重训计划与执行状态（2026-12-12）

> **历史快照**：本文保留 v2 方案和当时的实验执行记录。文中旧人类统计若来自 `A20runs.json` / `fights_a20.jsonl`，只描述当时数据，不能作为当前人类行为基线；当前数据、配置和人类统计入口分别见 [`data_pipeline_v21_2026-12-16.md`](data_pipeline_v21_2026-12-16.md) 与 [`human_data_830_stats_2026-12-19.md`](human_data_830_stats_2026-12-19.md)。

> 旧 46M/51M 只作为基线，不用于 v2 的初始化、merge 或 KL 约束。v2 是新架构、新数据、从零开始的训练线。
> 当前执行细节以本文件为准；入口状态见 [PROGRESS.md](../PROGRESS.md)。

## 结论

- **v2 架构已落地**：CardFacts v2（原生 60 列 + 27 列特殊效果，覆盖 30 张静默猎手卡）+ 辅助选择头；`config_v2.json` 从零训练。
- **单卡/遗物课程已验证**：fair 版 1,152 场（普通战）2M 预训练，合成 test `pass4` **72.7%**（邪教徒 81.3%、大颚虫 69.8%）；同一模型在标准 mix test 只有 30.7%，说明单卡课程能学，但不是完整战斗分布。
- **混合续训把战斗基线拉起来**：标准 mix train 52,635 场 + fair 1,152 场，从 fair best 继续 5M + 10M（累计 15M），官方 test `pass4` **36.4% → 37.7%**，val `pass4` **39.2%**；仍低于旧 46M 基线的 45.5%。
- **第 2 步搜索 pilot 已跑，但暂缓**：低人类战损场景的 1-ply 搜索 gate 全 act **2/10**、act1/2 **0/10**，模型仍远达不到人类低战损线。按预注册规则，combat `pass4` ≥42% 才恢复搜索数据生成。
- **第 4 步 v2 全局长训已实际启动**（2026-12-12）：从 v2 战斗模型（`runs/v2_fair_mix_15m/weights.pt`）init，`config_v2.json` + 选择头辅助数据，100M 封顶、10M 检查点、5M eval，可早停。

## 六步计划与状态

| 步骤 | 内容 | 状态 |
|---|---|---|
| 0 | 完善 CardFacts、增加辅助选择头、v2 配置 | **完成** |
| 1 | 构造单卡/单遗物特殊对局，训练模型理解单卡/遗物 | **fair 版旧数据已复核**；v3 手工课程 128 场全部通过 CPU gate，尚未训练；精英版数据保留 |
| 2 | 搜索低战损胜局，训练抽牌/能量/格挡/buff/debuff/弃牌/保留 | **50 场标签完成，gate 11/50，暂缓**（见 8.3） |
| 3 | 搜索无限局，训练卡牌/遗物联动 | 未开始，排在 2 之后 |
| 4 | 全局长训，10M/检查点，早停，封顶 100M | **已早停（40.37M）**；B1k/D 15.067/15.523（见 8.2） |
| 5 | 按第 4 步结果做针对性训练 | **Reward2 Stage2 成为新最佳**；WLP/卡牌教师已收口 |

## 0. 架构（已完成）

### CardFacts v2

`examples/silent_a20/card_facts_extra_v2.npy`，形状 `2 × 371 × 27`，与原生 60 列拼接后为 **87 列**。新增语义列：

- `poison_mult`（催化剂 2/3）、`retain_n`（计划妥当 1/2）、`draw_turn`/`discard_turn`（必备工具每回合抽/弃 1）、`gen_shiv`（刀刃之舞 3/4、斗篷与匕首 1/1）、`gen_shiv_turn`（无限刀刃）、`next_skill_twice`（爆发）、`empty_draw_only`（华丽收场）、`block_per_card`（余像）、`poison_turn`（毒雾）、`intangible_turns`（幽魂形态）、`on_discard`（本能反应/战术大师/隐秘打击/内脏切除）、`shiv_bonus`（精准）、`shiv_from_discard`（钢铁风暴）、`poison_explode`（尸爆术）、`retain_block`（残影）、`poison_on_attack`（涂毒）、`double_damage_next`（幻影杀手）、`next_card_free`（部署）、`copy_next`（夜魇 3/4）、`energy_next`（抢占先机）、`block_next`（闪躲翻滚）、`thorns`（铁蒺藜）、`discard_all`（计算下注）、`draw_to_hand`（独门技术）、`str_down`（尖啸 6/8）、`str_down_x`（萎靡）。

生成器 `card_facts_extra.py` 保留 v1/v2 两版；v2 供新模型。

### 辅助选择头

- `ObsEncoder.choice_rows()`：每个 choice slot 的 16 维行特征。
- `EmbedAgent.select_scores(obs, mask)`：choice 行 + trunk context → 小 MLP，输出每个候选的分数；`model.select_head=true` 时存在。
- `train.py` 新增 `--select-data/--select-every/--select-batch/--select-lr`：每 N 个 PPO iteration 用选择屏标签做 cross-entropy 辅助更新（单独 Adam，只训选择头；编码器由 PPO 更新）。
- 本地 smoke 通过：`select_loss` 1.66 → 1.39，checkpoint 含 `select.*`，facts 87 列。

### 配置

`examples/silent_a20/config_v2.json`：默认 `config.json` 只改 `model.card_extra = card_facts_extra_v2.npy`、`model.select_head = true`；训练参数保持默认。

## 1. 单卡/遗物数据与训练（fair 版完成）

### 数据

`data/sts_human/synthetic_single_card_relic_fair.jsonl`，**1,152 场**：

- 35 张卡 × 2 个普通遭遇 × 16 seeds；
- 17 个遗物 × 2 个普通遭遇 × 16 seeds；
- 每张卡的小牌组带 2 张该卡；遗物场景用初始牌组 + 单遗物；A20、真实初始 HP；
- `human_hp_loss` 目标按遭遇设置（邪教徒 6、大颚虫 8、`Gremlin Gang` 9）。

精英版 `synthetic_single_card_relic.jsonl` 保留（A20 精英 + 初始牌组不可学，见下）。

### 训练结果

- 精英版 2M：合成 test 普通战 `pass4` 81–91%，但精英（地精大块头/乐加维林）`pass4` **0%**、几乎全死；说明“初始牌组 + 1 张卡打 A20 精英”不是可学场景，已改用 fair 版。
- fair 版 2M（`runs/v2_single_card_fair_2m`，best 262k）：合成 test **`pass4` 72.7%**、HP 9.12（人类 7.5）、胜率 100%；邪教徒 81.3%、大颚虫 69.8%。
- 同一 fair 模型在标准 mix test：`pass4` 30.7%、HP 22.5、胜率 68.8%。

### 混合续训（fair + 标准 mix train）

- 数据：标准 mix 的 **train split 52,635 场** + fair 1,152 场 = 53,787 场；排除官方 test split，避免泄漏。
- 从 fair best 262k 继续 5M（`runs/v2_fair_mix_5m`）：官方 test **`pass4` 36.4%**、HP 20.08、胜率 72.9%。
- 再续 10M（`runs/v2_fair_mix_15m`）：val 逐段 37.0→39.2%；官方 test **`pass4` 37.7%**、HP 19.48、胜率 74.5%；act1 43.5 / act2 24.8 / act3 27.4 / act4 10.2；MONSTER 48.9 / ELITE 16.5 / BOSS 8.5。
- 对照：旧 46M 基线官方 test `pass4` 45.5%、旧 51M 50.3%（单场指标，仅作参照）。

## 2. 搜索低战损胜局（pilot 完成，暂缓）

`examples/silent_a20/lowdamage_search.py`：

- 从 `data/sts_human/fights_a20.jsonl` 筛 `human_hp_loss ≤ 5` 的场景；
- 每个决策取模型 top-k 合法动作，克隆 `native.Env`，用冻结策略续跑 `--turns` 回合，按胜负 + 剩余 HP 选最优；
- 输出每场人类 HP 损失、搜索 HP 损失、胜负、是否过 +4 gate。

pilot（15M v2 战斗模型）：

- 全 act 10 场（人类 0 损，floor 33–56）：gate **2/10**，平均搜索 HP 22.1；
- 仅 act1/2 10 场（人类 0 损）：gate **0/10**，胜 9/10，但平均 HP **43.6**（21–66）。

结论：模型仍远达不到人类低战损线；搜索本身也浅（top-k 2 / 1 回合）。**第 2 步暂缓到 combat `pass4` ≥42%**，届时用 top-k 4 / 2 回合重跑。

## 3. 无限局

未开始。等第 2 步的低战损标签可用后，再做无限/长联动局；避免在模型仍弱时用无限局过拟合。

## 4. v2 全局长训（运行中）

> 2026-12-13 状态：已于 40,370,176 步早停；B1k/D 15.067/15.523，未超过旧 51M，原始 checkpoint 不采用。最终口径见 8.2。

- 输出：`runs/silent_a20_v2_100m`
- 初始化：`runs/v2_fair_mix_15m/weights.pt`（v2 战斗模型，不是旧 46M/51M）
- 配置：`config_v2.json`；默认训练参数 + `--modifier --bc-prior 0.02 --w-every 4 --compact --no-graphs --micro 1024 --token-budget 196608 --mem-cap 0.9`
- 选择头辅助：`--select-data runs/card_select_dataset_51m_200`（DISCARD 搜索标签），`--select-every 4 --select-batch 64 --select-lr 3e-4`
- 步数：100M 封顶；**每 10M 存 checkpoint**，每 5M 跑 A0/A20 各 100 局 eval；可按 eval 早停
- 变体记录：`runs/silent_a20_v2_100m/VARIANT.json`

**已知 checkpoint 问题（2026-12-12 发现）**：`train.py` 的 milestone 判定是 `step % milestone_every == 0`，而迭代步长是 131,072；`--milestone-every 10000000` 永远不会命中，因此不会自动生成 `milestones/w0010M.pt`。3080 Ti 的 10M 权重已从 `weights.pt`（实际 step 10.6M）手动备份为 `milestones/w0010M.pt`；watcher 已在 20M 复制 `w0020M.pt`。后续 run 用 `--milestone-every 10485760`（80 次迭代的整数倍），或把代码改成阈值判断。

**20M–40M 观察与早停（2026-12-12）**：A20 greedy eval floor 5M **7.96** → 10M **9.75** → 15M **10.67** → 20M **11.76** → 25M **12.74** → 30M **12.02** → 35M **12.11** → 40M **12.27**；A0 greedy 23.51 → 25.76。A20 在 **12–12.7 平台** 20M 步，40M 仍 ≤12.5，按预注册规则在 **40,370,176 步早停**；仍 0 胜。最终 `weights.pt` step 40,370,176，`milestones/w0010M–w0040M` 均已保存。v2 全局长训**未超过 51M 基线**（B1k floor 16.726 / D 16.802），不采用。

判读规则：

1. 先看 10M 检查点的 A20 eval（floor、win、act1 死亡、skip、upgrades、deck）；出现连续平台或退化就 `STOP` 早停；
2. 对候选 checkpoint 用 **B1k + D 1,599** paired 复评，B1k 是训练 seed，D 才是 held-out；
3. 只有超过旧 51M 的 B1k 16.726 / D 16.802，才认为 v2 全局长训成功；否则按第 5 步做针对性训练。

## 4b. AMD 对照：tree-k=1（启动后实例卡死，待重建）

> 2026-12-13 状态：重建后改用 `--out /tmp` + `--milestone-every 10485760`，已跑到 10.09M（A20 8.92），权重/日志已取回；见 8.5。

目的：对照 3080 Ti 的 tree-k=4 全局长训，验证树状分叉数据是否影响涌现；AMD 侧**不使用树状差分数据**（`--tree-k 1`，plain PPO）。

- **状态（2026-12-12）**：启动后训练写入 `episodes.jsonl` 把实例的 `/workspace` 卷拖死；Jupyter API、内核和 `tail` 全部超时，无法继续。训练进程已停止，**当前 AMD 侧没有有效训练**。浏览器标签页已通过桌面控制关闭；实例本身待重建。重建后应改用 `--out /tmp`（或关闭 episode 归档）并 `--milestone-every 10485760`，避免再次拖死。

- 环境：AMD Radeon Cloud（`jupyter.anruicloud.com`），ROCm 7.2 + torch 2.10.0+rocm7.2.4，Radeon 48GB（torch 报 51.5GB），128 CPU，503GB RAM，`/workspace` 93GB 可用。
- 部署：本地 24MB 包（代码 + 预编译 Linux `sts_env` + v2 权重 + 选择数据）经 Jupyter API 分块上传；预编译 `.so` 直接可用（glibc/libstdc++ 兼容），**无需重编译**。BC 先验 `card.pt`/`campfire.pt` 从 3080 Ti 取回后上传，sha256 与本地一致。
- 输出：`runs/silent_a20_v2_100m_notree_amd`
- 初始化：`runs/v2_fair_mix_15m/weights.pt`（step 10,092,544，与 3080 Ti 全局长训同一个 init）
- 配置：`config_v2.json`；与 3080 Ti 全局长训相同的 `--modifier --bc-prior 0.02 --w-every 4 --compact --no-graphs --micro 1024 --token-budget 196608 --mem-cap 0.9 --select-data runs/card_select_dataset_51m_200 --select-every 4 --select-batch 64 --select-lr 3e-4`，额外 `--tree-k 1`
- 步数：100M 封顶；每 10M checkpoint、每 5M A0/A20 各 100 局 eval
- 启动确认：PID 14253，2048 envs × 64，tree k=1，4.40M 参数，cuda；BC 先验加载成功
- 速度：smoke 2,360–2,388 步/秒（3080 Ti 约 2,950）；100M 约 11.6 小时。实例 **22:22 自动销毁**，按当前速度只能跑到约 50–60M；10M/20M/…/50M checkpoint 仍可评估。
- 注意：硬件不同（ROCm vs CUDA），这不是纯 tree-k 因果对照；解释时以同一 init/config/数据/步数为准，硬件差异作为混杂因素记录。

## 4c. Reward2 对局课程（运行中）

> 2026-12-13 状态：Stage 1（10.09M）与 Stage 2（20.05M）均完成；Stage 2 B1k/D 17.320/17.787，成为新最佳。见 8.2。

针对第一幕行为诊断暴露的 OOC 问题（几乎不 skip、营火只睡觉、拒抓延迟收益牌），在 v2 40M 上继续训练，先改奖励再做“缓和 → 真实”的对局课程。

### 奖励变体

`examples/silent_a20/config_v2_reward2.json`（其余键与 `config_v2.json` 相同）：

| 键 | v2 | reward2 | 作用 |
|---|---:|---:|---|
| `r_cards` | 0.004 | **0.008** | 每次有效出牌奖励翻倍 |
| `r_cards_need_progress` | true | **false** | 降低出牌奖励门槛：出牌本身即计奖，不再要求该次出牌立即改变伤害/格挡/debuff 等 |
| `r_heal_scale` | 0.5 | **0.0** | 取消血量恢复奖励（正向 HP 变化不再计入 `hp_by_act`） |

`r_cards_turn_cap=10`、`r_cards_fight_cap=50`、`r_noprog_after=3`、`r_noprog=-0.03` 保持不变；`r_human_hp=0.2` 也保持不变（它按楼层比较 HP 比例，不是“回血奖励”）。

### 课程

- **Stage 1（10M）**：`runs/v2_reward2_mod_10m`，从 `runs/silent_a20_v2_100m/weights.pt`（40,370,176 步）init；`--modifier`（40% 新局敌人 5/6）；每 2.5M eval。
- **Stage 2（20M）**：`runs/v2_reward2_a20_20m`，从 Stage 1 的 `weights.pt` init；纯 A20、无 modifier；每 5M eval。
- 两阶段均 100 局 A0/A20 eval、5M 存档、`--milestone-every 5242880`（5.24M 的整数倍，避开 10M 不命中的问题）。
- 脚本：`pack/run_reward2_curriculum.sh`；远端日志 `runs/v2_reward2_curriculum.log`。

### 启动与 Stage 1 结果

Stage 1 已启动：2048 envs × 64、tree k=4、4.40M 参数、cuda；前两个 iteration **2,900–3,266 步/秒**，modifier_share 0.4。

Stage 1 在 **10,092,544 步**完成：

| 指标 | v2 40M | reward2 Stage 1 |
|---|---:|---:|
| A20 greedy floor | 12.27 | **13.08** |
| A20 sampled floor | 10.33 | 12.45 |
| A20 skip | 6.6% | **10.4%** |
| A20 upgrades/局 | 0.41 | 0.47 |
| A20 deck | 19.76 | 19.94 |
| A0 greedy floor | 25.76 | **27.75** |

- 方向正确但幅度小：skip 从 6.6% 升到 10.4%，仍远低于人类 25.6%；营火升级 0.47，仍远低于人类 2.50。
- 100 局死亡：地精大块头 17、守护者 15、乐加维林 13、六火亡魂 13、三哨卫 9——仍是第一幕精英/Boss。
- 常见抓牌：带毒刺击 82%、快斩 72%、切割 60%、刀刃之舞 80%、致命毒药 54%。
- 行为（300 D 种子）：skip 8.4% 全部 / 6.3% 完成第一幕（v2 4.8%/3.1%，人类 25.6%）；营火升级 0.05/局、2%（v2 0.10/4%，人类 2.50/84%）；毒雾 30.2%、余像 30.0% 上升，但灵动步法/催化剂/计划妥当/爆发/杂技/战术大师仍 0%；商店仍以攻击为主。**奖励 shaping 单独不足以修 OOC 估值。**
- Stage 2 完成（**20,054,016 步**）：A20 greedy **13.89**（5.1M 13.43 / 10.1M 12.70 / 15.1M 13.06）、A0 **29.10**；skip 8–9%、upgrades 0.6、deck 20.8；仍 0 胜。相对 v2 40M **+1.62** A20 floor，但远低于 51M（B1k 16.726）；营火升级/延迟收益牌仍未修复，reward2 课程到此结束。WLP 3M 战斗课程已接续。

### 判读

- 先看 Stage 1 的 2.5M/5M/7.5M/10M A20 eval，重点不是 floor 立刻超过 12.27，而是行为是否转向：skip 是否下降、营火升级是否上升、能力/延迟收益牌抓取是否上升。
- Stage 2 的 5M/10M/15M/20M eval 与 v2 40M（A20 greedy 12.27）和 51M（B1k 16.726 / D 16.802）比较；只有接近 51M 才值得跑 B1k+D。
- 奖励改动可能带来“刷牌”副作用（`cards_need_progress=false` 后非进度出牌也计奖）；观察 `train_turns_mean`、`train_length` 和战斗时长是否异常膨胀，必要时回退为 `true` 或降低 `r_cards`。

## 4d. 计划妥当/能力牌 RETAIN 课程与脚本标签（已生成，排队）

目标：修计划妥当的保留子策略，并让模型接触其它能力牌；用脚本教师而不是搜索标签（旧 RETAIN 搜索标签退化）。

### 脚本标签

- `tools/retain_curriculum.py`：14 组牌组（10 个 Silent 能力牌各一组 + 4 组混合能力）× 3 个 fair A20 遭遇 × 16 seeds = **672 个战斗场景**。
  - 每组牌组 = 计划妥当 1 张 + 2 张目标能力牌 + 3 打击/3 防御/生存者/中和。
  - 脚本策略先打计划妥当，**故意保留目标能力牌不打**，结束回合进入 RETAIN 屏；按优先级保留：计划妥当/幽魂形态/灵动步法/毒雾/余像/铁蒺藜/无限刀刃/必备工具/精准/涂毒/凌迟/催化剂/爆发等，**Strike/Defend/生存者/中和不教保留**（优先级 <40 直接跳过）。
  - 结果：**353 个 RETAIN 屏**，`runs/card_select_wlp/`（`select_states.npz` + `labels.jsonl`，task=retain，best=[choice slot]，script=true）。
- `tools/merge_select.py`：旧 DISCARD 200 屏 + 新 RETAIN 353 屏 = **553 屏**，`runs/card_select_wlp_discard/`。

### 训练接入

- `train.py load_select` 现在接受 `task in ("discard","retain")` 且 `len(best)==1` 的标签；选择头同时学 DISCARD/RETAIN。
- 新增 `--select-bc <weight>`：在 select 状态上对**策略 logits** 加 cross-entropy（目标 `ACT_CHOICE + best_slot`），让脚本标签真正改变策略，而不只是辅助头；单独 Adam（`select_lr`），在 PPO 更新之后执行，避免污染同一轮 old logp。
- CPU smoke 通过：`select_bc_loss` 1.04 → 0.40 → 0.48，`select_loss` 1.24 → 0.97；RETAIN 标签被正确读取。

### 排队课程

`pack/run_wlp_retain_curriculum.sh`（reward2 Stage 2 结束后已自动接续；672 场景 split 528/64/80，从 v2 40M init，3M 战斗课程已完成但未过 gate）：

1. **战斗课程 3M**：`train_combat.py`，从 v2 40M init，数据 `data/sts_human/wlp_power_scenarios.jsonl`，fair 遭遇；输出 `runs/v2_wlp_combat_3m`。
2. **全局长训 5M**：`train.py`，从战斗课程 `weights.pt` init，`config_v2_reward2.json`，`--select-data runs/card_select_wlp_discard --select-bc 0.1 --select-every 1`；输出 `runs/v2_wlp_full_5m`；2.5M/5M eval。
3. **RETAIN probe**：`card_select_probe.py --task retain --n 20`，检查保留选择与搜索 best 的匹配率。

### WLP 3M 战斗课程结果（2026-12-12）

- 672 场景（train 528 / val 64 / test 80），从 v2 40M init，4,000–4,300 步/秒。
- 64 场 val：**win 100%**、`pass4` **0.609–0.625**、HP 损失 10.8–11.0（人类 6.75）；邪教徒 pass4 0.81–0.875、大颚虫 0.54。最佳 `best.pt` 在 2,097,152 步（pass4 0.625）。
- 3M 结束后已自动接 **5M 全局长训**（`runs/v2_wlp_full_5m`，从战斗课程 `weights.pt` init，reward2 + `--select-data runs/card_select_wlp_discard --select-bc 0.1 --select-every 1`），之后自动跑 RETAIN probe。

### 已知缺口

- 战斗课程把计划妥当直接放进牌组，教的是“有 WLP 时怎么打/怎么保留”；**全局长训的卡牌奖励仍不会主动抓 WLP/能力牌**。如果 5M 后 WLP 抓取率仍为 0，下一步需要卡牌奖励教师（人类 BC 先验加强或脚本卡牌奖励标签），而不是继续加保留标签。
- 旧 RETAIN 搜索标签退化（模型 198/200 选槽 0），新数据集只使用脚本标签；旧的 200 个 RETAIN 搜索屏不进入合并集。

## 5. 针对性训练（未开始）

按第 4 步结果选择：

- 若战斗仍弱：继续 fair/标准 mix 的课程，或提高 act2–4/精英/Boss 的采样权重；
- 若 OOC 仍弱：计划妥当的 RETAIN 课程（保留催化剂/关键牌）+ 脚本续跑标签，修保留子策略；再做选择头；
- 若整局 floor 不动：优先检查 skip/抓牌/营火行为，而不是继续加步数。

## 当前产物

| 路径 | 内容 |
|---|---|
| `runs/v2_init/weights.pt` | v2 随机初始化（4.40M 参数，87 列 facts，select head） |
| `runs/v2_single_card_relic_2m/` | 精英版单卡 2M（对照，精英不可学） |
| `runs/v2_single_card_fair_2m/` | fair 版单卡 2M，best 262k，合成 test pass4 72.7% |
| `runs/v2_fair_mix_5m/` | fair + 标准 mix train 5M，官方 test pass4 36.4% |
| `runs/v2_fair_mix_15m/` | 再续 10M，官方 test pass4 37.7%，val 39.2% |
| `runs/silent_a20_v2_100m/` | 全局长训（已早停 40.37M；B1k/D 15.067/15.523，不采用） |
| `runs/silent_a20_v2_100m_notree_amd/` | AMD tree-k=1 对照（10.09M，A20 8.92；权重/日志已取回） |
| `runs/v2_reward2_mod_10m/` | reward2 课程 Stage 1（10.09M，完成） |
| `runs/v2_reward2_a20_20m/` | reward2 课程 Stage 2（20.05M，完成；B1k/D 17.320/17.787，新最佳） |
| `runs/v2_archive_10m/`、`runs/v2_archive_10m_strat2m/` | 255,318 场 archive 10M source + 2M act_room（最佳 pass4 41.74/41.58） |
| `examples/silent_a20/config_v2_reward2.json` | reward2 配置（出牌奖励翻倍/降门槛、取消回血奖励） |
| `pack/run_reward2_curriculum.sh` | 两阶段课程脚本 |
| `runs/v2_wlp_combat_3m/` | WLP/能力牌战斗课程（3M，完成；val pass4 0.609–0.625，未过 gate） |
| `runs/v2_wlp_full_5m/` | WLP 全局长训（5M，完成；A20 12.07，RETAIN probe 17/20 仍 slot 0） |
| `runs/card_select_wlp/` | 353 个脚本 RETAIN 屏 |
| `runs/card_select_wlp_discard/` | 553 屏合并（200 DISCARD + 353 RETAIN） |
| `data/sts_human/wlp_power_scenarios.jsonl` | 672 个 WLP/能力牌 fair 场景 |
| `tools/retain_curriculum.py`、`tools/merge_select.py` | RETAIN 标签生成 / 数据集合并 |
| `runs/card_select_dataset_51m_200/` | 400 屏选择数据（DISCARD 200 + RETAIN 200） |
| `runs/lowdamage_pilot_10.jsonl`、`runs/lowdamage_pilot_act12.jsonl` | 搜索 pilot 结果 |
| `runs/lowdamage_labels_46m_strat_50.jsonl`、`..._act12_50.jsonl` | 旧 46M 分层 50 场搜索标签（gate 11/50、act1/2 6/50） |
| `runs/v2_cardteacher_distill_2m/`、`runs/card_select_teacher_2k/` | 卡牌奖励教师 2M 蒸馏与 19,999 屏标签（floor 15.00，不采用） |
| `data/sts_human/synthetic_single_card_relic_fair.jsonl` | fair 单卡/遗物数据 |
| `data/sts_human/synthetic_single_card_relic.jsonl` | 精英版（进阶阶段保留） |

代码：`card_facts_extra.py`、`config_v2.json`、`agent.py`（choice_rows/select_scores）、`train.py`（select 辅助）、`single_card_scenarios.py`、`lowdamage_search.py`、`card_select_probe.py`、`tools/expand_card_extra.py`、`pack/remote_poll.sh`（修复后的轮询）。

## 关键决定

- **不改造旧 46M/51M**：不 init、不 merge、不做 KL；它们只作为 45.5%/50.3% 的单场基线。
- **单卡课程用 fair 普通战**：A20 精英 + 初始牌组不可学；精英版留到模型有更强牌组后再用。
- **搜索数据等模型足够强**：combat `pass4` ≥42% 才恢复第 2 步；否则搜索标签质量差。
- **计划妥当的 0% 抓取**：动作空间支持 RETAIN（`RetainCardsAction` + 选择屏 + 确认），但模型从不进入该状态，保留子策略退化（200 屏里 198 次选槽 0）；需要课程/脚本标签，不是 CardFacts 单独能修。

## 8. 2026-12-13 补充：扩展数据、B1k/D 复核与搜索标签

### 8.1 扩展数据与 source/act_room 分层

- v2 100M 对局归档 67,156 局 → 重建 **431,452 场 AI 战斗**（act1 400,432 / act2 30,806 / act3 214）；训练只取 act2/3 全部 31,020 场 + act1 随机 30,000 场 = **61,020 场**，run id 偏移 +50B，只进 train。
- 修正版单卡/遗物 fair 从 16 seeds 扩到 64 seeds = **4,608 场**；人类 train 战斗复制 1 份（2× = 20,662 场）。
- 组合 train **127,634 场**（AI 42,304 + ai_v2 61,020 + 人类 20,662 + fair 3,648），val 7,016，test 7,364；标准 combat test 仍用原始 6,852 场。
- 第一段 10M 用 `--stratify source`（human 0.30 / AI 0.65 / fair 0.05），第二段 2M 用 `--stratify act_room`（act2–4/精英/Boss）。
- 另建 255,318 场 archive train 的大数据版本（同样 10M source + 2M act_room），作为数据规模上限对照。

结果（标准 test 6,852 场）：

| 阶段 | step | pass4 | win | HP | act1 | act2 | act3 | act4 | ELITE | BOSS |
|---|---|---|---|---|---|---|---|---|---|---|
| Stage A best | 8,126,464 | **41.74%** | 78.53% | 17.43 | 46.05 | 27.73 | 38.22 | 17.89 | 19.71 | 11.83 |
| Stage A final | 10,092,544 | 41.11% | 78.75% | 17.34 | — | — | — | — | — | — |
| Stage B best | 1,048,576 | **41.58%** | 78.58% | 17.32 | 45.72 | 28.67 | 38.12 | 17.54 | 19.50 | 12.85 |
| Stage B final | 2,097,152 | 41.23% | 78.88% | 17.38 | — | — | — | — | — | — |

判读：数据规模 + 分层把 v2 标准 pass4 从 **38.50% → 41.74%（+3.24pp）**，距预注册 42% 只差 **0.26pp**（约 6,852 场的噪声量级）；点估计未过 gate，不能宣称过线。Stage B 2M 没有继续提升，10M source 阶段已到当前数据/目标的上限。产物：`runs/v2_archive_10m/`、`runs/v2_archive_10m_strat2m/`。

### 8.2 B1k + D 1,599 整局复评

| 模型 | B1k | D 1,599 | 对 hp10@51M 配对（B1k / D） |
|---|---|---|---|
| hp10@51M（旧最佳） | 16.726 | 16.802 | — |
| v2 40M | **15.067** | **15.523** | **−1.659 [−2.207,−1.108] / −1.279 [−1.694,−0.852]** |
| Reward2 Stage2 | **17.320** | **17.787** | **+0.594 [+0.028,+1.165] / +0.985 [+0.556,+1.426]** |

- v2 40M 确实低于旧 51M，40M 原始 checkpoint 不采用。
- **Reward2 Stage2（从 v2 40M 续训 30M，最终 step 20,054,016）超过旧 51M，成为新最佳整局基线。** 此前 13.89 vs 16.726 是 100 局训练内 eval 与 B1k/D raw greedy 的口径差，不是整局真实差距。
- B1k 是训练 seed，D 1,599 才是 held-out；两者都用 raw greedy、按 seed 配对 bootstrap。

### 8.3 低战损搜索标签（旧 46M 分层基座）

- 基座：旧 46M 分层 `strat2m_cont/best.pt`（标准 test pass4 48.22%）；1-ply top-k=4、rollout 2 turns。
- 全 act 50 场：gate **11/50（22%）**、mean human HP loss 0.00、mean search HP loss 22.12；act1/2 50 场：gate **6/50（12%）**、mean search HP loss 31.52。
- 标签含 `scenario` / `actions` / `candidates`，已存 `runs/lowdamage_labels_46m_strat_50.jsonl`、`runs/lowdamage_labels_46m_strat_act12_50.jsonl`。
- 判读：搜索仍远未达到低战损，标签质量不足，**暂不作为第 2 步示范数据**；先修卡牌/整局估值，而不是继续扩大搜索标签。

### 8.4 卡牌教师与容量结论

- 方案 1（人类卡牌 BC 软先验 β 扫描）**判负**：β=0.1/0.3 下灵动步法、计划妥当、催化剂等仍为 0；β=1.0 已停止。
- 方案 2（卡牌奖励屏离线蒸馏）2M 把目标牌拉起来（计划妥当 32.3%、催化剂 48.3%、后空翻 72.0%、爆发 40.0%、战术大师 50.7%），但 skip 8.5%→1.3%、升级 0.89→0.43，D 300 seed floor **15.00 vs Stage2 17.44**（−2.44），不采用；后续若继续，应降 `--select-bc` 到 0.02–0.05、改软标签 KL，并纳入 skip/营火行为。
- 方案 3 仍只登记、不执行；方案 4 暂缓。
- 容量评审：v2 4.40M 参数不是当前瓶颈；旧 4.34M 在同等容量下 combat 可达 **50.28%**，v2 通过数据/分层已到 41.74%。暂不扩参；若未来扩容，优先 6L d384 ≈12M，8L d512 ≈27M 在 3080 Ti 上不可行。

### 8.5 AMD tree-k=1 对照

- `runs/silent_a20_v2_100m_notree_amd`（Radeon Cloud，ROCm 7.2，48GB）改用 `--out /tmp` + `--milestone-every 10485760` 后跑到 **10.09M**：A20 greedy 5M **8.11** → 10.09M **8.92**；权重与日志已取回，实例可销毁。
- 与 UCloud tree-k=4 的差异仍是 ROCm/CUDA 硬件混杂，不能单独归因给 tree-k。

### 8.6 当前结论与下一步

1. **整局基线换成 Reward2 Stage2（17.320/17.787）**；后续候选必须用 B1k + D 1,599 复评，超过它才算新最佳。
2. **战斗线**：v2 标准 pass4 41.74%，差 0.26pp 到 42%；不再在 37.7% 上做短课程，优先 Reward2/旧 46M 基座上的数据与目标，或直接以 Reward2 Stage2 为整局基座。
3. **卡牌奖励**：方案 2 方向有效但权重过强；若要继续，先做 0.02–0.05 + 软标签 KL 的小成本 A/B，并同时监控 skip/升级。
4. **搜索线**：标签 gate 11/50，不进入训练；等整局/战斗估值改善后再评估。
5. **容量**：不扩参。
