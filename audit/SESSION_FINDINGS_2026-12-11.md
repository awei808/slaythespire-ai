# 本次会话查证汇总（2026-12-07 → 2026-12-11）

> **历史快照**：这是当时五轮查证的汇总，包含旧版本人类数据和旧实验分母。它是历史决策记录，不能作为当前人类行为基线；当前统计以 [`human_data_830_stats_2026-12-19.md`](human_data_830_stats_2026-12-19.md) 为准。

> 本文件把本次会话五轮查证的**全部结论、数据来源与负面结果**集中在一处。
> 细节分别见三份专题文档，本文件是导航与结论索引。
> 所有"本项目数字"均以 `PROGRESS.md` 当前状态为准；历史 run 的数字不外推。

---

## 导航

| 专题文档 | 对应轮次 | 当前性 |
|---|---|---|
| `sts_rl_difficulty_analysis_2026-12-07.md` | 第 1 轮（设计机制→RL 难点）＋第 2 轮（无限、棱镜碎片，第 8/9 节） | 研究快照，专题已拆分 |
| `long_fights_and_truncation_2026-12-07.md` | 第 2 轮（长战斗 / 循环 / 截断） | 历史专题核查 |
| `prismatic_shard_audit_2026-12-07.md` | 第 2 轮（棱镜碎片） | 历史专题核查 |
| `references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md` | 第 3–5 轮（Apotheosis / Amber Eye 全资料、效果表、训练量） | 当前 |

---

## 第 1 轮：《杀戮尖塔》设计机制 → 强化训练难点

**核心结论**：StS 的难度是六层叠加，不是单点；本项目 0 胜 / 16 层落在"无搜索 PPO"的已知能力区间内，不是训练不足。

### 六层难点

1. **意图完全公开** —— 深度转移到组合复杂度，而非隐藏信息。利好搜索，但策略网络只能近似。
2. **隐藏随机** —— 抽牌堆顺序、敌人随机分支、未来遭遇/奖励。StS 用伪随机序列，**存读档不改变数列**（SL 作弊根源）→ POMDP。
3. **动作空间由策略自己塑造** —— 加牌决定未来可用动作，探索问题叠加。AlphaDefect 原文明确点出。
4. **超长时域** —— Defect 一局约 800 决策，85% 在战斗（AlphaDefect）；"超过 1000 次决策"（Amber Eye）。
5. **极端稀疏奖励** —— 只有整局 win/loss；关键决策稀有且靠后。Chen & Xie：Ironclad A0 **Act-3 Boss 占 7% 决策但占 59% 失败**。
6. **单人无对手** —— 没有自对弈梯度 → 习得性无助（Amber Eye 原词）。

### 三个参照系统

| 系统 | 目标 | 结果 | 搜索 |
|---|---|---|---|
| **Apotheosis**（Kevin Li） | STS1 铁甲 A20 心脏 | 贪心 93.53%（1000 万局）/ 搜索 97.1%（2048 局） | K=4→12/32；标注 K=64–256 |
| **Amber Eye**（8e9f） | STS1 铁甲 A20H | 100 局 90 胜，19 连胜 | Gumbel AZ；自对弈 64/16→256/32；评估 262k positions/步 |
| **AlphaDefect**（arXiv 2611.31076） | STS2 A10，六角色 | 62–77% 贪心 / 68–80% 搜索 | 置信度 <90% 时 rollout，+3–6pp |

**消融结论（AlphaDefect）**：去掉卡牌/遗物/敌人的 learned identity embedding → **一局都赢不了**；去掉引擎计算的公开信息后果 → **−8.3pp**。

**其他参照**：Balatro RL（arXiv 2610.39049）的 3000 动作状态依赖空间、数百步稀疏奖励、全面随机；单智能体在贪婪/囤积间震荡，双策略分解 + 跨智能体信用才解决。

### 当时给出的建议排序（P1–P6）

P1 引擎计算的 per-action 后果特征（注意 `OBS_SIZE` 会变，现有权重不能直接载入）→ P2 战斗内/外分层效用 → P3 辅助预测 head → P4 用价值差分替换手工 cost 权重 → P5 K-world 确定化搜索 → P6 离线搜索标注 + 监督学习。

**不建议**：继续堆步数（3M 见顶、6M 横盘）、checkpoint 集成（gate 未过）、seed 进观测（Amber Eye savescum 反面实验：88%→40%）、人类 BC 硬掩码（floor 掉到 10.28–11.45）。

---

## 第 2 轮：无限玩法 与 棱镜碎片

### 2.1 无限 / 长战斗 / 截断

**实测（`runs/amd_final/episodes.jsonl`，144,634 局）**：

- **14 场战斗 ≥30 回合，全部 14 场阵亡**；最长 **115 回合**，全是满血 70 进入的 act1 Lagavulin（101–115 回合，10 场）与 Slime Boss（30 回合，4 场）。
- `truncated = 0 / 144,634`，最大步数 **926**，`max_steps = 5000`（5.4 倍余量）——**截断代码路径从未被触发，完全未测试**。
- `r_step = 0.0`、`r_turn = 0.0`（`config_3m_hp40.json`）——烧回合零代价。

**机制风险**：

1. 这是"退化版无限"：策略已找到"多活 100 回合"，尚未找到"永远不死"。
2. `rollout.py:86-88` 对 trunc 取 `final_obs` 价值、`:115` 设 `next_v[trunc]=trunc_v[trunc]`、`cont=0`。对时间上限是标准做法，但对"永不结束"的状态形成**自指价值不动点**。
3. 训练侧截断当"可继续"，`train.py:73` 评估只看 `e["won"]` → 语义不一致。
4. **不能惩罚回合数**：Amber Eye 的铁甲 agent 最终收敛到 "hard forcing looping decks"，无限是 StS1 正确解。惩罚必须打在"无进展回合"上。
5. 搜索层必须做环检测 + 双重渐进扩展（Amber Eye 明确要求）。
6. 长战斗压测洗牌、手牌上限 10 溢出、多选牌界面；`agent.py:84` 已记录过"停在选牌界面直到 max_steps"的退化。

**建议**：A1 无进展回合惩罚（非回合数）→ A2 回合数/截断率做常驻指标 → A3 完整对局训练加单场回合上限 → A4 统一截断口径 → A5 拿 115 回合局跑 `--game` 真机回放 → A6 搜索环检测。

**存疑**：115/110/101 回合各重复 3–4 次，提示是同一种子/场景的重复副本，有效样本量比 14 更小，需核实是否 `start_share`/`thin_share` 复制。

### 2.2 棱镜碎片（Prismatic Shard）

**结论：没有屏蔽，完整实现，范围与官方一致。**

| 位置 | 内容 |
|---|---|
| `RelicPools.h` 四角色 `shopRelicPool` | 均含 `PRISMATIC_SHARD`，静默商店能刷出 |
| `GameContext.cpp:1884` | `if (hasRelic(PRISMATIC_SHARD)) id = getAnyColorCard(...)`，带去重 |
| `Game.cpp:133` | `getAnyColorCard()` 用 `AnyColorTypeCardPool`（76/160/84），含全四职业牌 |
| `BattleContext.cpp:78` | `orbSlots = DEFECT ? 3 : (hasRelic ? 1 : 0)`，与官方 Weekly Patch 47 一致 |
| `Shop.cpp` / Discovery / `GameContext.cpp:3385` 感官之石 | 均不查该遗物，与官方"不受影响"清单一致 |

**实证**：144,634 局 `card_offers` 出现 Defragment 43、Vault 34、Fusion 46、Blizzard 71、Brilliance 12——异色卡确实进入静默奖励。

**排除的两个疑点**：

- 怀疑 `random(poolSize-1)` 会让每组末位卡永远抽不到 → **证伪**。`Flying Knee` 122,627 / `Predator` 44,767 / `Alchemize` 20,240，与邻位同量级；AnyColor 末位 `Wild Strike` 135 / `Wreath of Flame` 52 也出现。无 off-by-one。
- `All Out Attack` 计数 0 → 查错名字，常量表是 `All-Out Attack`。

**对训练的影响**：不要屏蔽（会让 sim 与真机不一致，违反约束 2）；带棱镜碎片的局必须单独统计胜率（策略对异色卡是 OOD：14.4 万局里 Defragment 只出现 43 次）；人类 A20 数据里这类局极少，是人类 BC 残缺的又一处来源。

**与无限合流**：官方 wiki 说棱镜碎片允许跨职业组合（After Image + 0 费牌、Master Reality 升级小刀等），是把跨职业无限引擎带进静默牌池的入口。

**反例对照**：Amber Eye **明确禁止购买棱镜碎片**，因为作者未实现其他颜色卡池——本项目在这一点上比它完整，不用照搬禁令。

---

## 第 3 轮：参考项目全资料

完整索引见 `references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md`。要点：

- **本项目参考材料里有两个 STS1 铁甲项目**：Apotheosis（代码/权重/mod 全开源，MIT）与 Amber Eye（只有文章、视频、tier list，无代码）。
- Apotheosis 仓库创建 2026-12-04，最后 push 12-11，69 stars；10 个 release；三个 PyTorch 权重 SHA-256 已记录。
- **v1.5.1（12-11）修了隐藏计数器泄漏**：稀有牌 pity counter 被 Neow 三小药水 / Cauldron / Calling Bell 推进玩家不可见位置，而 bot 此前被显示真实值；改为只给玩家可推算信息，搜索"想象"隐藏牌。修后 10 万种子 93.56%。由 issue #11 报告。
- v1.3.0 修过"Windows 上 `--search full` 静默不生效"——功能没跑却看起来正常。
- 作者 HN 自述方法差异：**"只建模胜率 + 拆 combat/macro"** vs Amber Eye 的分层效用 + 不拆网络。

---

## 第 4 轮：卡牌效果表是否直接给模型

**答案：两者都有，但表覆盖不完整。**

- `CARD_EFFECTS`（`spec_data.py:1075`）共 **372 条**，覆盖全部卡与 option 卡；**82 条是空表 `{}`**，含 Barricade / Corruption / Dark Embrace / After Image / Noxious Fumes / Well Laid Plans / Burst 等大量能力牌。
- **表确实进模型**：`featurizer.py:925-1042` 把每个 key 翻译成 `eff_src` / `eff_const`（base/upgraded 两套），`_content()` 产出 `d["effects"]`（25 维）+ `d["effect_flags"]`（15 维）；`magic` 键对每张卡强制指向 live magic 列。
- `dmg_live` / `blk_live` 是修正后的显示值，**只在 HAND / LIMBO 给出**，其他位置 MISSING。
- **卡牌描述文字不进模型**：`POWER_AMOUNT`（`spec_data.py:1470`）是自然语言注释，只供人读。
- 空表牌的语义靠 **card ID embedding（`E_card`, 512）** + **POWER token 数值**（`power_id` 256 维、`amount`、`amount2`、`power_type`）补。
- 具体卡：Footwork `{dex:M}` 完整；Blade Dance `{gen:M, shiv:1}`；Catalyst `{scales:1}`（**也没写 ×2/×3**）；Well Laid Plans `{}`（**本项目反而比它多给了 retain 信息**）；Burst `{}`。
- **结论**：类型化数值效果是显式给的；82 张空表牌语义、全部协同与长期价值仍要模型自己学。Apotheosis 也不是完整牌效表，不能指望抄表解决 Catalyst 倍率。

---

## 第 5 轮：Apotheosis 的训练量

**报告未披露**：GPU 型号、总墙钟、阶段 1/2 总步数、阶段 5 对局数。作者 HN 只说"约半年，断断续续"。

| 阶段 | 明确披露量 | 搜索 |
|---|---|---|
| 1 战斗训练 | 每窗口 **8192 场战斗 × 160 步** | K=4，到下一回合 |
| 2 在线整局 | 总步数未披露；64%→82%，窗口 160→**320** | 战斗 K=4→12（两回合）；宏观 K=16→32（四场或一场精英/Boss） |
| 3 离线战斗监督 | **100 万局**贪心 + **400 万战斗状态**标注（25/20/25/30），循环多轮 → 85.2% | K=64/128/256，两回合 |
| 4 离线宏观监督 | **2500 万贪心 + 2500 万单偏离 = 5000 万局**；每局四幕各 8 个宏观点 | K=256，H=3 层 |
| 5 战斗拟合 | 贪心对局，局数未披露 | — |

- 参数量：单网 14M，最终 π/V/W 共 **约 42M**。
- 评估：贪心 **1000 万局**，搜索 **2048 局**；v1.5.1 后另跑 **10 万种子**。

**量级对比（口径不同，仅数量级）**：本项目当前基线 51.1M **env steps**（非局），按归档中位数 272 步/局折算约 **19 万局**；Apotheosis 仅阶段 3+4 就是 **5100 万局**，约 **270 倍**。真正差距在搜索（400 万状态 × 全动作 × 64~256 世界 × 两回合），本项目无搜索。倍数不能当精确比值。

---

## 补充查证：Apotheosis 是否用人类对局数据（2026-12-11 22:43）

**用了，但只用于阶段 1 构造战斗场景，没有行为克隆。**

- 报告 §4.2.1 原文：依赖**游戏开发者发布的日志**（每份是一局人类玩家 run 的摘要），重建其中的战斗场景作为阶段 1 训练回合；重建只是近似，因为日志不足以完全还原每场战斗；目的是排除随机生成的牌组/遗物组合。
- 阶段 1 的动作由改进策略 Δ 采样（`a_t ~ Δ(·|s_t)`），不是模仿人类出牌。阶段 2 起"all improvements came from self-play"。
- 报告未给日志数量，无附录讲其他人类数据用法；仓库 `data/` 下只有 `profile/`，无 run 日志。
- **不要与 AlphaDefect（STS2）混淆**：后者明确说 evaluated networks 均未用人类对局，但有 Defect 的牌组大小奖励项（后移除）和附录 A.1 的人类 run 起始态变体。那是另一个项目。
- 对照：本项目用人类数据更重（1,557 局 A20 胜局 → BC + 13,211 场场景 + `r_human_hp`）；Apotheosis 只做了其中的场景重建一层，且来源是开发者日志而非 A20 胜局。

详见 `references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md` §4.2。

---

## 跨轮次的负面结果（避免重复踩）

1. `random(poolSize-1)` 末位卡排除假设 —— **证伪**，有实测计数。
2. `All Out Attack` 缺失 —— **名字写错**，实际是 `All-Out Attack`。
3. 棱镜碎片被屏蔽 —— **不实**，完整实现。
4. Apotheosis 有完整牌效表 —— **不实**，82 条空表，Catalyst 也没写倍率。
5. "无搜索 PPO 不可能强" —— **表述过强**。AlphaDefect search-free 也有 62–77%，但需 13–67 亿决策 + 引擎计算后果 + 实体 identity 三者同时到位。准确说法是"在 1.2 亿决策、无引擎后果、无搜索条件下上限在 16 层附近"。
6. Apotheosis 93.53%/97.1% —— **作者自报、报告标 DRAFT、无第三方复现**，但权重/mod/引擎公开可自验。

---

## 产物清单

- `audit/sts_rl_difficulty_analysis_2026-12-07.md`（含第 8/9 节）
- `audit/long_fights_and_truncation_2026-12-07.md`
- `audit/prismatic_shard_audit_2026-12-07.md`
- `audit/references/REFERENCE_PROJECTS_IRONCLAD_2026-12-11.md`（含 4.1 效果表、4.2 训练量）
- `audit/references/` 下本地源码副本 10 个文件（releases.json、tree.json、README、NOTICE、LICENSE、card_defs、spec_data、featurizer、rewards、combat_exit、models）
- `audit/SESSION_FINDINGS_2026-12-11.md`（本文件）
