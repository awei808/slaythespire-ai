# 棱镜碎片（Prismatic Shard）核查

> **历史快照**：本文记录的是 2026-12-07 的规则、模拟器和旧数据核查。若其中出现旧人类样本或旧分母，不能作为当前人类行为基线；当前人类统计以 [`human_data_830_stats_2026-12-19.md`](human_data_830_stats_2026-12-19.md) 为准。

> 本文记录官方规则、模拟器实现和训练数据中的棱镜碎片核对结果，日期为 2026-12-07。它说明当时检查的实现与数据，不替代当前 checkpoint 的行为评估。背景综述见 [训练难点与历史方向建议](sts_rl_difficulty_analysis_2026-12-07.md)。

## 9. 棱镜碎片（Prismatic Shard）核查结论

### 9.1 官方效果（已查证）

商店遗物，150 金。效果：**战斗奖励掉落的卡牌现在会包括无色牌和其他颜色的牌**（中文维基）。本职业牌仍可能出现，但概率被大幅稀释。

官方 wiki 明确：

- **受影响**：所有未指定颜色的卡牌奖励 —— 普通/精英/Boss 战后奖励、捕梦网（Dream Catcher）、小屋（Tiny House）、祈祷轮（Prayer Wheel）、星盘（Orrery）。
- **不受影响**：感官之石（指定无色）、异族影响、发现（Discovery）、工具箱（Toolbox）、尼利的宝典、攻击/技能/能力药水、图书馆事件、商人出售的牌。
- 副作用：非故障机器人角色每场战斗开始获得 1 个充能球槽（Weekly Patch 43/47：仅当最大充能球为 0 且不是故障机器人时设为 1）。

### 9.2 本项目模拟器：**没有屏蔽，完整实现，范围与官方一致**

| 位置 | 内容 |
|---|---|
| `sim/include/constants/Relics.h:181` | `PRISMATIC_SHARD` 在遗物枚举中 |
| `sim/include/constants/RelicPools.h`（四个角色的 `shopRelicPool`） | 均包含 `PRISMATIC_SHARD` → 静默的商店里能刷出来 |
| `sim/src/game/GameContext.cpp:1494` | 拾取时 case 为空，注释说明充能球槽在 `BattleContext::init` 设置 |
| `sim/src/combat/BattleContext.cpp:78` | `orbSlots = DEFECT ? 3 : (hasRelic(PRISMATIC_SHARD) ? 1 : 0)` —— 与官方一致 |
| `sim/src/game/GameContext.cpp:1884` | `createCardReward()` 内：`if (hasRelic(PRISMATIC_SHARD)) id = getAnyColorCard(cardRng, rarity); else id = getRandomClassCardOfRarity(...)`，带去重循环 |
| `sim/src/game/Game.cpp:133` | `getAnyColorCard()` 用 `AnyColorTypeCardPool`（common 76 / uncommon 160 / rare 84），**包含全部四个职业的牌** |
| `sim/include/constants/RelicPotionFacts.h:171` | 遗物 facts 行存在 |

**范围核对**：`createCardReward()` 的调用点覆盖 MONSTER / ELITE / BOSS / EVENT / REST（`:3893` 是捕梦网）、星盘（`:1398`）、Calling Bell（`:1416`）等；商店卡牌走 `sim/src/game/Shop.cpp`（**不查该遗物**，正确）；发现（Discovery）在 `BattleContext` 战斗侧（不查，正确）；感官之石在 `GameContext.cpp:3385` 有独立分支（不查，正确）。**与官方 wiki 的受影响/不受影响清单一致。**

### 9.3 实证确认（14.4 万局归档）

`runs/amd_final/episodes.jsonl`（144,634 局，静默 A0）的 `card_offers` 中出现大量异色卡：Defragment 43、Vault 34、Fusion 46、Blizzard 71、Brilliance 12 —— 都是别的职业的牌出现在静默的奖励里，**证明棱镜碎片在训练中确实生效**。

### 9.4 顺带核查并排除的两个疑点

- **卡池末位卡是否被 `random(poolSize-1)` 排除**：怀疑过 `Random::random(range)` 是 `[0, range)` 会让每组最后一张永远抽不到。实测 Silent 三档末位卡 `Flying Knee` 122,627 / `Predator` 44,767 / `Alchemize` 20,240 次，与邻位（`Dodge and Roll` 123,942 / `Distraction` 45,047 / `Malaise` 20,581）同量级；AnyColor 池末位 `Wild Strike` 135 / `Wreath of Flame` 52 也都出现。**假设证伪，无 off-by-one。**（`Random.h:155` 的 `random(int32_t range)` 重载与 `:165` 的 `random(int64_t range)` 语义不同，实测前者为闭区间。）
- `All Out Attack` 计数为 0 是查错了名字：常量表里是 `All-Out Attack`（连字符），不是缺失。

### 9.5 对训练的实际影响

1. **没有屏蔽 ⇒ 训练分布里已经包含"静默 + 异色卡"的对局**，这是真实游戏内容。屏蔽反而会让评估与真机不一致（`replay --game` 要求 sim 与真机一致）。
2. **对静默是双刃**：官方 wiki 的 anti-synergy 明确说，奖励池稀释后"显著更难找到特定牌或支撑本职业的协同"（毒/小刀）。带棱镜碎片的静默局在构筑上更依赖通用强卡而非静默专属流派。
3. **它正是无限组合的入口**：wiki 说棱镜碎片"允许玩家用多个职业的牌组成正常情况下不可能的强力组合"，点名 Juggernaut + After Image、Master Reality + Dual Wield / Nightmare / Shiv 等跨职业协同。对静默尤其相关的是 **After Image + 大量 0 费牌**、**Master Reality 升级小刀**。棱镜碎片会把跨职业无限/半无限引擎带进静默的牌池；长战斗与循环机制见[独立专题](long_fights_and_truncation_2026-12-07.md)。
4. **策略侧是否接得住**：`agent.py` 的卡牌 embedding + `N.CARD_FACTS` 覆盖全部 371 张卡（`len(N.CARD_NAMES)==371`），异色卡在表示上没有被排除。**但策略在静默对局里几乎没见过它们** —— 14.4 万局里 Defragment 只出现 43 次。这是典型的**分布外（OOD）输入**：一旦某局买了棱镜碎片，奖励界面会连续出现它没学过的牌，而选牌错误会直接毁掉那一局。
5. **充能球槽**：静默拿到棱镜碎片后每战 1 个充能球槽，`class` 观测块里 orb 相关列对所有角色都存在（`env.md`），观测上接得住。

### 9.6 建议

- **不要屏蔽**。会让 sim 与真机不一致（违反约束 2 的真机回放回归前提），也丢掉一个真实的构筑分支。
- **要加的是可观测性**：把"本局是否持有棱镜碎片"和"异色卡在奖励里出现的比例"做成训练/评估指标。`relics_gained` 与 `card_offers` 已在 episode log 里，是纯统计工作。
- **要单独看这一子集的胜率**：带棱镜碎片的静默局单独统计 floor/胜率。若显著低于基线，说明是策略在 OOD 选牌上崩，而不是整体能力不足——这会污染整体评估结论。
- **人类数据侧**：`data/sts_human/A20runs.json` 的 1,557 局静默人类对局里带棱镜碎片的局是极少数，所以人类 BC 的选牌监督对异色卡几乎没有覆盖。**这是"人类 BC 天然残缺"的又一处具体来源**，与 1.16 的"人类数据没有战斗动作"是同一类问题。
