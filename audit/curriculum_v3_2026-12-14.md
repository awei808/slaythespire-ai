# v3 合成战斗课程设计与 CPU 验证（2026-12-14）

## 汇总

总计 **128 场**：单卡/遗物 **104** 场（35 张卡 × 2 + 17 个遗物 × 2）、弃牌/小刀/毒联动各 **8** 场。脚本获胜 **128/128**；零战损 **109/128（85.2%）**；战损 ≤3 **128/128**；焦点效果/遗物触发代理通过 **128/128**。

| 类别 | 场景 | 胜利 | 0 战损 | ≤3 战损 | 焦点通过 |
|---|---:|---:|---:|---:|---:|
| 单卡/遗物 | 104 | 104 | 87 | 104 | 104 |
| 弃牌联动 | 8 | 8 | 8 | 8 | 8 |
| 小刀联动 | 8 | 8 | 8 | 8 | 8 |
| 毒联动 | 8 | 8 | 6 | 8 | 8 |
| **合计** | **128** | **128** | **109** | **128** | **128** |

> `human_hp_loss` 已由验证器按所选种子的最终 HP 差回写；验证器没有出现战损不一致。脚本策略是确定性启发式，不是最优解；0 战损只表示该脚本线可达，不表示任意策略都能 0 战损。

## 设计与 ID 契约

- 每个场景都有完整、非 starter 的独立牌组；同一 focus 的两场使用主/备支持包与不同遭遇。
- 牌组围绕目标机制：单卡课程让目标牌成为主要伤害/格挡/毒/抽弃/保留来源；遗物课程让牌组能实际触发遗物；联动课程分别围绕弃牌支付/回报、小刀生成/加伤、毒层/催化。
- 场景 JSON 的 `deck`/`relics` 写 **raw 枚举**：`CARD_NAMES[raw]`、`RELIC_NAMES[raw]`；observation 的 id 是 raw+1，读取时用 `id-1`。实测 `Footwork` raw=162、蛇之戒指 raw=125。
- 验证器用真实战斗效果（伤害、格挡、毒层、小刀、状态变化、选择屏）判定焦点是否生效，不以卡名回读代替。
- 所有牌均为升级版（`+`），初始 HP 70、A20、普通遭遇；这是机制教学数据，不是自然 A20 牌组强度样本。

## 单卡与遗物

### 灵动步法（卡牌）

- **场景 1**：遭遇邪教徒；遗物 蛇之戒指；牌组：扫腿+×2、后空翻+、冲刺+×2、尖啸+×2、匕首雨+×2、中和+、灵动步法+×5、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=0，回合=5；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Footwork]={'card': 'Footwork', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Footwork]={'card': 'Footwork', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Footwork]={'card': 'Footwork', 'damage': 0, 'block_gain'…`。
- **场景 2**：遭遇大颚虫；遗物 蛇之戒指；牌组：扫腿+×2、后空翻+、冲刺+×2、尖啸+×2、匕首雨+×2、中和+、灵动步法+×5、残影+、闪躲翻滚+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T1:EFFECT[Footwork]={'card': 'Footwork', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Footwork]={'card': 'Footwork', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T3:EFFECT[Footwork]={'card': 'Footwork', 'damage': 0, 'block_gain'…`。

### 催化剂（卡牌）

- **场景 3**：遭遇邪教徒；遗物 蛇之戒指；牌组：弹跳药瓶+、致命毒药+×2、带毒刺击+、后空翻+、扫腿+×2、催化剂+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+16、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T2:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。
- **场景 4**：遭遇大颚虫；遗物 蛇之戒指；牌组：弹跳药瓶+、致命毒药+×2、带毒刺击+、后空翻+、扫腿+×2、催化剂+×5、毒雾+、尸爆术+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+6、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T2:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。

### 计划妥当（卡牌）

- **场景 5**：遭遇大颚虫；遗物 蛇之戒指；牌组：幽魂形态+、扫腿+×2、后空翻+、冲刺+×2、尖啸+×2、计划妥当+×5、匕首雨+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=1，回合=5；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T1:EFFECT[Well-Laid Plans]={'card': 'Well-Laid Plans', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Well-Laid Plans]={'card': 'Well-Laid Plans', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Well-Laid Plans]={'card'…`。
- **场景 6**：遭遇邪教徒；遗物 蛇之戒指；牌组：幽魂形态+×2、扫腿+×2、后空翻+、冲刺+×2、尖啸+×2、计划妥当+×5、残影+、匕首雨+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=1，回合=8；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Well-Laid Plans]={'card': 'Well-Laid Plans', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Well-Laid Plans]={'card': 'Well-Laid Plans', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Well-Laid Plans]={'card':…`。

### 必备工具（卡牌）

- **场景 7**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、战术大师+、本能反应+、隐秘打击+、扫腿+×2、必备工具+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True；弃牌/选择：T0:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Predator+。
  - 关键回合：`T0:EFFECT[Tools of the Trade]={'card': 'Tools of the Trade', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:CHOOSE[21]:Tactician+；T1:EFFECT[Tools of the Trade]={'card': 'Tools of the Trade', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}`。
- **场景 8**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+、战术大师+、本能反应+、隐秘打击+、扫腿+×2、必备工具+×5、计算下注+、内脏切除+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True；弃牌/选择：T0:CHOOSE[21]:Eviscerate+；T0:CHOOSE[21]:Predator+；T0:CHOOSE[21]:Dagger Spray+。
  - 关键回合：`T0:EFFECT[Tools of the Trade]={'card': 'Tools of the Trade', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Tools of the Trade]={'card': 'Tools of the Trade', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Tools of the Tra…`。

### 后空翻（卡牌）

- **场景 9**：遭遇大颚虫；遗物 蛇之戒指；牌组：灵动步法+、冲刺+×2、匕首雨+×2、扫腿+×2、尖啸+×2、后空翻+×5、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=1，回合=4；焦点通过=是；证据：伤害+0、格挡+11、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Backflip]={'card': 'Backflip', 'damage': 0, 'block_gain': 8, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Backflip]={'card': 'Backflip', 'damage': 0, 'block_gain': 8, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Backflip]={'card': 'Backflip', 'damage': 0, 'block_gai…`。
- **场景 10**：遭遇邪教徒；遗物 蛇之戒指；牌组：灵动步法+、冲刺+×2、匕首雨+×2、扫腿+×2、尖啸+×2、后空翻+×5、残影+、闪躲翻滚+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+11、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Backflip]={'card': 'Backflip', 'damage': 0, 'block_gain': 8, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Backflip]={'card': 'Backflip', 'damage': 0, 'block_gain': 11, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T3:EFFECT[Backflip]={'card': 'Backflip', 'damage': 0, 'block_ga…`。

### 杂技（卡牌）

- **场景 11**：遭遇邪教徒；遗物 蛇之戒指；牌组：战术大师+、本能反应+、隐秘打击+、计算下注+、扫腿+×2、杂技+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T0:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:EFFECT[Acrobatics]={'card': 'Acrobatics', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:CHOOSE[21]:Tactician+；T1:EFFECT[Acrobatics]={'card': 'Acrobatics', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。
- **场景 12**：遭遇大颚虫；遗物 蛇之戒指；牌组：战术大师+、本能反应+、隐秘打击+、计算下注+×2、扫腿+×2、杂技+×5、早有准备+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T0:CHOOSE[21]:Reflex+；T1:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Reflex+。
  - 关键回合：`T0:EFFECT[Acrobatics]={'card': 'Acrobatics', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:CHOOSE[21]:Reflex+；T1:EFFECT[Acrobatics]={'card': 'Acrobatics', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。

### 早有准备（卡牌）

- **场景 13**：遭遇邪教徒；遗物 蛇之戒指；牌组：战术大师+、本能反应+、隐秘打击+、匕首雨+×2、扫腿+×2、早有准备+×5、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Dagger Spray+。
  - 关键回合：`T0:EFFECT[Prepared]={'card': 'Prepared', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+`。
- **场景 14**：遭遇大颚虫；遗物 蛇之戒指；牌组：战术大师+、本能反应+、隐秘打击+、匕首雨+×2、扫腿+×2、早有准备+×5、杂技+、计算下注+、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Calculated Gamble+。
  - 关键回合：`T0:EFFECT[Prepared]={'card': 'Prepared', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Calculated Gamble+`。

### 毒雾（卡牌）

- **场景 15**：遭遇邪教徒；遗物 蛇之戒指；牌组：致命毒药+、弹跳药瓶+、催化剂+、扫腿+×2、后空翻+、毒雾+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Noxious Fumes]={'card': 'Noxious Fumes', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Noxious Fumes]={'card': 'Noxious Fumes', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Noxious Fumes]={'card': 'Noxious Fum…`。
- **场景 16**：遭遇大颚虫；遗物 蛇之戒指；牌组：致命毒药+、弹跳药瓶+、催化剂+、扫腿+×2、后空翻+、毒雾+×5、尸爆术+、致残毒云+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Noxious Fumes]={'card': 'Noxious Fumes', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Noxious Fumes]={'card': 'Noxious Fumes', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Noxious Fumes]={'card': 'Noxious Fum…`。

### 余像（卡牌）

- **场景 17**：遭遇大颚虫；遗物 蛇之戒指；牌组：刀刃之舞+、斗篷与匕首+、匕首雨+×2、灵动步法+、后空翻+、余像+×5、扫腿+、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=2；焦点通过=是；证据：伤害+0、格挡+1、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[After Image]={'card': 'After Image', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[After Image]={'card': 'After Image', 'damage': 0, 'block_gain': 1, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}`。
- **场景 18**：遭遇邪教徒；遗物 蛇之戒指；牌组：刀刃之舞+、斗篷与匕首+、匕首雨+×2、灵动步法+、后空翻+、余像+×5、无限刀刃+、精准+、扫腿+、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=4；焦点通过=是；证据：伤害+0、格挡+4、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[After Image]={'card': 'After Image', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[After Image]={'card': 'After Image', 'damage': 0, 'block_gain': 1, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[After Image]={'card': 'After Image', 'damage…`。

### 幽魂形态（卡牌）

- **场景 19**：遭遇大颚虫；遗物 蛇之戒指；牌组：灵动步法+、扫腿+×2、冲刺+×2、尖啸+×2、后空翻+、幽魂形态+×5、匕首雨+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=3，回合=8；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Wraith Form]={'card': 'Wraith Form', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Wraith Form]={'card': 'Wraith Form', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T4:EFFECT[Wraith Form]={'card': 'Wraith Form', 'damage…`。
- **场景 20**：遭遇邪教徒；遗物 蛇之戒指；牌组：灵动步法+、扫腿+×2、冲刺+×2、尖啸+×2、后空翻+、幽魂形态+×5、残影+、闪躲翻滚+、匕首雨+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=2，回合=7；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Wraith Form]={'card': 'Wraith Form', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Wraith Form]={'card': 'Wraith Form', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T5:EFFECT[Wraith Form]={'card': 'Wraith Form', 'damage…`。

### 爆发（卡牌）

- **场景 21**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、后空翻+、扫腿+×2、冲刺+×2、中和+、爆发+×5、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=6；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Burst]={'card': 'Burst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Burst]={'card': 'Burst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Burst]={'card': 'Burst', 'damage': 0, 'block_gain': 0, 'poison_gain'…`。
- **场景 22**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+×2、后空翻+×2、扫腿+×2、冲刺+×2、中和+、爆发+×5、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Burst]={'card': 'Burst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Burst]={'card': 'Burst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Burst]={'card': 'Burst', 'damage': 0, 'block_gain': 0, 'poison_gain'…`。

### 华丽收场（卡牌）

- **场景 23**：遭遇邪教徒；遗物 蛇之戒指；牌组：华丽收场+×4、杂技+、早有准备+、匕首雨+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：伤害+55、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Grand Finale]={'card': 'Grand Finale', 'damage': 55, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。
- **场景 24**：遭遇大颚虫；遗物 蛇之戒指；牌组：华丽收场+×4、计算下注+、后空翻+、投掷匕首+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：伤害+45、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Grand Finale]={'card': 'Grand Finale', 'damage': 45, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。

### 刀刃之舞（卡牌）

- **场景 25**：遭遇大颚虫；遗物 蛇之戒指；牌组：精准+×2、斗篷与匕首+、灵动步法+、扫腿+×2、刀刃之舞+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+4、状态变化=False。
  - 关键回合：`T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 3, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Blade Dance]={'card': 'Blade Dance', 'dama…`。
- **场景 26**：遭遇邪教徒；遗物 蛇之戒指；牌组：精准+×2、斗篷与匕首+、灵动步法+、扫腿+×2、刀刃之舞+×5、无限刀刃+、余像+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+1、毒+0、小刀+4、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 1, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。

### 斗篷与匕首（卡牌）

- **场景 27**：遭遇邪教徒；遗物 蛇之戒指；牌组：精准+、刀刃之舞+、灵动步法+、后空翻+、扫腿+×2、斗篷与匕首+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+6、毒+0、小刀+2、状态变化=False。
  - 关键回合：`T0:EFFECT[Cloak and Dagger]={'card': 'Cloak and Dagger', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 2, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Cloak and Dagger]={'card': 'Cloak and Dagger', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 2, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Cloak and Dagger]={'ca…`。
- **场景 28**：遭遇大颚虫；遗物 蛇之戒指；牌组：精准+×2、刀刃之舞+×2、灵动步法+、后空翻+、扫腿+×2、斗篷与匕首+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+6、毒+0、小刀+2、状态变化=False。
  - 关键回合：`T0:EFFECT[Cloak and Dagger]={'card': 'Cloak and Dagger', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 2, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Cloak and Dagger]={'card': 'Cloak and Dagger', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 2, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。

### 无限刀刃（卡牌）

- **场景 29**：遭遇邪教徒；遗物 蛇之戒指；牌组：精准+×2、灵动步法+、扫腿+×2、冲刺+×2、无限刀刃+×5、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Infinite Blades]={'card': 'Infinite Blades', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Infinite Blades]={'card': 'Infinite Blades', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Infinite Blades]={'card': 'I…`。
- **场景 30**：遭遇大颚虫；遗物 蛇之戒指；牌组：精准+×2、灵动步法+、扫腿+×2、冲刺+×2、无限刀刃+×5、刀刃之舞+、余像+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Infinite Blades]={'card': 'Infinite Blades', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}`。

### 精准（卡牌）

- **场景 31**：遭遇大颚虫；遗物 蛇之戒指；牌组：刀刃之舞+×2、斗篷与匕首+、灵动步法+、扫腿+×2、精准+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Accuracy]={'card': 'Accuracy', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Accuracy]={'card': 'Accuracy', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Accuracy]={'card': 'Accuracy', 'damage': 0, 'block_gain'…`。
- **场景 32**：遭遇邪教徒；遗物 蛇之戒指；牌组：刀刃之舞+×2、斗篷与匕首+、灵动步法+、扫腿+×2、精准+×5、无限刀刃+、余像+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+1、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Accuracy]={'card': 'Accuracy', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Accuracy]={'card': 'Accuracy', 'damage': 0, 'block_gain': 1, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Accuracy]={'card': 'Accuracy', 'damage': 0, 'block_gain'…`。

### 钢铁风暴（卡牌）

- **场景 33**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、战术大师+、本能反应+、精准+、扫腿+×2、钢铁风暴+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Storm of Steel]={'card': 'Storm of Steel', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Storm of Steel]={'card': 'Storm of Steel', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Storm of Steel]={'card': 'Sto…`。
- **场景 34**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+、战术大师+×2、本能反应+、精准+、扫腿+×2、钢铁风暴+×5、计算下注+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Storm of Steel]={'card': 'Storm of Steel', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Storm of Steel]={'card': 'Storm of Steel', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Storm of Steel]={'card': 'Sto…`。

### 尸爆术（卡牌）

- **场景 35**：遭遇邪教徒；遗物 蛇之戒指；牌组：弹跳药瓶+、致命毒药+、催化剂+、扫腿+×2、后空翻+、尸爆术+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+9、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Corpse Explosion]={'card': 'Corpse Explosion', 'damage': 0, 'block_gain': 0, 'poison_gain': 9, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}`。
- **场景 36**：遭遇大颚虫；遗物 蛇之戒指；牌组：弹跳药瓶+、致命毒药+、催化剂+、扫腿+×2、后空翻+、尸爆术+×5、毒雾+、致残毒云+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+9、小刀+0、状态变化=False。
  - 关键回合：`T1:EFFECT[Corpse Explosion]={'card': 'Corpse Explosion', 'damage': 0, 'block_gain': 0, 'poison_gain': 9, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T2:EFFECT[Corpse Explosion]={'card': 'Corpse Explosion', 'damage': 0, 'block_gain': 0, 'poison_gain': 9, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}`。

### 残影（卡牌）

- **场景 37**：遭遇大颚虫；遗物 蛇之戒指；牌组：灵动步法+、后空翻+、闪躲翻滚+、冲刺+×2、匕首雨+×2、残影+×5、扫腿+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=6；焦点通过=是；证据：伤害+0、格挡+11、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Blur]={'card': 'Blur', 'damage': 0, 'block_gain': 11, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blur]={'card': 'Blur', 'damage': 0, 'block_gain': 11, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Blur]={'card': 'Blur', 'damage': 0, 'block_gain': 11, 'poison_gain': 0…`。
- **场景 38**：遭遇邪教徒；遗物 蛇之戒指；牌组：灵动步法+、后空翻+×2、闪躲翻滚+×2、冲刺+×2、匕首雨+×2、残影+×5、扫腿+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=5；焦点通过=是；证据：伤害+0、格挡+11、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Blur]={'card': 'Blur', 'damage': 0, 'block_gain': 8, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Blur]={'card': 'Blur', 'damage': 0, 'block_gain': 8, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blur]={'card': 'Blur', 'damage': 0, 'block_gain': 8, 'poison_gain': 0, '…`。

### 闪躲翻滚（卡牌）

- **场景 39**：遭遇大颚虫；遗物 蛇之戒指；牌组：灵动步法+、后空翻+、残影+、冲刺+×2、匕首雨+×2、闪躲翻滚+×5、扫腿+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+6、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Dodge and Roll]={'card': 'Dodge and Roll', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Dodge and Roll]={'card': 'Dodge and Roll', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Dodge and Roll]={'card': 'Dodge …`。
- **场景 40**：遭遇邪教徒；遗物 蛇之戒指；牌组：灵动步法+、后空翻+×2、残影+×2、冲刺+×2、匕首雨+×2、闪躲翻滚+×5、扫腿+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=5；焦点通过=是；证据：伤害+0、格挡+6、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Dodge and Roll]={'card': 'Dodge and Roll', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Dodge and Roll]={'card': 'Dodge and Roll', 'damage': 0, 'block_gain': 6, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Dodge and Roll]={'card': 'Dodge …`。

### 萎靡（卡牌）

- **场景 41**：遭遇大颚虫；遗物 蛇之戒指；牌组：幽魂形态+、扫腿+×2、后空翻+、冲刺+×2、中和+、萎靡+×5、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=4；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Malaise]={'card': 'Malaise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T1:EFFECT[Malaise]={'card': 'Malaise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T1:EFFECT[Malaise]={'card': 'Malaise', 'damage': 0, 'block_gain': 0, '…`。
- **场景 42**：遭遇邪教徒；遗物 蛇之戒指；牌组：幽魂形态+×2、扫腿+×2、后空翻+、冲刺+×2、中和+、萎靡+×5、尖啸+×2、匕首雨+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=1，回合=4；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Malaise]={'card': 'Malaise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T0:EFFECT[Malaise]={'card': 'Malaise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T1:EFFECT[Malaise]={'card': 'Malaise', 'damage': 0, 'block_gain': 0, '…`。

### 尖啸（卡牌）

- **场景 43**：遭遇邪教徒；遗物 蛇之戒指；牌组：灵动步法+、扫腿+×2、后空翻+、冲刺+×2、匕首雨+×2、尖啸+×6、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=2，回合=8；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Piercing Wail]={'card': 'Piercing Wail', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T0:EFFECT[Piercing Wail]={'card': 'Piercing Wail', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T0:EFFECT[Piercing Wail]={'card': 'Piercing Wa…`。
- **场景 44**：遭遇大颚虫；遗物 蛇之戒指；牌组：灵动步法+、扫腿+×3、后空翻+、冲刺+×2、匕首雨+×2、尖啸+×6、萎靡+、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Piercing Wail]={'card': 'Piercing Wail', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T0:EFFECT[Piercing Wail]={'card': 'Piercing Wail', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T1:EFFECT[Piercing Wail]={'card': 'Piercing Wa…`。

### 扫腿（卡牌）

- **场景 45**：遭遇大颚虫；遗物 蛇之戒指；牌组：灵动步法+、后空翻+、闪躲翻滚+、冲刺+×2、匕首雨+×2、扫腿+×6、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=10；焦点通过=是；证据：伤害+0、格挡+17、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Leg Sweep]={'card': 'Leg Sweep', 'damage': 0, 'block_gain': 14, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T1:EFFECT[Leg Sweep]={'card': 'Leg Sweep', 'damage': 0, 'block_gain': 14, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T2:EFFECT[Leg Sweep]={'card': 'Leg Sweep', 'damage': 0, 'blo…`。
- **场景 46**：遭遇邪教徒；遗物 蛇之戒指；牌组：灵动步法+、后空翻+、闪躲翻滚+×2、冲刺+×2、匕首雨+×2、扫腿+×6、残影+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=8；焦点通过=是；证据：伤害+0、格挡+17、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Leg Sweep]={'card': 'Leg Sweep', 'damage': 0, 'block_gain': 14, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T2:EFFECT[Leg Sweep]={'card': 'Leg Sweep', 'damage': 0, 'block_gain': 17, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T4:EFFECT[Leg Sweep]={'card': 'Leg Sweep', 'damage': 0, 'blo…`。

### 计算下注（卡牌）

- **场景 47**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、战术大师+、本能反应+、隐秘打击+、扫腿+×2、计算下注+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Calculated Gamble]={'card': 'Calculated Gamble', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Calculated Gamble]={'card': 'Calculated Gamble', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T2:EFFECT[Calculated Gamble…`。
- **场景 48**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+×2、战术大师+、本能反应+×2、隐秘打击+、扫腿+×2、计算下注+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T1:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:EFFECT[Calculated Gamble]={'card': 'Calculated Gamble', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Calculated Gamble]={'card': 'Calculated Gamble', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:CHOOSE[21]:Tactician+`。

### 本能反应（卡牌）

- **场景 49**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+×2、战术大师+、隐秘打击+、扫腿+×2、本能反应+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：弃牌/选择：T2:CHOOSE[21]:Reflex+。
  - 关键回合：`T2:CHOOSE[21]:Reflex+`。
- **场景 50**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+×2、战术大师+、隐秘打击+、扫腿+×2、本能反应+×5、早有准备+、计算下注+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Reflex+。
  - 关键回合：`T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Reflex+`。

### 战术大师（卡牌）

- **场景 51**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+×2、本能反应+、隐秘打击+、扫腿+×2、战术大师+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+；T2:CHOOSE[21]:Reflex+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+；T2:CHOOSE[21]:Reflex+`。
- **场景 52**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+×2、本能反应+、隐秘打击+、扫腿+×2、战术大师+×5、早有准备+、计算下注+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+`。

### 隐秘打击（卡牌）

- **场景 53**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、早有准备+、战术大师+、本能反应+、扫腿+×2、隐秘打击+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：伤害+4、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Predator+。
  - 关键回合：`T0:EFFECT[Sneaky Strike]={'card': 'Sneaky Strike', 'damage': 16, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+`。
- **场景 54**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+、早有准备+、战术大师+、本能反应+、扫腿+×2、隐秘打击+×5、投掷匕首+、计算下注+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+16、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T1:CHOOSE[21]:Prepared+。
  - 关键回合：`T1:EFFECT[Sneaky Strike]={'card': 'Sneaky Strike', 'damage': 16, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:CHOOSE[21]:Prepared+；T1:EFFECT[Sneaky Strike]={'card': 'Sneaky Strike', 'damage': 16, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。

### 内脏切除（卡牌）

- **场景 55**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、早有准备+、战术大师+、本能反应+、扫腿+×2、内脏切除+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+27、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Eviscerate]={'card': 'Eviscerate', 'damage': 27, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。
- **场景 56**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+、早有准备+、战术大师+、本能反应+、扫腿+×2、内脏切除+×5、投掷匕首+、计算下注+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：伤害+19、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+；T0:EFFECT[Eviscerate]={'card': 'Eviscerate', 'damage': 19, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。

### 部署（卡牌）

- **场景 57**：遭遇大颚虫；遗物 蛇之戒指；牌组：夜魇+、幽魂形态+、后空翻+、扫腿+×2、冲刺+×2、部署+×5、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=4；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Setup]={'card': 'Setup', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Setup]={'card': 'Setup', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Setup]={'card': 'Setup', 'damage': 0, 'block_gain': 0, 'poison_gai…`。
- **场景 58**：遭遇邪教徒；遗物 蛇之戒指；牌组：夜魇+、幽魂形态+、后空翻+×2、扫腿+×2、冲刺+×2、部署+×5、爆发+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T1:EFFECT[Setup]={'card': 'Setup', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Setup]={'card': 'Setup', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Setup]={'card': 'Setup', 'damage': 0, 'block_gain': 0, 'poison_gai…`。

### 夜魇（卡牌）

- **场景 59**：遭遇大颚虫；遗物 蛇之戒指；牌组：幽魂形态+、灵动步法+、扫腿+×2、后空翻+、冲刺+×2、夜魇+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=4；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T3:EFFECT[Nightmare]={'card': 'Nightmare', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。
- **场景 60**：遭遇邪教徒；遗物 蛇之戒指；牌组：幽魂形态+×2、灵动步法+、扫腿+×2、后空翻+、冲刺+×2、夜魇+×2、爆发+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=6；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Nightmare]={'card': 'Nightmare', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。

### 幻影杀手（卡牌）

- **场景 61**：遭遇邪教徒；遗物 蛇之戒指；牌组：刀刃之舞+、精准+、冲刺+×2、扫腿+×2、后空翻+、幻影杀手+×5、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Phantasmal Killer]={'card': 'Phantasmal Killer', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Phantasmal Killer]={'card': 'Phantasmal Killer', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Phantasmal Killer]={…`。
- **场景 62**：遭遇大颚虫；遗物 蛇之戒指；牌组：刀刃之舞+×2、精准+、冲刺+×2、扫腿+×2、后空翻+、幻影杀手+×5、猎杀者+×2、匕首雨+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Phantasmal Killer]={'card': 'Phantasmal Killer', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Phantasmal Killer]={'card': 'Phantasmal Killer', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Phantasmal Killer]={…`。

### 涂毒（卡牌）

- **场景 63**：遭遇邪教徒；遗物 蛇之戒指；牌组：刀刃之舞+、斗篷与匕首+、精准+、扫腿+×2、后空翻+、涂毒+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Envenom]={'card': 'Envenom', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Envenom]={'card': 'Envenom', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Envenom]={'card': 'Envenom', 'damage': 0, 'block_gain': 0, '…`。
- **场景 64**：遭遇大颚虫；遗物 蛇之戒指；牌组：刀刃之舞+×2、斗篷与匕首+、精准+、扫腿+×2、后空翻+、涂毒+×5、无限刀刃+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T1:EFFECT[Envenom]={'card': 'Envenom', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Envenom]={'card': 'Envenom', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}`。

### 抢占先机（卡牌）

- **场景 65**：遭遇邪教徒；遗物 蛇之戒指；牌组：串刺+×2、冲刺+×2、扫腿+×2、后空翻+、匕首雨+×2、抢占先机+×5、猎杀者+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Outmaneuver]={'card': 'Outmaneuver', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Outmaneuver]={'card': 'Outmaneuver', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Outmaneuver]={'card': 'Outmaneuver', 'damage…`。
- **场景 66**：遭遇大颚虫；遗物 蛇之戒指；牌组：串刺+×3、冲刺+×2、扫腿+×2、后空翻+、匕首雨+×2、抢占先机+×5、猎杀者+×2、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T1:EFFECT[Outmaneuver]={'card': 'Outmaneuver', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Outmaneuver]={'card': 'Outmaneuver', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Outmaneuver]={'card': 'Outmaneuver', 'damage…`。

### 铁蒺藜（卡牌）

- **场景 67**：遭遇大颚虫；遗物 蛇之戒指；牌组：灵动步法+、扫腿+×2、冲刺+×2、尖啸+×2、匕首雨+×2、铁蒺藜+×5、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Caltrops]={'card': 'Caltrops', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Caltrops]={'card': 'Caltrops', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T2:EFFECT[Caltrops]={'card': 'Caltrops', 'damage': 0, 'block_gain'…`。
- **场景 68**：遭遇邪教徒；遗物 蛇之戒指；牌组：灵动步法+×2、扫腿+×2、冲刺+×2、尖啸+×3、匕首雨+×2、铁蒺藜+×5、猎杀者+、串刺+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=True。
  - 关键回合：`T0:EFFECT[Caltrops]={'card': 'Caltrops', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Caltrops]={'card': 'Caltrops', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': True, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Caltrops]={'card': 'Caltrops', 'damage': 0, 'block_gain'…`。

### 独门技术（卡牌）

- **场景 69**：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、战术大师+、本能反应+、隐秘打击+、扫腿+×2、独门技术+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=5；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Expertise]={'card': 'Expertise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Expertise]={'card': 'Expertise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T3:EFFECT[Expertise]={'card': 'Expertise', 'damage': 0, 'bl…`。
- **场景 70**：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+×2、战术大师+、本能反应+×2、隐秘打击+、扫腿+×2、独门技术+×5、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+0、状态变化=False；弃牌/选择：T1:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:EFFECT[Expertise]={'card': 'Expertise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Expertise]={'card': 'Expertise', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:CHOOSE[21]:Tactician+`。

### 符文金字塔（遗物）

- **场景 71**：遭遇邪教徒；遗物 符文金字塔；牌组：杂技+、战术大师+、本能反应+、隐秘打击+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+`。
- **场景 72**：遭遇大颚虫；遗物 符文金字塔；牌组：杂技+、战术大师+、本能反应+、隐秘打击+、扫腿+×2、冲刺+×2、计划妥当+、后空翻+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+`。

### 异蛇之眼（遗物）

- **场景 73**：遭遇大颚虫；遗物 异蛇之眼；牌组：幽魂形态+、尸爆术+、萎靡+、冲刺+×2、扫腿+×2、后空翻+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：焦点效果代理通过。
- **场景 74**：遭遇邪教徒；遗物 异蛇之眼；牌组：幽魂形态+、尸爆术+、萎靡+、冲刺+×2、扫腿+×2、后空翻+、猎杀者+×2、串刺+×2、匕首雨+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：焦点效果代理通过。

### 化学物X（遗物）

- **场景 75**：遭遇邪教徒；遗物 化学物X；牌组：串刺+×2、萎靡+、冲刺+×2、扫腿+×2、后空翻+、匕首雨+×2、猎杀者+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：焦点效果代理通过。
- **场景 76**：遭遇大颚虫；遗物 化学物X；牌组：串刺+×3、萎靡+×2、冲刺+×2、扫腿+×2、后空翻+、匕首雨+×2、猎杀者+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。

### 铜钹（遗物）

- **场景 77**：遭遇邪教徒；遗物 铜钹；牌组：杂技+、早有准备+、计算下注+、战术大师+、本能反应+、隐秘打击+、扫腿+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Acrobatics+；T0:CHOOSE[21]:Calculated Gamble+。
  - 关键回合：`T0:CHOOSE[21]:Acrobatics+；T0:CHOOSE[21]:Calculated Gamble+`。
- **场景 78**：遭遇大颚虫；遗物 铜钹；牌组：杂技+、早有准备+、计算下注+×2、战术大师+、本能反应+、隐秘打击+、投掷匕首+、扫腿+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T1:CHOOSE[21]:Reflex+。
  - 关键回合：`T1:CHOOSE[21]:Reflex+`。

### 结实绷带（遗物）

- **场景 79**：遭遇邪教徒；遗物 结实绷带；牌组：杂技+、早有准备+、计算下注+、战术大师+、本能反应+、扫腿+×2、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T1:CHOOSE[21]:Tactician+。
  - 关键回合：`T1:CHOOSE[21]:Tactician+`。
- **场景 80**：遭遇大颚虫；遗物 结实绷带；牌组：杂技+×2、早有准备+×2、计算下注+、战术大师+、本能反应+、扫腿+×2、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+`。

### 袖剑（遗物）

- **场景 81**：遭遇邪教徒；遗物 袖剑；牌组：刀刃之舞+、斗篷与匕首+、精准+、切割+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。
- **场景 82**：遭遇大颚虫；遗物 袖剑；牌组：刀刃之舞+、斗篷与匕首+、精准+×2、切割+、扫腿+×2、冲刺+×2、无限刀刃+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。

### 苦无（遗物）

- **场景 83**：遭遇大颚虫；遗物 苦无；牌组：刀刃之舞+、斗篷与匕首+、精准+、无限刀刃+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：焦点效果代理通过。
- **场景 84**：遭遇邪教徒；遗物 苦无；牌组：刀刃之舞+×2、斗篷与匕首+、精准+、无限刀刃+、扫腿+×2、冲刺+×2、余像+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：焦点效果代理通过。

### 手里剑（遗物）

- **场景 85**：遭遇邪教徒；遗物 手里剑；牌组：刀刃之舞+、斗篷与匕首+、精准+、匕首雨+×2、扫腿+×2、冲刺+×2、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。
- **场景 86**：遭遇大颚虫；遗物 手里剑；牌组：刀刃之舞+、斗篷与匕首+×2、精准+×2、匕首雨+×2、扫腿+×2、冲刺+×2、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。

### 精致折扇（遗物）

- **场景 87**：遭遇大颚虫；遗物 精致折扇；牌组：刀刃之舞+、斗篷与匕首+、精准+、无限刀刃+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：焦点效果代理通过。
- **场景 88**：遭遇邪教徒；遗物 精致折扇；牌组：刀刃之舞+×2、斗篷与匕首+、精准+、无限刀刃+×2、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。

### 开信刀（遗物）

- **场景 89**：遭遇邪教徒；遗物 开信刀；牌组：杂技+、后空翻+、扫腿+、斗篷与匕首+、刀刃之舞+、计算下注+、灵动步法+、冲刺+、匕首雨+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Dagger Spray+；T1:CHOOSE[21]:Shiv；T2:CHOOSE[21]:Calculated Gamble+。
  - 关键回合：`T0:CHOOSE[21]:Dagger Spray+；T1:CHOOSE[21]:Shiv；T2:CHOOSE[21]:Calculated Gamble+`。
- **场景 90**：遭遇大颚虫；遗物 开信刀；牌组：杂技+、后空翻+、扫腿+、闪躲翻滚+、斗篷与匕首+、刀刃之舞+、灵动步法+、冲刺+、匕首雨+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：弃牌/选择：T1:CHOOSE[21]:Dagger Spray+；T2:CHOOSE[21]:Dagger Spray+；T3:CHOOSE[21]:Dagger Spray+。
  - 关键回合：`T1:CHOOSE[21]:Dagger Spray+；T2:CHOOSE[21]:Dagger Spray+；T3:CHOOSE[21]:Dagger Spray+`。

### 冰淇淋（遗物）

- **场景 91**：遭遇大颚虫；遗物 冰淇淋；牌组：冲刺+×2、猎杀者+×2、扫腿+、幽魂形态+、尸爆术+。
  - 结果：胜利=是，HP 战损=2，回合=4；焦点通过=是；证据：焦点效果代理通过。
- **场景 92**：遭遇邪教徒；遗物 冰淇淋；牌组：猎杀者+×2、冲刺+×2、扫腿+、幽魂形态+、尸爆术+。
  - 结果：胜利=是，HP 战损=1，回合=3；焦点通过=是；证据：焦点效果代理通过。

### 干瘪之手（遗物）

- **场景 93**：遭遇邪教徒；遗物 干瘪之手；牌组：余像+、灵动步法+、毒雾+、刀刃之舞+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：焦点效果代理通过。
- **场景 94**：遭遇大颚虫；遗物 干瘪之手；牌组：余像+×2、灵动步法+、毒雾+×2、刀刃之舞+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。

### 日晷（遗物）

- **场景 95**：遭遇邪教徒；遗物 日晷；牌组：杂技+、早有准备+、计算下注+、战术大师+、本能反应+、扫腿+、冲刺+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+`。
- **场景 96**：遭遇大颚虫；遗物 日晷；牌组：杂技+、早有准备+、计算下注+、战术大师+、本能反应+、后空翻+、冲刺+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+。
  - 关键回合：`T0:CHOOSE[21]:Reflex+；T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Reflex+`。

### 不休陀螺（遗物）

- **场景 97**：遭遇大颚虫；遗物 不休陀螺；牌组：切割+×2、早有准备+×2、中和+×2、逃脱计划+、杂技+、猎杀者+、匕首雨+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Neutralize+；T0:CHOOSE[21]:Dagger Spray+；T0:CHOOSE[21]:Prepared+。
  - 关键回合：`T0:CHOOSE[21]:Neutralize+；T0:CHOOSE[21]:Dagger Spray+；T0:CHOOSE[21]:Prepared+`。
- **场景 98**：遭遇邪教徒；遗物 不休陀螺；牌组：切割+×2、早有准备+、中和+、逃脱计划+、杂技+、投掷匕首+、冲刺+、猎杀者+、匕首雨+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Dagger Spray+；T0:CHOOSE[21]:Dagger Throw+；T0:CHOOSE[21]:Slice+。
  - 关键回合：`T0:CHOOSE[21]:Dagger Spray+；T0:CHOOSE[21]:Dagger Throw+；T0:CHOOSE[21]:Slice+`。

### 枯木树枝（遗物）

- **场景 99**：遭遇邪教徒；遗物 枯木树枝；牌组：肾上腺素+×2、刀刃之舞+、钢铁风暴+、精准+、杂技+、扫腿+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Shiv+。
  - 关键回合：`T0:CHOOSE[21]:Shiv+`。
- **场景 100**：遭遇大颚虫；遗物 枯木树枝；牌组：肾上腺素+×2、刀刃之舞+、钢铁风暴+、灵动步法+、杂技+、扫腿+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：弃牌/选择：T1:CHOOSE[21]:Corpse Explosion；T2:CHOOSE[21]:Adrenaline+；T2:CHOOSE[21]:Shiv+。
  - 关键回合：`T1:CHOOSE[21]:Corpse Explosion；T2:CHOOSE[21]:Adrenaline+；T2:CHOOSE[21]:Shiv+`。

### 添水（遗物）

- **场景 101**：遭遇大颚虫；遗物 添水；牌组：幽魂形态+、尸爆术+、萎靡+、冲刺+×2、扫腿+×2、后空翻+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=3；焦点通过=是；证据：焦点效果代理通过。
- **场景 102**：遭遇邪教徒；遗物 添水；牌组：幽魂形态+×2、尸爆术+、萎靡+、冲刺+×2、扫腿+×2、后空翻+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=4；焦点通过=是；证据：焦点效果代理通过。

### 天鹅绒颈圈（遗物）

- **场景 103**：遭遇邪教徒；遗物 天鹅绒颈圈；牌组：刀刃之舞+×2、无限刀刃+、精准+、余像+、斗篷与匕首+、灵动步法+、匕首雨+、冲刺+、早有准备+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：焦点效果代理通过。
- **场景 104**：遭遇大颚虫；遗物 天鹅绒颈圈；牌组：刀刃之舞+×2、无限刀刃+、精准+、余像+、斗篷与匕首+、扫腿+、匕首雨+、冲刺+、早有准备+。
  - 结果：胜利=是，HP 战损=1，回合=2；焦点通过=是；证据：焦点效果代理通过。

## 弃牌联动（8 场）

- **场景 1**（焦点 战术大师）：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、战术大师+×8、本能反应+、隐秘打击+、计算下注+、扫腿+×2、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+`。
- **场景 2**（焦点 战术大师）：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+、战术大师+×8、本能反应+、隐秘打击+、计算下注+、扫腿+×2、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+`。
- **场景 3**（焦点 战术大师）：遭遇大颚虫；遗物 蛇之戒指；牌组：必备工具+、战术大师+×8、本能反应+、内脏切除+、早有准备+、冲刺+×2、扫腿+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Tactician+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+；T0:CHOOSE[21]:Tactician+`。
- **场景 4**（焦点 战术大师）：遭遇邪教徒；遗物 蛇之戒指；牌组：必备工具+、战术大师+×8、本能反应+、内脏切除+、早有准备+、冲刺+×2、扫腿+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T0:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Reflex+。
  - 关键回合：`T0:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Tactician+；T1:CHOOSE[21]:Reflex+`。
- **场景 5**（焦点 战术大师）：遭遇邪教徒；遗物 蛇之戒指；牌组：杂技+、战术大师+×8、隐秘打击+、内脏切除+、后空翻+、匕首雨+×2、扫腿+、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：弃牌/选择：T1:CHOOSE[21]:Tactician+。
  - 关键回合：`T1:CHOOSE[21]:Tactician+`。
- **场景 6**（焦点 战术大师）：遭遇大颚虫；遗物 蛇之戒指；牌组：杂技+、战术大师+×8、隐秘打击+、内脏切除+、后空翻+、匕首雨+×2、扫腿+、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：弃牌/选择：T2:CHOOSE[21]:Tactician+。
  - 关键回合：`T2:CHOOSE[21]:Tactician+`。
- **场景 7**（焦点 战术大师）：遭遇大颚虫；遗物 蛇之戒指；牌组：计算下注+、本能反应+、战术大师+×8、早有准备+、灵动步法+、扫腿+×2、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：弃牌/选择：T1:CHOOSE[21]:Reflex+；T1:CHOOSE[21]:Tactician+。
  - 关键回合：`T1:CHOOSE[21]:Reflex+；T1:CHOOSE[21]:Tactician+`。
- **场景 8**（焦点 战术大师）：遭遇邪教徒；遗物 蛇之戒指；牌组：计算下注+、本能反应+、战术大师+×8、早有准备+、灵动步法+、扫腿+×2、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：弃牌/选择：T3:CHOOSE[21]:Tactician+；T3:CHOOSE[21]:Tactician+。
  - 关键回合：`T3:CHOOSE[21]:Tactician+；T3:CHOOSE[21]:Tactician+`。

## 小刀联动（8 场）

- **场景 1**（焦点 刀刃之舞）：遭遇邪教徒；遗物 苦无；牌组：刀刃之舞+×5、精准+、斗篷与匕首+、余像+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+1、毒+0、小刀+2、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 3, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'dama…`。
- **场景 2**（焦点 刀刃之舞）：遭遇大颚虫；遗物 苦无；牌组：刀刃之舞+×5、精准+、斗篷与匕首+、余像+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+1、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'dama…`。
- **场景 3**（焦点 刀刃之舞）：遭遇大颚虫；遗物 手里剑；牌组：无限刀刃+、精准+、刀刃之舞+×5、灵动步法+、后空翻+、扫腿+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+3、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'dama…`。
- **场景 4**（焦点 刀刃之舞）：遭遇邪教徒；遗物 手里剑；牌组：无限刀刃+、精准+、刀刃之舞+×5、灵动步法+、后空翻+、扫腿+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+4、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。
- **场景 5**（焦点 刀刃之舞）：遭遇邪教徒；遗物 精致折扇；牌组：刀刃之舞+×5、精准+、斗篷与匕首+、匕首雨+×2、扫腿+×2、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=0；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+3、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 3, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。
- **场景 6**（焦点 刀刃之舞）：遭遇大颚虫；遗物 精致折扇；牌组：刀刃之舞+×5、精准+、斗篷与匕首+、匕首雨+×2、扫腿+×2、冲刺+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+1、状态变化=False。
  - 关键回合：`T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 3, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'dama…`。
- **场景 7**（焦点 刀刃之舞）：遭遇大颚虫；遗物 蛇之戒指；牌组：斗篷与匕首+、精准+、余像+、冲刺+×2、刀刃之舞+×4、扫腿+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+1、毒+0、小刀+4、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 1, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T1:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 1, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}`。
- **场景 8**（焦点 刀刃之舞）：遭遇邪教徒；遗物 蛇之戒指；牌组：斗篷与匕首+、精准+、余像+、冲刺+×2、刀刃之舞+×4、扫腿+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=1；焦点通过=是；证据：伤害+0、格挡+0、毒+0、小刀+4、状态变化=False。
  - 关键回合：`T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 4, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 1, 'status_gain': False, 'monster_status_change': False, 'effective': True}；T0:EFFECT[Blade Dance]={'card': 'Blade Dance', 'dama…`。

## 毒联动（8 场）

- **场景 1**（焦点 催化剂）：遭遇邪教徒；遗物 蛇之戒指；牌组：弹跳药瓶+、致命毒药+、催化剂+×5、毒雾+、扫腿+×2、后空翻+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=5；焦点通过=是；证据：伤害+0、格挡+0、毒+6、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。
- **场景 2**（焦点 催化剂）：遭遇大颚虫；遗物 蛇之戒指；牌组：弹跳药瓶+、致命毒药+、催化剂+×5、毒雾+、扫腿+×2、后空翻+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+34、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。
- **场景 3**（焦点 催化剂）：遭遇大颚虫；遗物 蛇之戒指；牌组：尸爆术+、致命毒药+、催化剂+×5、致残毒云+、冲刺+×2、扫腿+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：伤害+0、格挡+0、毒+34、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T2:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。
- **场景 4**（焦点 催化剂）：遭遇邪教徒；遗物 蛇之戒指；牌组：尸爆术+、致命毒药+、催化剂+×5、致残毒云+、冲刺+×2、扫腿+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=1，回合=5；焦点通过=是；证据：焦点效果代理通过。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。
- **场景 5**（焦点 催化剂）：遭遇邪教徒；遗物 蛇之戒指；牌组：毒雾+、致命毒药+、弹跳药瓶+、尸爆术+、灵动步法+、后空翻+、催化剂+×4、扫腿+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=2，回合=7；焦点通过=是；证据：焦点效果代理通过。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。
- **场景 6**（焦点 催化剂）：遭遇大颚虫；遗物 蛇之戒指；牌组：毒雾+、致命毒药+、弹跳药瓶+、尸爆术+、灵动步法+、后空翻+、催化剂+×4、扫腿+、冲刺+、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=2；焦点通过=是；证据：伤害+0、格挡+0、毒+174、小刀+0、状态变化=False。
  - 关键回合：`T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 6, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 18, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T2:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain…`。
- **场景 7**（焦点 催化剂）：遭遇大颚虫；遗物 蛇之戒指；牌组：催化剂+×5、弹跳药瓶+、致命毒药+、涂毒+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=3；焦点通过=是；证据：焦点效果代理通过。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_g…`。
- **场景 8**（焦点 催化剂）：遭遇邪教徒；遗物 蛇之戒指；牌组：催化剂+×5、弹跳药瓶+、致命毒药+、涂毒+、扫腿+×2、冲刺+×2、匕首雨+、猎杀者+、串刺+、尖啸+。
  - 结果：胜利=是，HP 战损=0，回合=4；焦点通过=是；证据：伤害+0、格挡+0、毒+4、小刀+0、状态变化=False。
  - 关键回合：`T0:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 0, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': False, 'effective': False}；T1:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gain': 0, 'poison_gain': 2, 'shiv_gain': 0, 'status_gain': False, 'monster_status_change': True, 'effective': True}；T2:EFFECT[Catalyst]={'card': 'Catalyst', 'damage': 0, 'block_gai…`。

## 未通过项与失败原因

- **无**：128/128 场全部满足胜利、战损 ≤3、焦点代理通过。
- 日晷用 7 张牌组循环三次，验证器观察到第 3 次洗牌后的能量代理；洗牌计数本身仍不在公开 observation。
- 弃牌联动用 `Prepared`/`Calculated Gamble` 触发真实弃牌选择，战术大师/本能反应被实际弃出。

## 与旧 fair 单卡数据的区别

- 更早的 fair 数据用 raw 索引，但旧 128 行 test 中 96 行是遗物场景、只有 2 张卡；旧 72.7% 不能证明 35 张卡的理解。
- 后来把 `CARD`/`RELIC` 从 `i` 改成 `i+1` 的‘修正’又让 `_v2_64` 数据把 `Footwork` 写成 raw 163（`Force Field`）；两代数据都不能直接用于训练。
- v3 用 raw id 直接构造场景，逐场验证实际效果；每个 focus 都有完整牌组和两套遭遇，不再使用 starter + 目标牌的模板。

## 局限与后续建议

- 全部牌升级、固定普通遭遇、强支持组件和种子筛选会提高课程胜率；这些数据只用于机制教学。
- 遗物内部计数器多数不在公开 observation；验证器用真实触发动作作代理，代理不等价于读取计数器。
- 日晷的洗牌计数不在公开 observation；v3 用 7 张牌组循环三次并观察能量代理，代理不等价于读取遗物计数器。弃牌联动已用真实弃牌选择事件验证。
- 训练时应保留 held-out 普通战斗，并按 focus/source 分组评估，避免把课程机制分数当成自然 A20 胜率。
- 3080 Ti 已用于两轮小成本训练：seed1 `runs/v3_low_1p5m` 标准 combat test **42.27%**，seed2 复现 **41.40%**，均值 41.84%（基座 41.74），**未稳定达到 ≥42%**；高比例 13.5% 2M 负对照 41.67%。详见 [训练测试报告](v3_curriculum_training_2026-12-14.md) 与 [敏感性审计](curriculum_v3_sensitivity_2026-12-14.md)。

## 复现

```powershell
cd D:\slaythespire-ai
.\sts-lightspeed-toolkit\.venv\Scripts\python.exe .\sts-lightspeed-toolkit\tools\build_curriculum_v3.py
.\sts-lightspeed-toolkit\.venv\Scripts\python.exe .\sts-lightspeed-toolkit\verify\curriculum_v3_check.py --write-losses --seed-tries 12
.\sts-lightspeed-toolkit\.venv\Scripts\python.exe .\sts-lightspeed-toolkit\verify\curriculum_v3_check.py > runs\curriculum_v3_check.jsonl
.\sts-lightspeed-toolkit\.venv\Scripts\python.exe .\sts-lightspeed-toolkit\tools\report_curriculum_v3.py --check runs\curriculum_v3_check.jsonl > audit\curriculum_v3_2026-12-14.md
```
