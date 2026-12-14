# v3 课程“走错一步”敏感性审计（2026-12-14）

## 方法

- 数据：v3 四份课程共 128 场。
- 基线：`verify/curriculum_v3_check.py` 的确定性脚本策略，记录胜利与 HP 损失。
- 扰动：
  - **随机策略**：每回合随机选合法动作（2 个随机种子），选择屏仍按验证器处理，避免卡死；
  - **去焦点策略**：按脚本优先级行动，但禁止打出 `focus` 指定的卡（遗物场景不适用，只看随机策略）。
- 判定：若随机/去焦点仍能胜利且 HP 损失 ≤ 基线+2，则视为 **loose**；否则 `tight`。
- 工具：`sts-lightspeed-toolkit/tools/curriculum_sensitivity.py`；逐场输出 `runs/curriculum_v3_sensitivity.jsonl`。

> 这不是“最优 vs 次优”的严格证明，而是低成本的粗略下界：连随机行动都不掉血，说明牌组冗余/容错过高。

## 结果

| 类别 | 场景 | tight | loose | loose 比例 |
|---|---:|---:|---:|---:|
| 单卡 | 70 | 48 | 22 | 31% |
| 单遗物 | 34 | 14 | 20 | 59% |
| 弃牌/小刀/毒联动 | 24 | 13 | 11 | 46% |
| **合计** | **128** | **75** | **53** | **41%** |

- 单卡里 `Prepared`、`Acrobatics`、`Blade Dance`、`Blur`、`Burst`、`Corpse Explosion`、`Envenom`、`Eviscerate`、`Footwork`、`Leg Sweep`、`Noxious Fumes`、`Outmaneuver`、`Phantasmal Killer`、`Reflex`、`Sneaky Strike`、`Storm of Steel`、`Tactician`、`Wraith Form` 都出现 loose 场次。
- 遗物 loose 比例最高（59%）：`Chemical X`、`Dead Branch`、`Ice Cream`、`Kunai`、`Letter Opener`、`Mummified Hand`、`Ornamental Fan`、`Runic Pyramid`、`Shuriken`、`Snecko Eye`、`Sozu`、`Tingsha`、`Tough Bandages`、`Unceasing Top`、`Velvet Choker`、`Wrist Blade` 都有随机策略 0 战损的场次。
- 弃牌联动 8 场里 7 场 loose：`Tactician` 牌组即使不刻意弃出 payoff，随机/去焦点也能 0–2 战损获胜。

典型例子：

| 场景 | 基线 HP | 随机 HP（2 seed 均值） | 去焦点 HP | 判读 |
|---|---:|---:|---:|---|
| `Footwork` 第 1 场 | 0 | 2.0 | 0 | 不打出灵动步法也能 0 战损 |
| `Prepared` 第 12/13 场 | 0 | 0.0 | 0 | 随机行动都 0 战损 |
| `Chemical X` 第 74/75 场 | 0 | 0.0 | 0 | 遗物触发与否不影响胜负 |
| 弃牌联动第 1–7 场 | 0 | 0–2.0 | 0 | 不弃 `Tactician` 也能赢 |

## 判读

- 当前 v3 的目标是“能 0/低战损 + 焦点效果可见”，不是“错误动作会受惩罚”；牌组普遍有 5 张 focus、全升级、6 张通用攻击/防御 backbone，容错很高。
- 这会让模型学到“这些牌很强/可以随便打”，而不是“这张牌必须在正确时机用”。低比例 v3 训练仍到 42.27%，但课程信号的精度可能不足；扩到更大训练量前应先收紧。
- 最明显的问题是弃牌联动和遗物课程：随机行动也能过关，说明目标机制不是胜负的必要条件。

## 建议的 v3.1 收紧规则

1. **减少冗余**：focus 从 5 张降到 1–2 张；移除通用 `Dash`/`Dagger Spray`/`Predator`/`Skewer` 中的大部分，只保留刚好够 0 战损的防御/输出。
2. **取消全升级**：只升级关键牌，避免所有牌都超模；初始 HP 可降到 50–60，让错误动作更容易转化为战损。
3. **加入敏感性 gate**：每场必须同时满足
   - 脚本线胜利且 HP 损失 ≤3；
   - 随机策略（≥3 seeds）或去焦点策略至少一种失败/损失 >3；
   - focus 效果仍被实际触发。
4. **优先修弃牌/遗物**：这两类 loose 比例最高；弃牌牌组要强制“弃出 Tactician/Reflex 才有足够能量/抽牌”，遗物牌组要移除“即使不触发遗物也能赢”的通用 backbone。
5. **不要用随机策略当训练数据**：它只用于课程验收；训练仍用脚本线/搜索线。

## 产物

- 逐场结果：`sts-lightspeed-toolkit/runs/curriculum_v3_sensitivity.jsonl`
- 审计工具：`sts-lightspeed-toolkit/tools/curriculum_sensitivity.py`
- 课程与训练报告：[v3 课程](curriculum_v3_2026-12-14.md)、[训练测试](v3_curriculum_training_2026-12-14.md)
