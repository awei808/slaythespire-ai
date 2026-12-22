# 战斗辅助头与单机制敌人课程（2026-12-22）

> 记录按用户指示补齐的下一轮训练组件：受击伤害预测 + 战后 HP 预测两个战斗辅助头，以及 10 种机制、20 场场景的单机制敌人课程。本文不改变正式整局基线（Reward2 Stage2：B1k 17.320 / D 17.787）；未启动新训练，云服务器已按要求等待后再开。

## 1. 战斗辅助头

### 1.1 模型与目标

`examples/silent_a20/agent.py` 的 `EmbedAgent` 新增可选 `combat_heads=True`（配置 `model.combat_heads`），在共享策略主干 `pi_body` 上增加两个标量头（`Linear(body,64) -> ReLU -> Linear(64,1)` + sigmoid），**不进入动作分布**，旧配置/旧权重仍按原模型构造；`--init` 从旧 Reward2 等 checkpoint 加载时只允许缺失 `dmg.*` / `post_hp.*` 键并初始化新头。

- **`dmg` 预测（受击伤害）**：输入当前战斗公开观测，目标为本回合若立即结束回合时可见敌人攻击意图造成的生命损失占最大生命比例：
  `clip(max(0, sum(存活敌人 shown_damage * hits) - player_block) / max_hp, 0, 1)`。
  标签完全来自公开观测字段（怪物意图伤害/命中、玩家格挡、最大生命；非战斗状态为 0），实现于 `examples/silent_a20/combat_aux.py:incoming_damage_target`。
- **`post_hp` 预测（战后 HP）**：目标为战斗结束后的生命占最大生命比例。采用当前 post-2020-11-30 人类战斗数据：`tools/build_combat_aux_data.py` 从 `data/sts_human/final_2020_11_30/fights_silent_a20.jsonl` 的 7,704 场战斗逐行调用 `native.Env.start_combat(row)`，保存首回合观测/掩码，标签为 `clip((hp - human_hp_loss) / max_hp, 0, 1)`，同时保存该观测上的 `dmg_target`。
  - 生成文件：`data/sts_human/final_2020_11_30/combat_aux_human_v21.npz`（2,322,975 字节，SHA256 `bb8a1220aa6681ad65628e5cc32882728244fa007f422bfa48fce4a5fb22fe48`；7,704 行；`dmg_target` 均值 0.1858、`post_target` 均值 0.6329），元数据在 `.meta.json`。

### 1.2 训练接入

- `config_v21_full.json` 与 `config_v21_full_cards_progress.json` 新增 `model.combat_heads: true`、`training.aux_dmg_weight: 0.02`、`training.aux_hp_weight: 0.02`、`training.aux_batch: 256`（可用 `train.py --aux-dmg-weight/--aux-hp-weight/--aux-batch` 覆盖；`--combat-aux-data` 默认读取上述 npz，`''` 可禁用）。
- `ppo.update`：
  - 在主 rollout 的战斗状态上用 `dist_value_aux` 一次共享前向同时得到策略/value 与两个头预测，对 `dmg` 加带战斗掩码的 MSE（目标从每批 raw observation 现算）；
  - 每个 micro-batch 从人类辅助数据抽 `aux_batch` 个战前状态，`combat_aux()` 前向并同时对 `dmg`/`post_hp` 加 MSE；
  - 两个辅助权重随 PPO loss 一起反传进共享主干（不是 detached readout）；启用绝热权重时自动禁用 CUDA Graphs，走 eager 路径；
  - 返回值在原有 8 个字段后追加 `aux_dmg_mse`、`aux_hp_mse`；`train.py` 写入 `log.jsonl` 的 `aux_dmg_mse`/`aux_hp_mse`；
  - `train_config.json` fingerprint 新增 `aux_dmg_weight`/`aux_hp_weight`/`aux_batch`/`aux_data_sha256`。
- 辅助数据/课程文件已加入 `data/sts_human/final_2020_11_30/v21_inputs_manifest.json`（共 20 个文件）；`verify/data_pipeline_check.py` 断言配置键并校验全部输入哈希。

### 1.3 验证

- `python verify/combat_aux_check.py`：目标公式正反例（多怪/格挡/死亡怪/非战斗）、npz 加载与 batch 采样、`EmbedAgent(combat_heads=True)` 策略/value 与旧模型一致、两个头输出范围与共享主干梯度均通过。
- `train.py --smoke --steps 4096 --aux-dmg-weight 0.02 --aux-hp-weight 0.02 --aux-batch 64` 在本机运行通过，日志出现 `aux_dmg_mse` / `aux_hp_mse`（首轮约 0.308/0.106，第二轮 0.280/0.104），确认辅助头与主 PPO 联合更新。
- `verify/compact_check.py`、`verify/static_check.py`：模型既有前向/紧凑/静态路径等价性通过（新头不进入动作分布）。
- 旧 Reward2 权重 `load_state_dict(..., strict=False)` 仅缺少 8 个新头参数，`unexpected_keys` 为空。
- 尚**未**进行长程训练评估；0.02/0.02 为低权重起始值，下一轮按 D300/GP 指标评估后再决定是否调整。

## 2. 单机制敌人课程

### 2.1 课程内容

- 生成器：`tools/build_mechanic_curriculum.py` → `data/sts_human/synthetic_mechanic_v1.jsonl`（20 场 = 10 机制 × 2 场；SHA256 `dfda72df5db8800db91beda1895c777d7b51921eef05a43a4cc6ac9a3ddb75e4`；行字段同 v3.1 + `mechanic`/`tag`；`source=synthetic_mechanic_v1`；每场 hp=55、完整非初始牌组、raw 卡牌 ID）。
- 覆盖机制：反伤、蜷缩、狂怒、孢子云、模式切换、仪式、偷窃、睡眠、分裂、金属化。睡眠与金属化各 2 场均使用乐加维林（其同时带睡眠与金属化 8；两机制分别由对应状态校验）。
- 混合工具：`tools/build_mechanic_mix.py` 把课程按 `--copies` 只加入 train（不改 val/test），生成新 mix/split（如 `combat_v21_archive_v31_mech.jsonl`）；已用小样本冒烟验证 40 条课程只进入 train。

### 2.2 CPU 门禁与结果

- 验证器：`verify/curriculum_mechanics_check.py`（可用 `--write-losses` 回写 `human_hp_loss`）：
  1. 正确线：beam 搜索打通且 HP 损失 ≤3；
  2. 机制证据：反伤/蜷缩/狂怒/孢子云/模式切换/仪式/偷窃/睡眠/金属化在战斗状态中实际出现对应状态，分裂出现敌人数量增加；
  3. 错误线：5 个随机合法动作种子平均 HP 损失 >3 且 ≥3/5 局损失 >3 或失败；
  4. 默认要求全部正确线与 ≥90% 场景 tight。
- 实测：**20/20 正确线通过 ≤3 HP、20/20 机制证据出现、20/20 tight**（`random_all_bad=11/20`，其余场景为 4/5 局坏；`label_mismatch=0`）。各机制正确线平均损失：反伤 1–2、蜷缩 0、狂怒 3、孢子云 0、模式切换 0、仪式 0、偷窃 3、睡眠 0、分裂 0、金属化 0。
- 命令：
  - `python tools/build_mechanic_curriculum.py`
  - `python verify/curriculum_mechanics_check.py --write-losses`
  - `python tools/build_mechanic_mix.py --mix ... --split ... --mechanic ../data/sts_human/synthetic_mechanic_v1.jsonl --copies N --out-data ... --out-split ...`

## 3. 配置与文件哈希

- `config_v21_full.json` 最终 SHA256 `ffd0c26677506cf2829cdbb9c2e74c70773f3f7e02c15a87c6ed68980fe7610c`（在 ×1.5 终局奖励基础上加入 `combat_heads` 与 `aux_*`）。
- `config_v21_full_cards_progress.json` 最终 SHA256 `0153f4e27f29761900ec60d73458eea5dc98042fbe6e52dd22086d95915fcd1b`（仅 `r_cards_need_progress=true` 与 base 不同）。
- `data/sts_human/final_2020_11_30/v21_inputs_manifest.json` 更新为 20 个输入文件，新增：
  - `data/sts_human/final_2020_11_30/combat_aux_human_v21.npz` `bb8a1220…`
  - `data/sts_human/synthetic_mechanic_v1.jsonl` `dfda72df…`

## 4. 下一步（训练时）

1. 本轮先做 **full-run PPO with combat aux heads**：使用新 `config_v21_full.json`（含终局奖励 ×1.5、aux 头权重 0.02/0.02、默认 `--seed-file`）；从 Reward2 Stage2 `--init` 可加载并初始化新头。
2. 战斗专项阶段可用 `tools/build_mechanic_mix.py` 把 20 场单机制场景（建议 copies 10–20）附到 combat mix 的 train 中；以标准 combat test / D300 战损与目标聚合作为评估，不影响 val/test。
3. 所有训练前核对 `verify/data_pipeline_check.py`、`verify/combat_aux_check.py`、`verify/curriculum_mechanics_check.py`、`train.py --selftest`；训练仍需单个 GPU 进程。
