# 参考项目全资料：STS1 铁甲战士 AI 训练

> **历史参考快照**：本文是 2026-12-11 的外部项目调研资料，不是当前人类数据或当前训练状态入口。文中如引用本项目旧人类样本，只能作为历史背景；当前人类统计以 [`human_data_830_stats_2026-12-19.md`](../human_data_830_stats_2026-12-19.md) 为准。

日期：2026-12-11
用途：为本项目下一步「CardFacts 增补 / 外部实现调研」提供完整资料索引
说明：本项目的参考材料里**有两个** STS1 铁甲 AI 项目，本文件把两者都收全，不预判用户指哪一个。

---

## 0. 两个候选项目速览

| 项目 | 作者 | 目标 | 结果 | 代码/权重 | 与本项目最接近的点 |
|---|---|---|---|---|---|
| **Apotheosis** | Kevin Kainan Li（纽约量化研究员，`legendre6891`） | STS1 Ironclad **A20 击杀心脏** | 贪心 **93.53%**（1000 万局）/ 搜索 **97.1%**（2048 局） | **全部开源**：Rust 引擎 + Python agent + 网络权重 + 可实机游玩 mod，MIT | 五阶段训练、`determinization`、战斗退出项、`python/sts_train/encoding/` 卡牌特征规格 |
| **Amber Eye** | 8e9f | STS1 Ironclad **A20H**（含心脏） | 100 局 **90 胜**，19 连胜 | **仅文章 + 视频 + tier list，无代码/权重发布** | 统一 micro/macro 网络、多辅助 head、Gumbel AlphaZero、MCGS 环检测、奖励塑造 |

**作者本人的对照（HN，2026-12-04）**：
> "I saw the recent post about Amber Eye, a similar project (my network is quite a bit stronger, at 97% versus 90%). It's interesting to compare the methodological differences. I was very adamant in not modeling anything other than win probability, and decided earlier on to split actions between 'combat' actions and 'macro' actions. Amber Eye appears to take the other route, e.g. reduce the split where possible."
> —— Apotheosis 只建模胜率、拆 combat/macro；Amber Eye 倾向于不拆。

---

## 1. Apotheosis — 全资料

### 1.1 权威入口

| 类型 | 链接 |
|---|---|
| 技术报告 PDF | https://sts-apotheosis.github.io/report-001.pdf |
| 技术报告 HTML（正文更完整） | https://sts-apotheosis.github.io/report-001.html |
| GitHub 主仓库 | https://github.com/StS-Apotheosis/Apotheosis |
| 项目主页 | https://sts-apotheosis.github.io/ |
| 发布页（权重 + 各平台引擎 wheel） | https://github.com/StS-Apotheosis/Apotheosis/releases |
| 社区分叉（1.1.1/1.1.2 社区续作） | https://github.com/StS-Apotheosis/ApotheosisCommunity |
| Hacker News 讨论串 | https://news.ycombinator.com/item?id=50766864 |
| HN 镜像（含作者原帖全文） | https://platphormnews.com/story/50766864 |
| 中文全文翻译 | https://aifeed.cc/article/20261204/xun-lian-yi-ge-chao-ren-shui-ping-de-sha-lu-jian-ta-ai-sheng-l%C3%BC-97 |
| 英文报道 | https://ainews.leverageai.com.au/case/slay-the-spire-97-percent-agent-result |
| 作者邮箱 | kli6891@gmail.com |
| 作者 LinkedIn | https://www.linkedin.com/in/kevin-li-3aa78848 |

仓库元数据：创建 2026-12-04，最后 push 2026-12-11，69 stars / 8 forks，MIT（LICENSE 署名 Kevin Kainan Li and contributors），`main` 分支。

### 1.2 可下载资源

**PyTorch 搜索网络权重**（Release 页，三个 `.pt`，各约 57–58 MB；自 v1.0.0 起未变）：

| 文件 | SHA-256 |
|---|---|
| `pi3c10.pt` | `3ec882117016018eeeeea115442a5a973cc969128d5da58ee1c38554b14220cc` |
| `Wp3c10.pt` | `81527fdc01a23480c0f49d832d6e9b870e46e714c98f35cd564d08b46bb6046b` |
| `vp_c10.pt` | `176592addd0844704785ee5c5240b7b5ddd4c0bc223c481c69760b1de214b310` |

放到 `models/torch`。**贪心游玩不需要这三个文件** —— 仓库内的 `models/` 已带 numpy 权重（约 150 MB），`--search full` 才需要 PyTorch 版本。

**引擎 wheel**（`self_sts_engine-<版本>-cp311-abi3-<平台>.whl`，约 2.3–2.5 MB）：macOS x86/arm64、manylinux x86_64、Windows x64 四种，每个 release 都附；另有 `SHA256SUMS`。

**前置依赖**：Slay the Spire（作者用 GOG V2.2 验证；Steam V2.3.4 桥接未实测，但 agent 每步对比模拟器，规则不同会直接停）、ModTheSpire 3.30.0、BaseMod、CommunicationMod 1.2.1、`uv`（Python ≥3.11）。磁盘约 200 MB；`--search full` 另需 PyTorch（约 1 GB，Windows CUDA 版约 2 GB）。

**运行方式**：
```bash
uv sync                                  # 贪心
./play                                   # 自动打完整局
./play --advise                          # 给建议，玩家自己点
./play --delay 0.5                       # 每步至少 0.5 秒（默认 0 全速）
UV_PROJECT_ENVIRONMENT=.venv-torch uv sync --group bridge-torch
./play --search full                     # 带搜索，一局约 60–90 分钟
./play --search full --search-device cpu # CPU 搜索，float64 精确特征
./play --resume                          # 列出可选存档，按楼层继续
./play --resume runs/bridge/<run> --floor 23
./play --resume-save PATH                # 从自己的 Ironclad 存档继续
uv run python -m sts_bridge.net models/pi3c10   # 权重自检：重放记录输入，输出全匹配才退出 0
```

### 1.3 仓库结构（1476 个文件）

| 路径 | 内容 |
|---|---|
| `crates/sts-engine/`（1192 文件） | Rust 无头游戏引擎（Java 源码移植） |
| `crates/sts-env/`（43） | 环境配置（`src/config.rs` 8.3 KB） |
| `crates/sts-generated/`（16） | **从游戏 JAR 生成的静态表，含 `src/cards.rs`** |
| `crates/sts-py/`、`engine/python/` | Python 绑定层 |
| `python/sts_train/`（32） | 训练侧模块 |
| `python/sts_bridge/`（27） | 实机桥接 agent |
| `java/bridge-mod/`（21） | mod 源码，预编译为 `mod/SelfStsBridge.jar` |
| `java/canon/`（7） | 原版相关 |
| `models/pi3c10`、`models/v_c10`、`models/w_p3c10` | 三套 numpy 网络权重及元数据 |
| `data/profile/` | 固定游戏 profile（`profile.json`、`jar.sha256`、`profile.sha256`） |
| `LICENSE`、`NOTICE.md`、`RELEASE.json` | 许可与发布元数据 |

**训练侧文件（`python/sts_train/`）—— 对本项目最有价值**：

| 文件 | 大小 | 说明 |
|---|---|---|
| `encoding/spec_data.py` | 113 KB | **卡牌/实体特征规格 + `CARD_EFFECTS` 全卡效果表** |
| `encoding/featurizer.py` | 108 KB | 从引擎状态生成 token 特征 |
| `encoding/model.py` | 225 KB | 网络 |
| `encoding/card_defs.py` | 2.5 KB | **从 `crates/sts-generated/src/cards.rs` 解析卡牌基础/升级数值** |
| `encoding/xattn.py` / `xattn_units.py` / `fused_attn.py` / `fused_mlp.py` / `graphs.py` | 31–83 KB | 注意力与算子实现 |
| `search.py` | 700 KB | 搜索实现 |
| `eval.py` | 331 KB | 评估 |
| `migrate_switch.py` | 170 KB | 多角色迁移 |
| `rewards.py` | 86 KB | 奖励 |
| `chains.py` / `critic_rows.py` / `combat_exit.py` / `combat_charges.py` | 67/110/46/56 KB | 价值链、战斗退出项 |
| `wnet.py`、`valuedist.py`、`gauntlet_net.py`、`models.py`、`source.py`、`stats.py` | 3–33 KB | 辅助网络与工具 |

README 原文说"the training code is not included"，指的是**训练主循环**；上述模块随 agent 一起发布，特征规格与奖励代码实际上都在仓库里。

### 1.4 版本历史与关键修复（10 个 release）

| 版本 | 时间 | 要点 |
|---|---|---|
| v1.0.0 | 12-04 19:46 | 首次发布 |
| v1.1.0 | 12-09 | desync 后自动恢复 |
| v1.2.0 | 12-08 | （时间顺序与 tag 号不完全一致，以 API 时间为准） |
| v1.2.1 | 12-08 06:13 | 默认关闭屏幕震动；LICENSE 明确只覆盖本项目自身工作，游戏内容归 Mega Crit |
| v1.3.0 | 12-08 17:23 | **Windows 上 `--search full` 之前因缺 Unix 模块静默不生效**，现已预检并禁止静默降级；失败写 `search_failure.json` |
| v1.4.0 | 12-09 14:41 | 任意楼层续局（`--floor 23`）；支持 RunResumer 存档 |
| v1.5.0 | 12-09 23:21 | 从列表选续局存档 |
| **v1.5.1** | **12-11 01:21** | **隐藏计数器泄漏修复**（见下） |

**v1.5.1 泄漏修复（对本项目的约束 5 极有参考价值）**：
> Slay the Spire 有一个隐藏的 "pity counter"，越久没出稀有牌，稀有牌概率越高。有三个行为会先掷一次卡牌奖励再扔掉、玩家看不到：Neow's Three Small Potions、购买 Cauldron、拿 Calling Bell。这会让计数器走到玩家无法追踪的位置，而 bot **此前被显示了真实值**。现在它只能看到玩家能推算出的信息，搜索改为"想象"隐藏牌而不是知道它们。由 Yu-feng-Li 通过 issue #11 报告。修复后 10 万种子贪心 93.56%，强度不变。

这与本项目 `control 20` 故意注入泄漏的对照组是同一类问题：**"某个内部计数器被塞进了观测"这种泄漏可以长期存在而不影响表面指标，必须由外部审计发现。**

另 v1.3.0 的"搜索静默降级"也值得警惕：功能没生效但看起来一切正常。

### 1.5 方法论（报告五阶段）

- **网络**：Transformer，d_model=256、8 层，约 14M/网络；最终三网络 `(π, V, W)` 共约 42M。
  - `W`：地图选择节点（点进房间前）的贪心胜率估计 ∈[0,1]。
  - `V`：回合开始战斗节点，估计 `E[W(y(x;π))]`。
- **Chance node / determinization**：引擎能在公开信息边界内采样下一状态；"对 K 个世界确定化"= 克隆 K 次、**重掷隐藏信息**，同一动作各跑一遍取平均。**网络从不使用真实 seed**。评估用的是真实 seed 下的胜率。
- **Tokenization**：语义片段各一个 token（能量、每张手牌、每个敌人、全局状态、每个动作），token 是多个嵌入之和，例如 `Strike = CardIdentity[Ironclad/Strike] + CardType[Attack] + UnmodifiedDamage[6] + IsExhaust[False] + …`。
- **阶段 1（单场战斗）**：`r = ΔHP/80 + 3·1[获胜]`；训练场景来自**官方游戏日志重建的战斗**（拒绝随机生成牌组/遗物）；K=4 世界；`Δ(a|s) ∝ π(a|s)·exp(βQ(a))`，β=10；损失 `KL(Δ‖π) + ½·PPO(V⁰)`，GAE λ=0.8，Adam 3e-4，8192 场 × 160 步。
- **阶段 2（在线全对局）**：宏观 `R = 5·1[获胜] + 0.3/17·楼层`；战斗 K=4、宏观 K=16；地图选择 ε=25%、卡牌奖励/营火 ε=10%。**战斗退出项** `r = ΔHP/80 + 1[获胜]·(3 + W⁰(y') − W⁰(y°))`，`y°` 把药水/金币/maxHP 改回战前值，让价值网络自己给"省药水"定价。先卡在 64% → 关探索、窗口 160→320、λ 0.85→0.95、战斗 K=12 看两回合、宏观 K=32 看四场战斗或一场精英/Boss → **82%**。
- **阶段 3（离线战斗监督）**：π₀ 贪心玩 **100 万局**，采 400 万战斗状态（走廊 25%/精英 20%/Boss 25%/第四幕 30%），K=(64,128,256)、视野两回合标注 `(x, Δ(x))`；**后悔损失** `L = KL(Δ‖π) + βλ Σ_a π(a)[Q*−Q(a)]`，λ≈10 → **85.2%**。
- **阶段 4（离线宏观监督）**：2500 万局贪心 + 2500 万局单偏离贪心，BCE 训出最终 `W`（直接预测胜率）；宏观标注 K=256、H=3 层，目标 `a*≠a^g` 时取点质量、相同时取 π₀ 本身。
- **阶段 5（最终战斗拟合）**：用 π 贪心对局，拟合 `V(x) ← W(y(x;π))`。

### 1.6 实机保真实践（可直接借鉴）

- agent 在**影子引擎**和真实游戏里同时执行每个动作，每步对比；一旦分歧就停局并写 `divergence.json`，而不是在误读的状态上继续。
- `uv run python -m sts_bridge.net models/pi3c10` 做权重自检（重放记录输入，输出逐项匹配）。
- mod 额外把"跟随游戏所需的信息（含 RNG 状态）"补进通信状态——注意这是给**影子引擎复现**用的，不是给策略网络看的；策略侧仍不接触隐藏信息。
- 支持 RNGFix mod（`./play --resume-save` 等路径），Steam Workshop ID 2181005326。

---

## 2. Amber Eye — 全资料

### 2.1 权威入口

| 类型 | 链接 |
|---|---|
| 原文主页 | https://8e9f.github.io/amber_eye/ |
| 作者主页 | https://8e9f.github.io/ |
| Hacker News 讨论串 | https://news.ycombinator.com/item?id=50733552 |
| HN 日文镜像（全文转载，可访问） | https://hackernews.jp/story/50733552 |
| 中文全文整理 | https://aifeed.cc/article/20261202/amber-eye-yi-kuan-jie-jin-ding-ji-shui-ping-de-sha-lu-jian-ta-yin-qing |
| 100 局样本播放列表 | https://youtube.com/playlist?list=PLBt3ZH12eKzw |
| 样本 Run 80（Unceasing Top） | https://youtu.be/TmoDgD4Ghf4 |
| 样本 Run 12（3× Reckless Charge 循环） | https://youtu.be/vMD71lvmqfk |
| 样本 Run 96（双 Boss 遗物报废，Act3 商店救场） | https://youtu.be/pEH4aXzSzhA |
| 样本 Run 100（资源保护失败） | https://youtu.be/G2rmTCEqSZg |
| 样本 Run 90（Wild Strike+ / Fire Breathing） | https://youtu.be/V1uVBcM0eJY |
| 样本 Run 51（强开局被浪费，`t=2301`） | https://youtu.be/5loL9tEnOOg&t=2301 |
| 页内 tier list 锚点 | https://8e9f.github.io/amber_eye/#tier-lists |

**没有代码仓库、没有权重下载。** 依赖的外部项目：
- 模拟器基础 `sts_lightspeed`：https://github.com/gamerpuppy/sts_lightspeed （本项目用的就是这个 fork 的上游）
- CommunicationMod：https://github.com/ForgottenArbiter/CommunicationMod
- 相关 RNG 文章：https://forgottenarbiter.github.io/Correlated-Randomness/
- KataGo：https://github.com/lightvector/katago ；图搜索文档 https://github.com/lightvector/KataGo/blob/master/docs/GraphSearch.md
- Leela Chess Zero：https://lczero.org/

算法参考：AlphaZero https://arxiv.org/abs/1712.01815 ；Gumbel AlphaZero https://openreview.net/pdf?id=bERaNdoegnO ；Double Progressive Widening https://hal.science/hal-00542673v1/document ；Playout cap randomization https://arxiv.org/html/1902.10565v5#S3 ；Kickstarting https://arxiv.org/abs/1803.03835 ；Bitter Lesson http://www.incompleteideas.net/IncIdeas/BitterLesson.html

### 2.2 规模与结果

- 单机桌面 GPU，约一个月，**约 1380 万局**自对弈；作者估计复用经验后约一周可达同等强度。
- 评估：100 局真机（CommunicationMod 改版控制），**90 胜，19 连胜**，每步搜索预算 262k positions，单局 30–60 分钟。作者自评人类水平约 30–40% A20H 胜率。
- 模拟器约 **80 万 positions/秒**（8 核 CPU）。
- 自对弈搜索预算：多数时期 full 64 / fast 16 positions；末期 full 256 / fast 32。末期每翻 4 倍预算约 +1pp。

### 2.3 技术要点

- **搜索**：Gumbel AlphaZero（优于 PUCT，低预算更好，可用价值网络构造策略目标降方差）；随机性用"检测 RNG 使用 → 重掷隐藏信息"+ **双重渐进扩展**（每个动作的随机结果重采样上限随访问次数缓慢增长）；置换用 **MCGS** 合并同状态搜 DAG，**必须检测并剪断环**（无用无限循环），分支因子降约 1.2×，262k 预算下相当于约 15× 有效算力。
- **架构**：**单一 Transformer 统一 micro 与 macro**，理由是药水 / Feed / Incense Burner 跨战斗延续、且高方差打法可能为了多打精英而值得多掉血；符合 Bitter Lesson。
- **Token**：9 类（run / player / player status / monster / card / relic / potion / option / map）；每 token 最多 4 个 categorical ID（卡牌、遗物、怪物类型、怪物意图、卡牌区域）+ 最多 64 个 float；`LayerNorm(type_emb + cat_embs + type_specific_proj(nums))`；平均约 40 token/状态。
- **动作**：合法动作列表逐条打分，`e_a = emb(kind) + W_s h_source + W_t h_target + W_f f_a + W_c c`（最多 8 个上下文特征，如是否致命），MLP → logit → softmax。
- **Heads**：policy、soft policy（预测 `p^(1/4)`，KataGo 技术）、outcome（预测胜负**及第几层落败**）、当前层 HP（分类到 255）、逐层 HP（标量）。
- **奖励塑造**：`F(s)` 每推进一层/获胜给 1/57；`H(s)` 保 HP；初期 `U=F+H`，约 46 万局/1.5 小时首胜；后期战斗外 `P(win)+0.25H`、战斗内 `F+0.5H`，**训练末期仍优于纯 P(win)**。
- **Value memorization**：playout cap randomization（p=0.25 full move，其余 fast；fast 预算为 1/8 时约 −1pp）；value label 用 search result 与未来若干 move 结果的指数加权平均 → 胜率显著低估（起始位置低估 10pp+），但作者认为排序比校准重要。
- **探索**：对 card picks / event / Neow / relic 设 1–3% 目标出现率，用二分求 bias，选择概率 `min(1, c·exp(−m/T))`，T=4；只影响约 0.2% moves，代价约 3pp。
- **规模递增**：0.44M→1.2M→5.4M 参数，自对弈胜率约 55%→78%→85%；用 kickstarting（on-policy 蒸馏）让大模型快速超过老师。
- **工程**：replay 1000 万 states；标签量化 8-bit（1.5KB→120B/sample）；对局存 `(seed, action sequence)`，每动作 32-bit；内存 token dictionary 约 550B/state；14 worker threads + batch GPU、virtual visits（self-play 4 / 单局评估 2048）；约 75% MFU。

### 2.4 已知局限（与本项目直接相关）

- **三处隐藏信息泄漏**：①Black Star 燃烧精英时药水奖励被丢弃但 potion chance 仍更新且传给引擎；②Incense Burner 对 The Maw 小攻击 5 / 大攻击 30 在第 2 回合无法区分但仍收到意图；③事件战斗（Colosseum、Mind Bloom）遗物在战斗开始时已决定并从池中移除，引擎拿到遗物池信息（但网络输入不含遗物池，无法利用）。作者称影响可忽略。
- **模拟器未复刻的真机 bug/特性**：Discovery / Courier restocks 的 unseeded RNG；Reaper 结束战斗时动画队列导致不治疗、Fast Mode 影响触发；Corruption 显示费用非零但实际不耗能（Chrysalis 生成的技能亦如此，取决于 Fast Mode）；Searing Blow+2 异常（Match and Keep + Molten Egg）。
- **禁止购买棱镜碎片，因为作者未实现其他角色颜色卡池** —— 与本项目上一轮核查的"本项目已完整实现棱镜碎片"形成鲜明对照：**本项目在这点上比 Amber Eye 更完整**，不需要照搬它的禁令。
- value 校准差；micro 明显弱于 macro（白掉血、浪费药水）。
- savescum 反面实验：允许搜索预知 RNG 时小网络很快 88%，关掉后跌回约 40%，且"最优 savescum 策略不对应真实随机游戏的好策略"。

---

## 3. 两者方法论对照（作者本人给出的差异）

| 维度 | Apotheosis | Amber Eye |
|---|---|---|
| 价值目标 | **只建模胜率**（"very adamant in not modeling anything other than win probability"） | 分层效用 `F+H` / `P(win)+0.25H`，训练末期仍保留塑形 |
| 网络拆分 | **拆**：combat/macro 动作分开，三网络 `(π,V,W)` | **不拆**：单一网络评估所有状态，遵循 Bitter Lesson |
| 奖励 | 胜率 + 楼层推进 + 战斗退出项 | 多辅助 head 派生的效用函数 |
| 训练 | 5 阶段（RL → 在线 → 离线战斗监督 → 离线宏观监督 → 战斗拟合） | AlphaZero 自对弈 + 渐进扩容 |
| 策略改进 | 搜索标注 `(s, Δ(s))` + 交叉熵 / 后悔损失 | 搜索访问分布 + Gumbel + soft policy |
| 许可/开放 | MIT，权重 + mod + 引擎 + 大部分训练模块开源 | 无代码发布 |

**注意二者结论互相矛盾的地方**：Apotheosis 说"只建模胜率"就能 93.5%，Amber Eye 说塑形项到训练末期仍比纯胜率好。合理解释是二者网络规模、训练阶段、搜索预算都不同；**不能简单二选一**，本项目 1.18 的实验（HP 提价 5M 见顶）更接近 Amber Eye 的"塑形有平台期"描述。

---

## 4. 对本项目下一步「CardFacts 增补」的直接启发

`audit/hp_pricing_and_ooc_2026-12-11.md` 第 5 节指出：本项目 `CARD_FACTS` 是 **2×371×60 手工数值表**，Catalyst 升级不区分、Well-Laid Plans 缺保留语义、Blade Dance 缺小刀伤害。Apotheosis 的做法给出一条工程化程度更高的路线：

1. **从游戏 JAR 自动生成卡牌静态表，不手写。**
   `crates/sts-generated/src/cards.rs` 由 JAR 生成，`encoding/card_defs.py` 解析它，拿到每张牌 base 与 upgraded 两套 `cost / base_damage / base_block / base_magic_number / target / flags`，**并显式处理升级会改目标的牌（Blind、Trip）**。featurizer 与 spec 表生成器共用这一个解析器 → 单一事实源。

2. **用"类型化效果表"代替 60 列裸数字。**
   `spec_data.py` 定义 25 个效果键（`dmg / hits / block / vuln / weak / str / enemy_str / draw / energy / hp_loss / heal / exh / status / gen / magic / channel / poison / discard / focus / dex / energy_next / draw_next / evoke / mantra / scry / artifact / intangible`）和 15 个效果 flag（`exh_all / random_tgt / cond / scales / temp / orb_* / wrath / calm / exit_stance / discard_all / end_turn / shiv`），再给全卡一张 `CARD_EFFECTS` 表。本项目缺的三个语义在这张表里有对应物：

   | 卡 | Apotheosis 条目 | 本项目现状 |
   |---|---|---|
   | Blade Dance | `{"gen": M, "shiv": 1}` | 只有 `special 1, magic 3/4`，**缺 shiv flag** |
   | Catalyst | `{"scales": 1}` | 只有 `magic 1, special 1`，升级不区分（**注意：Apotheosis 也没显式写 ×2/×3，只是给了 scales flag**） |
   | Footwork | `{"dex": M}` | 已完整 |
   | Well-Laid Plans | 表中未见同名条目 | `magic 1/2, retain=0`，缺"保留 N 张" |

   → 结论：**Apotheosis 也不完美**（Catalyst 同样没写倍率），但它的 `shiv` / `scales` / `gen` / `draw_next` 这类语义 flag 是本项目可以直接补的低成本项，而且它的"从 JAR 自动生成 + 单一解析器"结构能保证升级态不再遗漏。

3. **live value 与 static value 分开。**
   `spec_data.py` 同时有 `cost_now` / `cost`、`dmg_live` / 静态 `effects`，还有 `cost_modified` / `cost_modified_turn` / `free_once` 等标志；本项目 `hand` 块已有 `cost this turn`，但卡牌事实里没有区分"静态文本值"与"当前修正值"。这正是我此前分析里"引擎计算的 per-action 后果"缺口（AlphaDefect 消融 −8.3pp）。

4. **可借鉴的保真纪律**：影子引擎逐步对比 + `divergence.json`、权重自检命令、以及 v1.5.1 那种"隐藏计数器不得进观测"的审计口径（对应本项目 `control 20`）。

**提醒**：Apotheosis 是铁甲、本项目是静默，卡牌效果表的取值来自它的多角色迁移（draft 16），静默专属牌（毒、弃牌、小刀、无实体）在 `CARD_EFFECTS` 里有部分覆盖（`poison` / `discard` / `shiv` / `intangible`），但仍需按本项目卡池核对，不能直接复制整表。

### 4.1 效果表的精确统计与数据流（2026-12-11 追加查证）

本地解析 `python_sts_train_encoding_spec_data.py` 得到：

- `CARD_EFFECTS` 共 **372 条**，覆盖全部卡与 option 卡。
- 使用频次（`featurizer.py` 的注释标注每个 key 的来源）：
  - 数值键：`dmg` 122、`block` 52、`draw` 41、`gen` 32、`energy` 16、`channel` 15、`weak` 12、`hits` 12、`vuln` 9、`hp_loss` 7、`str` 7、`status` 6、`discard` 6、`poison` 5、`exh` 4、`enemy_str` 4、`energy_next` 4、`draw_next` 4、`evoke` 4 ……
  - 标志键：`scales` **54（最高频标志）**、`cond` 32、`temp` 8、`random_tgt` 6、`calm`/`wrath` 各 6、`exh_all` 3、`shiv` 3、`discard_all` 3 ……
- **82 条是空表 `{}`**，包括 `Barricade`、`Berserk`、`Brutality`、`Combust`、`Corruption`、`Dark Embrace`、`Demon Form`、`Double Tap`、`Evolve`、`Feel No Pain`、`Fire Breathing`、`Juggernaut`、`Metallicize`、`Rupture`、`Apotheosis`、`Enlightenment`、`Forethought`、`Madness`、`Magnetism`、`Mayhem`、`After Image`、`Noxious Fumes`、`Well Laid Plans`、`Burst` 等——**大量能力牌 / 被动引擎牌**。

**效果表确实进模型输入**（`featurizer.py:925-1042`）：

1. `card_defs.py` 从 JAR 生成表解析每张卡的 base/upgraded 数值，校验 target 与 `card_meta` 一致，并把"升级后目标改变"（Blind / Trip）单独写入 `ctarget[row,1]`。
2. `CARD_EFFECTS` 的每个 key 被翻译成 `eff_src[row,k]`（取 D=base_damage / B=base_block / M=magic / 常量）与 `eff_const[row,k,2]`（base/upgraded 两套常量）。
3. `_content()` 按当前 `upgrades` 选择常量集合，产出 `d["effects"]`（25 维）与 `d["effect_flags"]`（15 维）——**这是模型真正看到的牌效**。
4. `magic` 键对每张卡都强制指向 live magic 列（`eff_src[1:, index("magic")] = SRC_M`），即使该卡的 `CARD_EFFECTS` 是空表——所以空表卡的原始 magic 仍可见。
5. `dmg_live` / `blk_live` 是修正后的显示伤害/格挡，**只在 HAND 与 LIMBO 位置给出**，其他位置为 MISSING，避免过期值。
6. **卡牌描述文字不进模型**：`spec_data.py:1470` 的 `POWER_AMOUNT` 是自然语言注释（如 `"Noxious Fumes": "Poison applied to all enemies per turn"`、`"After Image": "block gained per card played"`、`"Well-Laid Plans": "cards the player may retain at the end of each turn (Well-Laid Plans)"`），只供人读，不是特征。
7. 空表牌的语义靠两样东西补：**card ID embedding**（`E_card`，512 维，可学习）与 **POWER token 数值**。`POWER` token 有 `power_id`（`E_power`, 256）、`amount`（stacks/turns，-1 表示无数）、`amount2`（tooltip 第二个数）、`just_applied`、`power_type`（buff/debuff）——能力牌打出后的效果以数值状态出现在观测里。

**对应到本项目的具体卡**：

| 卡 | Apotheosis 条目 | 本项目 `CARD_FACTS` 现状 |
|---|---|---|
| Footwork | `{"dex": M}` | 完整 |
| Blade Dance | `{"gen": M, "shiv": 1}` | 缺小刀伤害 → 可补 `shiv` flag |
| Catalyst | `{"scales": 1}` | 缺倍率；**注意 Apotheosis 也没写 ×2/×3，只有 scales 标志** |
| Well Laid Plans | `{}`（空表） | `magic 1/2, retain=0`，**本项目比它多给了信息** |
| Burst | `{}`（空表） | 只有 special/magic，同问题 |
| Calculated Gamble | `{"draw":1, "scales":1, "discard_all":1}` | — |
| Reflex | `{"draw": M, "cond": 1}` | — |
| Tactician | `{"energy": M, "cond": 1}` | — |

**结论：两者都有。** 类型化数值效果（伤害/格挡/抽牌/能量/毒/小刀等）是显式给的；但 82 张空表牌的语义、全部协同与长期价值，仍必须由模型自己从 ID embedding + 运行时 power 数值中学。Apotheosis 也不是完整牌效表。

### 4.2 人类对局数据的使用（2026-12-11 追加查证）

**答案：用了，但只用在阶段 1 构造训练场景，没有用人类动作做监督。**

报告 §4.2.1「训练回合」原文：
> "we rely on game logs published by the developers of Slay the Spire, each containing a summary of a run played by a human player. We reconstruct combat scenarios from these games and use these reconstructions as training episodes. The reconstructions are only approximate (the run logs do not contain enough information to fully reconstruct every fight), but they suffice to provide 'reasonable' scenarios."

要点：

- **来源**：游戏开发者发布的日志，每份是一局人类玩家 run 的**摘要**（不是社区数据集，报告未给日志数量）。
- **用途**：只用日志里的牌组/遗物等信息**重建战斗场景**，给阶段 1 的单场战斗训练提供"合理"的初始局面；报告明确说排除了随机生成的牌组/遗物组合，也排除了自对弈场景（网络当时还打不了完整对局，自对弈产生的场景不够多样）。
- **重建是近似的**：日志信息不足以完全还原每场战斗。
- **没有行为克隆**：阶段 1 的动作由改进策略 Δ 采样（`a_t ~ Δ(·|s_t)`），不是模仿人类出牌；报告写"from this stage on, all improvements came from self-play"（阶段 2 起全部改进来自自对弈）。
- **报告没有附录讲人类数据的其他用法**；它是 DRAFT，正文到后记结束。
- 仓库里也没有人类数据文件：`data/` 下只有 `profile/`（游戏 jar 校验），无 run 日志。

**不要与 AlphaDefect（STS2，arXiv 2611.31076）混淆**：那篇明确说 "none of the evaluated networks was trained on human games"，并提到 Defect 训练早期用过一个比较牌组大小与人类胜局牌组的奖励项、后被移除，另有附录 A.1 讲用人类 run 做战斗起始态的变体。那是**另一个项目、另一个游戏**。Apotheosis 确实在阶段 1 用了人类日志重建场景。

**与本项目对照**：本项目的人类数据用得更重——`data/sts_human/A20runs.json`（1,557 局静默 A20 心脏胜局）用于 `human_bc.py` 的局外 BC、`human_fights.py` 的 13,211 场战前场景重建、`r_human_hp` HP 差分奖励（1.18 起）。Apotheosis 只做了本项目 `human_fights.py` 这一层，且来源是开发者日志而非 A20 胜局；它没做 BC、没做人类 HP 差分。

### 4.3 训练量（2026-12-11 追加查证）

报告**未披露** GPU 型号、总墙钟时间、阶段 1/2 的总步数、阶段 5 的对局数。作者 HN 原帖只说 "spent the last half-year or so, on and off"（约半年，断断续续）。

| 阶段 | 明确披露的训练量 | 搜索配置 |
|---|---|---|
| 1 战斗训练 | 每个训练窗口 **8192 场战斗 × 160 步** | K=4 世界，滚到下一回合开始；β=10，Adam 3e-4，GAE λ=0.8 |
| 2 在线整局 | 总步数未披露；胜率 64% 平台 → 82%，窗口 160→**320 步** | 战斗 K=4→**12**（两回合）；宏观 K=16→**32**（四场战斗或一场精英/Boss）；探索关闭，W⁰ 的 λ 0.85→0.95 |
| 3 离线战斗监督 | **100 万局**贪心 + **400 万战斗状态**标注（走廊/精英/Boss/第四幕 = 25/20/25/30%），配方循环多轮 → 85.2% | 每状态 K=**64/128/256**，两回合视野 |
| 4 离线宏观监督 | **2500 万局贪心 + 2500 万局单偏离贪心 = 5000 万局**；每局采四幕各 8 个宏观状态 | 宏观标注 K=**256** 世界、H=**3 层** |
| 5 最终战斗拟合 | 贪心对局，局数未披露 | — |

其他规模：
- 参数量：单网络约 14M（d_model=256、8 层），最终 π/V/W 共 **约 42M**。
- 评估：贪心胜率 **1000 万局**；搜索胜率 **2048 局**（每决策数百到数千次网络前向）。
- v1.5.1 修隐藏计数器后另用 **100,000 种子** 重测得 93.56%。

**量级对比（口径不同，只看数量级）**：本项目当前基线 51.1M **env steps**（非局），按本项目归档中位数 272 步/局折算约 **19 万局**；Apotheosis 仅阶段 3+4 明确写出的对局量就是 **5100 万局**，约 **270 倍**。但真正差距在搜索：阶段 3 的 400 万状态每个要对所有合法动作 × 64~256 世界 × 两回合展开，阶段 4 是宏观点 × 每动作 × 256 世界 × 3 层；本项目目前无搜索。两者模拟器实现、单步定义、评估协议都不同，倍数不能当精确比值。

---

## 5. 本地已保存资料

`audit/references/` 下（便于离线阅读与代码对照）：

| 文件 | 内容 |
|---|---|
| `apotheosis_releases.json` | GitHub releases API 全量（10 个版本 + 所有 asset 名/大小） |
| `apotheosis_tree.json` | 仓库完整文件树（1476 条，含每个文件大小） |
| `README.md` | Apotheosis README 全文（18.8 KB） |
| `NOTICE.md`、`LICENSE` | 许可文本 |
| `python_sts_train_encoding_card_defs.py` | 从 JAR 生成表解析卡牌定义的源码 |
| `python_sts_train_encoding_spec_data.py` | 卡牌特征规格 + `CARD_EFFECTS` 全表（113 KB） |
| `python_sts_train_encoding_featurizer.py` | 特征生成（108 KB） |
| `python_sts_train_rewards.py` | 奖励（86 KB） |
| `python_sts_train_combat_exit.py` | 战斗退出项（46 KB） |
| `python_sts_train_models.py` | 网络（16 KB） |

未能本地保存：两个报告 PDF/HTML 与 8e9f 原文（网络隧道 502），但上表链接可直接访问；报告正文要点已完整记录在本文件第 1.5 节与 `sts_rl_difficulty_analysis_2026-12-07.md` 第 3 节。

---

## 6. 可靠性提示

- Apotheosis 的 93.53% / 97.1% 为**作者自报**，报告标注 "DRAFT"，**无第三方复现**；但权重、mod、引擎均公开，且有实机逐步对比与权重自检，可自行验证。
- Amber Eye 的 90% 是 100 局样本，无代码发布；其中 tier list 是模型胜率估计，不是独立实验数据。
- 二者的数字都**不能外推到静默**：铁甲的 exhaust loop 有明确无限结构，静默是毒/小刀/弃牌的延迟收益结构。
