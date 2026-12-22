# 项目进度记录：静默猎手 A0 → A20 Transformer Agent

> **历史快照**：本文件保留旧的实验时间线和当时使用的数据口径。文中旧 `A20runs.json` / `fights_a20.jsonl` 数字不可外推为当前人类基线；当前状态看根目录 [`PROGRESS.md`](../PROGRESS.md)，当前人类统计看 [`human_data_830_stats_2026-12-19.md`](human_data_830_stats_2026-12-19.md)。

最后更新：2026-12-10

> **历史档案**：此文件保留原 `PROGRESS.md` 的完整实验记录（编号 1.1–1.28）。当前状态和建议以根目录 [`PROGRESS.md`](../PROGRESS.md) 为准；战斗计划见 [专项方案](combat_training_next_steps_2026-12-10.md)。

## 0. 目标与约束（用户口径）

- 在当前工作区训练一个打《杀戮尖塔 1》**静默猎手、进阶 20** 的 AI。
- 模型用 **set/pointer 式 Transformer**（可用变体），不用 GPT 式自回归。
- 训练环境为**无头无动画模拟器**；允许改模拟器源码。
- 允许树状差分数据（SL 存读档分叉）与有条件的小范围合理开挂，但必须能说清 L0（纯公开信息）/L2（确定化搜索）/L3（oracle 上界）的差别。
- **两周内出成果**，全程 AI 高强度参与，工期按 AI 辅助压缩，不按人工估算。
- 塔1 vs 塔2 的对比**不归本项目管**，已砍掉。
- 用户明确反感“AlphaDefect 式诡异抓牌/战斗”，关注可解释与保真。

## 1. 已完成

### 1.1 环境与构建

| 项 | 结果 |
|---|---|
| 仓库 | `D:/slaythespire-ai/sts-lightspeed-toolkit`（bpblakely fork，全角色 A0–A20） |
| Python | 3.12 venv 可用。需 `pybind11` 升到 **v2.13.6**（fork 锁的旧版不认 3.12 的 `_frame/_ts`）+ 装 `setuptools`（distutils shim） |
| 编译器 | 独立 VS 生成器找不到，改用 **Ninja + MSVC 14.51** 手动设 `INCLUDE/LIB/PATH` |
| 产物 | `build/core/sts_env.cp312-win_amd64.pyd`、`sts_replay.exe`、`sts_env_check.exe`、`sts_bench.exe`，都复制到 `build/core/Release/` |
| Python 导入 | `.venv/Lib/site-packages/sts_lightspeed_toolkit.pth` 写入 `bindings/` 与仓库根，**必须用正斜杠** |
| 包 | torch 2.9.1+cu126（阿里云镜像）、numpy、cmake、ninja |
| 自检 | `check 200 20 silent` OK；`control 20` 故意注入泄漏被抓到 |
| 吞吐 | 环境 1,495,259 步/秒（16 线程）；VecEnv n=256 约 398k 步/秒；GPU 策略推理 279k 决策/秒（batch 8192） |

### 1.2 反编译与静态对拍

- CFR 0.152 反编译 `desktop-1.0.jar`（V2.3.4）：`decompile/out/`（518 类：75 张静默卡 + powers + actions）、`decompile/full_out/`（遗物/能力/事件）、`decompile/core_out/`（核心结算类）。
- `decompile/compare_cards.py`：**75/75 张静默卡**费用、类型、稀有度、目标、基础伤害（含升级）零差异；75 张卡在 `BattleContext.cpp` 全部有实现分支。
- 机制抽查一致：致命毒药 5/7、刀刃之舞 3/4、爆发 1/2、计划妥当 1/2、夜魇 3、余像 1、千刀万剐 1/2、幽灵形态 2/3、计算赌博升级后取消消耗、华丽收场抽牌堆为空条件、催化剂 2/3 倍。

### 1.3 真机回放：抓到并修复 Neow bug

- 第一局静默 A20 第 3 步（Neow）DIFF：真机 HP 44，模拟器 35。
- 根因 `sim/src/game/GameContext.cpp:2345`：写成 `curHp = curHp / 10 * 7`（保留 70%，59→35）；真机是 `curHp -= curHp / 10 * 3`（59→44）。已改为后者并重编译。
- 修复后用新模拟器重新生成存档，回放结果：

| 对局 | 结果 |
|---|---|
| Defect A20，16 层 | exact，169 步，0 DIFF |
| Silent A20，13 层 | exact，105 步，0 DIFF |
| Silent A20，11 层 | exact，85 步，0 DIFF |
| Silent A20，10 层 | exact，81 步，0 DIFF |

- 覆盖 Neow、战斗、手牌选择、战斗/卡牌奖励、地图、事件、商店、篝火、Boss。
- **旧存档全部作废**（核心改了对不上），必须用修复后的模拟器重新生成。

### 1.4 静默 Transformer Agent

`examples/silent_a20/`：

- `agent.py`：复制 Defect 版，`trunk()` 换成 4 层 pre-norm Transformer（d=256，4 头，GELU FFN，约 4.32M 参数）。保留 `PlayHead`（手牌×目标）、`PotionHead`、`DeckAttention`。策略/价值从 CLS 出。
- `config.json`：`character: silent`、`ascension: 20`、`transformer: true`、`n_layers: 4`。
- `play.py`：评估脚本，无 `weights.pt` 时跑随机初始化模型。
- 性能修正：`dist_value` 共享主干只跑一遍；token 从 131 压到 75；AMP bf16；修掉打分头 float32/bf16 混用。
- 实测：模型单次前向 batch 1024 AMP 11.4k 决策/秒；端到端 n=1024 5.3k 步/秒；n=256 2.5k 步/秒。GPU 25W、2.5GHz，无降频。

### 1.5 事件/遗物/buff-debuff 审查

报告：`audit/sim_audit_2026-12-05.md`

- 清单完整：遗物 181/181、事件 51/51（内部 ID 与显示名不同，已逐个映射）、玩家能力 87 + 怪物能力 43。
- 抽样核对：11 个按最大生命扣血的事件（取整方式逐一对应 `ROUND/CEIL/FLOOR`）、18 个遗物、14 个能力，数值/伤害类型/触发条件全部一致。
- **曾误判“能力求值顺序存在系统性偏差”，已被用户实测证伪并更正**：`ApplyPowerAction.update()` 在 `powers.add` 后有 `Collections.sort(powers)`，按 `AbstractPower.priority` 升序（默认 5，钢笔尖/双倍 6，脆弱 10，无实体 75，虚弱 99）。加法项永远先于乘法项，模拟器写死的顺序恰好一致。真机实测：中和 3 伤、生存者 7 格挡、小刀 16 伤，三组都与模拟器一致。**不需要改状态容器。**
- 剩余边角：遗物列表不排序，独立效果无影响；`BattleContext.cpp:2555` 的 `// todo order of relics` 只在有交互的遗物组合上可能出问题。

### 1.6 回放速度与动作队列追踪

- 实测：105 步回放，`--delay 0.4` 约 68 s，`--delay 0` 101 s；启动约 17 s（资源加载），其余是动作时长。Fast Mode **已经开着**（`profiles/unlocked/preferences/STSGameplaySettings`）。
- “启动原版”不可行：CommunicationMod 是唯一指令通道，必须 ModTheSpire + BaseMod + CommunicationMod；现在也只加载这三个 jar，Workshop 的 6 个 item 只是被扫描。
- `replay.py` 的 `--delay` 默认已改为 0（看回放时显式传 `--delay 0.5`）。
- 新增 `oracle/recorder/src/stsrecorder/Trace.java`：挂 `GameActionManager` 的 `addToBottom/addToTop/addToTurnStart/addToNextCombat`，设 `STS_TRACE=<path>` 才写文件，输出 `seq / B|T|S|N / ActionClass / target / amount / power | base out type`。实测一局 81 步写 376 行、33 条伤害动作，回放仍 `exact 81 / 0 diff`。
- 结论：动画不影响顺序；真正会吞结算的是 `clearPostCombatActions` 和死亡中断，属于逻辑，必须建模。

### 1.7 树状差分训练器（PPO + 存读档分叉）

文件都在 `examples/silent_a20/`：

| 文件 | 内容 |
|---|---|
| `train.py` | 主循环：命令行、评估、日志、存盘、续训、防睡眠 |
| `tree.py` | 分叉计划：分组、组龄、节点 id |
| `rollout.py` | 采样（`collect`）与回报计算（`returns`） |
| `ppo.py` | PPO 更新（`update`）与自检（`selftest`） |

**分叉规则。** 2048 个 slot 按 `--tree-k 4` 分成 512 组。某组距上次分叉满 `--tree-every 16` 步，且随机选出的幸存者正处在“至少 2 个合法动作”的状态时，把幸存者整份拷贝进组内其余 3 个 slot。幸存者所在的线是普通的 on-policy 轨迹，其余成员是它 的分支；组内还有活着的成员时只从活的里面选幸存者，整条线都死了才由任意成员开新线。

**三个机制。**

1. **前缀缓存**：`VecEnv.fork` 直接拷贝共享前缀末端的状态（含 RNG），前缀只模拟一次。同一“节点”（同一血统、分叉后动作序列相同）的 slot 共用一次前向。
2. **兄弟差分**：分叉节点上，K 个分支给出同一状态的 K 个 λ-回报。动作优势 = 本分支回报 − 基线，基线 =（prior × 评论家价值 + 其它分支回报之和）/（prior + K − 1），默认 prior = 1；价值目标 = K 个回报的均值。优势沿 GAE 递推回传到幸存者的主干。
3. **剪断**：被下一次分叉覆盖的分支，样本保留，从它末状态的价值自举。

**原生改动（只动绑定层，不动模拟核心）。** `sim/bindings/sts_env.cpp` 新增 `VecEnv.fork(src, dst)`；`bindings/sts_rl/vec.py` 与 `sim/docs/env.md` 同步。旧存档不受影响：`runs/silent_fixed` 的对局重编译后重放仍是 `reproduces: yes`。

**检查。**

- `verify/fork_check.py`：拷贝逐字节一致、拷贝之间独立、坏调用被拒；**分叉出的完整对局仅凭 `(seed, actions)` 精确重放**；1536 个 slot 分叉耗时 13.3 ms。
- `train.py --selftest`：GAE 对拍定义 `A_t = Σ (γλ)^l δ_{t+l}`（直接求和，不走递归）、兄弟差分对拍定义、分叉计划的性质。
- 冷路径：`max_steps` 截断的自举、`--resume` 续训（日志里 iteration 步数连续）。

**自检抓到的 bug（都已修）。**

1. 对局自然结束时 `cont` 没置 0，GAE 跨局泄漏。
2. 优势写成了 `δ + 2f`：`G − V` 里已经含了一个 `γλ·A_next`。实现和参考实现当时用的是同一个错公式，所以没抓到；改成不依赖递归的直接求和后才暴露。
3. `ro.coh` / `ro.cut` 在迭代之间不清零，残留标记累积。是从日志发现的：分叉样本占比按理应稳定在约 6.5%，却在涨到 22%。
4. `RunningNorm` 在采样途中每个 tick 更新，旧 logp 与更新阶段的 logp 用了不同的归一化统计量，`|Δlogp|` 均值 0.0017 / p99 0.015 / 最大 0.041。改为一个 iteration 更新完之后才更新统计量：降到 0.00017 / 0.0046 / 0.013。剩下的是 bf16 舍入底（同精度换批次 0.0002），不需要给输出头单独开 fp32。

**实测（2048 envs × 64 步，minibatch 8192）。**

| 项 | micro 1024（采用） | micro 2048 |
|---|---|---|
| 吞吐 | 约 1,030 步/秒 | 约 1,120 步/秒 |
| 采样 / 更新 | 12.5 s / 115 s | 13.3 s / 103 s |
| 显存峰值 | 3.22 GB | 6.34 GB（实际占用 7.4 / 8 GB） |

- 更新占约 90% 的时间，是算力瓶颈；更新阶段 GPU 83–88 °C、频率在 1.9–2.55 GHz 波动，已到热降频边缘。
- 前缀共享省下约 3–4% 的前向；分叉样本占全部样本的 6.2%（即 1/16）。
- 50M 约 13.5 小时，100M 约 27 小时。原计划写的“3–6 小时”只够采样，不含更新。
- 上游 `README.md:71` 写明训练脚本不包含，全仓库没有任何 `train*.py`，只有一份训练好的 Defect 权重。超参照 `defect_a20/config.json` 逐项抄，除了 `n_envs`（上游 4096，这里 2048）。`start_share / start_max / thin_share` 已补进 `config.json`。`free_rewards / free_plays / turn_time` 三个键只出现在 Defect 配置里，没有任何代码读取，含义未知，未实现。

### 1.8 训练速度：空 token、CPU 发射与显存

**树状分叉不提速，这是结构性的。** 每个 slot 每个 tick 仍走一步，样本数和每个样本的计算量都不因分叉减少；前缀缓存能省的只是“把共享前缀重算一遍”，而分支是状态拷贝，前缀本来就只打一遍，相对普通 PPO 没有东西可省（实测同状态共用前向省 3.5% 的采样前向，采样只占总时间 10–16%）；90% 的时间在 PPO 更新，更新阶段每个样本独立计算。LLM 的前缀缓存靠因果注意力下的 KV 复用，set/pointer Transformer 没有这个东西。树针对的是样本效率，有没有加快涌现要靠 `--tree-k 1` 对照。

**空闲有两种。**

| | 大小 | 来源 | 处理 |
|---|---|---|---|
| 看不见的：空 token | 真实状态平均只有约 15 个有效 token（第一幕）/ 30–50（后期），模型固定算 75 个 | 遗物 32 槽、选项 16 槽、手牌 10 槽等大部分是空的；能力是数值列，不占 token | 已处理：`--compact` |
| 看得见的：CPU 发射 | 完整路径下更新阶段 GPU 约 22% 的时间没有 kernel 在跑；一个 1024 样本的 micro-batch，CPU 发射算子约 155 ms | Python/调度器逐算子发射 + 模型里 5 处 `nonzero` 同步点 + WDDM 下每次 CUDA 调用更贵 | 未处理：静态形状 + CUDA Graphs / torch.compile 可再快 1.3–1.8 倍，见下 |

**`--compact`（精确优化，已采用）。** `TokenTransformer.forward(keep=...)` 把每组 token 截到该批最长，空位本来就被注意力屏蔽、输出也从不读取，所以结果不变。验证：`verify/compact_check.py`（18,514 个存档真实状态，fp32 最大差 1e-6；故意切错时差异是它的 3000 倍）。更新时把相似状态排进同一个 minibatch（`batch_key`），重状态自然聚在一起。

| 完整训练流程（2048 envs × 64 步，独占 GPU） | 步/秒 | 更新耗时 | 显存峰值 |
|---|---|---|---|
| 完整 token 路径（第一次尝试） | 1,030–1,110 | 105–115 s | 3.22 GB |
| **紧凑路径，micro 2048** | **2,050** | **53 s** | **3.87 GB** |

- 第一个 iteration 的 PPO 统计量与完整路径逐位一致（熵 1.33、KL 0.0080、clip 13.0%），样本完全相同。
- 隔离微基准（前向+反向，每 1024 样本）：完整路径 micro 1024 约 285 ms；紧凑+相似批次 micro 1024 约 143 ms（2.0 倍）、micro 2048 约 113 ms（2.5 倍）。采样阶段（只前向）快 1.4–2.0 倍。

**显存预案（后期 20+ 遗物时）。**

- 增长的只有遗物 token（最多 32 个）。后期一个状态约 50 token，带手牌选择界面约 66；显存约等于 40–52 KB × 样本数 × token 数。
- **按 token 预算切 micro-batch**：`--token-budget`（默认 98,304 样本×token）。状态轻时 2,048 个一批，重时自动减少（66 token 时 1,489 个一批），显存基本恒定在 4 GB 左右。优化器步长按 minibatch 算，数学不变。
- **进程显存上限**：`--mem-cap`（默认 0.75）通过 `torch.cuda.set_per_process_memory_fraction` 生效，超限时 PyTorch 真的抛 OOM，现有保护把 micro 减半重试。这一条很关键：**这块卡的驱动默认在显存不足时借用系统内存**（micro 4096 的测试里峰值报到 12.48 GB，8 GB 卡没报错，速度掉到 1/7），没有上限就会悄悄变慢而不是报错。已实测：完整路径 micro 2048 撞上限 → 自动降到 1024 跑完。
- 重启退出独显直连后，显示不占 dGPU，预算更宽裕。

**下一步的大头是 CPU 发射开销（已处理，见下）。** 紧凑路径之后，GPU 在更新阶段只有约 70–81% 的时间有 kernel 在跑，其余在等 CPU 发射；一个 micro-batch 的 CPU 发射时间约 155 ms，与 GPU 计算时间同量级。

**静态形状 + CUDA Graphs（已采用，`--compact` 时默认开启）。** 两步，实测把两个假设都筛了一遍：

| 步骤 | 每 1024 样本（49 token 布局，独占 GPU） | 相对 |
|---|---|---|
| 紧凑路径，逐算子发射 | 208 ms | 1.00× |
| 静态形状（去掉 5 处 `nonzero` 同步），仍逐算子 | 203 ms | 1.03× |
| **静态形状 + CUDA Graph** | **167 ms** | **1.24×** |

**同步点本身几乎不花钱**（3%）——原先“同步让 GPU 空转”的判断是错的，瓶颈就是逐算子发射，只有图能消掉。完整流程：**2,050 → 2,511 步/秒**，更新 53 → 42.4 s，显存峰值 3.87 → 2.88 GB（micro 1024）。100M 约 11.1 小时。

实现上踩过的坑（都在代码注释里）：

- 模型里新增一套并行的静态实现（`ObsEncoder/TokenTransformer/PlayHead/PotionHead/DeckAttention.forward_static`、`EmbedAgent.dist_value_static`、`StaticPolicy`），逐位对拍 `verify/static_check.py`：fp32 最大差 6–7e-7，bf16 约 9e-3（和紧凑路径同量级噪声），少一个槽位时差异是它的 49 万倍。
- **不能用 CPU 列表做索引**：`q[:, self.global_num]` 每次调用都会同步拷贝一次，捕获期间直接报错。改成非持久缓冲区（`register_buffer(..., persistent=False)`，不进 state_dict）再 `index_select`。
- `make_graphed_callables(..., allow_unused_input=True)`：无选项的布局根本不跑 `DeckAttention`，它的参数在图里未被使用，否则捕获失败（未用参数得零梯度，和 `.grad is None` 被 Adam 跳过基本等价）。
- `RunningNorm.update` 改成完全原地（`copy_`/`fill_`）：捕获的图持有缓冲区的地址，重新绑定的张量会让图读到旧值。
- 图管理器 `graphs.py`：每种（批大小, token 布局）一张图，共用一个显存池；懒捕获，上限 12 张，超出后用“能装下的最小布局”兜底（多出的槽位是空的，输出不变）。布局先经 `quantize` 量化，避免形状组合爆炸。
- 未用图时的路径保持原样（`--no-graphs`），`play.py` 的完整路径不受影响（实测 20 局正常）。

**现在的瓶颈**：更新阶段约 108 µs/样本（31 token），已与纯 GPU 时间吻合。再往上只有两条路——更大的批（显存不够，2048 实测会溢出到系统内存变慢）或 kernel 融合（torch.compile + Triton，Windows 上是第三方轮子，见下文的取舍）。

**存盘与停止。** 权重每 1M 步存盘（约 70 MB），每 10M 步留一份里程碑；后台进程收不到 Ctrl+C（实测），停止靠 `--out` 目录里的 `STOP` 文件，它在当前 iteration 结束后存盘退出。

### 1.9 Linux 构建与跨平台确定性（魔搭 8 核 32G CPU 实例）

目的：确认模拟器和训练代码不依赖 Windows，为以后租 Linux GPU 做准备。打包了 `pack/sts_linux_check.tar.gz`（762 KB：裁剪的 `sim/`、`bindings/sts_rl`、`examples/silent_a20`、`verify/fork_check.py`、4 个 Windows 上录的存档、`linux_check.sh`），先在 Windows 上用同一棵裁剪树从零编译，确认包不缺文件。

2026-12-06 在魔搭免费 CPU Notebook（GCC 11.4.0 / Python 3.11.11 / pybind11 2.13.6 / 8 核 32 GB）上：

- 构建通过（Ninja Release，`-flto` 的 serial LTRANS 只是警告）；`sts_env_check check 20 20 silent` 的确定性/槽位复用/克隆/线程一致性全部 OK。
- `python -m sts_rl.check_env`：标量=批量、克隆、四角色混合批 OK；`n=256` 时 threads=8 是 527k steps/s，threads=16 反而 454k（8 核上超订阅变慢，和 Windows 同规律）。
- **4 个 Windows 上录的存档在 Linux 上重放逐字段一致（`reproduces: yes`）**：同一 seed + actions 在两平台给出同一结局，跨平台确定性成立。
- `verify/fork_check.py` 全过；fork 1536 个 slot 8.1 ms。
- 唯一要改的是 `sim/CMakeLists.txt`：`sts_core` 开 `POSITION_INDEPENDENT_CODE`。Linux 下它被链进 `sts_env.so`，没有 PIC 会报 `relocation R_X86_64_TPOFF32 ... recompile with -fPIC`；MSVC 忽略该属性，Windows 重编是 `ninja: no work to do`，二进制逐位不变，存档仍 `reproduces: yes`。
- 局限：实例是 CPU，`--compact` 的 CUDA Graphs 路径没跑；以后租 NVIDIA GPU 时在 Linux 上再确认一次图捕获（API 相同，预期无差异）。`linux_check.sh --with-torch` 可在 CPU 上跑 agent 自检与 8K 步冒烟（本次未跑）。

### 1.10 奖励调度（实验准备，默认行为未改）

**先纠正一个前提**：`config.json` 里没有 `r_hp` 键，血量奖励权重是 0；`r_step` 也是 0。所以“模型爱敲防御是因为血量奖励贯穿全程”在这套 trainer 上不成立——2M 步时的防御倾向更可能是价值函数只学会了“活着”，加上没有任何时间成本。想减少拖沓，直接杠杆是步数/回合数成本，不是减血奖励。

新增的配置项（默认关闭，baseline 不变）：

| 配置 | 含义 |
|---|---|
| `r_hp_by_act` / `r_floor_by_act` | 按幕的四段权重（act 1..4），设置后覆盖标量 `r_hp` / `r_floor` |
| `r_turn` | 每个“结束回合”动作支付；`r_turn = 20 * r_step` 即“1 回合 = 20 步” |
| `--config <path>` | 用变体配置跑 A/B，不动 `config.json` |

`verify/reward_check.py` 覆盖：默认权重不变、按幕权重、回合成本只落在 end-turn 动作上、标量权重回退、win/loss 不受影响。

变体 `config_shaped.json`：`r_floor_by_act=[0.10,0.15,0.20,0.25]`（后期每层更值钱）、`r_hp_by_act=[0.30,0.15,0.05,0]`（前期血、后期归零）、`r_step=-0.0005`、`r_turn=-0.01`。冒烟通过（2 个 iteration + 40 局贪心评估，floor 6.2）。

遗物奖励版 `config_relic.json`：在 shaped 基础上去掉 `r_elite`/`r_boss`，`r_combat=0.05` 对所有战斗给基础分，新增 `r_relic=0.15`（非 boss 遗物）和 `r_boss_relic=0.45`（boss 遗物）；详见 1.14。

注意两点：

- 血奖励会**增强**防御倾向，和“少防御”的目标相反；如果对照的目标是防拖沓，先把 `r_hp_by_act` 设成 `[0,0,0,0]`，只开 step/turn。
- 按幕层数权重把全程层数奖励从 5.5 提到 8.7，终端 `r_win=1.0` 相对更小；如果发现模型“只爬层不收尾”，同步提高 `r_win`。

### 1.11 AMD Radeon Cloud / W7900D 迁移评估（调研，2026-12-06）

**本机实际是 RTX 4060 Laptop 8 GB**（`nvidia-smi`；此前口头说的 4070 不对），当时功耗上限 80 W（最大 140 W），显示还接在独显上。用准备给 AMD 的同款命令（2048 envs × 64 步、4 iterations、`--compact --micro 1024`）重跑：**办公模式 + 独显直连下 update 128 s/iteration、约 1,024 步/秒**；**游戏模式 + 独显直连的文档记录是 42.4 s / 2,511 步/秒**。2026-12-06 13:07 切狂暴模式（140 W）+ 关闭独显直连后重测为 **2,605–2,640 步/秒**（update 41 s），见 1.12。

**硬件对比**：W7900D 96 CU、48 GB、864 GB/s、FP32 53、FP16/BF16 矩阵 106 TFLOPS；4060 Laptop 的 FP16/BF16 dense 约 55 TFLOPS（2×FP32 推算）。W7900D 峰值约 1.9×，不是数量级差距。

**迁移结论：算子无需重写。** 模型是纯 ATen（Linear/Embedding/LayerNorm/TransformerEncoder+SDPA、index_select/index_add、gather/log_softmax），没有自定义 CUDA kernel、Triton、flash-attn；模拟器是纯 CPU，Linux 已构建验证。ROCm 6.0–7.2 官方支持 gfx1100，PyTorch 2.9.1 wheel 带 gfx1100 kernel，RDNA3 bf16 完整支持，SDPA 走 AOTriton flash（head_dim ≤ 256），`torch.cuda.CUDAGraph`/`make_graphed_callables` 可用，`set_per_process_memory_fraction` 在 ROCm 有实现（只限 PyTorch allocator）。

**真正的风险在图捕获**：ROCm 官方 graph-safe 表里 rocBLAS ✓、hipBLASLt ⚠️ 部分、MIOpen/CK ✗；我们的模型没有 conv，不碰 MIOpen，但 SDPA/AOTriton 未在表内，需实测。多张图共享 pool 时建议 `TORCH_CUBLAS_WORKSPACE_CACHE=0`，并设 `MIOPEN_FIND_MODE=FAST`。社区报告 ROCm 10.2 在 RDNA3 上有 graph replay 回归（10.1 正常），所以优先用 Base 镜像（ROCm 7.2.1 / Python 3.12 / PyTorch 2.9.1，和本机 torch 同版本）。

**平台事实**（AMD Radeon Cloud 中国站）：基础实例 1 GPU × 16 核 × 55 GB，1 credit/GPU·小时；新用户 100 积分，每天最多换 20，30 天有效；**每账号同时只能开 1 个实例**；root SSH；Base 镜像 ROCm 7.2.1 / Python 3.12 / PyTorch 2.9.1。云上**不要 `pip install torch`**（会装成 CUDA 版覆盖 ROCm 版）。

**判断**：这套训练是 launch/overhead-bound（更新约 108 µs/样本，有效算力只有峰值千分之几），换 GPU 不会自动提速；48 GB 的唯一价值是把 micro 提到 2048/4096，摊薄启动开销。主力 100M 开跑前最多花 1–2 个 credit 验证：`linux_check.sh --train-bench` + `--no-graphs`/micro 变体，只有稳定 ≥ 本机重测值 ×1.3 才考虑迁移。

### 1.12 单一仓库与 A0 → A20 课程训练（2026-12-06）

**仓库合并。** 根目录现在是单一 git 仓库（`main`）。toolkit 与 sim 原来的嵌套 `.git`、bundle 和 submodule 指针一起移到 `.git-backup/`（已 gitignore，恢复方法见该目录 README）；根仓库直接跟踪 sim 源码、bindings、agent、verify、oracle 与文档。合并后 `sim/` 没有嵌套 git，`core_version()` 改读 `sim/CORE_VERSION`（当前 `f456349+dirty`，旧存档的版本串不变）；改 sim 核心时必须同步更新这一行。

**A0/A20 可分离。** `StsVecEnv` 的 ascension 是构造参数（0–20）；两档的 obs（1761 维）与动作 mask（146）形状完全一致，ascension 只是 obs 里的一个数值，所以 A0 权重能直接载入 A20，模型不用改。`train.py` 新增：

| 参数 | 作用 |
|---|---|
| `--ascension 0/20` | 覆盖 config.json；训练环境使用它 |
| `--eval-ascensions 0,20` | 每个评估点分别跑这些进阶；评估行带 `asc` |
| `--init <weights.pt>` | 从另一份权重热启动（新优化器、step 从 0），用于 A0 → A20 换 out |
| `--resume` | 不带 `--ascension` 时沿用 `train_state.pt` 里的 ascension，防止续训误切档 |

`weights.pt` / `train_state.pt` 记录 ascension；`play.py` 支持 `--weights`，并优先用权重里的 ascension，`--ascension` 可覆盖。

**验证（2026-12-06）。**

- `train.py --selftest` 全过；A0 smoke（256 envs，`--eval-ascensions 0,20`）训练行 `asc=0`、评估行同时有 0/20。
- A0 实跑：`runs/silent_a0` 到 262,144 步后正常 STOP 存盘，`weights.pt` / `train_state.pt` 的 `ascension=0`。
- 衔接 A（推荐，新 out）：`--init runs/silent_a0/weights.pt --ascension 20` 跑 1,024 步正常存盘，`weights.pt` 的 `ascension=20`。
- 衔接 B（原地续训）：A0 run 复制一份后 `--resume --ascension 20`，从 262,144 步继续、启动行 A20、日志行 `asc=20`。
- 保护：`--resume` 不带 `--ascension` 时启动行仍是 A0、日志 `asc=0`。

**重启后性能（2026-12-06 13:07）。** 切到狂暴模式（功耗上限 140 W）并关闭独显直连后，同款 4-iteration A20 基准（`runs/bench_turbo`）it2–4 为 **2,605 / 2,609 / 2,640 步/秒**，update 40.9–41.2 s，micro 512，峰值 2.88 GB。与此前的记录对比：**游戏模式 + 独显直连 2,511 / 42.4 s**（文档），**办公模式 + 独显直连 873–891 / 128–130 s**。狂暴相对游戏只快约 4–5%；训练时实测 GPU 功耗 59–76 W（温度 78–87 °C），未接近 140 W 上限（也基本没超过游戏模式的 80 W），瓶颈是 CPU 发射/overhead，不是 GPU 功耗。**判断：不必为速度开狂暴模式，游戏模式足够；在意温度/噪音就切回游戏模式，速度基本不变。关闭独显直连、关后台、重启对显存的收益更直接。**

**OOM 与修复（2026-12-06）。** 两次 OOM 都在 `collect` 的 rollout 前向：

- 2,883,584 步：`--mem-cap 0.75` 允许 6.00 GB，已分配 4.92 GB（图私有池 3.54 GB），剩 542 MB，请求 180 MB 失败。
- 6,422,528 步：`--mem-cap 0.8` 允许 6.40 GB，已分配 5.09 GB（图池 3.56 GB），另 1.19 GB 碎片，设备 **0 字节空闲**，请求 168 MB 失败。

两次都在退出前存盘。`--no-graphs` 稳定但只有 833–1,119 步/秒；每轮 `empty_cache` 不 OOM 但 rollout 从 9 s 拖到 17–25 s、掉到 1,474 步/秒，放弃。**最终方案：新进程用 `--micro 256 --mem-cap 0.8`**——CUDA 图按 256 捕获，图池从 3.5 GB 缩到很小，显存只用 3.6–4.4 GB；实测 1,418–1,905 步/秒，rollout 8.9/15.7 s，30M 约 3.5–4 小时。关键：micro 必须在启动时设小，OOM 自动减半不会缩小已捕获的大图。

**本机 A0 训练已完成（2026-12-06 18:13）。** `runs/silent_a0` 跑到 **30,015,488 步**后正常退出；`--micro 256 --mem-cap 0.8` 后期 1,400–2,100 步/秒、update 52–70 s、峰值 1.77 GB。最终评估（200 局/档，贪心）：A0 floor **23.3 ± 8.0**（最高 50）、胜率 **0%**；A20 floor **11.3 ± 5.0**（最高 31）、胜率 **0%**。训练中每 2M 步双评估；28.44M 时 A0 采样/贪心 20.56/21.88、A20 10.02/10.92，胜率 0。

### 1.13 AMD Radeon Cloud 实测与 A0 训练（2026-12-06）

**实例。** Radeon Cloud 中国站，账号 `awei808`；实例 `rgapi-one-click-52003-7b053882`，1 GPU（Radeon PRO W7900D，**实际识别 48 GB**，平台标 55 GB）× 16 核，Base 镜像 **ROCm 7.2.4 / Python 3.12.3 / PyTorch 2.10.0+rocm7.2.4**；1 积分/小时，8 小时自动销毁（22:45），当前剩余 10 积分；`/workspace` 持久化，实例销毁后保留。

**接入方式。** Edge + ZCode Browser Bridge 可以操作控制台；JupyterLab 地址 `https://jupyter.anruicloud.com/instances/rgapi-one-click-52003-7b053882/lab`。Jupyter 没有 token/cookie 可导出，但页面同源 API 可用：`api/contents` 上传/读取文件（base64 PUT），`api/terminals` + WebSocket `terminals/websocket/1` 执行 shell（root）。762 KB 的 `pack/sts_linux_check.tar.gz` 直接上传到 `/workspace` 并解压；当前 `train.py`、`play.py`、`archive.py`、`CORE_VERSION` 也通过 contents API 覆盖进裁剪树。

**构建与保真度。** 脚本的 `pip install --user numpy` 在 venv 里失败，改为 `python3 -m pip install numpy cmake ninja` 后 `linux_check.sh --train-bench` 全过：4 个 Windows 存档全部 `reproduces: yes`，fork/reward 检查 OK，torch 识别 ROCm GPU。ROCm 上 CUDA Graphs（hipGraph）能捕获（5–8 张），但长跑后在评估里触发 HIP `unspecified launch failure`，最终改用 `--no-graphs`。

**基准（A20，2048 envs × 64 步，4 iterations，micro 1024）。** 3,350 / 4,195 / 4,147 / 4,168 步/秒，update 24.2–29.0 s，峰值 3.85 GB。对照本机狂暴模式 2,605–2,640 步/秒、micro 512，AMD 约 **1.6×**；48 GB 显存完全不再有 8 GB OOM 问题。

**AMD A0 训练。** 从 0 起步，60M 步、`--max-hours 7`、A0 训练、每 2M 步同时评估 A0/A20，输出在 `/workspace/runs/silent_a0`。前两轮 `--compact --micro 1024`（带图）3,831 / 4,033 步/秒；**跑到 2,097,152 步第一次评估时 hipGraph 在 `evaluate` 里报 HIP `unspecified launch failure`，进程 abort**（有效 `train_state` 只到 1,048,576，损坏的 `weights.pt` 51 KB）。旧 run 归档为 `silent_a0_graphs_crash_2M`。

**最终 AMD 配置：`--no-graphs --micro 4096 --token-budget 393216`。** 4-iteration 基准 4,078 / 4,135 / 4,182 / 4,315 步/秒，峰值 8.37 GB，262k/524k 两次 A0/A20 评估全部通过；micro 4096 在 48 GB 上可行，速度和图路径相当（瓶颈仍是 CPU 发射）。从 1,048,576 步续训到 4.19M 时 3,843–4,105 步/秒、峰值 9.37 GB。3,145,728 步评估：A0 采样/贪心 9.82 / 11.13 层，A20 6.69 / 6.93 层，胜率 0。按 4,000 步/秒，60M 约 3.9 小时。

**监控与下载（CronCreate，每 60 分钟）。** 实例上 `python3 -m http.server 8765 --directory /workspace/export` + `rc-tunnel expose --port 8765` 暴露 `weights.pt` / `train_state.pt`（symlink 到 run）；本机 `tools/amd_fetch.py` 下载到 `runs/amd_checkpoints/<step>/`，用 torch 校验 step/ascension/参数数并写 `runs/amd_monitor.log`。已成功下载 2,097,152 和 3,145,728 两个 checkpoint（tunnel 约 1–2.5 MB/s）。`log.jsonl` 由定时任务通过 Jupyter contents API 读取。Cron `automation-1a6d6ffc-d734-464f-a642-9246724d4a5f`，每 60 分钟、最多 15 次（2026-12-06 从每 20 分钟调整）；训练完成后已停止并删除。

### 1.14 遗物奖励配置（2026-12-06）

新增 `examples/silent_a20/config_relic.json`，基于 `config_shaped.json`，保留 HP/回合/按幕 floor：

- 删除 config 里的 `r_elite` / `r_boss`；`r_combat=0.05` 现在对**所有**战斗（普通/精英/Boss/事件战）都给基础分。代码里 `r_elite`/`r_boss` 仍保留为可选额外项，默认 0；旧 config 会变成基础分+额外项（精英 0.25、Boss 0.55），新 config 不设它们。
- 新增 `r_relic=0.15`（非 boss 遗物）和 `r_boss_relic=0.45`（boss 遗物）。按观察遗物块里**新出现**的遗物 id 计，任何来源（战斗/精英/Boss/事件/宝箱）都算；boss 档位取 `native.RELIC_FACTS[:, 3]`；遗物被替换成新 id 时算新遗物，移除不扣分。
- 结果：精英一场 = 战斗 0.05 + 非 boss 遗物 0.15 = 0.20（与旧 `r_elite` 相同），Boss = 0.05 + boss 遗物 0.45 = 0.50（与旧 `r_boss` 相同），但收益改成跟实际掉落挂钩，不再无条件给。
- 实现：`RewardConfig.relic/boss_relic`、`relic_ids()`；`StsVecEnv` 只在启用遗物奖励时复制遗物 id 列，`gym_env` 用完整 obs 自动提取。
- 校验：`verify/reward_check.py` 增加全战斗基础分、遗物新增/替换/移除、full-obs 路径；`runs/smoke_relic` 24,576 步 smoke 通过；`verify/fork_check.py` 通过。

用法（A0 课程）：

```bash
python examples/silent_a20/train.py \
  --config examples/silent_a20/config_relic.json \
  --ascension 0 --eval-ascensions 0,20 --out runs/silent_a0_relic \
  --compact --micro 256 --mem-cap 0.8
```

若从已有权重微调，加 `--init <weights.pt> --lr 0.0001`；该文件默认 `ascension=20`，A0 必须 `--ascension 0`。

### 1.15 AMD 60M 完成与数据回收（2026-12-06）

- 训练在 **60,030,976 步**结束；最终 200 局贪心评估：**A0 0 胜，floor 26.5 ± 9.3（max 50）**；**A20 0 胜，floor 11.9 ± 5.4（max 33）**。最后一次周期评估（59.1M）是 A0 23.88/24.98、A20 10.59/11.05。
- 归档 `episodes.jsonl` **144,634 局**：`stats.json` 记录 **7 条 win**（2 个不同种子，树分叉重复）、**1 个 act4 心脏失败**（floor 55）；最高 floor **55**。两个胜局种子都是真实初始卡组（`start_cards`/`start_thin` 为空），完整动作分别为 838/693 步，`python -m sts_rl.replay` 均 `reproduces: yes`；心脏失败 run 757 步也 reproduces。
- 固定 200 局 eval 的 0 胜与归档的极低胜率一致：2 个唯一胜局 / 144,634 局 ≈ **0.0014%**（7 条记录 ≈ 0.0048%）。**不是“从未赢过”，而是尾部极稀有**；eval max 50 只是 200 局样本没抽到 max 55 的心脏局。
- 数据已回收到 `runs/amd_final/`：`weights.pt` / `train_state.pt`（60,030,976，sha 见 `checkpoint_meta.json`）、`log.jsonl`、`train.log`、`stats.json`、`train_config.json`、`meta.json`、`episodes.jsonl`（910 MB）与 `.gz`（88 MB）、590 个 kept run、`wins/` + `wins.jsonl`（2 个胜利）、`act4.jsonl`（心脏失败）、`top50.jsonl`（10 个 unique floor 50+）。`w0060M.pt` 与最终 weights sha 相同；`meta.json` 的 step 是归档启动时的旧值，最终以 `weights.pt` / `checkpoint_meta.json` 为准。
- 这些胜利/心脏 run 是后续自模仿、行为克隆和后期课程的直接材料。监控任务在训练完成后停止（`CronPauseSelf` 不可用，已删除 automation）。

### 1.16 人类数据、局外 BC 与 A20 人类 HP 差分（2026-12-06）

- `data/sts_human/A20runs.json` 有 7,155 局四角色 A20 胜局；Silent 1,591 局，清洗出 1,557 局（floor 57、path 53、HP 56 层）用于训练；`sample_silent_a20_win_100.json` 是其 100 局子集。
- 局外 BC（`examples/silent_a20/human_bc.py`）：按 run 80/10/10 切分。卡牌选择 32,092 / 4,060 / 4,097，test top1 **66.7%**、top3 **97.5%**（always-skip 37.3%）；路线 65,985 / 8,268 / 8,268，top1 **50.5%**、top3 **84.8%**（无候选节点，只学房间类型偏好；多数类 23.0%）；营火 11,463 / 1,436，top1 **72.6%**（3 类；多数类 SMITH 68.0%）。模型与指标在 `runs/human_bc/`。
- 人类 HP 表：1,557 局按层平均 `hp/max_hp`（56 层）；`config_human.json` 新增 `r_human_hp=0.2` 和 `r_human_hp_by_floor`。只在楼层上升时给 `agent_hp/max_hp - human_ref`，是**软差分**，不是战斗动作克隆。
- A20 微调：从 `runs/amd_final/weights.pt`（60M）`--init`，`--ascension 20 --no-start-share --lr 1e-4 --steps 5M --eval-every 1M --micro 256 --mem-cap 0.8`；运行目录 `runs/silent_a20_human`。首个 iteration 2,219 步/秒、update 49.2 s、floor 6.17（A20 真实开局）。
- **1M 评估（200 局/档，固定种子）**：A20 sampled **12.54 ± 5.46**（max 33）、greedy **13.19 ± 5.89**（max 31）；A0 sampled 25.53、greedy 26.75；对比 60M 基线 A20 sampled 10.59 / greedy 11.06，提升约 **1.6–2.1 层**，仍 0 胜。
- **本机按用户要求停在 1,572,864 步**（放 `STOP` 后跑完当前 iteration，存盘退出；2026-12-06 21:38）。最终 greedy 200 局：A0 floor 27.3 ± 8.5（max 50）、A20 **13.6 ± 6.2**（max 33），0 胜；A20 每局 5.7 张牌、skip 14%、3.3 遗物、deck 19.7；死因集中在 Lagavulin 35、Three Sentries 30、Slime Boss 25、Hexaghost 23、Gremlin Nob 19。
- **1M 数据分析**：路线不是主因——第 6 层精英选择率 agent 40% vs 人类 41%，第 7 层 30% vs 34%；真正的差距是战斗掉血：第 5 层 agent HP 0.55 vs 人类 0.74，第 6 层 0.24 vs 0.70，进第 16 层 Boss 时只有 0.09 vs 0.35。人类数据没有战斗动作，HP 差分只能给软信号；下一步应优先提升战斗效率（更多 A20 PPO/自模仿），而不是继续加路线权重。
- **AMD 迁移包**：`runs/silent_a20_human/amd_transfer_1572864.tar.gz`（59 MB；含 1,572,864 步的 `weights.pt`/`train_state.pt`、`config_human.json`、`train.py`、更新后的 `rewards.py`/`vec.py`）。`weights.pt` sha256 `b8aeaee7…`，`train_state.pt` sha256 `95b3bc7c…`。AMD 上用 `--resume` 续训，ROCm 沿用 `--no-graphs --micro 4096 --token-budget 393216`，`--max-hours 1.75` 在 2 小时额度内自动存盘退出。
- **AMD 无空闲 GPU，本机 2026-12-07 12:41 从 1,572,864 步续训**：`--resume --steps 5M`，2,000–2,500 步/秒、update 44–57 s；`--resume` 的评估点在 2,621,440 / 3,670,016 / 4,587,520，最终训练到 **5,111,808 步**（不是整 2M/3M；越过 5M 后又跑完当前 iteration）。
- **2,621,440 步评估（200 局/档）**：A20 sampled **12.61 ± 5.56**（max 33）、greedy **14.26 ± 6.07**（max 33）；A0 sampled **26.76**（max 51，**1/200 胜，win 0.5%**）、greedy **27.48**（max 50）。A20 sampled 与 1M 持平、greedy +1.07；A0 首次出现 eval 胜局，但 A20 仍 0 胜。
- **3,670,016 / 4,587,520 步评估**：A20 sampled 12.94 → **13.97**、greedy 13.93 → **13.88**（14 层附近平台）；A0 sampled 26.81 → 27.32、greedy 27.57 → **28.57**（max 50）。A20 仍 0 胜，sampled 缓慢上升、greedy 横盘；训练 floor 约 14–15。
- **5M 训练于 2026-12-07 13:21 完成（5,111,808 步）**：最终 greedy 200 局 A0 **28.6 ± 7.6**（max 50，return 7.98，407 步）、A20 **14.0 ± 5.9**（max 33，return 2.77，196 步），均 0 胜；A20 每局 5.9 张牌、skip 14%、3.9 遗物、deck 20.0，死因 Lagavulin 28、Three Sentries 23、Gremlin Nob 23、Slime Boss 23、Hexaghost 15。对比 60M 基线 A20 greedy 11.06，提高约 **2.9 层**；A0 greedy 24.98 → 28.6。A20 已明显进入 14 层平台，下一步应转向逐场战斗资源效率，而不是继续单纯堆 PPO 步数。
- 局限：人类数据没有战斗动作，局内只能做 HP/结果差分 + PPO；路线数据没有候选节点，路线 BC 只能做房间类型先验；旧版本卡名/遗物名与模拟器整合时需要映射。

### 1.17 战斗专项：场景接口、人类战前状态与战斗 PPO（2026-12-07）

- **C++ 接口**：`sim/include/env/Env.h` 新增 `CombatScenario` 与 `Env::start_combat`，`Env.combatOnly` 让 episode 在战斗结束就终止（不再进入奖励/地图）；`sim/bindings/sts_env.cpp` 新增 `Env.start_combat(dict)`、`VecEnv.set_combat_scenarios(list)`、`VecEnv.scenario`（每个 slot 当前场景，结束后自动切下一个）。`sim/CORE_VERSION` 更新为 `f456349+combat-scenario`。
- **为什么这样改**：不直接暴露 `GameContext::enterBattle`，而是从场景设置牌组/遗物/药剂/HP/幕/层/敌人，再走正常 `afterGameStep -> BattleContext::init`，所以敌人初始化、遗物、抽牌、动作 mask 都走正式路径。合成场景 50HP Silent 对 Cultist 已验证：30 步死亡、`won=0`、episode path `hp_before 50 / hp_after 0`；强牌组场景可胜并自动切场景。
- **人类战斗场景**：`examples/silent_a20/human_fights.py` 从 1,557 局干净静默 A20 胜局生成 **13,211 场**场景（act1 283、act2 2,051、act3 8,472、act4 2,405），输出 `data/sts_human/fights_a20.jsonl`。每场含 encounter、战前 HP/max HP、gold、牌组（含升级）、遗物、药剂、人类净 HP 损失/回合/药剂数。`damage_taken` 直接给每场敌人/伤害/回合，不必从前两层 HP 反推。
- **重建口径**：从最终 `master_deck` 反向撤销该层之后的选牌/购买/事件/营火升级；遇到 transform、Astrolabe/Empty Cage/Pandora's Box 等无法还原的卡牌变化就跳过该场（dropped deck_ambiguous 26,518）；遗物按 `relics_obtained`/事件/商店/boss relic 的楼层加入，药剂按 `potions_obtained`/`potions_floor_usage` 近似，未知名字跳过。牌组 10–80 张、遗物 ≤30、max HP ≤150 的场次才保留。
- **战斗环境/奖励**：`examples/silent_a20/combat_env.py` 用原生 `VecEnv` 循环场景；`cost = hp_lost/max_hp + 0.2 * potions_used`，人类同场 cost 作基线，reward `= human_cost - player_cost + ±1 win/loss - step/timeout`。人类全是胜局，AI 输一场一定比人类差。
- **基线**：5M 全对局权重在 1,240 个 test 场景上 greedy 胜率 **63.4%**，HP 消耗 0.108 vs 人类 0.140，38% 场次比人类省。当前 `examples/silent_a20/train_combat.py` 从该权重热启动，5M combat steps、n=2048、micro 1024、seed copies 2；首 iteration 约 1,300 步/秒、update ~90 s；每 1M 在 val 场景评估并保存 `runs/silent_a20_combat/`。
- **限制**：场景没有人类战斗动作/RNG，只对齐 encounter+牌组+遗物+HP；同一场多 seed 训练/评估。遗物计数（如 Girya）和药剂库存只能近似；act1 场景少（283），主要数据在 act3/4，正好对应“高层牌组联动更重要”的目标。
- **人类场景 1M 结果与分布问题**：val 胜率 63.4% → **74.5%**，但 HP cost 0.289（人类 0.155），只 22.5% 场次更省；完整 A20 对局 floor 从 14.0 掉到 **12.4**，hybrid（出牌用人类战斗策略、局外用原策略）12.6。原因是人类场景几乎全是 act3/4 强牌组，和 AI 实际早期弱牌组不匹配。
- **AI 场景补齐**：`ai_fights.py` 从 `runs/silent_a20_human/episodes.jsonl` 的 28,218 局、221,287 场战斗中重建 AI 自己的战前牌组/遗物/HP（取前 5 万场，act1 46,209 / act2 3,791），人类只提供同 encounter+act 的平均 HP 消耗基线。5M 权重在留出场景：胜率 **81.2%**、HP cost **0.207** vs 人类 **0.071**，只有 16.9% 更省——差距明确且分布正确。
- **AI 场景战斗 PPO**：从 5M 权重、cost_weight 2、win_bonus 1，500k 评估 **胜率 83.8%、HP cost 0.168、28.8% 更省**；1M 过拟合回落到 81.7% / 0.219（40k 场景重复训练）。因此重跑到 500k 并停，输出 `runs/silent_a20_combat_ai_500k/`。
- **120k AI 场景版本**：扩到 120,000 场（act1 109,416 / act2 10,584）训练 1M，500k 评估 81.2% / 0.173、1M 过拟合 77.4% / 0.202；数据量没有解决固定场景 RNG 重复训练的问题。最佳完整对局权重是 `runs/silent_a20_combat_ai_120k/w0524k.pt`。
- **完整 A20 结果（200 局）**：5M 基线 floor 14.0；120k 500k 直接加载 **14.4 ± 6.2**（max 33），hybrid（act1/2 用战斗策略、act3+ 用 5M）**14.5 ± 6.2**，仍 0 胜。按 200 局归档的战斗掉血：act1 **12.11 vs 基线 12.6**、act2 **18.40 vs 19.81**（direct）；hybrid act1 12.15 / act2 19.18。floor 提升约 0.4–0.5 层（约 1σ，不能单独当结论），但 act1/act2 每场掉血稳定下降。
- **结论**：场景接口和训练链路完整可用；战斗专项在分布正确的 AI 场景上确实降低 HP 消耗，但当前幅度还不足以突破 14 层平台。下一步优先做“每场随机 RNG/更大 seed 覆盖”和精英/Boss 加权，而不是继续加场景数量；完整对局可直接用 `w0524k.pt`，hybrid 提升不显著。

### 1.18 全对局参数/样本占比调优与 3M→6M（2026-12-07）

- **目标**：不改训练器结构，只动奖励参数和树分叉样本占比，从 5M A20 权重继续训练，看能否把 A20 floor 从 14.0 推高。
- **先排除局外硬约束**（代码已实现但最终不用）：
  - 营火 HP≥0.5 强制 SMITH + 人类 BC 卡牌 top1 硬掩码：100 局 sampled floor **10.28**（基线 13.57）；只开 BC 选牌 11.45；只开保守营火 0.7 为 13.03。硬掩码把进精英血量从 0.72 压到 0.63–0.68，当前战斗能力接不住，反而掉层。
  - 500k 只开保守营火 0.7：200 局 **13.98（带掩码）/14.23（不带掩码）**，升级 0.5 vs 0.33，但 floor 持平；BC 选牌硬掩码是主要负作用，放弃。
- **回血奖励减半**：`RewardConfig.heal_scale=0.5`（只缩放正向 HP 变化，掉血不变），`config_heal.json`。500k：A20 **14.31**（n=64/200）/13.65（n=100/100），A0 27.6；升级仍 0.3，行为没变。单靠回血奖励不够。
- **样本占比**：树分叉 `--tree-k 4 --every-ooc 32 --every-normal 24 --every-elite 8 --every-boss 4`，精英/Boss 分叉密度从默认约 1.5/0 提到 **7–9 / 18–28 次/场**；`--no-start-share` 保持真实初始卡组。3M 步 = 23 个 iteration，约 2.5k 步/秒，峰值 1.67 GB。
- **第一组 3M（半时间惩罚，`config_3m.json`）**：`r_heal_scale=0.5`、`r_step=-0.00025`、`r_turn=-0.005`、act1 `r_hp_by_act=0.30`。A20 200 局 greedy **14.53**（n=64 复评 14.07），A0 27.9；升级 0.3；场景级 act1 精英 54.6%/Boss 20.1%，与 5M 的 55.4%/18.6% 基本一样。
- **第二组 3M（hp40，`config_3m_hp40.json`）**：`r_turn=0`、`r_step=0`、act1 `r_hp_by_act=0.40`，其余同上。A20 **15.6 ± 6.4（200 局）**，n=64 复评 14.74；A0 28.4；升级 0.5、牌组 20.8、遗物 4.4。
  - 完整对局：每场伤害 12.25→**11.95**，回合 3.36→3.48；act1 普通战损 0.065、精英胜率 **77.7%**、进血 0.758；Boss 43.4%、战损 0.664、进血 0.794。提升来自普通战/精英少掉血和多回复，**不是 Boss**。
  - 场景级（AI 牌组，12,107 场）：act1 普通 95.5%/0.118、精英 55.1%/0.498、Boss 19.0%/0.684；act2 精英 21.4%、Boss 0%。**精英/Boss 执行没变**。
- **续训到 6M**：4.06M **14.96** / 5.11M **14.78** / 6.03M **15.3**（A20 greedy 200 局），A0 29.0；6M 场景普通战 0.111，但精英 55.2%、Boss 19.4% 仍不动。**A20 在 3M 见顶（15.6），6M 没有净提升；不再上 10M。**
- **检查点**：最佳 A20 3M `runs/silent_a20_3m_hp40/milestones/w0003M.pt`（副本 `keep/w0003M_best_a20.pt`）；6M `weights.pt`（A0 29.0，副本 `keep/w0006M_a0best.pt`）；`milestones/` 有 1M–6M 六份。
- **结论**：只调参数/样本占比能把 A20 从 14.0 推到 **15.6**，但 0 胜；墙仍是 act1 Boss/精英，场景级胜率没变。继续堆步数或加树分叉样本的边际收益很低。
- **无分叉对照（已完成）**：`runs/silent_a20_3m_nofork/`，同 `config_3m_hp40.json`、同 5M 初始化、`--tree-k 1`、3M 步，1M/2M/3M 评估同口径。
  - A20 200 局 greedy：1M **14.72**、2.1M **15.03**、3M **14.9 ± 6.5**；A0 27.6。分叉组 hp40 3M 为 A20 **15.6**、A0 28.4。官方口径差约 0.7 层（约 1σ）；n=64/200 局反过来：无分叉 **15.14** vs 分叉 14.74。
  - 场景级（AI 牌组）几乎相同：act1 普通 95.2%/0.123、精英 54.9%/0.501、Boss 19.2%/0.683；分叉组 95.5%/0.118、55.1%/0.498、19.0%/0.684。act2 精英 21.4%、Boss 0% 也一样。完整对局每房间：无分叉 act1 精英胜率 77.6%、Boss 43.8%、每场伤害 12.43、回合 3.37；分叉组 77.7%、43.4%、11.95、3.48。
  - 速度/显存：无分叉约 2.3–2.5k 步/秒、峰值 **1.85 GB**；分叉约 2.4–2.65k、峰值 **1.67 GB**，分叉组 `vl` 0.049 vs 无分叉 0.084（兄弟基线降低了评论家误差）。**没有证据表明分叉干扰学习；分叉组在官方口径略好、显存更低，保留默认 `--tree-k 4`。** 两组都是 0 胜，精英/Boss 场景胜率不变，说明墙不是分叉结构造成的。

### 1.19 固定种子逐局评估与集成评估（P0/P1，2026-12-07）

- **P0 固定种子逐局评估**：`bindings/sts_rl/vec.py` 新增 `StsVecEnv.reset_seeds(seeds)`，slot i 用指定的 `seeds[i]` 重置；`examples/silent_a20/eval.py` 按 `run_seed(seed_base, i)` 生成固定种子表，分 chunk 跑，每个 slot 只取第一条 episode，写 `eval_seeds.jsonl`（`step/asc/mode/model/seed/floor/won/act/return/length/truncated/death`）和 `meta.json`。`tools/paired_eval.py` 按 `(asc, seed)` 配对，给 floor 配对均值差、bootstrap 95% CI、精确符号检验；win 用精确 McNemar；默认 `--group-by min`，按双方都到达的最后一幕分层，避免用一方更远的幕做选择偏差。**200 局是同一张 1,000 种子表的前 200 条**，所以监控与决策严格嵌套；confirmation pool 用 `--seed-base 10777`，只在候选明显赢时启用。
- **为什么换协议**：旧 200 局评估只给均值±sd，不能判断逐局差异。3M vs 6M 的 greedy 200 局前缀给 **+0.86** 层（CI −0.07..+1.77，符号 p=0.52），1,000 局缩到 **+0.22**（CI −0.19..+0.61，p=0.53）：200 局的点估计不可靠，且即使 +0.86 也不显著。
- **3M vs 6M（1,000 配对，A20 greedy）**：3M **16.25**、6M **16.03**，差 **+0.22**，95% CI [−0.19, +0.61]，符号 p=0.5327（297+/281−）；win 双方 0%，McNemar p=1。sampled：3M **15.61** vs 6M **15.50**，差 **+0.12**，CI [−0.32, +0.57]，p=0.9693。6M 不优于 3M，和 1.18 的结论一致。
- **P1 集成（零训练）**：w0001M…w0006M 六份 checkpoint 的动作概率和 value 取平均，每份保留自己的 `RunningNorm`；1,000 配对种子，greedy 为主。ens6 **16.10** vs 6M **16.03**，差 **+0.07**，CI [−0.28, +0.41]，符号 p=0.8895（231+/235−）；vs 3M **−0.15**，CI [−0.49, +0.19]，p=0.2793（214+/238−）。三个模型 win 都是 0%。sampled 附带（同一 1,000 配对）：ens6 **15.43** vs 6M **15.50**（−0.06，CI −0.48..+0.36，p=0.8101）；vs 3M **15.61**（−0.18，CI −0.62..+0.24，p=0.4555）。sampled 也没有集成增益。
- **Gate 结论**：集成没有达到“floor +0.5 或 win +1–2pp 且显著”的严格门槛，**P3 蒸馏跳过**。1,000 局上 3M/6M/集成都在 16 层附近（sampled 15.4–15.6），差异远小于 200 局噪声；集成不提供可靠增益，不再堆 checkpoint 集成或 PPO 步数。
- **运行方式**：
  ```
  python examples/silent_a20/eval.py --weights runs/silent_a20_3m_hp40/milestones/w0003M.pt \
      --name 3M --ascensions 20 --modes greedy,sampled --seeds 1000 --chunk 100 --out runs/eval_3m_1k
  python examples/silent_a20/eval.py --weights runs/silent_a20_3m_hp40/weights.pt \
      --name 6M --ascensions 20 --modes greedy,sampled --seeds 1000 --chunk 100 --out runs/eval_6m_1k
  python examples/silent_a20/eval.py \
      --weights runs/silent_a20_3m_hp40/milestones/w0001M.pt,...,runs/silent_a20_3m_hp40/milestones/w0006M.pt \
      --name ensemble6 --ascensions 20 --modes greedy,sampled --seeds 1000 --chunk 100 --out runs/eval_ens6_1k
  python tools/paired_eval.py --a runs/eval_ens6_1k/eval_seeds.jsonl --b runs/eval_6m_1k/eval_seeds.jsonl \
      --asc 20 --mode greedy
  ```
  集成评估的 sampled 模式 1,000 局耗时明显更长（约 1.5 小时），greedy 是 gate 依据；sampled 已跑完，结论与 greedy 一致（集成无增益）。
- **边界**：P0/P1 只加评估工具和 `reset_seeds`，没有改训练器、奖励默认值或 sim 核心；OOC/BC 实验代码仍默认关闭、未提交；本轮没有提交任何 commit。

### 1.20 P1 per-action 特征、静态路径修复与 AMD P2-lite（2026-12-08）

- **P1 引擎特征（commit `1328548`）**：`sim/include/env/Env.h` 在 class 块之后追加 `action` 块（10 手牌 × 5 目标 × 4 个 float），`OBS_VERSION=4`、`OBS_SIZE 1761→1961`，所有旧块偏移不变。四个特征：`calculateCardDamage` 的**格挡前**伤害、对目标 `hp+block` 的斩杀标记、`calculateCardBlock` 的格挡（按卡面 block 基数）、`costForTurn` 支付后的剩余能量；只在 `ACT_PLAY + 5h + t` 有效的位置写入。绑定层导出 `ACTION_ROWS/ACTION_TARGETS/ACTION_W` 和 `OBS_LAYOUT["action"]`；`sim/docs/env.md` 补了块说明。
- **Agent**：`PlayHead` 的 score 输入从 256 加到 260，四个新列**零初始化**（首轮更新从零学习权重，避免新随机输入放大 body 的 1e-6 差异）；动态路径按 `(b,h,t)` 用 `index_select` 取行，静态路径直接 reshape 取块。旧 checkpoint 因 `OBS_SIZE` 变化不能加载，P1 必须开新的训练线。
- **静态路径两个修复（P1 暴露的老问题）**：
  - `token_keep` 原先把 relics/choices 截到 32/16，但两个块实际是 40/64；18 个选项的选牌界面在 static 路径被截尾，和 eager 不一致。改为按块行数统计，ladder 覆盖 40/64，`TokenTransformer.MAX_RELICS/MAX_CHOICES=40/64`，`ppo.batch_key` 的 token 计数同步；`compact_check` 的 dense token 数改为从 `GraphedPolicy.MAX_KEEP` 计算（131）。
  - **CUDA 图共享显存池在乱序回放时会破坏旧图的激活**，PPO 反向出现 NaN（已用同一 microbatch 复现：私有池正常、共享池 NaN）。`graphs.py` 改为每图私有池、上限 4 张，无适配图时捕获一张全槽位 dense 图。`--micro 256` 的真实 A0 iteration 峰值 **1.07 GB**（4 张图），smoke 1.33 GB；旧配置的共享池在 P1 下会在第 2 个 update 出 NaN。
- **P1 验证**：`verify/fork_check.py`、`combat_check.py`、`compact_check.py`（fp32 9.5e-7）、`static_check.py`（fp32 9.5e-7）全过；smoke A0/A20 与 1 个真实 A0 iteration 均无 NaN。P1 尚未长训（旧权重不可用），下一步才是从零/课程训练。
- **AMD P2-lite A/B（新实例，08:17 启动）**：第二个实例的 `/workspace` 不是持久盘（为空），因此上传 **pre-P1 HEAD**（`c9a37f0`，旧 OBS 1761）的裁剪树 + 50M `train_state.pt`，在 ROCm 上重建 sim（`check_env` 全过）。两组都用 `--resume` 从 **50,069,504** 步、`lr 1e-4`、`--no-graphs --micro 4096 --token-budget 393216`，各训到 **51,118,080** 步：
  - baseline `config_3m_hp40.json`：50.6M A20 greedy 17.46 / sampled 16.52；51.1M greedy **17.32** / sampled 16.10。
  - P2-lite `config_p2_layered.json`（`r_hp_battle_scale=1.0`、`r_hp_idle_scale=0.5`）：50.6M greedy 17.02 / sampled 16.50；51.1M greedy **17.22** / sampled **17.09**。
  - **1,000 局 greedy（777 池，AMD 同机同代码）**：50M **18.26**；baseline **18.66**（+0.40 vs 50M，95% CI [−0.01, +0.81]，符号 p=0.028）；P2-lite **18.81**（+0.55 vs 50M，CI [+0.15, +0.94]，p=0.017）。**P2-lite vs baseline 只有 +0.14（CI [−0.27, +0.55]，符号 p=0.57）**，act1 +0.23（p=0.47）、act2 +0.01；两者都 0 胜。
  - 结论：这 +0.4–0.55 层来自**继续训练**（主要是 act1 +0.6–0.9），不是 P2-lite 的分层 HP 权重；P2-lite 在 1M 预算下没有可检测增益，**不采用**。baseline 200 局 17.32 与 1k 18.66 的差异说明 200 局监控只能看趋势。
  - 收尾：layered 的最终 200 局训练内评估进程在打印阶段消失（checkpoint 已存），因此 1k 统一用保存的 `weights.pt` 评；训练本身正常到 51,118,080 步。产物已回收到 `runs/amd_p2_2026-12-08/`（两组 `weights.pt`/`train_state.pt`、三份 1k `eval_seeds.jsonl`、`base.log`/`layered.log`/`p2_run.log`），本地包 `pack/p2_amd.tar.gz`。

### 1.21 P1 热启动：60M → +1M（2026-12-08）

- **转换器**：`tools/p1_warmstart.py` 把 pre-P1 的 `train_state.pt` 转成 P1 格式：`norm.mean` 补 0、`norm.var` 补 1（1761→1961），`play.score[0]` 从 256×256 扩到 256×260 且新 4 列置零，对应 Adam 的 `exp_avg`/`exp_avg_sq` 同步补零；其余参数原样。转换后的策略在 256 个存档状态上与 60M 原策略 logp 差 **2.9e-6**、value 差 **3.6e-7**，所以热启动起点就是 60M 本身。
- **AMD 运行**：`--resume` 60,030,976 → **61,079,552**（+1.05M），`lr 1e-4`、`--no-graphs --micro 4096 --token-budget 393216`；为和 P2 baseline 同路径没有开 `--compact`，dense 131 token/样本：**1,720 步/秒、update 66.8s、峰值 21.79 GB**（P2 的 75 token 是 2,888 步/秒、38.5s、12.65 GB；长训应改回 `--compact`）。
- **训练内 200 局**：60.6M A20 sampled **17.03** / greedy **17.53**；61.1M 最终 greedy **17.4**，0 胜；A0 31.4（1/200 胜）。与 60M 的 17.48/17.32 在 200 局噪声内。
- **1,000 局 greedy 配对（同机同代码，777 池）**：P1-init（60M 原策略）**18.40**，与旧 60M 的 777 结果完全一致；P1-1M **18.61**，差 **+0.21（95% CI [−0.21, +0.62]，符号 p=0.40）**；act1 **+0.31（p=0.31）**、act2 **+0.03**；0 胜。死因 Slime Boss 115 vs 115、Hexaghost 93→81、Lagavulin 83→85、Guardian 55→63、Sentries 55→58，基本没动。
- **续跑到 10M（61,603,840 → 71,696,384，+10.09M）**：改用 `--compact --no-graphs --micro 4096`，**3,232 步/秒、update 33.9s、峰值 15.2–21.8 GB**，无 NaN；200 局训练内评估很噪（greedy 17.0–18.5，final 17.38；sampled final 16.31），没有明显趋势。
  - **1,000 局 greedy 配对（vs P1-init 18.40）**：P1-10M **18.67**，差 **+0.27（95% CI [−0.22, +0.76]，符号 p=0.059）**；act1 **+0.14（p=0.51）**、act2 **+0.54（CI [+0.07, +1.01]，p=0.019）**；0 胜。死因 Slime Boss 111 vs 115、Lagavulin 84 vs 83、Hexaghost 84 vs 93、Sentries 48 vs 55、Gremlin Nob 56（init 未进前八）。
  - action 列的权重绝对值从 1M 的 0.0048 长到 10M 的 0.0182（其他列约 0.0497），说明模型**确实在用**这四个特征，但整体层数仍只在 +0.27。
- **结论**：10M 也没有过“floor +0.5 且显著”的 gate；+0.27 的 p=0.059 是边缘，act2 +0.54 只在子组名义显著（未做多重比较校正），act1 基本不动。**P1 这 4 个 action facts 的收益不足以支撑继续按当前形式长训**；要么扩成更完整的 per-action 特征（多段 hits/总伤害、X 费、抽牌/加费/上毒/易伤），要么承认 18.4–18.7 是这批数据和架构的稳定平台，转搜索/其它方向。
- **产物**：`runs/p1_60m_2026-12-08/`（`p1_60m_weights.pt`/`p1_60m_state.pt`、`p1_10m_weights.pt`/`p1_10m_state.pt`、init/1M/10M 三份 1k `eval_seeds.jsonl`、`p1_60m.log`、`p1_train_10m.log`、`p1_10m_log.jsonl`）；打包树 `pack/p1_amd.tar.gz`。

### 1.22 下一架构：敌人 modifier、draw-pile token、W 与人类 OOC 软先验（2026-12-08）

- **每局敌人 modifier（sim 核心）**：`GameContext`/`BattleContext` 新增 `int modifier`；`modifier=1` 时敌人攻击（格挡前、含力量后的总伤害）、最大/当前 HP、获得格挡、治疗/再生回复、独立召唤物 HP 全部 ×5/6。初始格挡走 `Monster::addBlock`，治疗走 `Monster::heal`，召唤走 `construct`；史莱姆分裂继承已缩放的父 HP，不二次缩放；毒/心脏/三层小怪的非攻击伤害不缩放。`Env::randomModifier(seed, share)` 按 run seed 确定性采样，`VecEnv.modifier_share` 控制 share，`fork` 复制、episode 记录 `modifier`、`sts_rl.replay` 按记录重放；评估恒 0。`CORE_VERSION` 升至 `f456349+combat-scenario+action-facts+enemy-modifier+derived-fix`，旧存档作废（旧归档仍可按 modifier=0 回放，实测 AMD 胜局 `reproduces: yes`）。
- **训练退火**：`train.py --modifier`（或 config `"modifier": true`）在 0–30M 让 40% 的局获得 modifier=1，30–100M 线性降到 20%，末尾保持 20%；`log.jsonl` 每行记录 `modifier_share`，episode 记录实际 `modifier`。评估环境不传 share，永远 vanilla。
- **draw pile 逐牌 token**：原 4 个池化 pile 改为 deck/discard/exhaust 三个池化 token + draw pile 每张牌一个 token（无位置编码，空槽 mask）；`GROUPS` 加 `draw`，`token_keep`/`KEEP_LADDER`/`FIXED_TOKENS`/`GraphedPolicy.MAX_KEEP` 同步。dense 194 token；紧凑路径在 smoke 中约 45–60 token/样本。`verify/architecture_check.py` 验证 draw 行置换后策略输出不变（2e-5）。
- **宏观 W**：`EmbedAgent.w` 从 CLS body 预测 `最终楼层/56`（sigmoid），`macro_update` 用 rollout 中**在本次 rollout 内结束的局**的 OOC 样本做辅助 MSE，body detach，因此只训练 readout、不干扰 PPO；`--w-every/--w-lr/--w-epochs` 控制，`log.jsonl` 记录 `w_n`/`w_mae`。它是显式的长期读出，当前还没有直接进入动作选择（后续可作搜索/奖励的宏观先验）。
- **人类 OOC 软先验**：`SoftBCPrior` 把 human card BC 与 campfire BC 的 log-prob 加到策略 logits（`beta * log p_human`），不做硬 mask；卡牌奖励和营火两类 OOC 动作生效，路线因“房间类型≠地图节点”暂不纳入。`--bc-prior beta`（建议 0.05–0.2）启用，rollout/PPO update/eval 三处使用同一调整；`verify/architecture_check.py` 检查先验行在合法动作上归一。
- **测试**：`reward_check`、`fork_check`、`combat_check`、`compact_check`、`static_check`、`architecture_check` 全过；`train.py --smoke --modifier --bc-prior 0.05 --w-every 1` 跑通（A20 24,576 步，W MAE 从 22.7 降到 2.9 层，软先验下选牌/营火正常）。**未做**：W 直接参与决策、路线软先验、Frozen Eye 的 draw 顺序公开（sim 仍按无序处理）。
- **审查修正（2026-12-08，commit 5cbce3e）**：修了派生数值二次缩放——Shelled Parasite 的 Suck 回血和 Spire Shield 的 SMASH 格挡都来自已缩放的攻击，改走 `healRaw`/`addBlockRaw`（A0 SMASH 51→42 而非 35；A20 固定 99→82 不变）；Suck A0 10→8、A20 12→10。SURROUNDED + modifier 的意图/实际改为同一顺序（A20 Shield/Spear 57 显示=实际；vanilla 公式未改）。modifier 局不再进 `RunArchive`（`episodes.jsonl`/`runs/` 均不写），`train.py REAL`、`ai_fights.py`、static/compact checks 过滤 modifier，`sts_rl.replay --game` 拒绝 modifier 局。`train_state.pt` 保存 `opt_w` 和 `modifier`，`--resume` 无 `--modifier` 时沿用；`modifier_share` 记录本轮实际使用值；VecEnv 构造时 clamp share；加 `--no-modifier`。`architecture_check.py` 扩到 Lagavulin Metallicize、Suck（A0/A20）、SMASH（A0/A20）、Collector/Automaton/Reptomancer 召唤、玩家侧 obs/mask 不变、SURROUNDED 意图=实际、modifier 重放。
- **CUDA Graphs 回退/OOM 修复（2026-12-09，未提交）**：真实 A20 rollout 有 19 种 compact 布局；`GraphedPolicy` 原先把第 5 种回退成 194-token `MAX_KEEP` 图，8 GB + `--mem-cap 0.8` 下 4 张图已 reserved ~5.8 GB，第 5 张捕获即 OOM。`train.py` 的 OOM 重试只减半 micro、不清 graphs，micro 到 64 后可静默死循环。现在：无匹配布局走 eager（同一个 `StaticPolicy`，不捕获大图）；OOM 时 `graphs.graphs.clear()`、`eager.clear()`、丢弃 graphs、`empty_cache()` 后重试，eager 再 OOM 才减半 micro，最多 6 次、到 64 仍 OOM 则抛错。本机 8 GB 单 iteration（2048×64、compact、micro 512、modifier+bc-prior+W）实测：rollout 29.6 s、update 295 s（自动降到 micro 256 eager）、peak 2.01 GB；`weights.pt`/`train_state.pt` 正常，archive 849 局全部 modifier=0；`static_check`/`compact_check`/selftest 全过。AMD 仍按 `--no-graphs --micro 4096 --token-budget 393216`，先跑单 iteration smoke 再开 100M。

### 1.23 UCloud 4090：环境修复与训练基准（2026-12-09）

- **平台**：RTX 4090 24 GB（sm_89，24,564 MiB）、14 vCPU/64 GB、Ubuntu 22.04、driver 570.153.02、torch 2.9.1+cu126；Python 3.12（conda py312），Linux 原生构建。
- **环境修复**：torch 导入实际缺 `libcupti.so.12`（不是 libcups，终端字体误读）→ `nvidia-cuda-cupti-cu12==12.6.80`；随后 `ncclGroupSimulateEnd` 未定义 → `nvidia-nccl-cu12==2.27.5`；容器缺 `g++` → `apt-get install g++`；`cmake+ninja` 编译 sim；`sts_env_check check 200 20 silent` OK，原生 bench **2,247,752 步/秒**（16 线程）。trainer 需 `PYTHONPATH=$PWD/bindings`，`.so` 同步到 `build/core/Release/`。
- **人类 BC**：`runs/human_bc` 原本缺失，已上传 card/campfire/route/metrics（2.5 MB）；`card.pt` MD5 `9a8ebcc4b10f25ed622e7cff5ae5057c` 与本地一致。
- **基准（A20，2048×64=131,072 步/iteration，compact）**：
  - 新架构 vanilla，Graphs，micro 1024，`--mem-cap 0.9`，4 it：**5,105.9 步/秒**、update 20.94 s、rollout 4.75 s、峰值 4.93 GB。
  - 新架构 vanilla，无 Graphs，micro 2048，4 it：4,508.8 步/秒、update 24.83 s、rollout 4.27 s、峰值 7.45 GB。
  - **下一架构全功能（`--modifier --bc-prior 0.05 --w-every 4`），Graphs，micro 1024，4 it：4,653.1 步/秒、update 23.59 s、rollout 4.73 s、峰值 4.96 GB。**
  - 无 Graphs micro 4096：4,196.2 步/秒（更慢，峰值 13.49 GB）；Graphs micro 2048：捕获 OOM 回退 3,933.0 步/秒。**24 GB 上 micro 2048 + Graphs 仍 OOM，micro 1024 是安全上限。**
- **结论**：4090 全功能约为 4060 当前新架构（403.5 步/秒，Graphs OOM→eager micro 256）的 **11.5×**；约为 4060 旧架构（pre-P1，无 draw/modifier/BC/W）记录 2,511 的 **1.85×**（但模型更重，口径不同）。100M 全功能纯训练约 6.0 h，加评估约 7–8 h。**2,511/2,605 是旧架构记录，不能当新架构基线。**
- **瓶颈**：update 占 83%；3 epochs × 16 minibatch × 8 micro ≈ 384 次 forward/backward，48 次 clip+AdamW。模型主计算是 4 层 d256 Transformer（compact 约 45–60 token，FFN 1024）；`pi` 的 146 维线性很小。`PlayHead`/`PotionHead` 的 eager 路径只算合法动作，静态图路径固定算 play 50/potion 30 槽位（图路径的固定浪费，但相对 Transformer 小）。Graphs 已覆盖模型 fwd+bwd；图外是 PPO loss/ratio/clip/value/entropy/BC prior、`clip_grad_norm_`、AdamW 和索引，384 个小 micro 的 Python/逐算子开销是主项。rollout 4.7 s 里模拟器只占 ~0.06 s，其余是单线程 Python、numpy、分叉和 64 次 GPU 同步。24 GB 显存/带宽/PCIe 都不是瓶颈；**8 GB 上显存才是限制**（图池 OOM → micro 256 → 403）。
- **推荐命令**：`--compact --micro 1024 --token-budget 98304 --mem-cap 0.9`，保持 Graphs 默认开启；不要 micro 2048/4096。完整命令与产物见 `audit/ucloud_4090_benchmark_2026-12-09.md`。

### 1.24 RTX 3080 Ti 100M：训练结果、BC prior 复评与速度修正（2026-12-10）

> **2026-12-10 追记：本次 run 用的是替换前的无 HP 默认配置（无 `r_hp*`），按用户决定作废，见 1.25。**

- **平台/配置**：RTX 3080 Ti 12 GB、Xeon Gold 6248R 6C/12T、31 GB；torch 2.9.1+cu128；下一架构全功能（`--modifier --bc-prior 0.05 --w-every 4`），A20，2048×64=131,072 步/iteration，`--compact --no-graphs --micro 2048 --token-budget 196608 --mem-cap 0.9`。实际在 1,703,936 步出现 `OOM: micro 2048 -> 1024`，此后 751/763 个 iteration 都是 micro 1024。
- **完成度**：**100,007,936 步**（2026-12-09 21:22 → 2026-12-10 约 08:24），纯训练 **38,696.5 s = 10 h 45 m**，平均 **2,584.4 步/秒**；update 44.3 s（87.3%）、rollout 6.4 s（12.7%）、峰值 **9.02 GB**。首 10M 2,632 → 末 10M 2,480（−5.8%，局变长）。**之前 4-iteration 的 2,943 步/秒没有持续，100M 必须按 10.7–11 h 估算。**
- **与 4090**：3080 Ti 实际是 4090 全功能 4,653.1 步/秒的 **55.5%**（慢 1.80×）；update 44.3 vs 23.6 s（1.88×），rollout 6.4 vs 4.7 s（1.36×）。3080 Ti 采样时 GPU 平均 75.6%/257 W、进程 CPU 约 193%、系统 CPU 10.2%，不是 CPU/模拟器瓶颈；12 GB 显存迫使 no-graphs + micro 1024 是主要限制。
- **能力（raw 200 seeds，不加 BC prior）**：A0 greedy **31.39** ± 9.26（max 51）、sampled **28.66** ± 8.13（max 51）；A0 400 局有 **2 局过 act3**（两个不同 seed，greedy/sampled 各 1），未到心脏。A20 greedy **18.29** ± 7.44（max 48）、sampled **17.23** ± 7.66（max 50），**0 胜**；A20 约 54% 死 act1、45% 死 act2，只有约 2% 到 act3。
- **BC prior 负作用**：同一权重、同 100 seeds，训练协议（β=0.05）为 A0 27.84/26.91、A20 14.44/13.24；raw 为 A0 31.12/28.91、A20 17.60/17.00，高 2.0–3.8 层。本地同协议 greedy 复评 A0 28.02、A20 14.32，与云端最终评估对齐，说明差异来自 prior，不是评测噪声。**建议 β 0.01–0.02 或 50M 后退火到 0 做 A/B，评估同时报 raw/prior。**
- **A20 平台**：训练协议 greedy 13.58（50M）→ 14.44（100M），sampled 11.80 → 13.24；继续堆步数收益很小。下一步优先 act1 精英/Boss（Lagavulin、Gremlin Nob、Three Sentries、Hexaghost、Slime Boss）和 act2 前段战斗专项。
- **产物/检查点**：`runs/silent_a20_next_3080ti/weights.pt`（step 100,007,936、asc 20、modifier=True，MD5 `438f112c154c7328b3f8117ce30ade87`）、`train_state.pt`、`log.jsonl`、`console.log`；本地 200-seed 评估在 `runs/eval_3080ti_100m/`。1M 存盘和最终 `w0100M.pt` 正常，但 `--milestone-every 10M` 因 `step % 10M == 0` 永不命中而没有 10M–90M milestone；下次长训前应改成跨边界判断。最终 `weights.pt` 已按用户要求用 `git add -f` 纳入仓库（`runs/` 仍被 gitignore）。详见 `audit/3080ti_100m_training_2026-12-10.md`。

### 1.25 配置归一：默认 config.json 替换为 config_cards（2026-12-10）

- 2026-12-10 前默认 `config.json` 无 `r_hp*`；3080 Ti 100M（100,007,936 步）用的就是这份旧默认，**按用户决定本次训练作废**：不作为基线、不用于热启动/续训，权重保留仅为存档。
- 默认 `config.json` 已替换为 `config_cards.json`（最新变体，commit 790d169）：`r_hp_by_act=[0.4,0.15,0.05,0]`、`r_heal_scale=0.5`、`r_floor_by_act=[0.1,0.15,0.2,0.25]`、`r_relic=0.15`、`r_boss_relic=0.45`、`r_cards=0.004`（`r_cards_need_progress`）、`r_noprog=-0.03`、`r_human_hp=0.2`（56 层人类 HP 表）。
- 规则：**每次训练必须使用当前默认配置**；启动前核对 `r_hp_by_act` 等键，并把实际 `r_*` 写进日志；`weights.pt["training"]` 是唯一可信记录。`--config` 只用于明确 A/B 并记录变体名。详见 `AGENTS.md` 硬性约束 15。

### 1.26 3080 Ti 50M 新基线启动（2026-12-10）

- 实例：RTX 3080 Ti 12 GB（117.50.215.145），conda `py312`，torch 2.9.1+cu128；`/workspace/sts-lightspeed-toolkit` 为 100M 同一份工作区（无 git），已有 `build/core/Release/sts_env*.so`。
- 配置：实例的 `config.json` 已从 `config_cards.json` 覆盖（与本地一致）；`runs/silent_a20_next_3080ti_cards_50m/train_config.json` 已确认 `r_hp_by_act [0.4,0.15,0.05,0]`、`r_relic 0.15`、`r_boss_relic 0.45`、`r_cards 0.004`、`r_noprog -0.03`、`r_human_hp 0.2`（56 层表）。
- 训练：**从零**（不加载 void 100M 权重），A20，**50,000,000 步**，`--modifier --bc-prior 0.02 --w-every 4 --compact --no-graphs --micro 1024 --token-budget 196608 --mem-cap 0.9 --eval-ascensions 0,20 --eval-every 5000000 --eval-runs 100 --save-every 1000000 --log-every 5`；out `runs/silent_a20_next_3080ti_cards_50m`；日志 `console.log`/`log.jsonl`。
- 首两个 iteration：**2,975 / 2,915 步/秒**，rollout ~7 s、update ~37 s，peak **3.63 GB**，micro 1024，modifier_share 0.4。按此约 **5–5.5 h**（含每 5M 的 A0/A20 × sampled/greedy 100 局评估）。
- 已知：`--milestone-every 10M` 的 `step % 10M == 0` 仍不会命中，本轮没有 10M–40M milestone；`--save-every 1M` 的 `weights.pt`/`train_state.pt` 会覆盖更新，最终存盘正常。
- **40M 初评（2026-12-10 17:30）**：eval（训练协议，含 β=0.02 prior）A20 greedy 12.12 / A0 26.26；旧 100M 在同样 40M 是 11.12 / 24.51（+1.0 / +1.75），但 A20 自 25M 起在 11.5–12.5 平台，A0 30M→40M 仍从 23.4 升到 26.3。skip 训练曲线先由 6.7% 掉到 0.8%（5–10M）再回到 5–6%，全训练 skip 4.51%（19,504/432,352）；eval skip 6–7%，与旧 3080Ti 同段相近（AMD 8% 不可直接比）。训练归档（modifier=0、真实初始卡组、最后 40k 局）对 40M 旧归档：新 floor 14.24 vs 13.3；act1 死亡 76.6% vs 82.2%；act1 boss 后 HP 13.0% vs 9.7%；6–10 层每战 HP 损失 0.280 vs 0.304、11–15 层 0.140 vs 0.151；但 deck 21.3 vs 20.6、picked 6.92 vs 6.26、skip 5.1% vs 6.0%、每局全幕总战斗回合 28.1 vs 23.7（+19%；含多走 0.9 层；per-fight eval turns_mean A20 3.5 vs 3.0、A0 3.3 vs 2.9）、removed 1.31 vs 0.65、rest 升级 0.059 vs 0.011。结论：HP 奖励确实让战斗更保守、act1 生存和血量更好（但差距不大），没有改善抓牌/skip；A20 已进入平台，50M 后不宜直接再加到 100M，下一步应做 DeckAttention skip 校准/同头打分或牌组成本信号。日志已拉到本地 `sts-lightspeed-toolkit/runs/silent_a20_next_3080ti_cards_50m/`。

### 1.27 50M 计划内停止、人类 act1 skip 基线、skip 日志字段（2026-12-10）

- **停止与归档**：用户决定不再为剩余约 3.2M 步继续训练，本轮在 **46,792,704 步完成并停止**（原计划 50M）；最后一次 1M 存盘是 **46,006,272**。`weights.pt`（step 46,006,272，asc 20，modifier=True）、`train_state.pt`、`episodes.jsonl`（357 MB）、`console.log`/`log.jsonl`/`stats.json`/`train_config.json` 已归档在本地 `sts-lightspeed-toolkit/runs/silent_a20_next_3080ti_cards_50m/`。
- **人类 A20 心脏胜局 act1（floor 1–15，boss 前）skip 基线**（1,557 局）：offers/局 **7.22**（min 3 max 16）、picks/局 **5.37**（min 0 max 15，median 5）、skips/局 1.84；**总 skip 25.6%**，per-run skip mean 25.4%、median 22.2%、min 0%、max 100%；22.0% 的局 0 skip、51.6% ≥2 skip。按层 skip 从 **f1 17%** 升到 **f13 34%**（f14 31%），支持“第一层 skip 较低、受发牌/构筑影响大”的判断，必须看 min/max 而不是只看均值。
- **模型 act1 对照**：新 46M 归档（modifier=0、真实初始卡组、最后 40k 局）offers 6.46、picks 6.15（min 0 max 17）、**skip 4.9%**（per-run mean 5.1%、min 0、max 100%）；旧 100M play_analysis A20/A0 act1 skip 3.6%/4.4%。新版略高，但仍远低于人类 25.6%；deck/抓牌问题没有因为 HP/relic/card 奖励而改变。
- **act1 HP/药水历史对照**：人类净 HP loss 4.50/战（median 1.0，p90 17）、药水 0.27/局；模型新 46M act1 9.60/战（median 6）、65.0/局，全程药水 3.47/局。按 2026-12-10 用户确认的当前口径，目标改为净 HP loss ≤ 同 encounter/act 人类均值 +4；act1 均值门槛 8.50，需再降 1.10/战（−11.5%），median 门槛 5.0。药水不设阈值，只记录诊断，单场 reward 保留小 potion cost。
- **日志字段**：`train.py` 的 `ep_scalars` 和 `eval.py` 已加 per-run `skip_mean/skip_min/skip_max`、`picked_mean/picked_min/picked_max`；训练 console 行加 `skip <mean>`，评估行加 `skip <mean> [min-max]`、`picked <mean> [min-max]`；`eval.py` 每行加 `skip`。本地 `--smoke` 和 2-seed eval 已验证字段存在。
- **战斗专训方案评估（初步，已由 1.28 更新）**：人类数据没有战斗动作，只能提供战前状态与 `human_hp_loss` 参考；训练不是行为克隆。当前 HP gate 为同 encounter/act 人类净掉血均值 +4，药水只作诊断但保留成本。旧评估种子与战斗专训种子的用途、holdout 划分及阶段 gate 见 `audit/combat_training_next_steps_2026-12-10.md`。

### 1.28 战斗专项下一轮方案与当前基线（2026-12-10）

- **训练状态**：3080 Ti 新默认配置 A20 run 已完成并停止于 **46,792,704 步**（计划 50M；少量尾差按用户决定不再继续）；最后可恢复 checkpoint **46,006,272 步**，`train_state.pt` 同步保留。实际配置包含当前 `r_hp_by_act`、relic/card/noprog/human_hp 奖励，modifier、BC prior 0.02、W；最终 checkpoint 元数据确认 `modifier=True`。旧 100M 使用替换前无 HP 配置，仍作废。
- **阶段评估**：最新一轮 eval 在 **45,088,768 步**、每档 100 局：A0 sampled/greedy **24.88/25.91**，A20 **11.82/12.15**，均 0 胜。该评估不在最后 checkpoint 步数上，使用训练评估协议（BC prior 0.02）；不应写成最终权重 raw 评估。
- **行为诊断**：modifier=0、真实初始卡组的最后 40k 训练局中，A20 act1 每战 HP 损失 **9.60**，人类 **4.50**；每局药水模型 3.47、人类 4.66。skip 率模型 4.9%、人类 25.6%。前者提示单场战斗资源效率仍有空间；后者属于局外抓牌行为，单场战斗 PPO 不会直接解决。
- **下一步**：转做单场战斗专项，但不直接把旧的人类场景模型当主训练分布。优先从本轮 run 的真实 vanilla A20 `episodes.jsonl` 生成 AI 自身战前场景，再按 act/房型/encounter 检查覆盖；具体 gate、代码限制和建议流程见 [combat_training_next_steps_2026-12-10.md](combat_training_next_steps_2026-12-10.md)。
- **用户口径（2026-12-10 确认）**：HP gate 暂定 **+4 HP/战**（净 HP，人类同 encounter/act 均值 +4；模型 act1 9.60 vs 人类 4.50 → 需 −1.10/战，−11.5%；median 6.0 vs 5.0，−16.7%）；**放弃药水阈值**，药水只做诊断，但单场 reward 保留小 potion cost；人类场景用“战前状态 + `human_hp_loss`”目标，PPO 只要求战斗 HP 达标；模型自身场景同口径。“翻旧种子重新训练”= 在战斗专训用过的种子 + 一部分以前用过但未进专训的种子上做整局训练，看专训前后 floor；这批是 training-set，必须另留从未训练的 held-out D，并保持 777/10777 不训练，否则不能当泛化收益。


## 2. 当前状态
- **3080 Ti 新配置 A20 run 已完成并停止**：日志终点 46,792,704 步，最后 checkpoint 46,006,272；采用当前默认奖励配置，详细结果见 1.26–1.28。下一步是战斗专项（见 `audit/combat_training_next_steps_2026-12-10.md`）。
- **配置归一（2026-12-10）**：默认 `config.json` 已替换为 `config_cards.json`（HP/relic/card/noprog/human_hp 全开）；3080 Ti 100M 作废（见 1.25）；今后每次训练必须用当前默认配置，并在日志记录实际 `r_*` 键。
- **UCloud 4090 基准（2026-12-09）**：全功能（modifier + BC prior + W）4 轮平均 **4,653.1 步/秒**、update 23.59 s、rollout 4.73 s、峰值 4.96 GB；原版新模型 Graphs micro 1024 为 **5,105.9 步/秒**。100M 全功能纯训练约 6.0 h，加评估约 7–8 h。**2,511/2,605 是旧架构 4060 记录；当前新架构 4060 单 iteration 为 403.5 步/秒（Graphs OOM→eager micro 256），三者不可直接比。** 详见 1.23 与 `audit/ucloud_4090_benchmark_2026-12-09.md`。
- **3080 Ti 100M 已完成（2026-12-10）**：**100,007,936 步**，纯训练 10 h 45 m，平均 **2,584.4 步/秒**；micro 2048 在 1.7M 步 OOM 后降到 1024，2,943 的 4-it 基准未持续。raw 200 seeds：A0 **31.39/28.66**（400 局 2 局过 act3），A20 **18.29/17.23**（0 胜）；训练协议 BC prior 0.05 为 A0 27.84/26.91、A20 14.44/13.24，**raw 高 2–4 层，BC prior 是当前明确负向因素**。最终权重/日志在 `runs/silent_a20_next_3080ti/`，报告见 `audit/3080ti_100m_training_2026-12-10.md`；详见 1.24。**该 run 用的是替换前的无 HP 默认配置，按用户决定作废（见 1.25），不作为基线/热启动来源。**
- **下一架构已落地（2026-12-08）**：敌人整体 ×5/6 的每局 `modifier`（40%→20% 退火、评估 vanilla）、draw pile 逐牌 token（dense 194）、宏观 W 读出（辅助 MSE，body detach）、人类 OOC 软先验（card+campfire，`beta*log p`，无硬 mask）均已实现并通过 `architecture_check` / `compact_check` / `static_check` / `fork_check` / `combat_check`；`train.py --smoke --modifier --bc-prior 0.05 --w-every 1` 跑通。旧权重不兼容新 token 布局，需从零训练。审查后修了派生数值二次缩放、modifier 局归档/统计污染和 SURROUNDED 意图差 1；详见 1.22。
- **P1 热启动（2026-12-08）**：60M pre-P1 权重已用 `tools/p1_warmstart.py` 转成 P1（新列/Adam 补零，起点与 60M 等价），AMD 续到 71,696,384（+10.09M）；1k greedy P1-init **18.40**、P1-1M **18.61**（+0.21，p=0.40）、P1-10M **18.67**（+0.27，CI −0.22..+0.76，p=0.059；act2 +0.54，p=0.019；act1 平），0 胜。action 列权重确实在长（0.0048→0.0182），但整体没过 +0.5 gate；**P1 当前 4 个特征不支撑继续长训**。详见 1.21。
- **P1 与 AMD P2-lite（2026-12-08）**：P1 引擎 per-action 特征已提交（`1328548`：OBS 1961/v4、10×5×4 块、PlayHead +4 零初始化），旧 checkpoint 不兼容、尚未长训；同时修了 compact 路径的 relic/choice 截断和 CUDA 图共享池导致的 NaN。AMD 新实例上从 50M 续训 1M 的 A/B：50M 1k 18.26、baseline 18.66、P2-lite 18.81，**P2-lite 相对 baseline 仅 +0.14（CI −0.27..+0.55，p=0.57）无增益**，两者都 0 胜；+0.4–0.55 层来自继续训练（act1 为主）。详见 1.20。

- **P0/P1 评估协议（2026-12-07）**：固定种子逐局评估已落地（`reset_seeds`、`eval.py`、`paired_eval.py`）。1,000 配对 A20 greedy：3M **16.25** vs 6M **16.03**（+0.22，CI −0.19..+0.61，p=0.53）；六 checkpoint 概率集成 greedy **16.10** vs 6M **+0.07**（CI −0.28..+0.41，p=0.89）、vs 3M **−0.15**（p=0.28）；sampled **15.43** vs 6M **−0.06**、vs 3M **−0.18**。**集成未过严格 gate，P3 蒸馏跳过**；confirmation pool 10777 未启用。详见 1.19。
- **AMD A20 hp40 续训（2026-12-07 21:21 起）**：从 `runs/silent_a20_3m_hp40/weights.pt`（6M）`--init`，A20、`config_3m_hp40.json`、6 小时上限，`--no-graphs --micro 4096 --token-budget 393216`；3,600–4,100 步/秒、峰值 11.3 GB。每 10M 写 `weights.pt`/`train_state.pt`，本地 watcher 每 30 分钟经 rc-tunnel 拉到 `runs/amd_checkpoints_hp40/`。首份 **10,092,544 步 A20** 已于 22:29 拉回 `0010M_10092544/`：weights 17.6 MB sha256 `4d2aef1b…`、train_state 52.3 MB sha256 `3f9457bd…`，本地 sha 与下载元数据一致，`amd_fetch.py` 已用 torch 校验 step/ascension/9,267,257 个张量；当时训练已到 **15.07M 步、3,628 步/秒**。隧道约 0.2–0.3 MB/s（单份约 4.5 分钟），后续每 10M 拉取，最终存盘后由 watcher 在实例销毁前取回。截至 23:54 训练到 **33.03M 步、3,842 步/秒、峰值 11.34 GB**；最近一轮 `forks_per_fight` 普通 **1.23**、精英 **7.18**、Boss **20.60**，fork 占比约 **30% / 32% / 34%**——精英/Boss 的树分叉采样权重仍然很高，和本机 3M hp40 的 `--every-normal 24 --every-elite 8 --every-boss 4` 相同。第二份 **20,054,016 步 A20** 已于 23:01 拉回 `0020M_20054016/`：weights sha256 `7abe5f1d…`、train_state sha256 `0c7833f3…`；本地 sha 已校验。25M 评估（25,034,752 步，200 局/档）：A20 sampled **15.11** / greedy **15.67**、0 胜；A0 sampled **27.6（1/200 胜）** / greedy **29.50**——与 6M 的 15.3 / 29.0 同水平，200 局口径未见突破。第三份 **30,015,488 步 A20** 已于 23:53 拉回 `0030M_30015488/`：weights sha256 `2e1455a0…`、train_state sha256 `67de309f…`，本地校验通过。30M 的 200 局 greedy 评估 **16.50**：vs 6M 15.67 差 +0.83（CI −0.38..+2.04，符号 p=0.34），vs 3M 16.53 差 −0.03；200 局不显著。**1,000 局复核是真实突破：30M floor 17.12**，vs 6M **+1.09**（95% CI [+0.59, +1.60]，符号 p=6.4e-5，428+/318−），vs 3M **+0.88**（CI [+0.37, +1.37]，p=1.4e-4，425+/320−）；act1 分别 +1.24/+0.80，act2 方向为正；仍 0 胜，但 floor gate 已过。**10777 独立 confirmation 也过了：30M 17.31 vs 6M 16.24，+1.07（CI [+0.57, +1.56]，p=9.5e-5）；vs 3M 16.33，+0.98（CI [+0.48, +1.48]，p=9.1e-6）**——两个独立 1,000 种子池都确认约 +1 层，act1 +1.1–1.2。死因仍是 Hexaghost/Slime Boss/The Guardian + Lagavulin，30M 最大长度 703 步（6M 485），`truncated=0`。6 小时截止约 03:21；之后每 10M 继续拉取。**30M/40M 是目前可靠 best（10777 上统计打平）。40M（40,108,032）已于 00:34 拉回**（weights sha256 `a2d6aaa2…`）：**200 局 greedy 18.12**，vs 30M **+1.62**（CI [+0.48, +2.75]，p=6.4e-4），vs 6M **+2.45**（p=6.9e-5）；act1 +2.19，Boss 死亡 46 vs 30M 的 53；`turns_max` 17、无 ≥30 回合战斗、`truncated=0`；升级 0.68、deck 22.7、遗物 5.3。40M 的 **1,000 局 greedy：777 池 floor 18.02**，vs 30M 17.12 **+0.89**（CI [+0.44, +1.35]，p=1.1e-4），vs 6M 16.03 **+1.99**，vs 3M 16.25 **+1.77**；act1 +1.16/+2.37/+2.06；仍 0 胜。1,000 局 `turns_max=17`、无 ≥30 回合战斗、`truncated=0`；升级 0.74、deck 22.8、遗物 5.22、选牌 8.29/9.01（skip 约 8%）；死因 act1 Boss 267/1000、Lagavulin 50、act2 精英 49、Champ 24。**10777 独立复核修正了 40M 的定位：40M 17.53 vs 30M 17.31，仅 +0.22（CI [−0.24, +0.70]，p=0.47，不显著）；vs 6M 16.24 +1.29（CI [+0.78, +1.80]，p=1.8e-6），vs 3M 16.33 +1.20。结论：30M/40M 统计打平在 17.1–17.5；40M 相对 30M 的 777 增益是 seed-pool-specific，不能当 40M 优于 30M 的证据；对 6M/3M 的 +1.1–1.3 才是稳健提升。** 棱镜碎片子集：40M 的 1,000 局里只有 **2 局**持有（0.2%，floor 26 vs 总体 18.02，均死于 act2 精英）；50M 的 1,000 局有 **9 局**（0.9%，floor 26 vs 总体 18.2，deck 26.8，0 胜）。样本仍太小，未发现 OOD 崩坏，也不足以证明，但不会污染整体评估；`eval.py` 已加 `prismatic` 字段。**50M（50,069,504）已于 01:14 拉回**（weights sha256 `04d39f94…`）：50M 的 train eval（200 局/档）A20 sampled **16.62** / greedy **17.48**，A0 sampled **28.80（1/200 胜）** / greedy **30.20**；A20 greedy 17.48 略低于 40M 的 200 局 18.12，可能已进入平台。50M 的 **1,000 局 greedy：floor 18.27**，vs 40M **+0.26**（CI [−0.23, +0.73]，p=0.088，接近但未显著），vs 30M **+1.15**（p=4.9e-6），vs 6M **+2.24**（p=2.9e-15）；act1 +0.22/+1.48/+2.63；0 胜。1,000 局 `turns_max=19`、无 ≥30 回合、`truncated=0`；升级 1.01、deck 22.98、遗物 5.34、选牌 8.45/9.20；prismatic 9/1000；死因 act1 Boss 268、Lagavulin 29、act2 精英 50。50M 的 10777 复核：**18.07**，vs 40M 17.53 **+0.54**（CI [+0.05, +1.02]，符号 p=0.25，不显著），vs 30M 17.31 **+0.76**（CI [+0.29, +1.24]，p=0.0039），vs 6M 16.24 **+1.83**（p=3.4e-12）；act1 +0.80/+1.04/+2.18；0 胜；`turns_max=21`、无 ≥30 回合、`truncated=0`；升级 0.91、deck 22.83、遗物 5.29；prismatic 1/1000。**50M 是当前最高，但相对 40M 只是边际提升（+0.54，符号检验不显著）；50M 相对 30M 的 +0.76 稳健；30M/40M/50M 平台仍在 17–18.3。** **60M（60,030,976）已于 02:06 拉回**（weights sha256 `e0eff69c…`、train_state sha256 `0caf8725…`）；60M 的 1,000 局 greedy：**18.40**，vs 50M 18.27 **+0.12**（CI [−0.35, +0.61]，p=0.30，不显著），vs 40M 18.02 **+0.38**（CI [−0.12, +0.88]，p=0.18，不显著），vs 6M 16.03 **+2.37**（p=5.6e-15，稳健）；0 胜；`turns_max=17`、无 ≥30 回合、`truncated=0`；升级 1.04、deck 23.01、遗物 5.33、选牌 8.32/9.25；prismatic 4/1000；死因 act1 Boss 264、Lagavulin 36、act2 精英 54。**30M–60M 都在 17–18.4 平台；60M 是最高均值，但没有显著超过 50M/40M。** 60M 的 10777 复核：**18.45**，vs 50M 18.07 **+0.39**（CI [−0.10, +0.86]，符号 p=0.0034），vs 40M 17.53 **+0.93**（p=4.5e-4），vs 30M 17.31 **+1.15**（p=3.0e-7），vs 6M 16.24 **+2.22**（p=2.5e-14）；act1 +0.24/+1.11/+1.19/+2.47，act2 +0.71/+0.46/+1.05/+1.27；0 胜。**60M 是当前最高（777 18.40 / 10777 18.45）；对 50M 的 +0.39 均值未到 +0.5 gate、CI 跨 0，但对 40M/30M/6M 稳健。** **70M（70,123,520）已于 02:46 拉回**（weights sha256 `e84aec92…`）：70M 的 1,000 局 greedy **18.60**，vs 60M 18.40 **+0.20**（CI [−0.29, +0.68]，p=0.45，不显著），vs 50M 18.27 **+0.33**（p=0.30，不显著），vs 40M 18.02 **+0.58**（CI [+0.08, +1.08]，p=0.028，显著），vs 6M 16.03 **+2.57**；0 胜；`turns_max=18`、无 ≥30 回合、`truncated=0`；升级 1.08、deck 23.11、遗物 5.44；prismatic 5/1000；死因 act1 Boss 262、Lagavulin 31、act2 精英 52。70M 的 **10777 复核 18.32**，vs 60M 18.45 **−0.14**（CI [−0.63, +0.34]，p=0.17），vs 50M 18.07 +0.25（p=0.21），vs 40M 17.53 **+0.79**（CI [+0.28, +1.28]，p=0.037），vs 6M 16.24 +2.08；act2 −0.70 vs 60M；0 胜；`turns_max=19`、无长战斗、`truncated=0`；升级 1.04、deck 22.95、遗物 5.37；prismatic 1/1000。**70M 的 777 18.60 是 seed-pool-specific；10777 上 60M（18.45）更高；60M 是当前确认 best（18.40/18.45），70M 与之打平。** **Final checkpoint 77,594,624 已于 03:22 拉回**（`0077M_77594624`，weights sha256 `d939c333…`）；6h 训练正常结束。75M train eval：A20 sampled 16.39 / greedy 17.96（200 局），A0 sampled 29.55 / greedy 30.73。**Final 1k：18.98**，vs 60M 18.40 **+0.58**（CI [+0.06, +1.09]，符号 p=0.067），vs 70M 18.60 +0.38（CI [−0.13, +0.89]，p=0.033），vs 50M 18.27 +0.71（CI [+0.18, +1.24]，p=0.014）；0 胜；`turns_max=18`、无 ≥30 回合、`truncated=0`；升级 1.27、deck 23.27、遗物 5.60、选牌 8.58/9.49；prismatic 0；死因 act1 Boss 220、Lagavulin 32、act2 精英 62。**Final 的 10777 复核：18.71**，vs 60M 18.45 **+0.26**（CI [−0.22, +0.76]，符号 p=0.796，不显著），vs 70M 18.32 +0.40（CI [−0.09, +0.89]，p=0.0069），vs 50M 18.07 +0.65（CI [+0.16, +1.15]，p=0.011）；0 胜；`turns_max=19`、无 ≥30 回合、`truncated=0`；升级 1.25、deck 23.04、遗物 5.52；prismatic 5/1000；死因 act1 Boss 261、Lagavulin 24、Collector 26。**Final 是最高点估计（777 18.98 / 10777 18.71），但相对 60M 的 +0.58/+0.26 不显著；60M（18.40/18.45）是保守确认 best。** Final（77,594,624）已本地保存，10M–70M 全部 checkpoint 也已回收到 `runs/amd_checkpoints_hp40/`；训练与评估已收尾，watcher/watchdog 于 03:35 停止，不再启动新实验。P2 对照先试了 `--init` + lr 1e-4：2M 后 train eval greedy **15.14**，明显低于 50M 的 18.27——从强 checkpoint 重开 Adam 会退化，弃用（`runs/p2_base_lr1e4`）。再试 50M 的 `train_state.pt` **`--resume`**（保留 optimizer，实际 lr 确认 1e-4）：1M train eval greedy **15.77**，而 50M 同种子首 100 是 **18.11**——仍然退化。原因不是 lr，而是本地 `--resume` 从 `resets=0` 变成 seed 1000 的新训练分布，和 AMD 实际续训不一致；**本地 2M 对照不可信，已 STOP，P2-lite 不在本地做**。P2 若要继续，应在 AMD 侧用同一环境/训练分布，从 50M train_state 起 1–2M 并保留 optimizer；本轮先把 60M/70M/final 的真实续训和 1,000 局评估做完。
- **训练指导文档（2026-12-07）**：新增 `audit/sts_rl_difficulty_analysis_2026-12-07.md`（未跟踪、未提交），把游戏机制→训练难点和外部参照（Apotheosis / Amber Eye / AlphaDefect）整理成 P1–P6 建议。评审结论：16 层墙=act1 尾部的诊断与 1.18/1.19 一致；**文档 P1（引擎 per-action 后果特征）收益最大但改变 OBS/权重继承，P2（战斗内/外分层效用）最便宜且可热启动，P3/P4 随后，P5/P6 搜索最后**。新版第 8 节补充“无限/拖延”：加**无进展回合**惩罚（不要用回合数惩罚，会误伤真无限）、把每场 `turns`/`truncated` 做成常驻指标、评估单列截断；第 9 节补充棱镜碎片：模拟器**没有屏蔽**且与官方一致，不要屏蔽，补“是否持有/异色卡比例/该子集胜率”的可观测性。详见本轮对话。
- **自动值班（2026-12-07 23:50 起）**：`automation-31f4d261-49a9-443f-93a3-8fa06ad667f4`，每 30 分钟、共 16 次（最后约 07:30）。每次检查 AMD 日志/checkpoint、拉取缺的 10M 权重、跑 200/1,000 配对评估；按文档 P2（战斗内外分层效用）与 8.3 A1/A2/A4（无进展回合惩罚、turns/truncated 指标）推进；不改 sim 核心、不提交、不删除实验代码。
- **本地评估/奖励工具（2026-12-08）**：`examples/silent_a20/eval.py` 行新增 `turns_total/turns_max/fights/upgrades/deck/relics/picked/offers/prismatic`；`train.py` 的评估行新增 `truncated/turns_mean/turns_max/long_fights`（文档 8.3 A2/A4）。`rewards.py` 加 `hp_battle_scale` / `hp_idle_scale`（默认 1.0，P2-lite 分层 HP 开关），`verify/reward_check.py` 已覆盖并通过。已准备 `config_p2_layered.json`（battle 1.0 / idle 0.5，其余同 hp40），计划从 40M 做 2M 的 baseline vs P2-lite 同 init/同预算对照；尚未启动训练。
- **A20 全对局参数/样本调优（2026-12-07）**：只改奖励参数和树分叉占比，最好的是 3M 检查点 A20 greedy **15.6**（200 局，5M 基线 14.0），A0 28.4；续训到 6M 为 15.3 / A0 29.0，已横盘，不再上 10M。最佳 A20 权重 `runs/silent_a20_3m_hp40/milestones/w0003M.pt`，6M `runs/silent_a20_3m_hp40/weights.pt`；仍 0 胜，精英/Boss 场景胜率未变。详见 1.18。无分叉对照已完成：官方口径 14.9 vs 分叉 15.6（约 1σ），n=64 口径反过来 15.14 vs 14.74，场景级几乎相同——**没有分叉干扰学习的证据，保留 `--tree-k 4`**。
- **AMD Radeon Cloud A0 训练已完成**（2026-12-06 14:52 起，20:28 抓取）：实例 `rgapi-one-click-52003-7b053882`（W7900D 48 GB × 16 核，ROCm 7.2.4 / PyTorch 2.10.0），最终 **60,030,976 步**；最终 200 局 A0 0 胜/floor 26.5（max 50）、A20 0 胜/floor 11.9（max 33）。归档 144,634 局里有 **2 个唯一胜局 + 1 个 floor 55 心脏失败**（真实初始卡组，replay 均通过）。权重/日志/归档已回收到 `runs/amd_final/`，监控任务已停止。详见 1.13/1.15。
- **本机 A0 训练已完成**：`runs/silent_a0` 跑到 30,015,488 步正常退出（18:13），最终评估 A0 0 胜/floor 23.3、A20 0 胜/floor 11.3；`--micro 256 --mem-cap 0.8` 后期约 1,400–2,100 步/秒、峰值 1.77 GB。GPU 已空闲；A0 胜率未达标，暂不切 A20。当前是狂暴模式（140 W）+ 核显；A20 基准 2,605–2,640 / update 41 s；狂暴相对游戏模式（文档 2,511 / 42.4 s）只快 4–5%，训练功耗 59–76 W、温度到 87 °C，未触及 140 W 上限，**没有为速度开狂暴的必要，游戏模式足够；在意温度/噪音可切回游戏模式，速度基本不变**。之前办公模式 + 独显直连下 A0 只有 780–835 步/秒。**2026-12-09 更新：以上 2,511/2,605 均为旧架构记录；当前新架构（modifier+draw+BC+W）在 4060 上单 iteration 403.5 步/秒（Graphs OOM→eager micro 256，rollout 29.6 s/update 295.3 s/peak 2.01 GB）；4090 全功能 4,653.1。不要把 2,511 当新架构基线。**
- **A0 → A20 衔接已验证**（详见 1.12）：新 out 用 `--init runs/silent_a0/weights.pt --ascension 20`（推荐，配 `--lr 0.0001`）；或同一 out `--resume --ascension 20`（保留优化器状态）。`--resume` 不带 `--ascension` 时沿用存档里的档位。
- **本机 A20 人类 HP 差分续训中**（2026-12-07 12:41 起）：由于 AMD 无空闲 GPU，从 `runs/silent_a20_human` 的 1,572,864 步 `--resume --steps 5000000`，约 2,000–2,500 步/秒。2,621,440 步（200 局/档）：A20 sampled 12.61 / greedy **14.26**（max 33），A0 sampled **26.76（1/200 胜）** / greedy 27.48；A20 仍 0 胜。
- 第一次 A20 基线（完整 token 路径，3.54M 步，未存盘）日志在 `runs/silent_a20_tree_k4_attempt1_dense/`；2.1M 步评估：采样 6.89 层 / 贪心 6.97 层，胜率 0。
- **停止方法**：在 `--out` 目录里放一个名为 `STOP` 的文件，它在当前 iteration 做完后存盘退出（后台进程收不到 Ctrl+C，这一点已实测）。意外断电/硬杀最多丢 1M 步（约 8 分钟）。
- **看进度**：`tail -5 runs/silent_a0/train.log`；`log.jsonl` 里带 `"eval"` 的行是评估（`asc` 区分 0/20），带 `tokens`/`micro_min` 的是每轮更新实际承载的量。
- 中断后续训：同一条命令加 `--resume`（不带 `--ascension` 会沿用存档里的档位）。
- 训练进程运行期间用 `SetThreadExecutionState` 阻止空闲睡眠。本机接电源时的空闲睡眠超时是 2 小时，GPU 满载不算用户活动。这是进程级的，不改电源计划，进程退出即失效。
- **仓库已合并**（2026-12-06）：嵌套 toolkit/sim 的 `.git` 与 bundle 在 `.git-backup/`（不要删）；sim 核心版本串由 `sim/CORE_VERSION` 记录（当前 `f456349+dirty`）。本地核心改动：**Neow 修复**、**pybind11 v2.13.6**、**`bindings/sts_env.cpp` 的 fork**、**`docs/env.md`**、**`sts_core` 的 PIC**。
- `build/recorder/stsrecorder.jar` 已重新编译并同步到 `truth/game/mods/stsrecorder.jar`，两者哈希一致，回放验证通过。
- **Linux 构建已通**（2026-12-06，魔搭 8 核 32G CPU 实例）：GCC 11.4 / Python 3.11 / pybind11 2.13.6，`sts_env_check`、`sts_rl.check_env`、4 个 Windows 存档的 Linux 重放、fork 检查全部通过；唯一修复是 `sts_core` 加 PIC（见 1.9）。训练仍按计划在 Windows 上跑。

## 3. 当前下一步：A20 战斗专项

当前建议、已确认的脚本边界和启动流程集中在 [combat_training_next_steps_2026-12-10.md](combat_training_next_steps_2026-12-10.md)。执行原则：用本轮新配置 checkpoint 起步；优先训练来自模型自身真实 vanilla A20 对局的战前状态；先核对场景覆盖和 held-out 指标，再做小预算微调；最终以固定种子完整局 paired eval 判断是否保留。现有单场训练入口尚无 elite/Boss 加权，且 `--eval-only` 不能保证每场完整结束，不能直接当最终 gate。

### 历史待办（保留记录，不代表当前建议）

以下项目来自早期 A0/P1/100M 计划，已由后续实验状态取代；命令仅供历史复现，勿视为当前待执行任务。

- **3080 Ti 100M 历史 run 已作废（配置用错）**：该 run 的 raw 数值（A0 31.4/28.7、A20 18.3/17.2）仅作存档，**不再作为基线、热启动来源或下一步依据**。下一轮不再重跑整局 100M，而转向当前 46.8M 新配置 checkpoint 的战斗专项。详见 1.25、1.28 与 `audit/3080ti_100m_training_2026-12-10.md`。
- **当前首要工作：战斗场景可学习性与专项微调**：不先开 4090 100M，也不继续堆 3080 Ti 新配置步数。先按 `audit/combat_training_next_steps_2026-12-10.md` 补齐完整 held-out 评估和 +4/pass4 指标，再做 0.5–1M 诊断；诊断通过后正式训练按 5–10M 步规划。固定评估池 777/10777 和全新 held-out D 不参与训练。
- **P2 EMA / P4 战斗可学习性（P1 之后）**：P1 集成未过 gate，P3 蒸馏跳过。下一步先做零训练的 EMA（同一 1,000 种子协议对比 single/3M/6M），再做战斗场景的 learnability 加权（`p(1-p)^3` 或按 encounter/act 分层）并重点补 act1 精英/Boss；两个候选都必须先过 1,000 局 gate，胜者再用 seed-base 10777 的 confirmation pool 复核。search 仍因 public-info determinization / C++ 改造和 replay/fork fidelity 排在后面。详见 1.19。
- **AMD 60M 已完成，0 eval 胜但归档有 2 个唯一胜局 + 1 个心脏失败**：下一步优先用 `runs/amd_final/wins/`、`act4.jsonl`、`top50.jsonl` 做自模仿/行为克隆和后期课程，而不是直接切 A20；固定 eval 200 局对 ~0.001–0.005% 的胜率样本太小。详见 1.15。
1. **本机 A0 阶段已完成（30M），但胜率未达标，暂不切 A20**：最终评估 A0/A20 均 0 胜，未满足“胜率高了切 A20”；A20 热启动命令保留如下，等 A0 胜率或 AMD 60M 对照有结论后再执行：

   ```
   python examples/silent_a20/train.py --steps 100000000 --out runs/silent_a20 \
       --ascension 20 --eval-ascensions 0,20 --init runs/silent_a0/weights.pt --lr 0.0001 --compact --micro 1024
   ```

   A20 看 `asc=20` 的评估行（A20 胜率、平均层数、心脏击杀率），同时保留 `asc=0` 行观察遗忘；与上游 Defect（144M 步、平均 19.6 层、0 胜）对比。
2. **真机回放回归**（需要 Steam 在跑）：`python -m sts_rl.report runs/silent_a0` 看抓牌和跳过率；从 `runs/` 抽 20 局 `python -m sts_rl.replay <run.json> --game`，DIFF 率 >1% 立即停下修 sim。
3. **树状复用的对照实验**：`--tree-k 1` 跑同样步数。它是样本效率手段，不提速（原因见 1.8）；有没有加快涌现只有对照能回答。运行内代理指标是 `mse_v` 对 `mse_b`（分叉节点上评论家基线与兄弟基线的均方误差，目前兄弟基线约准 3 倍）。**2026-12-07 已完成 `runs/silent_a20_3m_nofork/`：同 `config_3m_hp40.json`、同 5M 初始化、3M 步、1M/2M/3M 各 200 局。结果：官方 A20 14.9 vs 分叉 15.6（约 1σ），n=64 口径 15.14 vs 14.74，场景级精英/Boss 几乎相同；没有分叉干扰学习的证据，保留 `--tree-k 4`。详见 1.18。**
4. **可选：按战斗类型的差分间隔**（`--every-normal/--every-elite/--every-boss/--every-ooc`、`--start-gap`，已实现并测过，默认关闭）。用户的计划是普通战斗 1–3 次、精英 3–6 次、Boss 6–10 次；当前统一 16 步在后期长战斗里已接近这个范围。
5. **可选：kernel 融合**（torch.compile + `triton-windows` 3.5.1.post2x，需与 torch 2.9.1 的 Triton 3.5 对齐）。现状已是纯 GPU 时间，融合能把每样本时间再压一些；代价是第三方轮子、重编译停顿与数值变化。未做。
6. 关注抓牌：冒烟阶段贪心策略跳过率曾 100%，1.8M 步时训练对局已回到每局 2–3.5 张、跳过 1–19%。长期不回升再考虑奖励项。

## 4. 关键路径速查

| 用途 | 路径 |
|---|---|
| 模拟器源码 | `sts-lightspeed-toolkit/sim/` |
| Python 环境 | `sts-lightspeed-toolkit/`（`bindings/sts_rl/`） |
| 静默 Agent | `sts-lightspeed-toolkit/examples/silent_a20/` |
| 审查报告 | `audit/sim_audit_2026-12-05.md` |
| 卡牌对拍 | `decompile/compare_cards.py` |
| 反编译产物 | `decompile/out/`、`decompile/full_out/`、`decompile/core_out/` |
| 真机副本 | `truth/game/`，profile 在 `truth/profiles/` |
| 动作追踪 | `D:/slaythespire-ai/trace.log`（由 `STS_TRACE` 指定） |
| 训练器 | `sts-lightspeed-toolkit/examples/silent_a20/{train,tree,rollout,ppo}.py` |
| 分叉检查 | `sts-lightspeed-toolkit/verify/fork_check.py` |
| 紧凑 token 检查 | `sts-lightspeed-toolkit/verify/compact_check.py` |
| 静态路径检查 | `sts-lightspeed-toolkit/verify/static_check.py` |
| Linux 验证包 | `pack/sts_linux_check.tar.gz`（`bash sts_linux_check/linux_check.sh [--with-torch]`） |
| UCloud 4090 环境/基准 | `audit/ucloud_4090_benchmark_2026-12-09.md` |
| 当前战斗专项方案 | `audit/combat_training_next_steps_2026-12-10.md` |
| Audit 文档导航 | `audit/README.md` |
| 3080 Ti 100M 历史报告（已作废） | `audit/3080ti_100m_training_2026-12-10.md` |
| 3080 Ti 100M 报告 | `audit/3080ti_100m_training_2026-12-10.md` |
| 3080 Ti 100M 最终权重/日志 | `sts-lightspeed-toolkit/runs/silent_a20_next_3080ti/`（`weights.pt` 已纳入 git；`train_state.pt`/日志本地保留） |
| CUDA 图管理器 | `sts-lightspeed-toolkit/examples/silent_a20/graphs.py` |
| 第一次尝试（完整 token 路径，已停） | `sts-lightspeed-toolkit/runs/silent_a20_tree_k4_attempt1_dense/` |
| 本机 A0 训练（已完成 30M） | `sts-lightspeed-toolkit/runs/silent_a0/`（`train.log`、`log.jsonl`、`weights.pt`、`milestones/`） |
| AMD 60M 最终数据 | `sts-lightspeed-toolkit/runs/amd_final/`（权重、日志、144,634 局归档、`wins/`、`act4.jsonl`、`top50.jsonl`） |
| A20 阶段（待启动） | `sts-lightspeed-toolkit/runs/silent_a20/` |
| 合并前仓库备份 | `.git-backup/`（旧 `.git`、bundle、恢复说明） |
| core 版本串 | `sts-lightspeed-toolkit/sim/CORE_VERSION` |
