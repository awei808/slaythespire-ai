# AGENTS.md — 工作区约定

本工作区用于训练《杀戮尖塔 1》静默猎手的 Transformer Agent：先做进阶 0 课程训练，胜率达标后切进阶 20 微调。详细进度见 `PROGRESS.md`。

## 环境

- 根目录：`D:/slaythespire-ai`（以下路径都相对它）。
- Python 用 `sts-lightspeed-toolkit/.venv`（3.12），不要用系统 Python。
- 依赖：numpy、torch 2.9.1+cu126、cmake、ninja、setuptools。pip 走清华镜像。
- 编译需要 MSVC + Ninja；仓库里 `scripts/build.py` 的 VS 生成器找不到独立 MSVC，必须手动设环境：

```bash
export PATH="/d/MSVC/VC/Tools/MSVC/14.51.36231/bin/Hostx64/x64:/usr/bin:/bin:/c/Windows/System32:/c/Windows:$PATH"
export INCLUDE="D:/MSVC/VC/Tools/MSVC/14.51.36231/include;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/ucrt;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/um;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/shared;C:/Program Files (x86)/Windows Kits/10/Include/10.0.26100.0/winrt"
export LIB="D:/MSVC/VC/Tools/MSVC/14.51.36231/lib/x64;C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/ucrt/x64;C:/Program Files (x86)/Windows Kits/10/Lib/10.0.26100.0/um/x64"
cd /d/slaythespire-ai/sts-lightspeed-toolkit
.venv/Scripts/cmake.exe -S sim -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTS_PYTHON=ON -DPYTHON_EXECUTABLE=D:/slaythespire-ai/sts-lightspeed-toolkit/.venv/Scripts/python.exe
.venv/Scripts/cmake.exe --build build/core --parallel 16
cp build/core/sts_env*.pyd build/core/sts_replay.exe build/core/sts_env_check.exe build/core/sts_bench.exe build/core/Release/
```

- Python 3.12 必须把 `sim/pybind11` 切到 **v2.13.6**；重 clone 后要重做。
- Git Bash 会话 PATH 常坏，命令前先 `export PATH="/usr/bin:/bin:/c/Windows/System32:/c/Windows:$PATH"`。
- 给 Python 传路径一律用 `D:/...`，不要用 `/d/...`。
- **UCloud 4090（Linux，2026-12-09）**：`/workspace/slaythespire-ai-main/sts-lightspeed-toolkit`；torch 2.9.1+cu126 需补 `nvidia-cuda-cupti-cu12==12.6.80` 和 `nvidia-nccl-cu12==2.27.5`（前者缺失会报 `libcupti.so.12`），并 `apt-get install g++`。构建同 Linux（`cmake -S sim -B build/core -G Ninja -DSTS_PYTHON=ON`），产物在 `build/core`，再拷一份到 `build/core/Release`。trainer 要 `export PYTHONPATH=$PWD/bindings`。训练用 `--compact --micro 1024 --token-budget 98304 --mem-cap 0.9`，Graphs 默认开启。详细数据见 `audit/ucloud_4090_benchmark_2026-12-09.md`。

## 目录

| 路径 | 内容 |
|---|---|
| `sts-lightspeed-toolkit/sim/` | C++ 模拟器源码（已改；core 版本串在 `sim/CORE_VERSION`） |
| `sts-lightspeed-toolkit/bindings/sts_rl/` | Python VecEnv、rewards、replay、check_env |
| `sts-lightspeed-toolkit/examples/silent_a20/` | 静默 Transformer agent + config + play.py + 训练器（`train.py`、`tree.py`、`rollout.py`、`ppo.py`）；战斗专项 `human_fights.py`、`combat_env.py`、`train_combat.py` |
| `sts-lightspeed-toolkit/verify/` | 回放校验工具；`fork_check.py` 是存读档分叉的不变量检查，`combat_check.py` 检查单场场景接口 |
| `sts-lightspeed-toolkit/runs/` | 训练与评估输出（`silent_a0/`、`amd_final/`、`silent_a20_human/`、`human_bc/`、`silent_a20_combat/`） |
| `data/sts_human/` | SlayTheData A20 人类胜局（`A20runs.json` 64 MB，静默 1,591 局，清洗后 1,557 局；只有选牌/路线/血量，无战斗动作）；`fights_a20.jsonl` 是 13,211 个战前场景 |
| `sts-lightspeed-toolkit/tools/` | AMD checkpoint 下载/监控脚本（`amd_fetch.py`） |
| `.git-backup/` | 合并前 toolkit / sim 的 `.git` 与 bundle（**不要删**，已 gitignore） |
| `sts-lightspeed-toolkit/oracle/recorder/` | 真机记录器 mod（含 `Trace.java`） |
| `decompile/` | CFR 反编译产物与对拍脚本 |
| `audit/` | 审查报告 |
| `truth/` | 真机副本、profile、mod（**不要删**） |
| `audit/`、`PROGRESS.md` | 文档 |

## 常用命令

```bash
# 环境自检与吞吐
./build/core/sts_env_check.exe check 200 20 silent
./build/core/sts_env_check.exe bench 16 5 20 silent

# 重新生成静默 A20 存档（修复后的模拟器）
python -m sts_rl.replay <run.json> --log          # 仅重模拟
python -m sts_rl.replay <run.json> --game --delay 0   # 真机回放（需要 Steam 在跑）

# 动作队列追踪（可选）
STS_TRACE=D:/slaythespire-ai/trace.log python -m sts_rl.replay <run.json> --game --delay 0

# 记录器改动后必须重建并同步，否则 verify_target 拒绝启动
python -m oracle.build_recorder
cp build/recorder/stsrecorder.jar truth/game/mods/stsrecorder.jar

# 训练（PPO + 树状分叉 + 紧凑 token + CUDA Graphs）/ 续训 / 自检 / 冒烟
# 当前：A0 课程训练（评估同时看 A0/A20，评估行带 asc；--micro 256 缩小 CUDA 图池，A0 必须）
python examples/silent_a20/train.py --steps 30000000 --out runs/silent_a0 --ascension 0 --eval-ascensions 0,20 --compact --micro 256 --mem-cap 0.8
# A0 达标后切 A20：从 A0 权重热启动（新 out，建议 --lr 0.0001 微调）
python examples/silent_a20/train.py --steps 100000000 --out runs/silent_a20 --ascension 20 --eval-ascensions 0,20 --init runs/silent_a0/weights.pt --lr 0.0001 --compact --micro 1024
# 下一架构（2026-12-08；旧权重不兼容）：敌人 modifier + draw 逐牌 token + 宏观 W + 人类 OOC 软先验
# 0-30M 40% 的局敌人全属性 x5/6，30-100M 退火到 20%；评估永远 vanilla
python examples/silent_a20/train.py --steps 100000000 --out runs/silent_a20_next --ascension 20 --eval-ascensions 0,20 --modifier --bc-prior 0.05 --w-every 4 --compact --micro 512 --mem-cap 0.8 --eval-every 2000000 --eval-runs 200
# 同一 out 续训；A0 的 --micro 256 --mem-cap 0.8 必须带上，否则图池恢复 3.5 GB 会 OOM
python examples/silent_a20/train.py --resume --steps 30000000 --out runs/silent_a0 --ascension 0 --eval-ascensions 0,20 --compact --micro 256 --mem-cap 0.8
python examples/silent_a20/train.py --selftest
python examples/silent_a20/train.py --smoke --ascension 0 --eval-ascensions 0,20 --eval-every 8192 --out runs/smoke_tree
python examples/silent_a20/train.py --config examples/silent_a20/config_shaped.json --steps 20000000 --out runs/silent_a20_shaped --compact --micro 1024
# 遗物奖励版（全战斗 0.05 基础分；非 boss 遗物 0.15、boss 遗物 0.45）
python examples/silent_a20/train.py --config examples/silent_a20/config_relic.json --steps 10000000 --out runs/silent_a0_relic --ascension 0 --eval-ascensions 0,20 --init runs/silent_a0/weights.pt --lr 0.0001 --compact --micro 256 --mem-cap 0.8
# 人类数据：先跑局外 BC（卡牌/路线/营火），再从 AMD 60M 权重做 A20 人类 HP 差分微调
python examples/silent_a20/human_bc.py --data D:/slaythespire-ai/data/sts_human/A20runs.json
python examples/silent_a20/train.py --config examples/silent_a20/config_human.json --ascension 20 --eval-ascensions 0,20 --steps 5000000 --out runs/silent_a20_human --init runs/amd_final/weights.pt --lr 0.0001 --no-start-share --compact --micro 256 --mem-cap 0.8 --eval-every 1000000 --eval-runs 200
# 战斗专项：从人类 A20 胜局生成战前场景，再用单场 PPO 微调；先验证场景接口
python examples/silent_a20/human_fights.py --report
python verify/combat_check.py
python examples/silent_a20/train_combat.py --steps 5000000 --out runs/silent_a20_combat --load runs/silent_a20_human/weights.pt --n-envs 2048 --rollout 64 --micro 1024 --token-budget 98304 --seed-copies 2 --eval-every 1000000 --save-every 1000000
python verify/fork_check.py
python verify/compact_check.py
python verify/static_check.py
python verify/reward_check.py
python verify/architecture_check.py

# 停止训练（在本机唯一可靠的方式）：后台进程收不到 Ctrl+C
touch runs/silent_a0/STOP     # 它在当前 iteration 做完后存盘退出（最多等一个 iteration）
```

训练输出的读法：`train.log` 是控制台（每 5 个 iteration 一行，评估行以 `eval` 开头）；`log.jsonl` 每个 iteration 一行（`tokens`、`micro_min` 是更新实际承载的量），评估行带 `"eval"` 和 `asc`；`weights.pt` 记录 ascension，可直接给 `play.py --weights <path>` 用（必要时 `--ascension` 覆盖）；`train_state.pt` 用于续训；`milestones/` 每 10M 步一份。

## 硬性约束

1. **不要删 `.workbuddy/` 或 `truth/`**。
2. **改 sim 核心后**：重编译 → 同步 `build/core/Release/` 的 pyd/exe → 旧存档全部作废，必须重新生成；再跑真机回放回归。合并后 `sim/` 没有嵌套 `.git`，`core_version()` 读 `sim/CORE_VERSION`，改 `src/`、`include/` 或 `bindings/sts_env.cpp` 时必须同步更新该文件最后一行。
3. **不要往模型输入里加 seed / RNG 计数器 / 抽牌堆顺序**：那是开挂。策略只看 `public_view()` / observation；搜索用 chance node。
4. `no_unpick()` 已在 agent 里用，别去掉——否则策略会卡在“反复勾选同一张牌”的零成本循环里。
5. 真机回放需要 Steam 在跑、Workshop 的 ModTheSpire/BaseMod/CommunicationMod 已装；Fast Mode 已开启，不要关。
6. `control 20` 输出里的 `FAIL` 是**故意注入泄漏的对照组**，不是真泄漏；看末尾 `control 2: caught` 才是结论。真正的 `check` 是 OK。
7. 回放默认 `--delay 0`；`--delay 0.5` 只用于观看，测试时别加。
8. **只改绑定层**（`sim/bindings/sts_env.cpp`）不算核心改动：重编译后只需同步 pyd，旧存档仍有效，但要挑一局 `python -m sts_rl.replay` 确认 `reproduces: yes`。
9. **训练运行期间不要改 sim 核心**（`src/`、`include/`）：存档盖的是 core 版本，中途改会让前后存档对不上。也不要再开第二个占 GPU 的训练进程：显存只有 8 GB，GPU 更新时已到热降频边缘。
10. trainer 里 `RunningNorm` 只在一个 iteration 的**更新之后**才更新统计量。采样途中更新会让 PPO 的新旧 logp 用上不同的归一化，比值带偏差。
11. 评估只看 `log.jsonl` 里带 `"eval"` 的行（固定种子 `run_seed(777, i)`、真实初始卡组），A0/A20 用行里的 `asc` 区分。训练对局里有 40% 带开局加牌或精简卡组（`start_share` / `thin_share`），不是真实游戏，不能当胜率报。
12. **显存**：这块卡的驱动默认在显存不足时借用系统内存（慢数倍且不报错）。训练器用 `--mem-cap`（默认 0.75）给进程设上限、用 `--token-budget`（默认 98,304 样本×token）按 token 数切 micro-batch，后期 20+ 遗物时显存仍约 3 GB。A0 长局在 0.75/0.8 cap 下都可能在 rollout OOM（CUDA Graphs 私有池在 micro 512/1024 时占 3.5 GB）；**A0 用 `--micro 256 --mem-cap 0.8`**，图池按 256 捕获后显存约 3.6–4.4 GB。micro 必须在进程启动时设小，OOM 自动减半不会缩小已捕获的大图。不要每轮 `torch.cuda.empty_cache()`——实测会把 rollout 从 9 s 拖到 17–25 s。改模型前向后必须重跑 `verify/compact_check.py` 与 `verify/static_check.py`。
13. 后台训练进程收不到 Ctrl+C（实测），停它只认 `--out` 目录里的 `STOP` 文件。
14. **`--compact` 默认走 CUDA Graphs**（`graphs.py`：每种（批大小, token 布局）一张图，**每张图私有显存池**，上限 12 张）。图池不能跨图共用：按需捕获、乱序回放时共享池会破坏旧图的激活，反向直接出 NaN（2026-12-08 加 P1 per-action 特征后暴露）。静态路径里不能出现 CPU 列表索引（会同步拷到设备，捕获直接失败）、`.item()`、数据相关的形状；`RunningNorm.update` 必须原地更新（图持有缓冲区地址）。图路径与逐算子路径逐位等价，见 `verify/static_check.py`。micro 用 1024；2048 会溢出/图池 OOM（24 GB 4090 上 Graphs micro 2048 也会 OOM），4096 更慢；24 GB 4090 上 micro 1024 峰值约 4.9 GB，8 GB 本机仍按 256/512。

## 已知结论（别重复踩）

- Neow 惩罚 bug 已修：`GameContext.cpp` 里 `curHp -= curHp / 10 * 3`，不是 `curHp = curHp / 10 * 7`。
- 能力求值顺序**没有 bug**：`ApplyPowerAction` 里有 `Collections.sort(powers)`，按 `priority` 升序，加法项（5）永远先于乘法项（6/10/99）。用户已真机实测三组数据确认，与模拟器一致。
- 清单完整：遗物 181/181、事件 51/51（内部 ID ≠ 显示名，如 `BackToBasics`→“Ancient Writing”）。
- 顺序验证只能看动作队列，不能看动画；动画在 `effectList`，不影响结算顺序。
- `Env` 是纯值类型，拷贝相互独立（`GameContext::map` 已做写时复制），所以 `VecEnv.fork` 是安全的；分叉出的对局仅凭 `(seed, actions)` 就能重放，`verify/fork_check.py` 守着这条。
- 写数值代码的自检时，参考实现不能和实现出自同一个推导。GAE 的优势bug（`δ + 2f`）就是这样漏过去的，改成直接按定义求和才抓到。
- bf16 前向的 logp 舍入底约 0.0002（均值），对 clip 0.2 的 PPO 够用，不需要给输出头单独开 fp32。logp 对不上时先查归一化统计量有没有在采样途中变过。
- 本机接电源时空闲 2 小时睡眠，GPU 满载不算用户活动。长任务要自己调 `SetThreadExecutionState`（进程级，不改电源计划）。
- Git Bash 会把 `/query` 这类参数当路径转换，调 `powercfg` 等 Windows 命令前加 `MSYS_NO_PATHCONV=1`。
- **Linux 构建**：`sts_core` 必须开 `POSITION_INDEPENDENT_CODE`（`sim/CMakeLists.txt` 已设），否则静态库链进 `sts_env.so` 会报 `relocation R_X86_64_TPOFF32 ... recompile with -fPIC`；MSVC 忽略该属性，Windows 二进制不变（重编 `ninja: no work to do`），存档仍 `reproduces: yes`。GCC 11.4 / Python 3.11 / pybind11 2.13.6 已在魔搭 8 核 CPU 实例验证通过，验证包 `pack/sts_linux_check.tar.gz`。
- 默认 `config.json` **没有血量奖励**（`r_hp` 缺省 0），也没有时间成本（`r_step=0`）：防御倾向不是血奖励造成的。奖励变体：`config_shaped.json`（按幕 floor + HP + 回合成本，`r_turn = 20 * r_step` 即一回合=20步）；`config_relic.json`（在 shaped 基础上去掉 `r_elite`/`r_boss`，`r_combat=0.05` 对所有战斗给基础分，`r_relic=0.15` 非 boss 遗物、`r_boss_relic=0.45` boss 遗物）。代码里 `r_combat` 现在是所有房间的基础分，`r_elite`/`r_boss` 变成额外项（默认 config 仍保留）；新配置不设这两个额外项。
- **A0/A20 的 obs（1761 维）与 mask（146 个动作）形状完全一致**，ascension 只是 obs 里的一个数值：A0 权重可直接 `--init` 到 A20；`--resume` 不带 `--ascension` 时沿用存档里的 ascension。`StsVecEnv` 的 ascension 是整批共用的构造参数，同一进程内混合 A0/A20 需要改核心，目前没做。
- **AMD Radeon Cloud**：W7900D 实际 **48 GB**（平台标 55 GB），ROCm 7.2.4 / PyTorch 2.10.0；hipGraph 能捕获但长跑后评估会 HIP `unspecified launch failure`，**AMD 训练用 `--no-graphs --micro 4096 --token-budget 393216`**（基准 4,078–4,315 步/秒、峰值 8.4–9.4 GB，本机狂暴 2,605–2,640）。48 GB 不再有 8 GB OOM。接入用 Edge Bridge + Jupyter 的 `api/contents`/`api/terminals`，下载用 `tools/amd_fetch.py` + rc-tunnel；`/workspace` 持久化。详见 `PROGRESS.md` 1.13。
- **AMD 60M 归档有胜局**：144,634 局里 2 个唯一 seed 获胜（7 条树分叉重复），1 个 seed 到 act4 心脏失败（floor 55）；胜局都是真实初始卡组，动作 838/693 步，`sts_rl.replay` 均 `reproduces: yes`。固定 200 局 eval 看不到约 0.001–0.005% 的尾部，不能据此说“从未赢过”；数据在 `runs/amd_final/wins/`、`act4.jsonl`、`top50.jsonl`。
- 本机显卡实为 **RTX 4060 Laptop 8 GB**（不是 4070）。同款 4-iteration A20 基准：**游戏模式 + 独显直连 2,511 步/秒 / 42.4 s**（文档记录）；**办公模式 + 独显直连 873–891 步/秒 / 128–130 s**；**狂暴模式 + 关闭独显直连 2,605–2,640 步/秒 / 41 s**（2026-12-06 13:07 重测）。狂暴相对游戏只快 4–5%；训练时 GPU 实际功耗 59–76 W，未接近 140 W 上限（也基本没超过游戏模式的 80 W），瓶颈是 CPU 发射/overhead，不是 GPU 功耗——**不必为速度开狂暴模式，游戏模式足够**；关闭独显直连/关后台/重启对显存的收益更直接。AMD W7900D（48 GB，gfx1100）能跑（纯 ATen，无自定义 kernel；ROCm 6.0–7.2 支持 gfx1100、bf16、hipGraph），但峰值只约本机 1.9×，负载是 overhead-bound，**不值得为速度迁移**；48 GB 只对 micro 2048/4096 有意义。详见 `PROGRESS.md` 1.11/1.12。**2026-12-09 修正：2,511/2,605 是旧架构记录（pre-P1，无 draw/modifier/BC/W）；当前新架构在 4060 上单 iteration 403.5 步/秒（Graphs OOM→eager micro 256，rollout 29.6 s/update 295.3 s/peak 2.01 GB），与新架构 4090 全功能 4,653.1 步/秒（update 23.6 s/rollout 4.7 s/peak 4.96 GB）不可直接比；新架构 vanilla A20 在 4090 上 Graphs micro 1024 为 5,105.9 步/秒。详见 `PROGRESS.md` 1.23。**

## 当前状态

- **下一架构已实现（2026-12-08）**：每局敌人整体 ×5/6 的 `modifier`（`--modifier`，40%→20% 退火、评估 vanilla）、draw pile 逐牌 token（dense 194）、宏观 W 读出（`--w-every`，辅助 MSE、body detach）、人类 OOC 软先验（`--bc-prior`，卡牌+营火，`beta*log p` 无硬 mask）。`verify/architecture_check.py` 与 `compact/static/fork/combat/reward_check` 全过；`train.py --smoke --modifier --bc-prior 0.05 --w-every 1` 跑通。旧权重不兼容新 token 布局，需从零训练。详见 `PROGRESS.md` 1.22。
- **审查修正（2026-12-08）**：派生数值（Suck 回血、SMASH 格挡）不再二次 ×5/6；SURROUNDED+modifier 的意图=实际；modifier 局不进归档、不计真实统计、`--game` 拒绝；`train_state.pt` 保存 `opt_w`/`modifier`。详见 `PROGRESS.md` 1.22。
- **CUDA Graphs 回退修正（2026-12-09）**：真实 A20 rollout 有 19 种 compact 布局；`GraphedPolicy` 原先把第 5 种回退成 194-token `MAX_KEEP` 图，8 GB + `--mem-cap 0.8` 下捕获即 OOM；`train.py` 的 OOM 重试又不清 graphs，micro 到 64 后静默死循环。现在无匹配布局走 eager；OOM 时清空/丢弃 graphs 并打印后重试，eager 再 OOM 才减半 micro，最多 6 次、下限抛错。本机 8 GB 单 iteration（2048×64、compact、micro 512、modifier+bc-prior+W）实测：rollout 29.6 s、update 295 s（自动降到 micro 256 eager）、peak 2.01 GB，weights/train_state/archive 正常；`static_check`/`compact_check`/selftest 全过。AMD 仍用 `--no-graphs --micro 4096 --token-budget 393216`，先跑 `--steps 131072 --eval-runs 1` 单 iteration smoke 再开 100M。
- **UCloud 4090 基准（2026-12-09）**：全功能（modifier+BC+W）4 轮 **4,653.1 步/秒**、update 23.6 s、rollout 4.7 s、峰值 4.96 GB；原版新模型 Graphs micro 1024 **5,105.9 步/秒**。100M 约 6 h（含评估 7–8 h）。micro 1024 是 Graphs 安全上限，2048 会在 24 GB 上 OOM；micro 4096 更慢。详见 `PROGRESS.md` 1.23 和 `audit/ucloud_4090_benchmark_2026-12-09.md`。
- 仓库已合并为单一根仓库（2026-12-06）：toolkit 与 sim 的嵌套 `.git` 备份在 `.git-backup/`，根仓库跟踪全部源码；`core_version()` 改读 `sim/CORE_VERSION`，当前为 `f456349+combat-scenario+action-facts+enemy-modifier+derived-fix`。
- **本机 A0 训练已完成**：`runs/silent_a0` 跑到 30,015,488 步正常退出（2026-12-06 18:13），最终评估 200 局/档：A0 0 胜/floor 23.3，A20 0 胜/floor 11.3；`--micro 256 --mem-cap 0.8` 后期约 1,400–2,100 步/秒、峰值 1.77 GB。GPU 已空闲；A0 胜率未达标，暂不切 A20。第一次 A20 基线（完整 token 路径，3.54M 步，未存盘）日志在 `runs/silent_a20_tree_k4_attempt1_dense/`。
- **AMD Radeon Cloud A0 训练已完成**：最终 **60,030,976 步**；最终 200 局 A0 0 胜/floor 26.5（max 50）、A20 0 胜/floor 11.9（max 33）。归档 144,634 局里有 **2 个唯一胜局 + 1 个 floor 55 心脏失败**（真实初始卡组，replay 均通过）；固定 200 局 eval 的 0 胜与约 0.001–0.005% 的胜率一致。权重/日志/归档在 `runs/amd_final/`（`wins/`、`act4.jsonl`、`top50.jsonl`、`episodes.jsonl`），监控任务已停止。详见 `PROGRESS.md` 1.15。
- **人类数据与局外 BC（2026-12-06）**：`data/sts_human/A20runs.json` 有 1,557 局干净静默 A20 胜局；`examples/silent_a20/human_bc.py` 在 80/10/10 按局切分上得到卡牌 test top1 66.7%/top3 97.5%、路线 50.5%/84.8%、营火 72.6%；模型在 `runs/human_bc/`。数据没有战斗动作，局内只能用 HP/结果差分强化学习。
- **A20 人类 HP 差分微调已完成 5,111,808 步**：`runs/silent_a20_human`，从 `runs/amd_final/weights.pt` 热启动，`config_human.json` 加 `r_human_hp=0.2` 和 56 层人类 HP 表；`--no-start-share` 保证真实初始卡组。评估趋势：1M A20 sampled/greedy 12.54/13.19 → 2.62M 12.61/**14.26** → 3.67M 12.94/13.93 → 4.59M 13.97/13.88 → **5.11M 最终 greedy 14.0**（max 33，0 胜）；A0 greedy 24.98（60M 基线）→ 28.6，2.62M 曾出现 1/200 胜。A20 进入 14 层平台，死因集中 Lagavulin/Three Sentries/Gremlin Nob/Slime Boss/Hexaghost。路线分布与人类接近，差距在战斗掉血（第 6 层 HP 0.24 vs 人类 0.70）；下一步优先做逐场战斗资源效率，而不是继续堆 PPO 步数。AMD 迁移包 `runs/silent_a20_human/amd_transfer_1572864.tar.gz` 仍可用 `--resume`。
- **战斗专项已完成第一轮（2026-12-07）**：新增 `CombatScenario` / `Env.start_combat` / `VecEnv.set_combat_scenarios`，单场 episode 在战斗结束即终止；`human_fights.py` 生成 13,211 个人类战前场景（act1 283/act2 2,051/act3 8,472/act4 2,405），`ai_fights.py` 生成最多 120,000 个 AI 自己战前场景（act1 109,416/act2 10,584，人类只给同 encounter+act 的 HP 基线）。人类场景训练 1M 后完整对局 floor 12.4（分布不匹配）；AI 场景 50k/120k 训练在 500k 最佳，120k 500k 完整 A20 200 局 **floor 14.4 ± 6.2**（基线 14.0），act1 掉血 **12.11 vs 12.6**、act2 **18.40 vs 19.81**，仍 0 胜；hybrid（act1/2 战斗策略、act3+ 原策略）14.5 ± 6.2。最佳权重 `runs/silent_a20_combat_ai_120k/w0524k.pt`，`verify/combat_check.py` 守场景接口。下一步应做每场随机 RNG/更大 seed 覆盖和精英/Boss 加权，而不是继续加场景数。
- 本机 2026-12-06 13:04 重启后是狂暴模式（140 W）+ 独显直连关闭：A20 基准 2,605–2,640 步/秒、update 41 s；游戏模式 + 独显直连的记录是 2,511 / 42.4 s，狂暴只快 4–5%；训练功耗 59–76 W，**不必为速度开狂暴，游戏模式足够**。A0 用 `--micro 256 --mem-cap 0.8` 避免 8 GB OOM。
- 树状复用是样本效率手段，不提速（结构性原因见 `PROGRESS.md` 1.8）；它是否加快涌现需要 `--tree-k 1` 对照。紧凑 token + CUDA Graphs 是精确优化（约 2.4 倍于最初的完整路径），已验证逐位等价。
