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

## 目录

| 路径 | 内容 |
|---|---|
| `sts-lightspeed-toolkit/sim/` | C++ 模拟器源码（已改；core 版本串在 `sim/CORE_VERSION`） |
| `sts-lightspeed-toolkit/bindings/sts_rl/` | Python VecEnv、rewards、replay、check_env |
| `sts-lightspeed-toolkit/examples/silent_a20/` | 静默 Transformer agent + config + play.py + 训练器（`train.py`、`tree.py`、`rollout.py`、`ppo.py`） |
| `sts-lightspeed-toolkit/verify/` | 回放校验工具；`fork_check.py` 是存读档分叉的不变量检查 |
| `sts-lightspeed-toolkit/runs/` | 训练与评估输出（`silent_a0/` 是当前 A0 课程训练；`silent_a20/` 是待启动的 A20 阶段） |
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
# 同一 out 续训；A0 的 --micro 256 --mem-cap 0.8 必须带上，否则图池恢复 3.5 GB 会 OOM
python examples/silent_a20/train.py --resume --steps 30000000 --out runs/silent_a0 --ascension 0 --eval-ascensions 0,20 --compact --micro 256 --mem-cap 0.8
python examples/silent_a20/train.py --selftest
python examples/silent_a20/train.py --smoke --ascension 0 --eval-ascensions 0,20 --eval-every 8192 --out runs/smoke_tree
python examples/silent_a20/train.py --config examples/silent_a20/config_shaped.json --steps 20000000 --out runs/silent_a20_shaped --compact --micro 1024
python verify/fork_check.py
python verify/compact_check.py
python verify/static_check.py
python verify/reward_check.py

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
14. **`--compact` 默认走 CUDA Graphs**（`graphs.py`：每种（批大小, token 布局）一张图，共用显存池，上限 12 张）。静态路径里不能出现 CPU 列表索引（会同步拷到设备，捕获直接失败）、`.item()`、数据相关的形状；`RunningNorm.update` 必须原地更新（图持有缓冲区地址）。图路径与逐算子路径逐位等价，见 `verify/static_check.py`。micro 用 1024；2048 会溢出到系统内存反而变慢。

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
- 默认 `config.json` **没有血量奖励**（`r_hp` 缺省 0），也没有时间成本（`r_step=0`）：防御倾向不是血奖励造成的。奖励变体在 `config_shaped.json`（按幕权重 + 回合成本，`r_turn = 20 * r_step` 即一回合=20步），用 `--config` 跑，默认行为不变。
- **A0/A20 的 obs（1761 维）与 mask（146 个动作）形状完全一致**，ascension 只是 obs 里的一个数值：A0 权重可直接 `--init` 到 A20；`--resume` 不带 `--ascension` 时沿用存档里的 ascension。`StsVecEnv` 的 ascension 是整批共用的构造参数，同一进程内混合 A0/A20 需要改核心，目前没做。
- **AMD Radeon Cloud**：W7900D 实际 **48 GB**（平台标 55 GB），ROCm 7.2.4 / PyTorch 2.10.0；hipGraph 能捕获但长跑后评估会 HIP `unspecified launch failure`，**AMD 训练用 `--no-graphs --micro 4096 --token-budget 393216`**（基准 4,078–4,315 步/秒、峰值 8.4–9.4 GB，本机狂暴 2,605–2,640）。48 GB 不再有 8 GB OOM。接入用 Edge Bridge + Jupyter 的 `api/contents`/`api/terminals`，下载用 `tools/amd_fetch.py` + rc-tunnel；`/workspace` 持久化。详见 `PROGRESS.md` 1.13。
- 本机显卡实为 **RTX 4060 Laptop 8 GB**（不是 4070）。同款 4-iteration A20 基准：**游戏模式 + 独显直连 2,511 步/秒 / 42.4 s**（文档记录）；**办公模式 + 独显直连 873–891 步/秒 / 128–130 s**；**狂暴模式 + 关闭独显直连 2,605–2,640 步/秒 / 41 s**（2026-12-06 13:07 重测）。狂暴相对游戏只快 4–5%；训练时 GPU 实际功耗 59–76 W，未接近 140 W 上限（也基本没超过游戏模式的 80 W），瓶颈是 CPU 发射/overhead，不是 GPU 功耗——**不必为速度开狂暴模式，游戏模式足够**；关闭独显直连/关后台/重启对显存的收益更直接。AMD W7900D（48 GB，gfx1100）能跑（纯 ATen，无自定义 kernel；ROCm 6.0–7.2 支持 gfx1100、bf16、hipGraph），但峰值只约本机 1.9×，负载是 overhead-bound，**不值得为速度迁移**；48 GB 只对 micro 2048/4096 有意义。详见 `PROGRESS.md` 1.11/1.12。

## 当前状态

- 仓库已合并为单一根仓库（2026-12-06）：toolkit 与 sim 的嵌套 `.git` 备份在 `.git-backup/`，根仓库跟踪全部源码；`core_version()` 改读 `sim/CORE_VERSION`，仍返回 `f456349+dirty`。
- **本机 A0 训练**：`runs/silent_a0`，已过 ~10M 步；`--micro 256 --mem-cap 0.8`，约 1,200–1,900 步/秒。第一次 A20 基线（完整 token 路径，3.54M 步，未存盘）日志在 `runs/silent_a20_tree_k4_attempt1_dense/`。
- **AMD Radeon Cloud A0（当前主训练）**：实例 `rgapi-one-click-52003-7b053882`（W7900D 48 GB × 16 核，ROCm 7.2.4 / PyTorch 2.10.0），60M 步。带图在 2.1M 评估时 HIP 崩溃；改为 `--no-graphs --micro 4096 --token-budget 393216` 后从 1,048,576 续训到 4.19M：3,843–4,105 步/秒、峰值 9.37 GB；3.145M 评估 A0 9.82/11.13、A20 6.69/6.93。8h 自动销毁（22:45），剩 10 积分，`/workspace` 持久化；每 20 分钟用 `tools/amd_fetch.py` 下载 checkpoint 到 `runs/amd_checkpoints/`。详见 `PROGRESS.md` 1.13。
- 本机 2026-12-06 13:04 重启后是狂暴模式（140 W）+ 独显直连关闭：A20 基准 2,605–2,640 步/秒、update 41 s；游戏模式 + 独显直连的记录是 2,511 / 42.4 s，狂暴只快 4–5%；训练功耗 59–76 W，**不必为速度开狂暴，游戏模式足够**。A0 用 `--micro 256 --mem-cap 0.8` 避免 8 GB OOM。
- 树状复用是样本效率手段，不提速（结构性原因见 `PROGRESS.md` 1.8）；它是否加快涌现需要 `--tree-k 1` 对照。紧凑 token + CUDA Graphs 是精确优化（约 2.4 倍于最初的完整路径），已验证逐位等价。
