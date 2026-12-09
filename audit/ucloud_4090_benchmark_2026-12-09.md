# UCloud 4090：环境修复与训练基准（2026-12-09）

## 0. 结论

- UCloud 4090 实例已能完整训练下一架构（`--modifier --bc-prior 0.05 --w-every 4`），并跑通 4 个 iteration 的稳定性测试。
- **全功能 4 轮平均 4,653.1 步/秒**（update 23.59 s、rollout 4.73 s、峰值显存 4.96 GB）。100M 步纯训练约 **6.0 小时**，加每 2M 一次 200 局评估约 **7–8 小时**。
- 新架构 vanilla A20（不启用 modifier/BC prior/W）Graphs + micro 1024 为 **5,105.9 步/秒**，峰值 4.93 GB；这是当前 4090 上最快的稳定配置。
- **2,511 / 2,605 步/秒是旧架构在 4060 上的记录**，不是当前新架构的基线。当前新架构在 4060 上单 iteration 为 **403.5 步/秒**（Graphs OOM 后 eager micro 256），两者不可直接比。
- 4090 的瓶颈不是显存容量、带宽或模拟器，而是 **update 里大量小批量 forward/backward + 图外 PPO loss/优化器 + Python/发射开销**；rollout 则是单线程 Python + 每步 GPU 同步。

## 1. 平台

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090，24,564 MiB，sm_89，max SM 3105 MHz，450 W |
| CPU / RAM | 14 vCPU / 64 GB |
| 系统 | Ubuntu 22.04（NGC 容器），driver 570.153.02 |
| Python | 3.12（`/usr/local/miniconda3/envs/py312`） |
| torch | 2.9.1+cu126，CUDA 12.6 |
| 仓库 | `/workspace/slaythespire-ai-main` |
| 磁盘 | 50 GB，约 41 GB 可用 |

## 2. 环境问题与修复

### 2.1 `import torch` 报 `libcupti.so.12`（不是 libcups）

终端字体把 `libcupti` 显示得像 `libcups`，一度排查错方向。根因是之前一次 `pip install --force-reinstall` 被中断，torch 的 pip NVIDIA 依赖没装全。修复：

```bash
pip install --force-reinstall --no-deps --no-cache-dir \
  /workspace/torch-2.9.1+cu126-cp312-cp312-manylinux_2_28_x86_64.whl
pip install nvidia-cuda-cupti-cu12==12.6.80 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2.2 `libtorch_cuda.so: undefined symbol: ncclGroupSimulateEnd`

系统 NCCL 太旧，torch 2.9.1 需要 NCCL 2.27.5：

```bash
pip install nvidia-nccl-cu12==2.27.5 -i https://pypi.tuna.tsinghua.edu.cn/simple
```

修复后 `torch.cuda.is_available()` 为 True，设备名 RTX 4090，capability (8, 9)。

### 2.3 缺 `g++`

容器只有 `gcc`，`/usr/bin/g++` 不存在，CMake 报 `No CMAKE_CXX_COMPILER could be found`：

```bash
apt-get install -y g++
```

### 2.4 编译模拟器

```bash
cd /workspace/slaythespire-ai-main/sts-lightspeed-toolkit
cmake -S sim -B build/core -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTS_PYTHON=ON \
  -DPYTHON_EXECUTABLE=/usr/local/miniconda3/envs/py312/bin/python
cmake --build build/core --parallel 14
```

Linux 产物直接在 `build/core/`：`sts_env.cpython-312-x86_64-linux-gnu.so`、`sts_env_check`、`sts_bench`、`sts_replay`。Python 层默认找 `build/core/Release`，所以同步一份：

```bash
mkdir -p build/core/Release
cp build/core/sts_env*.so build/core/sts_env_check build/core/sts_bench build/core/sts_replay build/core/Release/
```

### 2.5 trainer 的 `PYTHONPATH`

云端没有 editable install，`train.py` 只把 `examples/silent_a20` 加进 `sys.path`，需要手动加 `bindings`：

```bash
export PYTHONPATH=$PWD/bindings
```

### 2.6 人类 BC 权重

`runs/human_bc` 原本不存在，`--bc-prior` 会失败。已从本机上传：

- `runs/human_bc/card.pt`（2.4 MB，MD5 `9a8ebcc4b10f25ed622e7cff5ae5057c`，与本地一致）
- `runs/human_bc/campfire.pt`
- `runs/human_bc/route.pt`
- `runs/human_bc/metrics.json`

`card.pt` 已用 `torch.load` 校验，包含 `card` / `relic` / `state`。

### 2.7 未安装的 pip NVIDIA 包

`nvidia-cuda-runtime`、`cublas`、`cufft`、`curand`、`cusolver`、`cusparse`、`nvrtc`、`nvtx`、`nvjitlink`、`cufile` 仍未装；torch 通过系统 CUDA 12.6 的库运行，4 轮训练已验证。若后续遇到某个算子缺库，再按 torch wheel 的 METADATA 版本补齐。

## 3. 构建与自检

```bash
./build/core/sts_env_check check 200 20 silent
# determinism + slot reuse: 200 games
# thread parity: 200 games on 8 threads
# clone: 1453 clones; hidden-state perturbation: 1455 states
# OK

./build/core/sts_env_check bench 16 5 20 silent
# steps_per_s=2,247,752, games_per_s=45,939.9
```

原生模拟器 2.25M 步/秒（16 线程），所以训练时的模拟器本身不是瓶颈。

## 4. 训练基准

方法：A20，2048 envs × 64 steps = 131,072 步/iteration；`--compact`；每个配置连续跑 4 个 iteration（micro 4096 与 Graphs micro 2048 只跑 1 个，因为前者更慢、后者 OOM）。指标取 `log.jsonl` 的 `sps`、`rollout_s`、`update_s`、`peak_gb`。

| 配置 | 步/秒 | update | rollout | 峰值 |
|---|---:|---:|---:|---:|
| 原生 C++ 模拟器（16 线程） | 2,247,752 | — | — | — |
| 新架构 vanilla，Graphs，micro 1024，`--mem-cap 0.9`，4 it | **5,105.9** | 20.94 s | 4.75 s | 4.93 GB |
| 新架构 vanilla，无 Graphs，micro 2048，4 it | 4,508.8 | 24.83 s | 4.27 s | 7.45 GB |
| 下一架构全功能，Graphs，micro 1024，4 it | **4,653.1** | 23.59 s | 4.73 s | 4.96 GB |
| 新架构 vanilla，无 Graphs，micro 4096，1 it | 4,196.2 | 26.39 s | 4.84 s | 13.49 GB |
| 新架构 vanilla，Graphs，micro 2048，1 it | OOM 回退 3,933.0 | 28.50 s | 4.82 s | 7.43 GB |

“全功能”= `--modifier --bc-prior 0.05 --w-every 4`。对比 vanilla，全功能 update 多 2.65 s（约 12.7%）：modifier 局战斗更长、token 略多，其余来自 BC prior 的 logits 修正与每 4 轮一次的 W 更新；rollout 基本不变。

训练期间 GPU 采样（`nvidia-smi dmon -s u`，无 Graphs 4 it）：**平均 SM 利用率 83.8%，峰值 98%**。注意 `nvidia-smi` 的 utilization 只表示“有 kernel 在跑”的时间比例，不代表 tensor core 占用率；小 kernel 很多时它也会显得很高。

## 5. 瓶颈分析

### 5.1 update 是主项，rollout 不是

全功能一次 iteration 约 28.3 s，其中 update 23.59 s（83%）、rollout 4.73 s（17%）。模拟器本身 131,072 步只需约 0.06 s（2.25M 步/秒），所以 rollout 的 4.7 s 几乎全是 Python 逻辑与 GPU 同步。

### 5.2 update：384 个小 micro-batch + 图外 PPO loss

`ppo.update` 的结构（`examples/silent_a20/ppo.py`）：

- 3 epochs × 16 minibatches（`minibatch=8192`）；
- 每个 minibatch 再按 `micro=1024` 和 `token-budget=98304` 切成 8 个 micro-batch（重状态会更小）→ **约 384 次 forward/backward**（Graphs 已把模型 fwd+bwd 捕获成图）；
- 每个 minibatch 做一次 `clip_grad_norm_` 与 `opt.step()`（48 次 AdamW）。

模型 4.34M 参数、d_model 256、4 层；主计算是 4 层 Transformer（compact 约 45–60 token，FFN d256→1024→256），`pi` 的 146 维线性很小。`PlayHead`/`PotionHead` 的 eager 路径只对合法动作打分；**静态图路径**为了固定形状会为所有槽位打分（play 50、potion 30），这是图路径的固定浪费，但相对 Transformer 很小。真正的固定开销是 **每个 micro 的图外 PPO loss / advantage / BC prior / 索引**：384 个 micro、每个 1024 样本，tensor 小、kernel 多，Python/发射占比高。

### 5.3 CUDA Graphs 覆盖 fwd+bwd，图外是 PPO loss/clip/优化器

PyTorch 的 `make_graphed_callables` 会把 `StaticPolicy` 的**前向和反向**都捕获成图（官方文档：forward 追加 backward 节点，backward 走 CUDA graph）；模型 fwd/bwd 的发射开销已经被图消掉。图外仍是 `Categorical` / ratio / clip / value / entropy / BC prior、`clip_grad_norm_`、AdamW 和索引；这些是 384 个小 micro 的逐算子/Python 开销。Graphs 相对无 Graphs 只快约 13–16%，说明剩余时间主要是模型 kernel 本身（小 GEMM/注意力/逐元素）与图外 loss/优化器，而不是“backward 没进图”。

图池按（批大小, token 布局）私有：micro 1024 时峰值约 4.9 GB，稳定；micro 2048 时最大布局的私有池在 24 GB 上仍会 OOM（上面那行“Graphs micro 2048”就是捕获阶段 OOM，随后回退 micro 1024 eager）。micro 4096 虽然显存够（13.5 GB），但 update 更慢（26.4 s），没有收益。

### 5.4 rollout：单线程 Python + 64 次同步

rollout 每 tick 要做：

- `np.unique(tree.node)`、`token_keep`、`tree.plan`（CPU/numpy）；
- 对去重后的状态做一次 forward；
- `dist.sample()`、`logp/v` 取回 CPU、`env.step`（C++，pybind）；
- 分叉、`context(v.obs)`、`info["episodes"]` 处理。

64 个 tick 串行，每个 tick 都有一次 GPU→CPU 同步；4.73 s / 64 ≈ 74 ms/tick。GPU 在每个 tick 里只干几毫秒，其余是 Python 发射、numpy、C++ 调用与同步。

### 5.5 不是瓶颈的东西

- **显存容量**：24 GB 上峰值不到 5 GB，容量不是限制。8 GB 上才是限制：图池 OOM → 丢 Graphs → eager micro 256，直接掉到 403 步/秒。
- **显存带宽**：4090 约 1 TB/s；模型/激活 <5 GB，小张量为主，带宽不是限制。
- **PCIe**：每 iteration H2D 约 2.8 GB（obs 8192×1761×4 × 48 minibatch 量级），20 s 内约 140 MB/s，远低于 PCIe 4.0 x16。
- **NCCL / 多卡通信**：单卡训练，NCCL 只是被链接；装 2.27.5 是为了符号，不是通信瓶颈。
- **功耗/温度**：本次没有采到训练中的 power 曲线；模型小、kernel 短，不像 4060 那样接近功耗墙。4060 的实测是 59–76 W（140 W 上限），4090 这里没有证据说是功耗限制。

### 5.6 4060 的 403 与旧记录 2,511 的区别

- **2,511 / 2,605–2,640**：旧架构（无 modifier / draw-pile token / BC prior / W，pre-P1），compact + Graphs + micro 1024，4060 上的记录。
- **403.5**：当前新架构（modifier + draw token + BC prior + W），4060 8 GB 上 Graphs 捕获 OOM，丢弃 Graphs 后 eager、micro 自动降到 256；rollout 29.6 s、update 295.3 s、峰值 2.01 GB。
- 所以 403 不是“4060 硬件退化”，而是**新架构 + 8 GB 图池 OOM 后的降级路径**；2,511 也不是同一模型的基线。
- 4090 全功能 4,653.1 相对 4060 当前新架构 403.5 是 **11.5×**；相对旧架构 4060 记录 2,511 是 **1.85×**（但模型更重，不是同口径）。

## 6. 推荐训练命令

```bash
cd /workspace/slaythespire-ai-main/sts-lightspeed-toolkit
export PYTHONPATH=$PWD/bindings

python examples/silent_a20/train.py \
  --steps 100000000 \
  --out runs/silent_a20_next \
  --ascension 20 --eval-ascensions 0,20 \
  --modifier --bc-prior 0.05 --w-every 4 \
  --compact --micro 1024 --token-budget 98304 --mem-cap 0.9 \
  --eval-every 2000000 --eval-runs 200
```

- **保持 Graphs 默认开启**，micro 用 **1024**；不要用 micro 2048（图池 OOM）或 4096（更慢）。
- 停止：`touch runs/silent_a20_next/STOP`（后台进程收不到 Ctrl+C）。
- 100M 纯训练约 6.0 h；加评估约 7–8 h（100M / 4,653.1 = 21,491 s ≈ 5.97 h）。
- 云端磁盘剩约 41 GB，足够 100M 的归档/检查点；如果长期跑，注意 `episodes.jsonl` 增长。

## 7. 云端产物

| 用途 | 路径 |
|---|---|
| 仓库 | `/workspace/slaythespire-ai-main/sts-lightspeed-toolkit` |
| 构建 | `build/core/`（Release 同步一份） |
| 无 Graphs 4 it | `runs/bench4090_4it/`、`/workspace/bench4090_4it.log` |
| Graphs 4 it | `runs/bench4090_g4it/`、`/workspace/bench4090_g4it.log` |
| 全功能 4 it | `runs/bench4090_next4/`、`/workspace/bench4090_next4.log` |
| 人类 BC | `runs/human_bc/` |
| GPU 采样 | `/workspace/gpu_dmon.log` |

## 8. 遗留

- `data/sts_human` 未上传；只影响重新训练 `human_bc.py`，不影响本次 `--bc-prior` 训练。
- pip NVIDIA 包未补齐（见 2.7）；目前由系统 CUDA 12.6 兜底，4 轮训练已验证。若长训出现缺库，再补 `nvidia-cublas-cu12==12.6.4.1` 等。
- 24 GB 显存对当前 4.34M 参数模型明显富余；继续买更大 GPU（A100/H100）不会按比例提速。要提速优先：更快的单核 CPU、减少图外 PPO loss/索引/优化器开销（micro 2048 若可行、`torch.compile`）、降低静态图路径的固定槽位打分（play 50/potion 30）或改混合路径；146 维 `pi` 线性本身不是主因。
