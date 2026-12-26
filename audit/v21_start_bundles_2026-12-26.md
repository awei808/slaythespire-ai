# 训练初始牌组随机组合（start_bundles，2026-12-26）

> 按用户 2026-12-26 要求，在训练对局中按 seed 随机向初始牌组加入指定组合；只改训练，评估仍是真实初始牌组。改动落在绑定层 `sim/bindings/sts_env.cpp` 与 Python 训练配置/包装层，未改 `sim/src`、`sim/include`，`sim/CORE_VERSION` 不变。当前最佳整局权重仍是 2026-12-24 的 20M 两 seed 权重（旧配置 SHA256 `ffd0c266…` 训练得到）；新训练使用下列更新后的锁定配置。

## 1. 规则与配置

- 新增 `config_v21_full.json` / `config_v21_full_cards_progress.json` 的 `training` 键：
  - `"start_bundles"`：四组卡牌（按 `native.CARD_NAMES` 精确英文名；括号内为官方简中名）：
    1. `["Acrobatics", "Tactician", "Reflex"]`（杂技 + 战术大师 + 本能反应）
    2. `["Footwork", "Blur"]`（灵动步法 + 残影）
    3. `["Grand Finale", "Backflip"]`（华丽收场 + 后空翻）
    4. `["Catalyst", "Deadly Poison", "Noxious Fumes"]`（催化剂 + 致命毒药 + 毒雾）
  - `"start_bundle_share": 1.0`：每个训练 run 均从四组中等概率选一组加入初始牌组（未升级）。
- 选择机制：由 run seed 通过独立盐 `START_BUNDLE_SALT = 0x2545f4914f6cdd1d` 决定；与 `start_share`、`thin_share`、`modifier_share` 的随机流独立，不改变这些既有选项的行为。选中的牌追加在既有 `start_share` 额外牌之后；`start_share=0.28`、`start_max=6`、`thin_share=0.12` 等原值保持不变。
- 配置缺省（未写这两个键的旧配置/单变量变体）等价于无 bundle、share=0，行为与改动前完全一致；`--no-start-share` 会把 bundle share 置 0（真实初始牌组）。
- 记录与隔离：牌组 IDs 照旧写入 episode 的 `start_cards`；这些 run 不是真实游戏，**不进 archive、不进入 `RunStats`/`stats.json`、不参与真实评估**。评估环境 `train.py` 不传 start bundles，始终真实初始牌组。
- 配置哈希（2026-12-26）：
  - `config_v21_full.json`：旧 `ffd0c26677506cf2829cdbb9c2e74c70773f3f7e02c15a87c6ed68980fe7610c`（1967 B）→ 新 `a43e5ecf45f60290464968f5d1b744c5d358024e1cf38e51dbc487264ecb831d`（2179 B）。
  - `config_v21_full_cards_progress.json`：旧 `0153f4e27f29761900ec60d73458eea5dc98042fbe6e52dd22086d95915fcd1b`（1966 B）→ 新 `9a99e4ec16d7fffbf815aa4f9a758718ee4965f6265a010527302917d174a1cf`（2178 B）；两份配置仍只差 `r_cards_need_progress`。
  - `v21_inputs_manifest.json` 已更新上述两项的 SHA256/大小（在 gitignore 的 `data/` 内）。

## 2. 实现文件

- `sts-lightspeed-toolkit/sim/bindings/sts_env.cpp`：`VecEnv` 新增 `startBundles`、`startBundleShare`，pybind `start_bundles`/`start_bundle_share` 参数；三条 reset 路径（显式 reset、in-step auto reset、seed-pool auto reset）统一调用 `startCardsFor(seed, character)`：先取 `Env::randomStartCards`，再追加按 seed/独立盐选出的 bundle；校验 share 0..1、非空 bundle、卡片 id 范围。
- `sts-lightspeed-toolkit/bindings/sts_rl/vec.py`：`StsVecEnv(..., start_bundles=None, start_bundle_share=0.0)`，解析精确卡名或 raw id，校验并传给 native。
- `sts-lightspeed-toolkit/examples/silent_a20/train.py`：解析/校验 `training.start_bundles` 与 `start_bundle_share`；新增 `--start-bundle-share` 覆盖；bundle 只传给训练 env，不传评估 env；fingerprint 增加 `start_bundles`、`start_bundle_ids`、`start_bundle_share`；`--no-start-share` 同样把 bundle share 置 0。另加安全回退：当所有训练 run 都带 `start_cards` 导致 `real` 为空时，训练日志 `train_*` 标量从可用非截断 episodes 汇总（`RunStats`/archive/评估仍保持 real-only）。
- `sts-lightspeed-toolkit/verify/start_bundle_check.py`（新）：覆盖确定性/四组分布/追加顺序、share 0 与缺省、与 start/thin/modifier 独立、auto reset、seed-pool auto reset、评估真实局、archive 过滤、bundle episode 重放、非法参数拒绝，共 9 组测试。
- `verify/data_pipeline_check.py`：检查两份完整配置的新键/值，并断言两份配置只差 `r_cards_need_progress`。
- `sim/docs/env.md`：记录 native/Python 的 bundle 参数、独立盐与评估口径。

## 3. 验证记录

- 本地绑定重编译并同步 `build/core/Release/`：`cmake --build build/core --parallel 16` 成功（未改 core，`CORE_VERSION` 不变）。
- `.venv/Scripts/python.exe verify/start_bundle_check.py` → `start bundle check: OK`（9 项全部通过；本机复跑确认）。
- `.venv/Scripts/python.exe verify/data_pipeline_check.py` → `v21 input hashes: 20 files match`, `v21 archive ...`, `locked configs: full=v2+reward2+start_bundles`, `data pipeline check: OK`。
- `.venv/Scripts/python.exe examples/silent_a20/train.py --selftest` → 通过；`verify/fork_check.py` → `fork check: OK`。
- `train.py --smoke --steps 2000 --device cpu` → 通过；`train_config.json` 记录 bundle/share/fingerprint；archive 的 `episodes.jsonl` 为空（bundle 训练局不归档）；临时产物已清理。
- 空 `real` 回退验证：临时小配置 `start_bundle_share=1.0` 下日志行仍含 `train_floor` 等字段，archive/stats 仍为空。
- 绑定额外回归（AGENTS 第 3 条）：对旧 run `runs/3m_probe/runs/000000001_silent_f06_TCC22KXMPVI9.json` 执行 `PYTHONPATH=bindings .venv/Scripts/python.exe -m sts_rl.replay ... --log` → `reproduces: yes`（A20，45 actions，逐步骤 trace 通过）。
- 注意：`start_bundle_share=1.0` 时所有训练 run 都带 `start_cards`，因此 `RunStats`/`stats.json` 与 archive 按既有规则保持为空；训练日志 `train_*` 用回退汇总（明确不是正式真实局统计）。评估线不受影响。

## 4. 请求的模型抓取率：余像、肾上腺素、幽魂形态、炼制药水、幻影杀手

口径：D300（300 seeds/seed，greedy A20，共 600 局）的卡牌奖励屏；抓取率 = 该牌出现并被选中的次数 ÷ 该牌出现次数（同名升级合并；skip 不进入该牌分母）。数据来自 `runs/v21_2026-12-23_20m/behavior_d300_20m_s*.jsonl`。

| 牌 | 20M（当前最佳） | 8M | Reward2 Stage2 |
|---|---:|---:|---:|
| 余像（`After Image`） | 41/73 = **56.16%** | 41/64 = 64.06% | 33/63 = 52.38% |
| 肾上腺素（`Adrenaline`） | 85/88 = **96.59%** | 59/70 = 84.29% | 59/60 = 98.33% |
| 幽魂形态（`Wraith Form`） | 47/88 = **53.41%** | 38/68 = 55.88% | 31/55 = 56.36% |
| 炼制药水（`Alchemize`） | 21/85 = **24.71%** | 28/74 = 37.84% | 8/71 = 11.27% |
| 幻影杀手（`Phantasmal Killer`） | 40/93 = **43.01%** | 40/98 = 40.82% | 20/78 = 25.64% |

20M 逐 seed：余像 16/36（44.4%）/ 25/37（67.6%）；肾上腺素 38/40（95.0%）/ 47/48（97.9%）；幽魂形态 19/40（47.5%）/ 28/48（58.3%）；炼制药水 13/47（27.7%）/ 8/38（21.1%）；幻影杀手 22/46（47.8%）/ 18/47（38.3%）。

## 5. 使用注意

- 下一次全局长训默认使用新配置（hash `a43e…`）：所有训练 run 在初始牌组经 seed 随机追加一组组合；评估仍是真实初始牌组。若要做 A/B，可设置 `training.start_bundle_share` 或传 `--start-bundle-share 0` 回到真实初始牌组；也可追加/修改 `start_bundles` 列表。
- 20M 当前最佳权重是用旧配置 `ffd0c266…` 训练的；在新配置下直接 `--resume` 旧 run 会因配置哈希不同被拒绝（符合配置锁定规则）。需要对比时保留旧配置内容/权重；不要混用新旧 fingerprint。
- 未改核心模拟器；旧存档仍有效，bundle 逻辑只在训练绑定层生效。
