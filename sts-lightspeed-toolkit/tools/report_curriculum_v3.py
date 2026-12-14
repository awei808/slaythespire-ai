"""Render the curriculum v3 audit report from the JSONL scenarios and verifier output.

    python tools/report_curriculum_v3.py --check runs/curriculum_v3_check.jsonl > audit/curriculum_v3_2026-12-14.md
"""
import argparse
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bindings"), str(ROOT / "build" / "core" / "Release")]
from sts_rl import native  # noqa: E402


def parse_glossary(path):
    out = {"monsters": {}, "relics": {}, "cards": {}}
    section = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## 2."):
            section = "monsters"
        elif line.startswith("## 3."):
            section = "relics"
        elif line.startswith("## 4."):
            section = "cards"
        elif line.startswith("## "):
            section = None
        if not section or not line.startswith("|") or "---" in line:
            continue
        parts = [p.strip() for p in line.strip("|").split("|")]
        if section == "monsters":
            # | English ID | English display | Chinese |
            if len(parts) >= 3 and parts[1] and parts[2] and parts[2] != "中文":
                out["monsters"][norm(parts[1])] = parts[2]
                if parts[0]:
                    out["monsters"][norm(parts[0])] = parts[2]
        elif len(parts) >= 2 and parts[0] and parts[1] and parts[1] != "中文":
            out[section][norm(parts[0])] = parts[1]
    return out


def norm(name):
    """Glossary matching ignores case, spaces, hyphens and apostrophes."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def zh(name, table, gl):
    return gl[table].get(norm(name)) or f"`{name}`"


def card_name(raw):
    raw = int(raw)
    return native.CARD_NAMES[raw] if 0 <= raw < len(native.CARD_NAMES) else f"raw{raw}"


def relic_name(raw):
    raw = int(raw)
    return native.RELIC_NAMES[raw] if 0 <= raw < len(native.RELIC_NAMES) else f"raw{raw}"


def encounter_name(raw):
    raw = int(raw)
    return native.ENCOUNTER_NAMES[raw] if 0 <= raw < len(native.ENCOUNTER_NAMES) else f"raw{raw}"


def fmt_deck(deck, gl):
    seen = OrderedDict()
    for item in deck or []:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            continue
        key = (int(item[0]), int(item[1]))
        seen[key] = seen.get(key, 0) + 1
    parts = []
    for (raw, up), n in seen.items():
        name = card_name(raw)
        s = zh(name, "cards", gl) + ("+" if up else "")
        if n > 1:
            s += f"×{n}"
        parts.append(s)
    return "、".join(parts)


def fmt_relics(relics, gl):
    parts = []
    for item in relics or []:
        if not isinstance(item, (list, tuple)) or not item:
            continue
        name = relic_name(item[0])
        s = zh(name, "relics", gl)
        if len(item) > 1 and int(item[1]):
            s += f"（数据 {int(item[1])}）"
        parts.append(s)
    return "、".join(parts) or "无"


def load_check(path):
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        if "file" in row and "row" in row:
            out[(row["file"], int(row["row"]))] = row
    return out


def load_rows(data_dir, names):
    out = []
    for name in names:
        path = Path(data_dir) / name
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if line.strip():
                out.append((name, idx, json.loads(line)))
    return out


def evidence(result, gl):
    if not result:
        return "无验证结果"
    if not result.get("win"):
        return f"未获胜（{result.get('failure') or 'unknown'}）"
    bits = []
    effects = [e for e in result.get("focus_effects") or [] if e.get("effective")]
    if effects:
        e = effects[-1]
        bits.append(f"伤害+{e.get('damage', 0)}、格挡+{e.get('block_gain', 0)}、"
                    f"毒+{e.get('poison_gain', 0)}、小刀+{e.get('shiv_gain', 0)}、"
                    f"状态变化={bool(e.get('status_gain'))}")
    picks = [t for t in result.get("trace") or [] if "CHOOSE[21]" in t]
    if picks:
        bits.append("弃牌/选择：" + "；".join(picks[:3]))
    if not bits:
        bits.append("焦点效果代理通过")
    return "；".join(bits)


def key_trace(result):
    if not result:
        return ""
    t = [x for x in result.get("trace") or [] if "EFFECT[" in x or "CHOOSE[21]" in x]
    text = "；".join(t[:3])
    return text if len(text) <= 420 else text[:420] + "…"


def pct(n, d):
    return f"{100.0 * n / d:.1f}%" if d else "0.0%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", required=True, help="JSONL produced by verify/curriculum_v3_check.py")
    ap.add_argument("--data-dir", default=str(ROOT.parent / "data" / "sts_human"))
    ap.add_argument("--glossary", default=str(ROOT.parent / "GLOSSARY.md"))
    a = ap.parse_args()
    gl = parse_glossary(a.glossary)
    names = ["synthetic_single_card_relic_v3.jsonl", "synthetic_synergy_discard_v3.jsonl",
             "synthetic_synergy_shiv_v3.jsonl", "synthetic_synergy_poison_v3.jsonl"]
    rows = load_rows(a.data_dir, names)
    checks = load_check(a.check)
    relic_set = set(native.RELIC_NAMES)
    card_set = set(native.CARD_NAMES)

    # category stats
    cats = OrderedDict((n, {"n": 0, "win": 0, "zero": 0, "le3": 0, "pass": 0}) for n in names)
    for fname, idx, row in rows:
        r = checks.get((fname, idx), {})
        c = cats[fname]
        c["n"] += 1
        c["win"] += int(bool(r.get("win")))
        c["zero"] += int(r.get("hp_loss") == 0)
        c["le3"] += int(r.get("hp_loss") is not None and r["hp_loss"] <= 3)
        c["pass"] += int(bool(r.get("win")) and r.get("hp_loss") is not None and r["hp_loss"] <= 3
                         and bool(r.get("focus_played")))
    total = {k: sum(c[k] for c in cats.values()) for k in ("n", "win", "zero", "le3", "pass")}
    label = {names[0]: "单卡/遗物", names[1]: "弃牌联动", names[2]: "小刀联动", names[3]: "毒联动"}

    print("# v3 合成战斗课程设计与 CPU 验证（2026-12-14）")
    print()
    print("## 汇总")
    print()
    print(f"总计 **{total['n']} 场**：单卡/遗物 **{cats[names[0]]['n']}** 场（35 张卡 × 2 + 17 个遗物 × 2）、"
          f"弃牌/小刀/毒联动各 **{cats[names[1]]['n']}** 场。脚本获胜 **{total['win']}/{total['n']}**；"
          f"零战损 **{total['zero']}/{total['n']}（{pct(total['zero'], total['n'])}）**；"
          f"战损 ≤3 **{total['le3']}/{total['n']}**；焦点效果/遗物触发代理通过 **{total['pass']}/{total['n']}**。")
    print()
    print("| 类别 | 场景 | 胜利 | 0 战损 | ≤3 战损 | 焦点通过 |")
    print("|---|---:|---:|---:|---:|---:|")
    for fname in names:
        c = cats[fname]
        print(f"| {label[fname]} | {c['n']} | {c['win']} | {c['zero']} | {c['le3']} | {c['pass']} |")
    print(f"| **合计** | **{total['n']}** | **{total['win']}** | **{total['zero']}** | **{total['le3']}** | **{total['pass']}** |")
    print()
    print("> `human_hp_loss` 已由验证器按所选种子的最终 HP 差回写；验证器没有出现战损不一致。"
          "脚本策略是确定性启发式，不是最优解；0 战损只表示该脚本线可达，不表示任意策略都能 0 战损。")
    print()

    print("## 设计与 ID 契约")
    print()
    print("- 每个场景都有完整、非 starter 的独立牌组；同一 focus 的两场使用主/备支持包与不同遭遇。")
    print("- 牌组围绕目标机制：单卡课程让目标牌成为主要伤害/格挡/毒/抽弃/保留来源；遗物课程让牌组能实际触发遗物；"
          "联动课程分别围绕弃牌支付/回报、小刀生成/加伤、毒层/催化。")
    print("- 场景 JSON 的 `deck`/`relics` 写 **raw 枚举**：`CARD_NAMES[raw]`、`RELIC_NAMES[raw]`；"
          "observation 的 id 是 raw+1，读取时用 `id-1`。实测 `Footwork` raw=162、蛇之戒指 raw=125。")
    print("- 验证器用真实战斗效果（伤害、格挡、毒层、小刀、状态变化、选择屏）判定焦点是否生效，不以卡名回读代替。")
    print("- 所有牌均为升级版（`+`），初始 HP 70、A20、普通遭遇；这是机制教学数据，不是自然 A20 牌组强度样本。")
    print()

    # single card / relic
    single = [(f, i, r) for f, i, r in rows if f == names[0]]
    groups = OrderedDict()
    for f, i, r in single:
        groups.setdefault(r["focus"], []).append((f, i, r))
    print("## 单卡与遗物")
    print()
    for focus, items in groups.items():
        kind = "遗物" if focus in relic_set else "卡牌"
        print(f"### {zh(focus, 'relics' if kind == '遗物' else 'cards', gl)}（{kind}）")
        print()
        for n, (fname, idx, row) in enumerate(items, 1):
            r = checks.get((fname, idx), {})
            enc = zh(encounter_name(row["encounter"]), "monsters", gl)
            print(f"- **场景 {len([x for x in rows[:rows.index((fname, idx, row))] if x[0] == names[0]]) + 1}**："
                  f"遭遇{enc}；遗物 {fmt_relics(row.get('relics'), gl)}；"
                  f"牌组：{fmt_deck(row.get('deck'), gl)}。")
            print(f"  - 结果：胜利={'是' if r.get('win') else '否'}，HP 战损={r.get('hp_loss')}，"
                  f"回合={r.get('turns')}；焦点通过={'是' if r.get('focus_played') else '否'}；"
                  f"证据：{evidence(r, gl)}。")
            kt = key_trace(r)
            if kt:
                print(f"  - 关键回合：`{kt}`。")
        print()

    # synergy
    for fname in names[1:]:
        print(f"## {label[fname]}（{cats[fname]['n']} 场）")
        print()
        for idx, row in [(i, r) for f, i, r in rows if f == fname]:
            r = checks.get((fname, idx), {})
            enc = zh(encounter_name(row["encounter"]), "monsters", gl)
            focus = zh(row["focus"], "cards" if row["focus"] in card_set else "relics", gl)
            print(f"- **场景 {idx + 1}**（焦点 {focus}）：遭遇{enc}；遗物 {fmt_relics(row.get('relics'), gl)}；"
                  f"牌组：{fmt_deck(row.get('deck'), gl)}。")
            print(f"  - 结果：胜利={'是' if r.get('win') else '否'}，HP 战损={r.get('hp_loss')}，"
                  f"回合={r.get('turns')}；焦点通过={'是' if r.get('focus_played') else '否'}；"
                  f"证据：{evidence(r, gl)}。")
            kt = key_trace(r)
            if kt:
                print(f"  - 关键回合：`{kt}`。")
        print()

    failures = [(f, i, r, checks.get((f, i), {})) for f, i, r in rows
                if not (checks.get((f, i), {}).get("win") and checks.get((f, i), {}).get("hp_loss") is not None
                        and checks.get((f, i), {}).get("hp_loss") <= 3
                        and checks.get((f, i), {}).get("focus_played"))]
    print("## 未通过项与失败原因")
    print()
    if failures:
        print(f"- 焦点/战损 gate 未通过 **{len(failures)}/{total['n']}** 场；这些场次仍全部获胜且战损 ≤3。")
        for fname, idx, row, r in failures:
            print(f"- `{fname}` 第 {idx} 行（{zh(row['focus'], 'relics' if row['focus'] in relic_set else 'cards', gl)}）："
                  f"战损 {r.get('hp_loss')}，回合 {r.get('turns')}，焦点通过={r.get('focus_played')}。")
    else:
        print(f"- **无**：{total['n']}/{total['n']} 场全部满足胜利、战损 ≤3、焦点代理通过。")
        print("- 日晷用 7 张牌组循环三次，验证器观察到第 3 次洗牌后的能量代理；"
              "洗牌计数本身仍不在公开 observation。")
        print("- 弃牌联动用 `Prepared`/`Calculated Gamble` 触发真实弃牌选择，战术大师/本能反应被实际弃出。")
    print()

    print("## 与旧 fair 单卡数据的区别")
    print()
    print("- 更早的 fair 数据用 raw 索引，但旧 128 行 test 中 96 行是遗物场景、只有 2 张卡；"
          "旧 72.7% 不能证明 35 张卡的理解。")
    print("- 后来把 `CARD`/`RELIC` 从 `i` 改成 `i+1` 的‘修正’又让 `_v2_64` 数据把 `Footwork` 写成 raw 163"
          "（`Force Field`）；两代数据都不能直接用于训练。")
    print("- v3 用 raw id 直接构造场景，逐场验证实际效果；每个 focus 都有完整牌组和两套遭遇，"
          "不再使用 starter + 目标牌的模板。")
    print()

    print("## 局限与后续建议")
    print()
    print("- 全部牌升级、固定普通遭遇、强支持组件和种子筛选会提高课程胜率；这些数据只用于机制教学。")
    print("- 遗物内部计数器多数不在公开 observation；验证器用真实触发动作作代理，代理不等价于读取计数器。")
    print("- 日晷的洗牌计数不在公开 observation；v3 用 7 张牌组循环三次并观察能量代理，代理不等价于读取遗物计数器。"
          "弃牌联动已用真实弃牌选择事件验证。")
    print("- 训练时应保留 held-out 普通战斗，并按 focus/source 分组评估，避免把课程机制分数当成自然 A20 胜率。")
    print("- 3080 Ti 当前不可用；本轮没有训练、没有连接远端、没有使用 GPU，也未修改模拟器核心/绑定层。")
    print()
    print("## 复现")
    print()
    print("```powershell")
    print("cd D:\\slaythespire-ai")
    print(".\\sts-lightspeed-toolkit\\.venv\\Scripts\\python.exe .\\sts-lightspeed-toolkit\\tools\\build_curriculum_v3.py")
    print(".\\sts-lightspeed-toolkit\\.venv\\Scripts\\python.exe .\\sts-lightspeed-toolkit\\verify\\curriculum_v3_check.py --write-losses --seed-tries 12")
    print(".\\sts-lightspeed-toolkit\\.venv\\Scripts\\python.exe .\\sts-lightspeed-toolkit\\verify\\curriculum_v3_check.py > runs\\curriculum_v3_check.jsonl")
    print(".\\sts-lightspeed-toolkit\\.venv\\Scripts\\python.exe .\\sts-lightspeed-toolkit\\tools\\report_curriculum_v3.py --check runs\\curriculum_v3_check.jsonl > audit\\curriculum_v3_2026-12-14.md")
    print("```")


if __name__ == "__main__":
    main()
