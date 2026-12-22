"""Act-1 pre-boss behaviour: historical model checkpoints vs current human Silent A20 data.

    python pack/act1_behavior.py

Model episodes come from tools/behavior_eval.py (300 held-out D seeds, greedy A20); human runs come from
`data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl` (all 830 post-2020-11-30 Silent A20 runs).
"Act 1 pre-boss" means floor <= 15; the floor-16 card reward is the boss reward and is excluded. Human
statistics include losses where the relevant opportunity was reached; the 430 Heart wins are a separate
winning-human reference and are not used as the general behaviour denominator.
"""
import ast
import collections
import json
import re
from pathlib import Path

HUMAN = Path("data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl")
MODELS = {
    "v2_40m": Path("pack/behavior_v2_40m.jsonl"),
    "hp10_51m": Path("pack/behavior_51m.jsonl"),
    "reward2_s1": Path("pack/behavior_reward2_s1.jsonl"),
}
OUT_MD = Path("audit/act1_behavior_2026-12-12.md")
OUT_JSON = Path("pack/act1_behavior.json")
LAST_FLOOR = 15


def canon(name):
    s = str(name or "")
    s = re.sub(r"\+\d*$", "", s)
    s = re.sub(r"_(G|R|B|P)$", "", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def base(name):
    s = str(name or "")
    s = re.sub(r"\+\d*$", "", s)
    s = re.sub(r"_(G|R|B|P)$", "", s)
    return s


def load_glossary():
    cards, relics, section = {}, {}, None
    for line in open("GLOSSARY.md", encoding="utf-8"):
        if line.startswith("## 4."):
            section = "cards"
        elif line.startswith("## 3."):
            section = "relics"
        elif line.startswith("## "):
            section = None
        if not line.startswith("|") or section is None:
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) < 2 or parts[0] in ("英文", "英文 ID") or parts[1] in ("中文",):
            continue
        en, zh = parts[0].strip("`"), parts[1]
        if en and zh and not zh.startswith("—"):
            (cards if section == "cards" else relics)[canon(en)] = zh
    return cards, relics


CARDS_ZH, RELICS_ZH = load_glossary()
# Internal/old SlayTheData names seen in A20runs.json; map them to the official Simplified Chinese names.
ALIASES = {
    "cripplingpoison": "致残毒云",   # Crippling Cloud
    "underhandedstrike": "隐秘打击",  # Sneaky Strike (old name in the data)
    "venomology": "炼制药水",         # Alchemize
    "gash": "爪击",                   # Claw
    "lockon": "瞄准靶心",             # Bullseye
    "conservebattery": "充电",        # Charge Battery
    "papercrane": "纸鹤",             # Paper Krane
}
POWERS = {canon(x) for x in (
    "Accuracy", "After Image", "A Thousand Cuts", "Caltrops", "Envenom", "Footwork", "Infinite Blades",
    "Noxious Fumes", "Tools of the Trade", "Well-Laid Plans", "Wraith Form",
    "Panache", "Mayhem", "Magnetism", "Sadistic Nature",
)}


def zh_card(name):
    k = canon(name)
    return CARDS_ZH.get(k, ALIASES.get(k, f"`{name}`"))


def zh_relic(name):
    k = canon(name)
    return RELICS_ZH.get(k, ALIASES.get(k, f"`{name}`"))


def new_stats():
    return {"runs": 0, "act1_runs": 0, "screens": 0, "skips": 0, "picks": 0,
            "screens_done": 0, "skips_done": 0, "picks_done": 0,
            "offers": collections.Counter(), "picks_card": collections.Counter(),
            "pick_share": collections.Counter(),
            "rest": 0, "smith": 0, "other_fire": 0, "smith_card": collections.Counter(),
            "removed": collections.Counter(), "removed_n": 0,
            "shop_cards": collections.Counter(), "shop_relics": collections.Counter(),
            "shop_other": collections.Counter(), "shop_n": 0,
            "power_picks": collections.Counter(), "power_picks_done": collections.Counter(),
            "power_plays": collections.Counter(),
            "power_play_n": 0, "rooms": collections.Counter()}


def human_runs():
    if HUMAN.suffix.lower() == ".jsonl":
        records = [json.loads(line) for line in open(HUMAN, encoding="utf-8") if line.strip()]
    else:
        x = json.load(open(HUMAN, encoding="utf-8"))
        records = [{k: x[k][str(i)] for k in x} for i in range(len(x["play_id"]))]
    out = []
    for r in records:
        if r.get("character_chosen") != "THE_SILENT" or r.get("ascension_level") != 20:
            continue
        out.append(r)
    return out


def model_runs(path):
    out = []
    for line in open(path, encoding="utf-8"):
        e = json.loads(line)
        if e.get("ascension") == 20 and e.get("character") == "SILENT" and int(e.get("modifier", 0)) == 0:
            out.append(e)
    return out


def add_offer(st, cards, picked):
    st["screens"] += 1
    if not picked:
        st["skips"] += 1
        return
    st["picks"] += 1
    st["pick_share"][canon(picked)] += 1
    for c in cards:
        st["offers"][canon(c)] += 1
        if canon(c) == canon(picked):
            st["picks_card"][canon(c)] += 1


def human_stats(runs):
    st = new_stats()
    for r in runs:
        st["runs"] += 1
        st["act1_runs"] += int(float(r.get("floor_reached") or 0) >= 17)
        for c in r.get("card_choices") or []:
            if float(c.get("floor") or 99) > LAST_FLOOR:
                continue
            picked = c.get("picked")
            if picked in ("SKIP", "Singing Bowl"):
                picked = None
            cards = [base(x) for x in (c.get("not_picked") or []) if x]
            if picked:
                cards.append(base(picked))
                if canon(picked) in POWERS:
                    st["power_picks"][canon(picked)] += 1
            add_offer(st, cards, picked)
        for c in r.get("campfire_choices") or []:
            if float(c.get("floor") or 99) > LAST_FLOOR:
                continue
            key = str(c.get("key") or "")
            if key == "REST":
                st["rest"] += 1
            elif key == "SMITH":
                st["smith"] += 1
                st["smith_card"][canon(c.get("data"))] += 1
            else:
                st["other_fire"] += 1
        for name, fl in zip(r.get("items_purged") or [], r.get("items_purged_floors") or []):
            if float(fl) <= LAST_FLOOR:
                st["removed"][canon(name)] += 1
                st["removed_n"] += 1
        for name, fl in zip(r.get("items_purchased") or [], r.get("item_purchase_floors") or []):
            if float(fl) > LAST_FLOOR:
                continue
            k = canon(name)
            if k in CARDS_ZH:
                st["shop_cards"][k] += 1
            elif k in RELICS_ZH:
                st["shop_relics"][k] += 1
            else:
                st["shop_other"][k] += 1
            st["shop_n"] += 1
        for code in (r.get("path_per_floor") or [])[:LAST_FLOOR]:
            st["rooms"][code] += 1
    return st


def model_stats(runs):
    st = new_stats()
    for r in runs:
        st["runs"] += 1
        done = int(r.get("act") or 1) >= 2
        if done:
            st["act1_runs"] += 1
        for c in r.get("card_offers") or []:
            if int(c.get("act") or 1) != 1 or int(c.get("floor") or 99) > LAST_FLOOR:
                continue
            picked = c.get("picked")
            cards = [base(x) for x in (c.get("cards") or []) if x]
            if picked and canon(picked) in POWERS:
                st["power_picks"][canon(picked)] += 1
                if done:
                    st["power_picks_done"][canon(picked)] += 1
            add_offer(st, cards, picked)
            if done:
                st["screens_done"] += 1
                if picked:
                    st["picks_done"] += 1
                else:
                    st["skips_done"] += 1
        if not done:
            continue
        for u in r.get("upgrades") or []:
            if int(u.get("act") or 1) == 1 and int(u.get("floor") or 99) <= LAST_FLOOR and u.get("source") == "rest":
                st["smith_card"][canon(u.get("card"))] += 1
        for z in r.get("cards_removed") or []:
            if int(z.get("act") or 1) == 1 and int(z.get("floor") or 99) <= LAST_FLOOR:
                st["removed"][canon(z.get("card"))] += 1
                st["removed_n"] += 1
        for z in r.get("cards_added") or []:
            if int(z.get("act") or 1) == 1 and int(z.get("floor") or 99) <= LAST_FLOOR and z.get("source") == "shop":
                st["shop_cards"][canon(z.get("card"))] += 1
                st["shop_n"] += 1
        for z in r.get("relics_gained") or []:
            if int(z.get("floor") or 99) <= LAST_FLOOR and z.get("source") == "shop":
                st["shop_relics"][canon(z.get("relic"))] += 1
                st["shop_n"] += 1
        tr = r.get("trace") or {}
        for key, v in (tr.get("campfire_floor") or {}).items():
            try:
                act, floor, opt = ast.literal_eval(key)
            except Exception:
                continue
            if int(act) == 1 and int(floor) <= LAST_FLOOR:
                if opt == 0:
                    st["rest"] += v
                elif opt == 1:
                    st["smith"] += v
                else:
                    st["other_fire"] += v
        for key, v in (tr.get("power_floors") or {}).items():
            try:
                act, floor, card = ast.literal_eval(key)
            except Exception:
                continue
            if int(act) == 1 and int(floor) <= LAST_FLOOR:
                st["power_plays"][canon(card)] += v
                st["power_play_n"] += v
        for f in r.get("path") or []:
            if int(f.get("act") or 1) == 1 and int(f.get("floor") or 99) <= LAST_FLOOR:
                st["rooms"][f.get("room")] += 1
    return st


def rate(st, card):
    o = st["offers"].get(card, 0)
    return (100.0 * st["picks_card"].get(card, 0) / o) if o else 0.0


def fmt_counter(counter, n, top=10, zhmaker=zh_card):
    return ", ".join(f"{zhmaker(k)} {v / max(n, 1):.2f}" for k, v in counter.most_common(top))


def main():
    human = human_runs()
    models = {name: model_runs(path) for name, path in MODELS.items()}
    h = human_stats(human)
    ms = {name: model_stats(runs) for name, runs in models.items()}

    lines = []
    add = lines.append
    add("# 第一幕 Boss 前行为分析（830局重算，2026-12-19）")
    add("")
    add("口径：A20 静默猎手，greedy；**第一幕 Boss 前 = 楼层 ≤15**，楼层 16 的 Boss 奖励牌不计。")
    add("人类为当前版本全部 830 局 Silent A20（430 胜、400 负）；模型为 300 个 held-out D 种子（历史 v2 checkpoint，各 300 局）。人类行为分母不是 430 胜局 HP reference。")
    add("")
    add("> 本报告的人类侧由 `data/sts_human/final_2020_11_30/human_runs_silent_a20.jsonl` 重算；详细 all_830/wins_430 统计见 `audit/human_data_830_stats_2026-12-19.md`。模型行是历史 checkpoint 对照，不能当作当前模型评估。")
    add("")
    add("## 样本")
    add("")
    add("| 数据 | 局数 | 到达第一幕终点 | 第一幕完成率 |")
    add("|---|---:|---:|---:|")
    add(f"| 人类 all_830 | {h['runs']} | {h['act1_runs']} | {100*h['act1_runs']/max(h['runs'],1):.1f}% |")
    for name, st in ms.items():
        add(f"| {name} | {st['runs']} | {st['act1_runs']} | {100*st['act1_runs']/max(st['runs'],1):.0f}% |")
    add("")
    add("## 第一幕整体")
    add("")
    add("| 数据 | 奖励屏/局 | 抓牌/局 | skip | 每屏抓取 |")
    add("|---|---:|---:|---:|---:|")
    add(f"| 人类 | {h['screens']/h['runs']:.2f} | {h['picks']/h['runs']:.2f} | {100*h['skips']/h['screens']:.1f}% | {100*h['picks']/h['screens']:.1f}% |")
    for name, st in ms.items():
        add(f"| {name} 全部 | {st['screens']/st['runs']:.2f} | {st['picks']/st['runs']:.2f} | {100*st['skips']/st['screens']:.1f}% | {100*st['picks']/st['screens']:.1f}% |")
        n = st["act1_runs"] or 1
        add(f"| {name} 完成第一幕 | {st['screens_done']/n:.2f} | {st['picks_done']/n:.2f} | {100*st['skips_done']/max(st['screens_done'],1):.1f}% | {100*st['picks_done']/max(st['screens_done'],1):.1f}% |")
    add("")
    add("> 模型“全部”包含第一幕死亡局，奖励屏/局会被死亡截断；条件抓取率仍按每个实际出现的奖励屏计算。")
    add("")
    add("## 各牌抓取率（非 skip 屏，条件于该牌出现）")
    add("")
    add("| 卡牌 | 人类出现 | 人类抓取 | v2 出现 | v2 抓取 | 51M 出现 | 51M 抓取 | S1 出现 | S1 抓取 | S1−人类 |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    cards = set(h["offers"])
    for st in ms.values():
        cards |= set(st["offers"])
    rows = []
    for c in cards:
        ho = h["offers"].get(c, 0)
        mo = ms["v2_40m"]["offers"].get(c, 0)
        so = ms["hp10_51m"]["offers"].get(c, 0)
        ro = ms["reward2_s1"]["offers"].get(c, 0)
        if ho < 10 or mo < 10:
            continue
        hr, mr, sr, rr = rate(h, c), rate(ms["v2_40m"], c), rate(ms["hp10_51m"], c), rate(ms["reward2_s1"], c)
        rows.append((c, ho, hr, mo, mr, so, sr, ro, rr, rr - hr))
    rows.sort(key=lambda r: -abs(r[9]))
    for c, ho, hr, mo, mr, so, sr, ro, rr, gap in rows[:40]:
        add(f"| {zh_card(c)} | {ho} | {hr:.1f}% | {mo} | {mr:.1f}% | {so} | {sr:.1f}% | {ro} | {rr:.1f}% | {gap:+.1f}% |")
    add("")
    add("## 火堆（第一幕）")
    add("")
    add("| 数据 | 睡觉/局 | 升级/局 | 其他/局 | 升级占比 |")
    add("|---|---:|---:|---:|---:|")
    add(f"| 人类 | {h['rest']/h['runs']:.2f} | {h['smith']/h['runs']:.2f} | {h['other_fire']/h['runs']:.2f} | {100*h['smith']/max(h['smith']+h['rest'],1):.0f}% |")
    for name, st in ms.items():
        n = st["act1_runs"] or 1
        add(f"| {name} | {st['rest']/n:.2f} | {st['smith']/n:.2f} | {st['other_fire']/n:.2f} | {100*st['smith']/max(st['smith']+st['rest'],1):.0f}% |")
    add("")
    add(f"人类升级目标：{fmt_counter(h['smith_card'], h['smith'], 10)}")
    add("")
    for name, st in ms.items():
        add(f"{name} 升级目标：{fmt_counter(st['smith_card'], st['smith'], 10)}")
    add("")
    add("## 删牌（第一幕）")
    add("")
    add("| 数据 | 删牌/局 | 主要删牌 |")
    add("|---|---:|---|")
    add(f"| 人类 | {h['removed_n']/h['runs']:.2f} | {fmt_counter(h['removed'], h['runs'], 8)} |")
    for name, st in ms.items():
        n = st["act1_runs"] or 1
        add(f"| {name} | {st['removed_n']/n:.2f} | {fmt_counter(st['removed'], n, 8)} |")
    add("")
    add("## 能力牌")
    add("")
    add("| 数据 | 第一幕打出/局 | 第一幕抓取/局 | 主要能力牌 |")
    add("|---|---:|---:|---|")
    add(f"| 人类 | 无战斗出牌数据 | {sum(h['power_picks'].values())/h['runs']:.2f} | {fmt_counter(h['power_picks'], h['runs'], 8)} |")
    for name, st in ms.items():
        n = st["act1_runs"] or 1
        add(f"| {name} | {st['power_play_n']/n:.2f} | {sum(st['power_picks_done'].values())/n:.2f} | {fmt_counter(st['power_plays'], n, 8)} |")
    add("")
    add("> 人类数据没有逐次出牌记录，能力牌只能对比“抓取/局”；模型侧同时给出第一幕实际打出次数。")
    add("")
    add("## 商店（第一幕）")
    add("")
    add("| 数据 | 购买/局 | 卡牌 | 遗物 | 其他 |")
    add("|---|---:|---:|---:|---:|")
    add(f"| 人类 | {h['shop_n']/h['runs']:.2f} | {sum(h['shop_cards'].values())/h['runs']:.2f} | {sum(h['shop_relics'].values())/h['runs']:.2f} | {sum(h['shop_other'].values())/h['runs']:.2f} |")
    for name, st in ms.items():
        n = st["act1_runs"] or 1
        add(f"| {name} | {st['shop_n']/n:.2f} | {sum(st['shop_cards'].values())/n:.2f} | {sum(st['shop_relics'].values())/n:.2f} | 0 |")
    add("")
    add(f"人类购买：{fmt_counter(h['shop_cards'], h['runs'], 10)}；遗物：{fmt_counter(h['shop_relics'], h['runs'], 8, zh_relic)}")
    add("")
    for name, st in ms.items():
        n = st["act1_runs"] or 1
        add(f"{name} 买牌：{fmt_counter(st['shop_cards'], n, 10)}；遗物：{fmt_counter(st['shop_relics'], n, 8, zh_relic)}")
    add("")
    add("> 模型 episode 只记录卡牌/遗物购买；药水与商店删牌没有逐项记录，故“其他”为 0。")
    add("")
    add("## 第一幕路线（到达第二幕的局）")
    add("")
    add("| 数据 | 普通战 | 精英 | 营火 | 商店 | 事件 | 宝箱 |")
    add("|---|---:|---:|---:|---:|---:|---:|")
    add(f"| 人类 | {h['rooms']['M']/h['runs']:.2f} | {h['rooms']['E']/h['runs']:.2f} | {h['rooms']['R']/h['runs']:.2f} | {h['rooms']['$']/h['runs']:.2f} | {h['rooms']['?']/h['runs']:.2f} | {h['rooms']['T']/h['runs']:.2f} |")
    for name, st in ms.items():
        n = st["act1_runs"] or 1
        add(f"| {name} | {st['rooms']['MONSTER']/n:.2f} | {st['rooms']['ELITE']/n:.2f} | {st['rooms']['REST']/n:.2f} | {st['rooms']['SHOP']/n:.2f} | {st['rooms']['EVENT']/n:.2f} | {st['rooms']['TREASURE']/n:.2f} |")
    add("")
    add("## 关键差异（自动摘要）")
    add("")
    for name, st in ms.items():
        gaps = []
        for c in cards:
            ho = h["offers"].get(c, 0)
            mo = st["offers"].get(c, 0)
            if ho < 10 or mo < 10:
                continue
            gaps.append((rate(st, c) - rate(h, c), c))
        gaps.sort()
        low = ", ".join(f"{zh_card(c)} {g:+.0f}pt" for g, c in gaps[:6])
        high = ", ".join(f"{zh_card(c)} {g:+.0f}pt" for g, c in gaps[-6:][::-1])
        add(f"- {name}：低于人类最多的是 {low}；高于人类最多的是 {high}。")
    add("")
    add(f"数据文件：`pack/behavior_v2_40m.jsonl`、`pack/behavior_51m.jsonl`、`pack/behavior_reward2_s1.jsonl`；原始计数：`{OUT_JSON}`。")
    text = "\n".join(lines) + "\n"
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)

    raw = {"human_runs": len(human), "models": {}}
    for name, st in ms.items():
        raw["models"][name] = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in st.items()}
    raw["human"] = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in h.items()}
    OUT_JSON.write_text(json.dumps(raw, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
