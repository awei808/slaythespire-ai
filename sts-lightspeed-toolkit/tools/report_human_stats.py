#!/usr/bin/env python3
"""Report current post-2020-11-30 human Silent A20 statistics.

The all-outcome 830-run JSONL is the primary behaviour source. The 430 Heart wins
are reported separately as a winning-human HP/damage reference and are never
presented as the overall human population.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))

import human_fights as hf  # noqa: E402
from sts_rl import native  # noqa: E402

SKIP_PICKS = {"", "SKIP", "NONE", None, "Singing Bowl"}
ROOM_NAMES = {i: name for i, name in enumerate(native.ROOM_NAMES)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def base_card(name) -> str:
    return re.sub(r"\+\d*$", "", str(name or ""))


def act_of(floor) -> int:
    floor = int(float(floor or 0))
    return 1 if floor <= 17 else 2 if floor <= 34 else 3 if floor <= 52 else 4


def safe_mean(values):
    return round(statistics.mean(values), 4) if values else None


def safe_median(values):
    return round(statistics.median(values), 4) if values else None


def count_table(counter: Counter, limit: int | None = None) -> list[dict]:
    rows = [{"name": str(k), "count": int(v)} for k, v in counter.most_common(limit)]
    return rows


def load_glossary(path: Path) -> dict[str, str]:
    """Read the repository's two-column and three-column glossary tables."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|") or "---" in line:
            continue
        parts = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(parts) == 3:
            key, display, zh = parts
            if display and zh and zh != "—":
                out[normalize_name(display)] = zh
                out[normalize_name(key)] = zh
        elif len(parts) == 2:
            key, zh = parts
            if key and zh and zh != "—":
                out[normalize_name(key)] = zh
    return out


def normalize_name(value) -> str:
    value = str(value or "").strip().strip("`")
    value = re.sub(r"\+\d*$", "", value)
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def zh_name(value, glossary: dict[str, str]) -> str:
    raw = str(value or "")
    aliases = {
        "underhandedstrike": "隐秘打击",
        "cripplingpoison": "致残毒云",
        "venomology": "炼制药水",
        "lockon": "瞄准靶心",
        "conservebattery": "充电",
    }
    return glossary.get(normalize_name(raw), aliases.get(normalize_name(raw), raw))


def hp_curve(runs: list[dict]) -> list[dict]:
    sums = [0.0] * 56
    counts = [0] * 56
    for run in runs:
        hp = run.get("current_hp_per_floor") or []
        max_hp = run.get("max_hp_per_floor") or []
        for i in range(min(56, len(hp), len(max_hp))):
            if max_hp[i] and hp[i] is not None and float(hp[i]) >= 0:
                sums[i] += float(hp[i]) / float(max_hp[i])
                counts[i] += 1
    return [{"floor": i + 1, "n": counts[i], "hp_frac": round(sums[i] / counts[i], 4) if counts[i] else None}
            for i in range(56)]


def card_stats(runs: list[dict]) -> dict:
    total_screens = 0
    total_skips = 0
    total_picks = 0
    by_card = defaultdict(lambda: {"offers": 0, "picks": 0})
    by_act = defaultdict(lambda: {"screens": 0, "skips": 0, "picks": 0, "offers": 0})
    by_floor = defaultdict(lambda: {"screens": 0, "skips": 0, "picks": 0, "offers": 0})

    for run in runs:
        for choice in run.get("card_choices") or []:
            floor = int(float(choice.get("floor", 0) or 0))
            act = act_of(floor)
            not_picked = [base_card(x) for x in (choice.get("not_picked") or []) if x]
            picked_raw = choice.get("picked")
            skipped = picked_raw in SKIP_PICKS
            picked = None if skipped else base_card(picked_raw)
            offered = list(dict.fromkeys(not_picked + ([] if picked is None else [picked])))
            # Some exports omit the chosen card from not_picked; a reward screen still has it.
            total_screens += 1
            total_skips += int(skipped)
            total_picks += int(not skipped)
            a = by_act[act]
            a["screens"] += 1
            a["skips"] += int(skipped)
            a["picks"] += int(not skipped)
            a["offers"] += len(offered)
            f = by_floor[floor]
            f["screens"] += 1
            f["skips"] += int(skipped)
            f["picks"] += int(not skipped)
            f["offers"] += len(offered)
            for card in offered:
                by_card[card]["offers"] += 1
            if picked is not None:
                by_card[picked]["picks"] += 1

    def finish(row):
        row = dict(row)
        row["skip_rate"] = round(row["skips"] / row["screens"], 4) if row["screens"] else None
        row["pick_rate"] = round(row["picks"] / row["screens"], 4) if row["screens"] else None
        return row

    cards = []
    for name, row in sorted(by_card.items(), key=lambda kv: (-kv[1]["offers"], kv[0])):
        cards.append({"name": name, "offers": row["offers"], "picks": row["picks"],
                      "pick_rate": round(row["picks"] / row["offers"], 4) if row["offers"] else None})
    return {
        "screens": total_screens,
        "skips": total_skips,
        "picks": total_picks,
        "skip_rate": round(total_skips / total_screens, 4) if total_screens else None,
        "pick_rate": round(total_picks / total_screens, 4) if total_screens else None,
        "by_act": {str(k): finish(v) for k, v in sorted(by_act.items())},
        "by_floor": {str(k): finish(v) for k, v in sorted(by_floor.items())},
        "cards": cards,
    }


def campfire_stats(runs: list[dict]) -> dict:
    counts = Counter()
    by_act = defaultdict(Counter)
    floors = Counter()
    for run in runs:
        for row in run.get("campfire_choices") or []:
            key = str(row.get("key") or "UNKNOWN")
            floor = int(float(row.get("floor", 0) or 0))
            counts[key] += 1
            by_act[str(act_of(floor))][key] += 1
            floors[floor] += 1
    return {"total": sum(counts.values()), "choices": dict(counts),
            "by_act": {k: dict(v) for k, v in sorted(by_act.items(), key=lambda x: int(x[0]))},
            "by_floor": dict(sorted(floors.items()))}


def route_stats(runs: list[dict]) -> dict:
    counts = Counter()
    by_act = defaultdict(Counter)
    per_run = []
    for run in runs:
        path = run.get("path_per_floor") or []
        seen = Counter()
        for floor, room in enumerate(path, 1):
            room = str(room)
            counts[room] += 1
            by_act[str(act_of(floor))][room] += 1
            seen[room] += 1
        per_run.append(dict(seen))
    return {"visits": dict(counts), "by_act": {k: dict(v) for k, v in sorted(by_act.items())},
            "mean_per_run": {k: round(statistics.mean(x.get(k, 0) for x in per_run), 4)
                             for k in sorted(counts)}}


def shop_stats(runs: list[dict]) -> dict:
    counts = Counter()
    kinds = Counter()
    by_act = defaultdict(Counter)
    for run in runs:
        floors = run.get("item_purchase_floors") or []
        items = run.get("items_purchased") or []
        for floor, item in zip(floors, items):
            floor_i = int(float(floor or 0))
            name = base_card(item)
            counts[name] += 1
            if hf.card_of(item)[0] is not None:
                kind = "card"
            elif hf.relic_of(item) is not None:
                kind = "relic"
            elif hf.bot_of(item) is not None:
                kind = "potion"
            else:
                kind = "other"
            kinds[kind] += 1
            by_act[str(act_of(floor_i))][kind] += 1
    return {"purchases": sum(counts.values()), "by_kind": dict(kinds),
            "by_act": {k: dict(v) for k, v in sorted(by_act.items())},
            "top_items": count_table(counts, 50)}


def purge_stats(runs: list[dict]) -> dict:
    counts = Counter()
    by_act = Counter()
    for run in runs:
        for floor, item in zip(run.get("items_purged_floors") or [], run.get("items_purged") or []):
            counts[base_card(item)] += 1
            by_act[str(act_of(floor))] += 1
    return {"removed": sum(counts.values()), "by_act": dict(by_act), "top_cards": count_table(counts, 50)}


def relic_stats(runs: list[dict]) -> dict:
    counts = Counter()
    for run in runs:
        for row in run.get("relics_obtained") or []:
            if row.get("key"):
                counts[str(row["key"])] += 1
        for row in run.get("boss_relics") or []:
            if row.get("picked"):
                counts[str(row["picked"])] += 1
        for event in run.get("event_choices") or []:
            for name in event.get("relics_obtained") or []:
                counts[str(name)] += 1
        for floor, item in zip(run.get("item_purchase_floors") or [], run.get("items_purchased") or []):
            if hf.relic_of(item) is not None:
                counts[str(item)] += 1
    return {"logged_acquisitions": sum(counts.values()), "top_relics": count_table(counts, 80)}


def final_state_stats(runs: list[dict]) -> dict:
    decks = [len(r.get("master_deck") or []) for r in runs if r.get("master_deck")]
    upgrades = [sum(bool(re.search(r"\+\d*$", str(c))) for c in (r.get("master_deck") or [])) for r in runs]
    relics = [len(r.get("relics") or []) for r in runs]
    return {"deck_n": {"n": len(decks), "mean": safe_mean(decks), "median": safe_median(decks)},
            "upgraded_cards": {"n": len(upgrades), "mean": safe_mean(upgrades), "median": safe_median(upgrades)},
            "relic_n": {"n": len(relics), "mean": safe_mean(relics), "median": safe_median(relics)}}


def fight_stats(rows: list[dict], glossary: dict[str, str]) -> dict:
    def summarize(sub):
        damage = [float(r.get("human_damage", 0)) for r in sub]
        frac = [float(r.get("human_damage", 0)) / max(float(r.get("max_hp", 1)), 1.0) for r in sub]
        turns = [float(r.get("human_turns", 0)) for r in sub]
        potions = [float(r.get("human_potions", 0)) for r in sub]
        return {"n": len(sub), "damage_mean": safe_mean(damage), "damage_frac_mean": safe_mean(frac),
                "turns_mean": safe_mean(turns), "potions_mean": safe_mean(potions)}

    by_act = {str(a): summarize([r for r in rows if int(r.get("act", 0)) == a]) for a in range(1, 5)}
    by_room = {}
    for room in sorted({int(r.get("room", 0)) for r in rows}):
        by_room[str(room)] = summarize([r for r in rows if int(r.get("room", 0)) == room])
    encounters = Counter(int(r.get("encounter", 0)) for r in rows)
    top = []
    for ident, n in encounters.most_common(80):
        sub = [r for r in rows if int(r.get("encounter", 0)) == ident]
        name = native.ENCOUNTER_NAMES[ident] if 0 <= ident < len(native.ENCOUNTER_NAMES) else str(ident)
        top.append({"name": name, "n": n, **summarize(sub)})
    return {"n": len(rows), "by_act": by_act, "by_room": by_room, "top_encounters": top}


def build_report(runs: list[dict], fights: list[dict], source: Path, fight_path: Path, glossary_path: Path) -> dict:
    wins = [r for r in runs if r.get("victory") and int(r.get("floor_reached") or 0) == 57]
    builds = Counter(str(r.get("build_version") or "") for r in runs)
    outcomes = Counter("win" if r.get("victory") else "loss" for r in runs)
    reached = Counter()
    for run in runs:
        path = run.get("path_per_floor") or []
        for floor in (17, 34, 52, 57):
            if len(path) >= min(floor, len(path)) and (floor <= len(path) or int(run.get("floor_reached") or 0) >= floor):
                reached[str(floor)] += 1
    glossary = load_glossary(glossary_path)
    return {
        "schema": 1,
        "source": str(source),
        "source_sha256": sha256(source),
        "source_rows": len(runs),
        "min_build": min(str(r.get("build_version") or "") for r in runs),
        "builds": {k: int(v) for k, v in sorted(builds.items())},
        "outcomes": dict(outcomes),
        "wins_heart": len(wins),
        "losses_or_nonheart": len(runs) - len(wins),
        "act_reached": dict(reached),
        "all_830": {
            "card_choices": card_stats(runs),
            "campfire": campfire_stats(runs),
            "route": route_stats(runs),
            "shop": shop_stats(runs),
            "purge": purge_stats(runs),
            "relic": relic_stats(runs),
            "final_state": final_state_stats(runs),
            "hp_by_floor": hp_curve(runs),
        },
        "wins_430": {
            "hp_by_floor": hp_curve(wins),
            "final_state": final_state_stats(wins),
        },
        "fights": {"path": str(fight_path), "sha256": sha256(fight_path),
                   "rows": len(fights), "stats": fight_stats(fights, glossary)},
    }


def md_table(rows, headers):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out.extend("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |" for row in rows)
    return "\n".join(out)


def render_markdown(data: dict, glossary: dict[str, str]) -> str:
    all_data = data["all_830"]
    wins_data = data["wins_430"]
    card = all_data["card_choices"]
    lines = [
        "# 当前人类参考与行为基线（830局，2026-12-19）",
        "",
        "> 本报告由 `tools/report_human_stats.py` 从当前版本人类 JSONL 自动生成。它是当前人类统计的唯一入口。旧 `A20runs.json`、旧 `fights_a20.jsonl` 和旧 `runs/human_bc` 只保留为历史记录，不能用于当前模型结论。",
        "",
        "## 口径",
        "",
        "- `all_830`：830 局、430 胜、400 负的当前版本静默猎手 A20 对局，用于一般行为统计。",
        "- `wins_430`：其中 430 局到达心脏的胜局，只用于胜者 HP/战斗参考；不能称为总体人类平均。",
        "- 人类记录没有逐次战斗出牌动作；战斗统计只包含战前状态、战后掉血、回合和药水，不能当作人类战斗动作示范。",
        "",
        "## 数据完整性",
        "",
        f"- 输入：`{data['source']}`，{data['source_rows']} 行，SHA256 `{data['source_sha256']}`。",
        f"- 派生战斗：`{data['fights']['path']}`，{data['fights']['rows']} 行，SHA256 `{data['fights']['sha256']}`。",
        f"- build 最小值：`{data['min_build']}`；胜局：{data['wins_heart']}；非胜局：{data['losses_or_nonheart']}。",
        "",
        "### build 分布",
        "",
        md_table([{"build": k, "runs": v} for k, v in data["builds"].items()], ["build", "runs"]),
        "",
        "## 核心行为统计（all_830）",
        "",
        f"- 奖励屏：{card['screens']} 个；跳过：{card['skips']} 次（{card['skip_rate']:.2%}）；抓牌：{card['picks']} 次（{card['pick_rate']:.2%}）。",
        f"- 营火选择：{all_data['campfire']['total']} 次；{all_data['campfire']['choices']}。",
        f"- 删牌：{all_data['purge']['removed']} 次；商店购买：{all_data['shop']['purchases']} 次；日志记录的遗物获取：{all_data['relic']['logged_acquisitions']} 次。",
        "",
        "### 各幕奖励屏",
        "",
        md_table([{"act": k, **v} for k, v in card["by_act"].items()], ["act", "screens", "skips", "picks", "skip_rate", "pick_rate"]),
        "",
        "### 出现次数最多的卡牌",
        "",
        md_table([{"card": zh_name(r["name"], glossary), "offers": r["offers"], "picks": r["picks"],
                    "pick_rate": f"{r['pick_rate']:.2%}" if r["pick_rate"] is not None else ""}
                   for r in card["cards"][:40]], ["card", "offers", "picks", "pick_rate"]),
        "",
        "## 胜者参考线（wins_430）",
        "",
        "胜者参考线由 430 局心脏胜局计算。JSON 里的 `source_rows=830` 表示输入总行数，不能误读为 HP 曲线使用了 830 个胜局。",
        "",
        md_table([{"floor": r["floor"], "n": r["n"], "hp_frac": r["hp_frac"]}
                  for r in wins_data["hp_by_floor"]], ["floor", "n", "hp_frac"]),
        "",
        "## 人类战斗参考（7,704场）",
        "",
        md_table([{"act": k, **v} for k, v in data["fights"]["stats"]["by_act"].items()],
                 ["act", "n", "damage_mean", "damage_frac_mean", "turns_mean", "potions_mean"]),
        "",
        "## 当前结论",
        "",
        "1. 当前唯一合法的人类行为统计源是 830 局 post-2020-11-30 数据；旧 1,557 局/13,211 场数字全部降级为历史版本观察。",
        "2. 430 胜局可以用于构造胜者 HP 和战斗损失参考，但不能代表所有人类 A20 对局；比较模型一般行为时优先使用 `all_830`。",
        "3. 旧报告中关于跳过、延迟收益牌、营火升级、删牌、商店和路线的百分比必须以本报告的 830 局重算结果为准，不能直接沿用旧结论。",
        "4. 由于人类数据没有出牌动作，7,704 场战斗只能提供状态和结果参考，不能被当作人类战斗行为克隆数据。",
    ]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "human_runs_silent_a20.jsonl"))
    ap.add_argument("--fights", default=str(ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "fights_silent_a20.jsonl"))
    ap.add_argument("--json-out", default=str(ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "human_stats_830.json"))
    ap.add_argument("--md-out", default=str(ROOT.parent / "audit" / "human_data_830_stats_2026-12-19.md"))
    ap.add_argument("--glossary", default=str(ROOT.parent / "GLOSSARY.md"))
    a = ap.parse_args()
    source, fight_path, glossary_path = map(Path, (a.runs, a.fights, a.glossary))
    if not source.is_file() or not fight_path.is_file():
        raise SystemExit("runs and fights files must exist")
    runs = load_jsonl(source)
    fights = load_jsonl(fight_path)
    data = build_report(runs, fights, source, fight_path, glossary_path)
    json_out, md_out = Path(a.json_out), Path(a.md_out)
    json_out.parent.mkdir(parents=True, exist_ok=True)
    md_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    md_out.write_text(render_markdown(data, load_glossary(glossary_path)), encoding="utf-8")
    print(f"runs {len(runs)} wins {data['wins_heart']} fights {len(fights)} -> {json_out} / {md_out}", flush=True)


if __name__ == "__main__":
    main()
