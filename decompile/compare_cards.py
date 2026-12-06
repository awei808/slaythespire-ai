"""Compare Silent card metadata: decompiled Java (desktop-1.0.jar) vs sts_lightspeed C++ tables."""
import re, pathlib, sys

SIM = pathlib.Path(r"D:/slaythespire-ai/sts-lightspeed-toolkit/sim")
JAVA = pathlib.Path(r"D:/slaythespire-ai/decompile/out/com/megacrit/cardcrawl/cards/green")
H = (SIM / "include/constants/Cards.h").read_text(encoding="utf-8", errors="ignore")


def arr(name):
    m = re.search(re.escape(name) + r"\s*(?:\[[^\]]*\])?\s*=\s*\{(.*?)\};", H, re.S)
    if not m:
        raise SystemExit(f"array not found: {name}")
    return [x.strip() for x in m.group(1).split(",")]


def arr2(name):
    m = re.search(re.escape(name) + r"\s*\[2\]\[371\]\s*\{(.*?)\n\s*\};", H, re.S)
    body = m.group(1)
    blocks = re.findall(r"\{([^{}]*)\}", body)
    return [[x.strip() for x in b.split(",") if x.strip()] for b in blocks]


names = [x.strip('"') for x in arr("cardEnumStrings")]
idx = {n: i for i, n in enumerate(names)}
types = [x.split("::")[-1] for x in arr("cardTypes")]
rarities = [x.split("::")[-1] for x in arr("cardRarities")]
targets = [x.strip().lower() == "true" for x in arr("cardTargets")]
dmg = arr2("cardBaseDamage")

# getEnergyCost switch: group case labels until a return
cost_fn = H[H.index("static constexpr int getEnergyCost"):]
cost_fn = cost_fn[:cost_fn.index("\n    }", cost_fn.index("default:")) + 6]
cost = {}
labels = []
for line in cost_fn.splitlines():
    s = line.strip()
    m = re.match(r"case CardId::([A-Z0-9_]+):", s)
    if m:
        labels.append(m.group(1)); continue
    m = re.match(r"return\s+(.+);", s)
    if m and labels:
        expr = m.group(1)
        for lab in labels:
            cost[lab] = expr
        labels = []


def cpp_cost(name, up):
    e = cost.get(name, "1")
    if e.startswith("upgraded ?"):
        a, b = re.findall(r"-?\d+", e)
        return int(a) if up else int(b)
    return int(e)


def java(path):
    t = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"super\((.*?)\);", t, re.S)
    args = [a.strip() for a in re.split(r",(?![^()]*\))", m.group(1))]
    def num(pat):
        mm = re.search(pat + r"\s*=\s*(-?\d+)", t)
        return int(mm.group(1)) if mm else -1
    def up(pat):
        mm = re.search(pat + r"\((-?\d+)\)", t)
        return int(mm.group(1)) if mm else 0
    return {
        "cost": int(args[3]),
        "type": args[5].split(".")[-1],
        "rarity": args[7].split(".")[-1],
        "target": args[8].split(".")[-1],
        "dmg": num("baseDamage"),
        "block": num("baseBlock"),
        "magic": num("baseMagicNumber"),
        "up_dmg": up("upgradeDamage"),
        "up_block": up("upgradeBlock"),
        "up_magic": up("upgradeMagicNumber"),
        "up_cost": up("upgradeBaseCost"),
        "exhaust": "this.exhaust = true" in t,
        "retain": "this.selfRetain = true" in t or "this.retain = true" in t,
        "innate": "this.isInnate = true" in t,
    }


def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


jmap = {norm(p.stem): p for p in JAVA.glob("*.java")}
jmap["cripplingcloud"] = jmap.get("cripplingpoison", jmap.get("cripplingcloud"))
rows, miss, bad = [], [], []
for n, i in idx.items():
    if i == 0:
        continue
    jp = jmap.get(norm(n))
    if not jp:
        continue
    j = java(jp)
    c = {"cost": cpp_cost(n, False), "cost_up": cpp_cost(n, True),
         "type": types[i], "rarity": rarities[i],
         "target": "ENEMY" if targets[i] else "NONE",
         "dmg": int(dmg[0][i]), "dmg_up": int(dmg[1][i])}
    diffs = []
    if c["cost"] != j["cost"]:
        diffs.append(f"cost {j['cost']} vs {c['cost']}")
    if c["type"] != j["type"]:
        diffs.append(f"type {j['type']} vs {c['type']}")
    if c["rarity"] != j["rarity"]:
        diffs.append(f"rarity {j['rarity']} vs {c['rarity']}")
    if j["target"] == "ENEMY" and not targets[i]:
        diffs.append("target ENEMY vs NONE")
    if j["target"] in ("NONE", "SELF") and targets[i]:
        diffs.append(f"target {j['target']} vs ENEMY")
    if j["dmg"] != c["dmg"]:
        diffs.append(f"dmg {j['dmg']} vs {c['dmg']}")
    if j["dmg"] >= 0 and j["dmg"] + j["up_dmg"] != c["dmg_up"]:
        diffs.append(f"dmg+ {j['dmg'] + j['up_dmg']} vs {c['dmg_up']}")
    rows.append((n, c, j, diffs))
    if diffs:
        bad.append((n, diffs))

print(f"matched Silent cards: {len(rows)} / 75")
print(f"metadata mismatches: {len(bad)}")
for n, d in bad:
    print(f"  {n}: " + "; ".join(d))
print("\nblock/magic (sim not tabulated, Java values for spot check):")
for n in ("CATALYST", "DEADLY_POISON", "BLADE_DANCE", "WRAITH_FORM", "BURST", "WELL_LAID_PLANS", "CALCULATED_GAMBLE"):
    jp = jmap.get(norm(n))
    if jp:
        j = java(jp)
        print(f"  {n}: block={j['block']} (+{j['up_block']}) magic={j['magic']} (+{j['up_magic']}) exhaust={j['exhaust']} retain={j['retain']}")
