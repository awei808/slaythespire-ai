"""Inventory diff v2: powers (strip Power suffix) and events (side-by-side)."""
import re
import pathlib

SIM = pathlib.Path(r"D:/slaythespire-ai/sts-lightspeed-toolkit/sim")
JAVA = pathlib.Path(r"D:/slaythespire-ai/decompile/full_out/com/megacrit/cardcrawl")

def norm(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())

def enum_names(path, name):
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"enum class %s\s*:\s*std::uint8_t\s*\{(.*?)\};" % name, text, re.S)
    if not m:
        m = re.search(r"enum class %s\s*\{(.*?)\};" % name, text, re.S)
    body = re.sub(r"//[^\n]*", "", m.group(1))
    return [x.strip() for x in body.split(",") if x.strip()]

powers_sim = enum_names(SIM / "include/constants/PlayerStatusEffects.h", "PlayerStatus")
mpowers_sim = enum_names(SIM / "include/constants/MonsterStatusEffects.h", "MonsterStatus")
events_sim = enum_names(SIM / "include/constants/Events.h", "Event")

game_powers = sorted(p.stem for p in (JAVA / "powers").glob("*.java"))
game_events = sorted(p.stem for p in (JAVA / "events").rglob("*.java"))

sim_p = {norm(x) for x in powers_sim} | {norm(x) for x in mpowers_sim}
# game class -> strip trailing "Power"
game_p = {norm(re.sub(r"Power$", "", x)): x for x in game_powers}
missing = sorted(game_p[k] for k in game_p if k not in sim_p)
print("=== powers in game, not matched in sim (%d) ===" % len(missing))
print(missing)
print("\nsim powers with no game class:")
inv = {v: k for k, v in game_p.items()}
print(sorted(x for x in (powers_sim + mpowers_sim) if norm(x) not in inv))

print("\n=== sim events (%d) ===" % len(events_sim))
print(events_sim)
print("\n=== game events (%d) ===" % len(game_events))
print(game_events)
