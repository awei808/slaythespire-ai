"""Inventory diff: which relics / powers / events exist in the sim vs the real game."""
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

def array_strings(path, varname):
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"%s\s*\[\]\s*\{([^}]*)\}" % varname, text, re.S)
    return [x.strip().strip('"') for x in m.group(1).split(",") if x.strip()]

relics_sim = enum_names(SIM / "include/constants/Relics.h", "RelicId")
relic_ids = array_strings(SIM / "include/constants/Relics.h", "relicIds")
powers_sim = enum_names(SIM / "include/constants/PlayerStatusEffects.h", "PlayerStatus")
mpowers_sim = enum_names(SIM / "include/constants/MonsterStatusEffects.h", "MonsterStatus")
events_sim = enum_names(SIM / "include/constants/Events.h", "Event")

game_relics = sorted(p.stem for p in (JAVA / "relics").glob("*.java"))
game_powers = sorted(p.stem for p in (JAVA / "powers").glob("*.java"))
game_events = sorted(p.stem for p in (JAVA / "events").rglob("*.java"))

print("=== counts ===")
print("relics  sim %d (ids %d)  game %d" % (len(relics_sim), len(relic_ids), len(game_relics)))
print("powers  sim %d + monster %d  game %d" % (len(powers_sim), len(mpowers_sim), len(game_powers)))
print("events  sim %d  game %d" % (len(events_sim), len(game_events)))

# relic match on the game's own id strings
sim_relic_ids = {norm(x) for x in relic_ids}
game_relic_n = {norm(x): x for x in game_relics}
missing_relics = sorted(game_relic_n[k] for k in game_relic_n if k not in sim_relic_ids)
print("\n=== relics in game, no matching sim id (%d) ===" % len(missing_relics))
print(missing_relics)

extra = sorted(x for x in relic_ids if norm(x) not in game_relic_n and x != "INVALID")
print("\n=== sim ids with no game class (%d) ===" % len(extra))
print(extra)

sim_p = {norm(x) for x in powers_sim} | {norm(x) for x in mpowers_sim}
game_p_n = {norm(x): x for x in game_powers}
missing_powers = sorted(game_p_n[k] for k in game_p_n if k not in sim_p)
print("\n=== powers in game, not in sim (%d) ===" % len(missing_powers))
print(missing_powers)

sim_e = {norm(x) for x in events_sim}
game_e_n = {norm(x): x for x in game_events}
missing_events = sorted(game_e_n[k] for k in game_e_n if k not in sim_e)
print("\n=== event classes in game, not in sim enum (%d) ===" % len(missing_events))
print(missing_events)
