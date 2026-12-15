"""Checks for the raw-id / observation-id and name-alias boundaries.

Run with no arguments::

    python verify/name_id_check.py

These are the failures that are invisible in ordinary training logs:

  * run-history internal relic ids (relicIds) vs display names (relicNames);
  * raw card enum ids (``start_combat`` scenarios) vs observation ids (raw + 1);
  * ambiguous basic-card names shared by all four characters (Strike_B/Strike_G/...);
  * the Singing Bowl card-reward skip spelling.

The alias table is compared with ``sim/include/constants/Relics.h`` itself, so adding a
renamed relic there without updating the Python resolver fails this check.
"""
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))

from sts_rl import RewardConfig, native  # noqa: E402
from sts_rl.rewards import CombatShaping  # noqa: E402

import card_facts_extra  # noqa: E402
import custom_rewards  # noqa: E402
import build_curriculum_v3 as curriculum_v3  # noqa: E402
import build_curriculum_v31 as curriculum_v31  # noqa: E402
import human_bc  # noqa: E402
import human_fights as hf  # noqa: E402
import import_human_runs  # noqa: E402
import ooc  # noqa: E402
import single_card_scenarios as scs  # noqa: E402


def relic_pairs():
    """(internal id, display name) pairs from the simulator's Relics.h."""
    lines = (ROOT / "sim" / "include" / "constants" / "Relics.h").read_text(encoding="utf-8").splitlines()

    def array(name):
        out, on = [], False
        for line in lines:
            if name in line and "[]" in line:
                on = True
                line = line.split("{", 1)[1] if "{" in line else ""
            if on:
                out += re.findall(r'"([^"]*)"', line)
                if "};" in line:
                    break
        return out

    names, ids = array("relicNames"), array("relicIds")
    assert len(names) == len(ids) == len(native.RELIC_NAMES), (len(names), len(ids), len(native.RELIC_NAMES))
    return list(zip(ids, names))


def main():
    # Every display name resolves, and internal relic ids resolve to the same simulator id.
    for i, name in enumerate(native.RELIC_NAMES):
        assert hf.relic_of(name) == i, (name, hf.relic_of(name), i)
    for internal, display in relic_pairs():
        if hf.norm(internal) == hf.norm(display):
            continue
        assert hf.relic_of(internal) == hf.relic_of(display), (internal, display,
                                                                hf.relic_of(internal), hf.relic_of(display))
    assert hf.relic_of("Akabeko") == 0, "relic id 0 is Akabeko, not an empty slot"
    assert hf.MAX_RELICS == 40, hf.MAX_RELICS

    # Internal IDs always resolve; duplicate display names remain intentionally ambiguous.
    display_counts = {}
    for name in native.CARD_NAMES:
        display_counts[hf.norm(name)] = display_counts.get(hf.norm(name), 0) + 1
    for name in native.CARD_NAMES:
        if display_counts[hf.norm(name)] == 1:
            assert hf.card_of(name)[0] is not None, name
    for name in native.CARD_IDS:
        assert hf.card_of(name)[0] is not None, name
    assert hf.card_of("Strike")[0] is None
    assert hf.card_of("Defend")[0] is None
    for name in native.POTION_NAMES:
        assert hf.bot_of(name) is not None, name
    for name in native.ENCOUNTER_NAMES:
        assert hf.ENCOUNTER.get(hf.norm(name)) is not None, name
    for name in hf.RELIC_ALIASES:
        assert hf.relic_of(name) is not None, name

    # Singing Bowl is the reward-skip spelling in the new run history.
    assert "Singing Bowl" in hf.SKIP_PICKS
    assert "Singing Bowl" in human_bc.SKIP_PICKS
    assert "Singing Bowl" in import_human_runs.SKIP

    # Human BC canonicalizes every relic spelling before vocabulary and state lookup.
    synthetic = {
        "relics": [],
        "relics_obtained": [{"floor": 1, "key": "Boot"}],
        "event_choices": [
            {"floor": 2, "relics_obtained": ["Golden Idol"], "relics_lost": ["Boot"]},
            {"floor": 4, "relics_obtained": ["Potion Belt"]},
        ],
        "items_purchased": ["The Boot", "Potion Belt"],
        "item_purchase_floors": [1, 3],
        "path_taken": ["M", "M", "M", "R"],
        "current_hp_per_floor": [70, 68, 66, 66],
        "max_hp_per_floor": [70, 70, 70, 70],
        "gold_per_floor": [0, 0, 0, 0],
        "card_choices": [{"floor": 3, "picked": "Footwork",
                           "not_picked": ["Footwork", "Acrobatics", "Dagger Spray"]}],
        "campfire_choices": [{"floor": 4, "key": "REST"}],
    }
    card_vocab, relic_vocab = human_bc.vocabularies([synthetic])
    assert relic_vocab.count("The Boot") == 1 and "Boot" not in relic_vocab
    assert "Golden Idol" in relic_vocab and "Potion Belt" in relic_vocab
    ring = native.RELIC_NAMES[hf.relic_of("Ring of the Snake")]
    assert human_bc.relic_set(synthetic, 1) == {ring, "The Boot"}
    assert human_bc.relic_set(synthetic, 2) == {ring, "Golden Idol"}
    assert human_bc.relic_set(synthetic, 3) == {ring, "Golden Idol", "Potion Belt"}
    assert human_bc.relic_set(synthetic, 4) == {ring, "Golden Idol", "Potion Belt"}
    assert human_bc.path_floor(16) == 18 and human_bc.path_floor(32) == 35
    assert human_bc.path_floor(47) == 50
    assert human_bc.path_floor(48) == 51
    assert human_bc.path_floor(49) == 53
    assert human_bc.path_floor(52) == 56
    assert {floor: human_bc.act_of(floor) for floor in (16, 17, 34, 51, 52, 53)} == {
        16: 1, 17: 1, 34: 2, 51: 3, 52: 3, 53: 4}

    # obtain_stats[0] is the authoritative floor-zero set, regardless of final relic order.
    neow_run = {
        "neow_bonus": "ONE_RARE_RELIC",
        "relic_stats": {"obtain_stats": [{"Ring of the Snake": 0, "Prismatic Shard": 0}]},
        "relics": ["Ring of the Snake", "The Boot", "Prismatic Shard"],
        "relics_obtained": [{"floor": 3, "key": "Boot"}],
    }
    assert set(hf.relic_state(neow_run, 0, include_floor=True)) == {ring, "Prismatic Shard"}
    assert set(hf.relic_state(neow_run, 2, include_floor=True)) == {ring, "Prismatic Shard"}
    assert set(hf.relic_state(neow_run, 3, include_floor=True)) == {ring, "Prismatic Shard", "The Boot"}
    potions_only = {
        "neow_bonus": "THREE_SMALL_POTIONS",
        "relic_stats": {"obtain_stats": [{"Ring of the Snake": 0}]},
        "relics": ["Ring of the Snake", "The Boot"],
        "relics_obtained": [{"floor": 3, "key": "Boot"}],
    }
    assert set(hf.relic_state(potions_only, 0, include_floor=True)) == {ring}

    boss_neow = {
        "neow_bonus": "BOSS_RELIC",
        "relic_stats": {"obtain_stats": [{"Ring of the Snake": 0, "Black Star": 0}]},
        "relics": ["Black Star"],
    }
    assert set(hf.relic_state(boss_neow, 100, include_floor=True)) == {"Black Star"}
    boss_neow_missing_stats = {
        "neow_bonus": "BOSS_RELIC",
        "relics": ["Busted Crown", "Pocketwatch"],
        "relics_obtained": [{"floor": 5, "key": "Pocketwatch"}],
    }
    assert set(hf.relic_state(boss_neow_missing_stats, 100, include_floor=True)) == {"Busted Crown", "Pocketwatch"}
    unknown_relic = {"relics_obtained": [{"floor": 1, "key": "Unrecognized Relic"}]}
    assert hf.relics_at(unknown_relic, 1) is not None
    assert hf.relic_state(unknown_relic, 2, strict=True) is None
    assert hf.relics_at(unknown_relic, 3) is None
    assert human_bc.relic_set(unknown_relic, 2) == {ring}
    for field in ("relics_obtained", "relics_lost"):
        unknown_event = {"event_choices": [{"floor": 2, field: ["Unrecognized Relic"]}]}
        assert hf.relics_at(unknown_event, 2) is not None
        assert hf.relics_at(unknown_event, 3) is None
    assert hf.relics_at({"boss_relics": [{"not_picked": ["Black Star"]}]}, 18) == [hf.relic_of(ring)]

    serpent = {
        "relic_stats": {"obtain_stats": [{"Ring of the Snake": 0}]},
        "relics_obtained": [{"floor": 17, "key": "Ring of the Serpent"}],
    }
    serpent_name = native.RELIC_NAMES[hf.relic_of("Ring of the Serpent")]
    assert set(hf.relic_state(serpent, 16, include_floor=True)) == {ring}
    assert set(hf.relic_state(serpent, 17, include_floor=True)) == {serpent_name}
    assert human_bc.relic_set(serpent, 17) == {serpent_name}
    assert set(hf.relic_state(serpent, 18)) == {serpent_name}
    assert set(hf.relics_at(serpent, 18)) == {hf.relic_of("Ring of the Serpent")}

    future_relics = {
        "neow_bonus": "RANDOM_COMMON_RELIC",
        "relics": ["Ring of the Snake", "The Boot", "Golden Idol"],
        "relics_obtained": [{"floor": 2, "key": "Boot"}],
        "event_choices": [{"floor": 3, "relics_obtained": ["Golden Idol"]}],
    }
    assert human_bc.relic_set(future_relics, 1) == {ring}
    assert human_bc.relic_set(future_relics, 3) == {ring, "The Boot", "Golden Idol"}
    card_ids = {name: i for i, name in enumerate(card_vocab)}
    relic_ids = {name: i for i, name in enumerate(relic_vocab)}
    stats = {"dropped": 0}
    ds, _ = human_bc.card_dataset([synthetic], [0], card_ids, relic_ids, stats)
    assert ds is not None and stats["dropped"] == 0
    _, _, card_num = human_bc.state_features(
        synthetic, 3, {}, human_bc.relic_set(synthetic, 3, relic_ids), card_ids, relic_ids)
    assert np.isclose(card_num[-1], 3 / 20)
    route, _ = human_bc.route_dataset([synthetic], [0], card_ids)
    campfire, _ = human_bc.campfire_dataset([synthetic], [0], card_ids)
    assert np.isclose(route.tensors[0][2, 6].item(), 2 / 20)
    assert np.isclose(campfire.tensors[0][0, 6].item(), 3 / 20)
    boss_route = {
        "path_taken": ["M"] * 17,
        "current_hp_per_floor": [70] * 18,
        "max_hp_per_floor": [70] * 18,
        "gold_per_floor": [0] * 18,
        "boss_relics": [{"picked": "Black Star"}],
    }
    boss_routes, _ = human_bc.route_dataset([boss_route], [0], card_ids)
    assert human_bc.path_floor(15) == 16 and human_bc.path_floor(16) == 18
    assert np.isclose(boss_routes.tensors[0][15, 6].item(), 1 / 20)
    assert np.isclose(boss_routes.tensors[0][16, 6].item(), 2 / 20)

    # Curriculum display aliases must pin generic basics to Silent's internal IDs.
    silent_strike = native.CARD_IDS.index("Strike_G")
    silent_defend = native.CARD_IDS.index("Defend_G")
    for curriculum in (curriculum_v3, curriculum_v31):
        assert curriculum.CARD_RAW_ID["Strike"] == silent_strike
        assert curriculum.CARD_RAW_ID["Defend"] == silent_defend
        assert curriculum.CARD_RAW_ID["Strike_G"] == silent_strike
        assert curriculum.CARD_RAW_ID["Defend_G"] == silent_defend
    assert custom_rewards.card_ids(["Strike_G"])[0] == silent_strike + 1
    assert custom_rewards.card_ids(["Defend_G"])[0] == silent_defend + 1
    assert card_facts_extra.build().shape[1] == len(native.CARD_NAMES)
    for name in custom_rewards.POISON + custom_rewards.STRENGTH:
        assert custom_rewards.card_ids([name])[0] == native.CARD_NAMES.index(name) + 1
    try:
        custom_rewards.card_ids(["Strike"])
    except ValueError:
        pass
    else:
        raise AssertionError("ambiguous Strike display name must be rejected")

    # The teacher vocabulary may contain run-history internal relic ids; OOC's native table uses display names.
    internal_for = {}
    for internal, display in hf.RELIC_ALIASES.items():
        internal_for.setdefault(hf.norm(display), internal)
    teacher_vocab = [internal_for.get(hf.norm(n), n) for n in native.RELIC_NAMES]
    teacher_index = ooc._index(teacher_vocab, native.RELIC_NAMES, native.RELIC_NAMES,
                               aliases=ooc._RELIC_DISPLAY_ALIASES)
    assert (teacher_index >= 0).all(), [native.RELIC_NAMES[i] for i in np.flatnonzero(teacher_index < 0)]

    # Silent basics are the *_G raw variants.  A generic "Strike"/"Defend" lookup must not be used to
    # build a Silent scenario: the first display name is Strike_B/Defend_B.
    assert native.CARD_IDS.index("Strike_G") != native.CARD_NAMES.index("Strike")
    assert native.CARD_IDS.index("Defend_G") != native.CARD_NAMES.index("Defend")
    assert scs.STRIKE == native.CARD_IDS.index("Strike_G"), scs.STRIKE
    assert scs.DEFEND == native.CARD_IDS.index("Defend_G"), scs.DEFEND

    # CombatShaping reads hand ids as observation ids; CARD_FACTS is raw-indexed.
    def obs(raw_id):
        o = np.zeros((1, native.OBS_SIZE), np.float32)
        o[0, 7] = 1
        o[0, native.OBS_LAYOUT["hand"][0]] = raw_id + 1
        return o

    sh = CombatShaping(1, RewardConfig(cards=0.004, cards_need_progress=False))
    footwork = native.CARD_IDS.index("Footwork")
    strike = native.CARD_IDS.index("Strike_G")
    assert bool(sh.before(obs(footwork), np.array([0], np.int32))["power"][0])
    assert not bool(sh.before(obs(strike), np.array([0], np.int32))["power"][0])

    real_data = ROOT.parent / "data" / "sts_human" / "final_2020_11_30" / "human_runs_silent_a20.jsonl"
    if real_data.exists():
        runs = human_bc.load_runs(real_data, all_outcomes=True)
        assert len(runs) == 830, len(runs)
        mismatches = []
        terminal_mismatches = []
        path_mismatches = []
        incompatible_paths = []
        path_positions = 0
        for run in runs:
            for floor in range(57):
                bc_state = human_bc.relic_set(run, floor)
                fight_state = {native.RELIC_NAMES[rid] for rid in hf.relics_at(run, floor + 1)}
                if bc_state != fight_state:
                    mismatches.append((run.get("play_id"), floor, bc_state, fight_state))
                    break
            final_names = {human_bc.canonical_relic(name) for name in (run.get("relics") or [])}
            final_state = hf.relic_state(run, 100, include_floor=True, strict=True)
            if final_state is None or set(final_state) != final_names:
                terminal_mismatches.append((run.get("play_id"), final_state, final_names))
            taken = run.get("path_taken") or []
            per_floor = run.get("path_per_floor") or []
            empty_floors = {i + 1 for i, room in enumerate(per_floor) if room is None}
            if (sum(room is not None for room in per_floor) != len(taken)
                    or not empty_floors.issubset({17, 34, 52, 57})):
                incompatible_paths.append((run.get("play_id"), len(taken), len(per_floor), sorted(empty_floors)))
                continue
            actual_floors = [i + 1 for i, room in enumerate(per_floor) if room is not None]
            for i, actual_floor in enumerate(actual_floors):
                floor = human_bc.path_floor(i)
                path_positions += 1
                if floor != actual_floor:
                    path_mismatches.append((run.get("play_id"), i, floor, actual_floor))
                    break
        assert not mismatches, mismatches[:5]
        assert not terminal_mismatches, terminal_mismatches[:5]
        assert not path_mismatches, path_mismatches[:5]
        print(f"relic timeline boundary check: {len(runs)} runs x 57 boundaries OK")
        print(f"terminal relic invariant: {len(runs)}/{len(runs)} exact matches")
        print(f"path_per_floor alignment: {len(runs) - len(incompatible_paths)} runs, {path_positions} positions OK")
        if incompatible_paths:
            print(f"path source inconsistencies (not checked): {incompatible_paths}")

    print("name/id check: OK")


if __name__ == "__main__":
    main()
