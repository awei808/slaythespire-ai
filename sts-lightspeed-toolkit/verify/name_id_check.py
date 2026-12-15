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
sys.path.insert(0, str(ROOT / "tools"))

from sts_rl import RewardConfig, native  # noqa: E402
from sts_rl.rewards import CombatShaping  # noqa: E402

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

    # All card/potion/encounter names used by run-history files resolve through the shared tables.
    for name in native.CARD_NAMES:
        assert hf.card_of(name)[0] is not None, name
    for name in native.CARD_IDS:
        assert hf.card_of(name)[0] is not None, name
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

    print("name/id check: OK")


if __name__ == "__main__":
    main()
