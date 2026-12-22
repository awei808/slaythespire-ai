"""Checks of the reward shaping knobs (per-act weights, turn cost, combat base and relics).

    python verify/reward_check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings"))
from sts_rl import RewardConfig, native  # noqa: E402
from sts_rl.rewards import CombatShaping  # noqa: E402

N = 16
PL_OFF = native.OBS_LAYOUT["player"][0]
MO_OFF, MO_ROWS, MO_W = native.OBS_LAYOUT["monsters"]
HA_OFF, HA_ROWS, HA_W = native.OBS_LAYOUT["hand"]
# Silent basic cards use the *_G raw variants; "Strike"/"Defend" also name the other colors' basics.
STRIKE = native.CARD_IDS.index("Strike_G")
DEFEND = native.CARD_IDS.index("Defend_G")
FOOTWORK = native.CARD_NAMES.index("Footwork")
ACROBATICS = native.CARD_NAMES.index("Acrobatics")
DEBUFF = {k: native.MONSTER_BASE + list(native.MONSTER_STATUS_NAMES).index(k)
          for k in ("POISON", "VULNERABLE", "WEAK")}


def combat_obs(hp=50, block=0, energy=3, turn=1, dmg=0, hits=0, card=STRIKE, up=0):
    """One full observation in battle: monster 0 has ``hp``, the player is on ``turn`` with ``block``/``energy``,
    hand slot 0 holds ``card`` (a raw id; observations store raw + 1); dmg/hits are the monster's visible attack intent."""
    o = np.zeros((1, native.OBS_SIZE), np.float32)
    o[0, 7] = 1
    o[0, MO_OFF] = 1
    o[0, MO_OFF + 1] = hp
    o[0, MO_OFF + 2] = 100
    o[0, MO_OFF + 7] = 1
    o[0, MO_OFF + 8] = dmg
    o[0, MO_OFF + 9] = hits
    o[0, PL_OFF + 2] = block
    o[0, PL_OFF + 3] = energy
    o[0, PL_OFF + 4] = turn
    o[0, PL_OFF + 5] = 5
    o[0, PL_OFF + 6] = 10
    o[0, HA_OFF] = card + 1
    o[0, HA_OFF + 1] = up
    return o


def shaping_step(sh, before, after, action, ended=False):
    """One decision step through CombatShaping; returns the shaping reward of the step."""
    a = np.array([action], np.int32)
    ctx = sh.before(before, a)
    return float(sh.after(after, after, a, np.array([ended]), ctx)[0])


def row(hp=70, max_hp=70, gold=0, floor=1, act=1, in_battle=0, room=0):
    o = np.zeros(N, np.float32)
    o[[0, 1, 2, 3, 4, 7, 8]] = [hp, max_hp, gold, floor, act, in_battle, room]
    return o


def combat_shaping_checks():
    """Card-play reward, progress gate, per-turn/per-fight caps, no-progress penalty, fork and reset."""
    cfg = RewardConfig(cards=0.004, cards_turn_cap=10, cards_fight_cap=50, cards_need_progress=True,
                       noprog_after=3, noprog=-0.03, noprog_fight_cap=-0.30)
    # a damaging turn pays a card and keeps it; ending the turn after it costs nothing
    sh = CombatShaping(1, cfg)
    b = combat_obs(hp=50, energy=3, turn=1, dmg=10, hits=1)
    a = combat_obs(hp=45, energy=2, turn=1, dmg=10, hits=1)
    assert abs(shaping_step(sh, b, a, 0) - 0.004) < 1e-9
    assert abs(shaping_step(sh, a, combat_obs(hp=45, energy=3, turn=2, dmg=0, hits=0), 80)) < 1e-9
    assert sh.np_len[0] == 0

    # no progress: a Defend into no attack pays nothing, and the third consecutive turn adds -0.03
    for k in range(1, 4):
        turn = 1 + k
        b = combat_obs(hp=45, energy=3, turn=turn, dmg=0, hits=0, card=DEFEND)
        a = combat_obs(hp=45, block=5, energy=2, turn=turn, dmg=0, hits=0, card=DEFEND)
        assert shaping_step(sh, b, a, 0) == 0
        r = shaping_step(sh, a, combat_obs(hp=45, energy=3, turn=turn + 1, dmg=0, hits=0, card=DEFEND), 80)
        assert abs(r - (0.0 if k < 3 else -0.03)) < 1e-9, (k, r)
    assert sh.np_len[0] == 3 and abs(sh.fight_np[0] + 0.03) < 1e-9

    # the per-fight penalty cap: an almost-full fight only pays the room left
    sh.fight_np[0] = -0.29
    b = combat_obs(hp=45, energy=3, turn=5, dmg=0, hits=0, card=DEFEND)
    a = combat_obs(hp=45, block=5, energy=2, turn=5, dmg=0, hits=0, card=DEFEND)
    assert shaping_step(sh, b, a, 0) == 0
    r = shaping_step(sh, a, combat_obs(hp=45, energy=3, turn=6, dmg=0, hits=0, card=DEFEND), 80)
    assert abs(r + 0.01) < 1e-9, r
    assert abs(sh.fight_np[0] + 0.30) < 1e-9

    # per-turn cap: 12 paid cards a turn pay 10
    sh = CombatShaping(1, cfg)
    hp, total = 1000, 0.0
    for _ in range(12):
        b = combat_obs(hp=hp, energy=3, turn=1, card=STRIKE)
        hp -= 1
        a = combat_obs(hp=hp, energy=2, turn=1, card=STRIKE)
        total += shaping_step(sh, b, a, 0)
    assert abs(total - 10 * 0.004) < 1e-9, total
    assert shaping_step(sh, combat_obs(hp=hp, energy=3, turn=1, card=STRIKE),
                        combat_obs(hp=hp, energy=3, turn=2, card=STRIKE), 80) == 0

    # per-fight cap: six turns of ten cards pay 50
    sh = CombatShaping(1, cfg)
    hp, total = 1000, 0.0
    for turn in range(1, 7):
        for _ in range(10):
            b = combat_obs(hp=hp, energy=3, turn=turn, card=STRIKE)
            hp -= 1
            a = combat_obs(hp=hp, energy=2, turn=turn, card=STRIKE)
            total += shaping_step(sh, b, a, 0)
        total += shaping_step(sh, combat_obs(hp=hp, energy=3, turn=turn, card=STRIKE),
                              combat_obs(hp=hp, energy=3, turn=turn + 1, card=STRIKE), 80)
    assert abs(total - 50 * 0.004) < 1e-9, total

    # a Defend that actually blocks an attack is progress and pays; a draw-only play pays nothing
    sh = CombatShaping(1, cfg)
    b = combat_obs(hp=50, energy=3, turn=1, dmg=10, hits=1, card=DEFEND)
    a = combat_obs(hp=50, block=5, energy=2, turn=1, dmg=10, hits=1, card=DEFEND)
    assert abs(shaping_step(sh, b, a, 0) - 0.004) < 1e-9
    assert shaping_step(sh, a, combat_obs(hp=50, energy=3, turn=2, dmg=0, hits=0, card=DEFEND), 80) == 0
    assert sh.np_len[0] == 0
    sh = CombatShaping(1, cfg)
    b = combat_obs(hp=50, energy=3, turn=1, dmg=0, hits=0, card=ACROBATICS)
    a = combat_obs(hp=50, energy=2, turn=1, dmg=0, hits=0, card=ACROBATICS)
    assert shaping_step(sh, b, a, 0) == 0

    # a power is progress even with no damage, block or energy gain
    sh = CombatShaping(1, cfg)
    b = combat_obs(hp=50, energy=3, turn=1, dmg=10, hits=1, card=FOOTWORK)
    a = combat_obs(hp=50, energy=2, turn=1, dmg=10, hits=1, card=FOOTWORK)
    assert abs(shaping_step(sh, b, a, 0) - 0.004) < 1e-9
    assert shaping_step(sh, a, combat_obs(hp=50, energy=3, turn=2, dmg=10, hits=1, card=FOOTWORK), 80) == 0
    assert sh.np_len[0] == 0

    # fork copies the state; reset clears it
    sh = CombatShaping(2, cfg)
    b = np.concatenate([combat_obs(hp=50, energy=3, turn=1, dmg=10, hits=1)] * 2)
    a = np.concatenate([combat_obs(hp=45, energy=2, turn=1, dmg=10, hits=1)] * 2)
    act = np.array([0, 0], np.int32)
    ctx = sh.before(b, act)
    sh.after(a, a, act, np.array([False, False]), ctx)
    assert sh.plays.tolist() == [1, 1] and sh.in_fight.all()
    sh.plays[1], sh.in_fight[1] = 0, False
    sh.fork([0], [1])
    assert sh.plays[1] == sh.plays[0] == 1 and sh.in_fight[1] and sh.turn[1] == 1
    sh.reset()
    assert not sh.in_fight.any() and not sh.plays.any()


def main():
    zero = lambda n: np.zeros(n, bool)   # noqa: E731
    # the default weights are unchanged: a step that changes nothing pays nothing
    assert RewardConfig().compute(np.stack([row()]), np.stack([row()]), zero(1), zero(1))[0] == 0

    # floor: the per-act weights replace the scalar, and only the climb pays
    c = RewardConfig(floor_by_act=(0.1, 0.15, 0.2, 0.25))
    b = np.stack([row(floor=5, act=1), row(floor=5, act=2), row(floor=5, act=3), row(floor=5, act=4)])
    a = np.stack([row(floor=6, act=1), row(floor=6, act=2), row(floor=6, act=3), row(floor=6, act=4)])
    assert np.allclose(c.compute(b, a, zero(4), zero(4)), [0.1, 0.15, 0.2, 0.25])
    assert np.allclose(c.compute(a, a, zero(4), zero(4)), 0), "no climb, no pay"

    # hp: a point lost early costs more than the same point lost late, and nothing where the weight is zero
    c = RewardConfig(hp_by_act=(0.3, 0.15, 0.05, 0.0))
    b = np.stack([row(hp=70, act=1), row(hp=70, act=2), row(hp=70, act=3)])
    a = b.copy()
    a[:, 0] = 60
    r = c.compute(b, a, zero(3), zero(3))
    assert np.allclose(r, [-0.3 * 10 / 70, -0.15 * 10 / 70, -0.05 * 10 / 70])

    # healing counts heal_scale; damage is unchanged
    c = RewardConfig(hp_by_act=(0.3, 0.15, 0.05, 0.0), heal_scale=0.5)
    b = np.stack([row(hp=50), row(hp=50)])
    a = np.stack([row(hp=40), row(hp=60)])
    assert np.allclose(c.compute(b, a, zero(2), zero(2)), [-0.3 * 10 / 70, 0.3 * 10 * 0.5 / 70])

    # battle/idle HP layering scales the hp term only; damage in battle keeps its weight, idle damage is halved
    c = RewardConfig(hp=0.5, hp_battle_scale=1.0, hp_idle_scale=0.5)
    b = np.stack([row(hp=70, in_battle=1), row(hp=70, in_battle=0)])
    a = np.stack([row(hp=60, in_battle=1), row(hp=60, in_battle=0)])
    assert np.allclose(c.compute(b, a, zero(2), zero(2)), [-0.5 * 10 / 70, -0.5 * 10 / 70 * 0.5])

    # human hp reference: paid only when the floor goes up; above the human line pays, below costs
    c = RewardConfig(floor=0.0, human_hp=0.5, human_hp_by_floor=(0.5, 0.4))
    b = np.stack([row(floor=1, hp=60, max_hp=100), row(floor=2, hp=60, max_hp=100), row(floor=1, hp=30, max_hp=100)])
    a = np.stack([row(floor=2, hp=60, max_hp=100), row(floor=2, hp=30, max_hp=100), row(floor=2, hp=30, max_hp=100)])
    r = c.compute(b, a, zero(3), zero(3))
    assert np.allclose(r, [0.1, 0.0, -0.05])

    # turn: paid on the end-turn action only; 20 * step is "one turn costs twenty steps"
    c = RewardConfig(step=-0.0005, turn=-0.01)
    r = c.compute(np.stack([row()] * 2), np.stack([row()] * 2), zero(2), zero(2), np.array([True, False]))
    assert np.allclose(r, [-0.0105, -0.0005])
    assert np.isclose(c.turn, 20 * c.step)

    # the scalar weights still work when no schedule is set, and win / loss are untouched
    c = RewardConfig(floor=0.1, hp=0.5, win=1.0, loss=-0.5)
    b = np.stack([row(floor=5, hp=70), row(floor=5, hp=70)])
    a = np.stack([row(floor=6, hp=63), row(floor=5, hp=70)])
    r = c.compute(b, a, np.array([True, False]), np.array([False, True]))
    assert np.allclose(r, [0.1 + 0.5 * (-7 / 70) + 1.0, -0.5])

    # every fight pays the combat base; elite/boss are optional extra bonuses
    c = RewardConfig(combat=0.05)
    b = np.stack([row(in_battle=1, room=0), row(in_battle=1, room=4), row(in_battle=1, room=7)])
    a = np.stack([row(in_battle=0), row(in_battle=0), row(in_battle=0)])
    assert np.allclose(c.compute(b, a, zero(3), zero(3)), 0.05)
    c = RewardConfig(combat=0.05, elite=0.2, boss=0.5)
    assert np.allclose(c.compute(b, a, zero(3), zero(3)), [0.05, 0.25, 0.55])

    # relic: pay new ids once; boss-tier ids use boss_relic; removal pays nothing
    boss_id = next(i + 1 for i, f in enumerate(native.RELIC_FACTS) if f[3] > 0)
    plain_id = 1
    assert native.RELIC_FACTS[plain_id - 1][3] == 0
    c = RewardConfig(relic=0.15, boss_relic=0.45)
    b_rel = np.zeros((4, 4), np.int64)
    a_rel = b_rel.copy()
    a_rel[0, 0] = plain_id
    a_rel[1, 0] = boss_id
    a_rel[2, :2] = [plain_id, boss_id]
    b_rel[3, 0] = plain_id          # removed: no reward
    r = c.compute(np.stack([row()] * 4), np.stack([row()] * 4), zero(4), zero(4),
                  before_relics=b_rel, after_relics=a_rel)
    assert np.allclose(r, [0.15, 0.45, 0.60, 0.0])

    # full observations are accepted too: the relic block is read automatically
    off, rows, width = native.OBS_LAYOUT["relics"]
    o0 = np.zeros((2, native.OBS_SIZE), np.float32)
    o1 = o0.copy()
    o1[0, off] = plain_id
    o1[1, off] = boss_id
    assert np.allclose(c.compute(o0, o1, zero(2), zero(2)), [0.15, 0.45])

    # terminal deck terms: paid once on win/loss (not truncation), reading the final deck block.  Upgraded
    # Strike/Defend get their upgraded tier weight and the universal upgraded-card term as well.
    def deck_obs(cards):
        o = np.zeros((1, native.OBS_SIZE), np.float32)
        doff, drows, dw = native.OBS_LAYOUT["deck"]
        for i, (cid, up) in enumerate(cards):
            o[0, doff + i * dw] = cid + 1
            o[0, doff + i * dw + 1] = float(up)
        return o
    c = RewardConfig(win=0.0, heart=0.0, deck_strike=-0.015, deck_strike_up=-0.02, deck_defend=0.005,
                     deck_defend_up=0.01, deck_upgraded=0.005)
    final = deck_obs([(STRIKE, 0), (STRIKE, 0), (STRIKE, 1), (DEFEND, 0), (DEFEND, 1),
                      (ACROBATICS, 1), (ACROBATICS, 0)])
    # 2 base Strikes, 1 upgraded Strike, 1 base Defend, 1 upgraded Defend, 3 upgraded cards
    expected = 2 * -0.015 + -0.02 + 0.005 + 0.01 + 3 * 0.005
    b = np.stack([row()] * 3)
    a = b.copy()
    r = c.compute(b, a, np.array([True, False, False]), np.array([False, True, False]),
                  final_obs=np.repeat(final, 3, axis=0))
    assert np.allclose(r, [expected, expected, 0.0]), r
    assert np.allclose(c.compute(b, a, np.array([True, False, False]), np.array([False, True, False])),
                       [0.0, 0.0, 0.0]), "no final observation means no deck term"
    combat_shaping_checks()
    print("reward check: OK")


if __name__ == "__main__":
    main()
