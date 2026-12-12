"""Damage distribution and damage-observation likelihoods (Champions, singles).

Formula and order follow the pinned Showdown source:
- sim/battle-actions.ts `getDamage`: crit ignores negative offensive and positive
  defensive boosts; base = tr(tr(tr(22 * bp * atk) / def) / 50) at level 50.
- data/mods/champions/scripts.ts `modifyDamage`: +2, (spread: n/a in singles),
  weather (not modelled: such hits are skipped), crit tr(x * 1.5), random roll
  tr(tr(x * (100 - r)) / 100) for r in 0..15, STAB `modify(x, 1.5)` (2 with
  Adaptability), type effectiveness (x2 per step / tr(x / 2) per step), burn
  `modify(x, 0.5)` for physical moves, `ModifyDamage` event modifiers, minimum 1,
  16-bit truncation.
- HP shown to the other player (sim/pokemon.ts `getHealth`, champions branch):
  floor(100 * hp / maxhp) or 1 when that is 0; `y`/`r` suffix at 20 and `g`/`y`
  at 50 tell which side of the exact 1/5 or 1/2 boundary the HP is.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from decision_ai.inference.pokemon.modifiers import M_0_5, M_1_5, chain, modify

LEVEL_FACTOR = 22  # tr(2 * 50 / 5 + 2)
ROLLS = 16


def boosted(stat: int, stage: int) -> int:
    stage = max(-6, min(6, stage))
    table = (2, 3, 4, 5, 6, 7, 8)  # /2
    if stage >= 0:
        return stat * table[stage] // 2
    return stat * 2 // table[-stage]


@dataclass(frozen=True)
class DamageInputs:
    base_power: int
    attack: int  # unboosted stat
    atk_boost: int
    defense: int
    def_boost: int
    crit: bool
    stab: bool
    type_mod: int
    burned_physical: bool
    bp_mods: tuple[int, ...] = ()
    atk_mods: tuple[int, ...] = ()
    def_mods: tuple[int, ...] = ()
    final_mods: tuple[int, ...] = ()
    stab_mod: int | None = None


def damage_rolls(x: DamageInputs) -> list[int]:
    """The 16 equally likely damage values."""
    atk_boost, def_boost = x.atk_boost, x.def_boost
    if x.crit:
        atk_boost = max(atk_boost, 0)
        def_boost = min(def_boost, 0)
    attack = boosted(x.attack, atk_boost)
    if x.atk_mods:
        attack = modify(attack, chain(x.atk_mods))
    defense = boosted(x.defense, def_boost)
    if x.def_mods:
        defense = modify(defense, chain(x.def_mods))
    defense = max(defense, 1)
    bp = x.base_power
    if x.bp_mods:
        bp = max(1, modify(bp, chain(x.bp_mods)))
    base = (LEVEL_FACTOR * bp * attack // defense) // 50
    base += 2
    if x.crit:
        base = base * 3 // 2
    final = chain(x.final_mods) if x.final_mods else 4096
    out = []
    for r in range(ROLLS):
        d = base * (100 - r) // 100
        if x.stab:
            d = modify(d, x.stab_mod or M_1_5)
        if x.type_mod > 0:
            d <<= x.type_mod
        elif x.type_mod < 0:
            for _ in range(-x.type_mod):
                d //= 2
        if x.burned_physical:
            d = modify(d, M_0_5)
        if final != 4096:
            d = modify(d, final)
        if d == 0:
            d = 1
        out.append(d & 0xFFFF)
    return out


def scaled_rolls(rolls: Sequence[int], factor: float) -> list[int]:
    """Rolls under an unknown extra modifier (approximate mixture component)."""
    return [max(1, int(d * factor)) for d in rolls]


# ------------------------------------------------------------- HP display
def shown_hp(hp: int, max_hp: int) -> tuple[int, str]:
    """(percent, colour suffix) as the opponent sees it (champions getHealth)."""
    if hp <= 0:
        return 0, ""
    pct = (100 * hp) // max_hp or 1
    suffix = ""
    if pct == 20:
        suffix = "y" if hp * 5 > max_hp else "r"
    elif pct == 50:
        suffix = "g" if hp * 2 > max_hp else "y"
    return pct, suffix


def parse_shown(cond: str) -> tuple[int, str, bool] | None:
    """'43/100' -> (43, '', False); '20/100y par' -> (20, 'y', False); '0 fnt' -> (0,'',True)."""
    if not cond:
        return None
    head = cond.split()[0]
    if head == "0":
        return 0, "", True
    if "/" not in head:
        return None
    cur, den = head.split("/", 1)
    suffix = ""
    while den and den[-1].isalpha():
        suffix = den[-1] + suffix
        den = den[:-1]
    try:
        return int(cur), suffix, cur == "0"
    except ValueError:
        return None


def hp_candidates(pct: int, suffix: str, max_hp: int) -> list[int]:
    """Exact HP values consistent with a shown percentage (+ suffix)."""
    if pct <= 0:
        return [0]
    return [h for h in range(1, max_hp + 1) if shown_hp(h, max_hp) == (pct, suffix)]


def likelihood_exact_hp(rolls: Sequence[int], hp_before: int, hp_after: int) -> float:
    """Own side (exact HP): P(observed HP change | rolls)."""
    if hp_after <= 0:
        return sum(1 for d in rolls if d >= hp_before) / len(rolls)
    dmg = hp_before - hp_after
    return sum(1 for d in rolls if d == dmg) / len(rolls)


def likelihood_shown_hp(
    rolls: Sequence[int],
    max_hp: int,
    before: tuple[int, str],
    after: tuple[int, str, bool],
) -> tuple[float, bool]:
    """Opponent side (shown %): (likelihood, exact_prior_state).

    The HP before the hit is uniform over the values consistent with the shown
    percentage unless it is exactly known (100/100 = full HP).
    """
    starts = hp_candidates(before[0], before[1], max_hp)
    if not starts:
        return 0.0, False
    exact_start = len(starts) == 1
    a_pct, a_suffix, a_fainted = after
    hits = 0
    for h0 in starts:
        for d in rolls:
            h1 = h0 - d
            if a_fainted:
                hits += h1 <= 0
            elif h1 > 0 and shown_hp(h1, max_hp) == (a_pct, a_suffix):
                hits += 1
    return hits / (len(starts) * len(rolls)), exact_start
