"""Effective speed and move-order likelihoods.

Showdown (pinned) order of operations, sim/pokemon.ts `getStat('spe')`:
boost stage (floor), then the `ModifySpe` event: chained modifiers (Choice Scarf
x1.5, Iron Ball x0.5, Tailwind x2, weather / terrain abilities x2, Quick Feet
x1.5); paralysis runs last (priority -101): `finalModify` then floor(x * 50/100)
unless Quick Feet. data/mods/champions/scripts.ts `getActionSpeed`: Trick Room
negates the speed (no 10000 - x underflow). Equal speeds are ordered at random.
"""

from __future__ import annotations

from dataclasses import dataclass

from decision_ai.inference.pokemon.damage_evidence import boosted
from decision_ai.inference.pokemon.modifiers import M_2, SPEED_ABILITIES, SPEED_ITEMS, chain, modify


@dataclass(frozen=True)
class SpeedField:
    weather: str | None
    terrain: str | None
    trick_room: bool


def ability_speed_mod(ability: str | None, field: SpeedField, status: str | None) -> int:
    if ability not in SPEED_ABILITIES:
        return 4096
    cond, mod = SPEED_ABILITIES[ability]
    kind, _, value = cond.partition(":")
    if kind == "weather" and field.weather == value:
        return mod
    if kind == "terrain" and field.terrain == value:
        return mod
    if kind == "status" and status:
        return mod
    return 4096


def effective_speed(
    stat: int,
    boost: int,
    *,
    item: str | None,
    ability: str | None,
    status: str | None,
    tailwind: bool,
    field: SpeedField,
) -> int:
    spe = boosted(stat, boost)
    mods = []
    if item in SPEED_ITEMS:
        mods.append(SPEED_ITEMS[item])
    a = ability_speed_mod(ability, field, status)
    if a != 4096:
        mods.append(a)
    if tailwind:
        mods.append(M_2)
    if mods:
        spe = modify(spe, chain(mods))
    if status == "par" and ability != "quickfeet":
        spe = spe * 50 // 100
    return spe


def p_first(speed_a: int, speed_b: int, trick_room: bool) -> float:
    """P(a acts before b) for equal priority."""
    if trick_room:
        speed_a, speed_b = -speed_a, -speed_b
    if speed_a > speed_b:
        return 1.0
    if speed_a < speed_b:
        return 0.0
    return 0.5
