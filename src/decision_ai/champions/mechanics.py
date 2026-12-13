"""Simplified, explicitly-labelled battle mechanics for heuristic policies.

This is NOT a damage calculator. It provides:

* `classify_move`: what kind of move this is and how well our heuristics can
  value it (SUPPORTED / APPROXIMATE / UNSUPPORTED), derived from Showdown static
  data plus the list of function-valued keys (`callbacks`) exported with it.
* Champions stat formulas (data/mods/champions/scripts.ts `statModify`, the
  non-"Level Clause Mod" branch used by BSS Reg M-D).
* `estimate_damage`: the standard damage formula with average random roll and
  no crit, used only as a *heuristic*. Ignores most items/abilities/field.
* Ability/item immunities that the TypeChart cannot express. Showdown
  implements these as functions, so they are listed here explicitly and
  validated against the catalog (`validate_tables`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING

from decision_ai.ids import to_id

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog, MoveInfo

LEVEL = 50
AVERAGE_RANDOM = 0.925  # mean of the 0.85..1.00 damage roll
STAB = 1.5
# Gen 5+ distribution for 2-5 hit moves: 2,3 hits 35% each; 4,5 hits 15% each.
EXPECTED_HITS_2_TO_5 = 2 * 0.35 + 3 * 0.35 + 4 * 0.15 + 5 * 0.15  # 3.1


class Support(StrEnum):
    SUPPORTED = "supported"  # valued from static data as intended
    APPROXIMATE = "approximate"  # valued with an explicit simplification
    UNSUPPORTED = "unsupported"  # cannot be valued; policies use a fallback rule


class MoveKind(StrEnum):
    ATTACK = "attack"
    FIXED_DAMAGE = "fixed_damage"
    MULTI_HIT = "multi_hit"
    VARIABLE_POWER = "variable_power"
    OHKO = "ohko"
    CHARGE = "charge"
    SELF_SWITCH_ATTACK = "self_switch_attack"
    RECOIL_ATTACK = "recoil_attack"
    CONDITIONAL_ATTACK = "conditional_attack"
    # status moves
    BOOST = "boost"
    HEAL = "heal"
    INFLICT_STATUS = "inflict_status"
    HAZARD = "hazard"
    SCREEN = "screen"
    PROTECT = "protect"
    WEATHER = "weather"
    TERRAIN = "terrain"
    FIELD = "field"
    OTHER_STATUS = "other_status"


HAZARDS = {"stealthrock", "spikes", "toxicspikes", "stickyweb"}
HAZARD_MAX_LAYERS = {"stealthrock": 1, "spikes": 3, "toxicspikes": 2, "stickyweb": 1}
SCREENS = {"reflect", "lightscreen", "auroraveil"}
# Moves that undo the target's (or every Pokémon's) stat stages. The effect is a
# Showdown function (onHit / onHitField), not static data, so the moves are listed
# like HAZARDS. Phazing moves are read from the data (`forceSwitch`) instead.
BOOST_REMOVAL = {"haze", "clearsmog", "freezyfrost", "spectralthief", "topsyturvy"}


# Weather (observation `field.weather` ids, as poke-env names them) -> kind.
# Snow (Snowscape, the only snow weather legal in Champions) raises Ice-types' Def
# x1.5; the old Hail does not (and is not legal), so it is a separate kind.
WEATHER_KINDS = {
    "sunnyday": "sun", "desolateland": "sun",
    "raindance": "rain", "primordialsea": "rain",
    "sandstorm": "sand", "snowscape": "snow", "snow": "snow", "hail": "hail",
}  # fmt: skip
WEATHER_NEGATING_ABILITIES = {"cloudnine", "airlock"}
# Two-turn moves that skip the charge turn in a weather (a Showdown function, so
# listed like HAZARDS), and Solar Beam / Blade's power halving in other weathers.
CHARGE_SKIPPED_IN = {"solarbeam": "sun", "solarblade": "sun", "electroshot": "rain"}
SOLAR_MOVES = {"solarbeam", "solarblade"}
SOLAR_WEAK_WEATHERS = {"rain", "sand", "snow", "hail"}
# Abilities whose holder's moves act as in a weather whatever the field's weather
# (Mega Sol: Pokemon.effectiveWeather() in Showdown's sim/pokemon.ts).
WEATHER_OVERRIDE_ABILITIES = {"megasol": "sun"}
UMBRELLA_ITEM = "utilityumbrella"  # its holder ignores sun and rain


def weather_kind(weather_ids: object) -> str | None:
    """The active weather kind ("sun", "rain", "sand", "snow", "hail") from the
    observation's weather ids, or None."""
    for wid in weather_ids or ():
        kind = WEATHER_KINDS.get(str(wid))
        if kind:
            return kind
    return None


def holder_weather(weather: str | None, item: str | None) -> str | None:
    """The weather as it applies to one Pokémon (Utility Umbrella drops sun / rain)."""
    if weather in ("sun", "rain") and item == UMBRELLA_ITEM:
        return None
    return weather


def weather_defense_factor(types: object, stat: str, weather: str | None) -> float:
    """Sandstorm: Rock-types' SpD x1.5. Snow (Snowscape): Ice-types' Def x1.5.
    Hail has neither."""
    types = tuple(types or ())
    if weather == "sand" and stat == "spd" and "Rock" in types:
        return 1.5
    if weather == "snow" and stat == "def" and "Ice" in types:
        return 1.5
    return 1.0


def weather_damage_factor(move_type: str, weather: str | None) -> float:
    """Sun / rain modifier on Fire and Water moves (Utility Umbrella is handled by the caller)."""
    if weather == "sun":
        return {"Fire": 1.5, "Water": 0.5}.get(move_type, 1.0)
    if weather == "rain":
        return {"Water": 1.5, "Fire": 0.5}.get(move_type, 1.0)
    return 1.0


def removes_boosts(move: object) -> bool:
    """True if `move` (a MoveInfo) can take away the target's stat stages."""
    raw = getattr(move, "raw", None) or {}
    return getattr(move, "id", None) in BOOST_REMOVAL or bool(raw.get("forceSwitch"))


# Moves whose success depends on a condition checked by a Showdown function.
_CONDITION_CALLBACKS = {"onTry", "onTryMove", "beforeMoveCallback", "onTryHit", "onDisableMove"}

# Ability -> attacking type it makes the holder immune to (Showdown: onTryHit /
# isGrounded checks; not representable in the TypeChart).
ABILITY_TYPE_IMMUNITY = {
    "levitate": "Ground",
    "eartheater": "Ground",
    "flashfire": "Fire",
    "wellbakedbody": "Fire",
    "waterabsorb": "Water",
    "stormdrain": "Water",
    "dryskin": "Water",
    "voltabsorb": "Electric",
    "lightningrod": "Electric",
    "motordrive": "Electric",
    "sapsipper": "Grass",
}
ITEM_TYPE_IMMUNITY = {"airballoon": "Ground"}
# Types that cannot receive a major status (Showdown `setStatus` immunity).
STATUS_TYPE_IMMUNITY = {
    "brn": {"Fire"},
    "par": {"Electric"},
    "psn": {"Poison", "Steel"},
    "tox": {"Poison", "Steel"},
    "frz": {"Ice"},
}


@dataclass(frozen=True)
class MoveProfile:
    move_id: str
    kind: MoveKind
    support: Support
    estimated_power: float | None  # comparable "base power" for heuristics, None if unknown
    notes: tuple[str, ...] = ()
    recoil_fraction: float = 0.0  # of damage dealt
    drain_fraction: float = 0.0
    self_switch: bool = False
    status: str | None = None  # status inflicted by a status move
    boosts: dict[str, int] = field(default_factory=dict)  # self boosts from a status move
    heal_fraction: float = 0.0  # of max HP
    side_condition: str | None = None


def _frac(pair) -> float:
    return float(pair[0]) / float(pair[1]) if pair else 0.0


def classify_move(move: MoveInfo) -> MoveProfile:
    raw = move.raw
    cbs = set(move.callbacks)
    notes: list[str] = []
    if move.category == "Status":
        return _classify_status(move, notes)

    bp = float(move.base_power)
    recoil = _frac(raw.get("recoil"))
    drain = _frac(raw.get("drain"))
    common = {
        "recoil_fraction": recoil,
        "drain_fraction": drain,
        "self_switch": bool(raw.get("selfSwitch")),
    }
    if raw.get("ohko"):
        return MoveProfile(move.id, MoveKind.OHKO, Support.UNSUPPORTED, None, ("ohko",), **common)
    if raw.get("damage") is not None or "damageCallback" in cbs:
        dmg = raw.get("damage")
        if dmg == "level" or isinstance(dmg, int):
            return MoveProfile(
                move.id, MoveKind.FIXED_DAMAGE, Support.SUPPORTED, None,
                (f"fixed damage: {dmg}",), **common,
            )  # fmt: skip
        return MoveProfile(
            move.id, MoveKind.FIXED_DAMAGE, Support.UNSUPPORTED, None,
            ("damageCallback",), **common,
        )  # fmt: skip
    if "basePowerCallback" in cbs or bp == 0:
        return MoveProfile(
            move.id, MoveKind.VARIABLE_POWER, Support.UNSUPPORTED, None,
            ("basePowerCallback",), **common,
        )  # fmt: skip
    if "charge" in move.flags or raw.get("flags", {}).get("recharge"):
        notes.append("two-turn: power halved per turn used")
        return MoveProfile(
            move.id, MoveKind.CHARGE, Support.APPROXIMATE, bp / 2, tuple(notes), **common
        )
    multihit = raw.get("multihit")
    if multihit:
        if raw.get("multiaccuracy"):
            notes.append("multiaccuracy approximated as all hits")
        if isinstance(multihit, (list, tuple)):
            hits = EXPECTED_HITS_2_TO_5 if tuple(multihit) == (2, 5) else sum(multihit) / 2
            notes.append(f"expected hits {hits:g}")
            support = Support.APPROXIMATE
        else:
            hits = float(multihit)
            support = Support.APPROXIMATE if raw.get("multiaccuracy") else Support.SUPPORTED
        return MoveProfile(move.id, MoveKind.MULTI_HIT, support, bp * hits, tuple(notes), **common)
    if "onBasePower" in cbs or "onModifyMove" in cbs or "onModifyType" in cbs:
        notes.append("conditional power/type modifier ignored")
    if cbs & _CONDITION_CALLBACKS:
        notes.append("usage condition not modelled (may fail)")
        return MoveProfile(
            move.id, MoveKind.CONDITIONAL_ATTACK, Support.APPROXIMATE, bp, tuple(notes), **common
        )
    if raw.get("selfSwitch"):
        return MoveProfile(
            move.id, MoveKind.SELF_SWITCH_ATTACK, Support.SUPPORTED, bp, tuple(notes), **common
        )
    if recoil or raw.get("hasCrashDamage") or raw.get("mindBlownRecoil"):
        return MoveProfile(
            move.id, MoveKind.RECOIL_ATTACK, Support.APPROXIMATE, bp, tuple(notes), **common
        )
    support = Support.APPROXIMATE if notes else Support.SUPPORTED
    return MoveProfile(move.id, MoveKind.ATTACK, support, bp, tuple(notes), **common)


def _classify_status(move: MoveInfo, notes: list[str]) -> MoveProfile:
    raw = move.raw
    side = raw.get("sideCondition")
    if side in HAZARDS:
        return MoveProfile(move.id, MoveKind.HAZARD, Support.SUPPORTED, None, side_condition=side)
    if side in SCREENS:
        support = Support.APPROXIMATE if side == "auroraveil" else Support.SUPPORTED
        return MoveProfile(move.id, MoveKind.SCREEN, support, None, side_condition=side)
    if raw.get("stallingMove"):
        return MoveProfile(move.id, MoveKind.PROTECT, Support.APPROXIMATE, None)
    # Any function-valued behaviour (weather-dependent healing, HP costs, once-only
    # moves, extra volatile effects...) is not modelled: such moves are approximate.
    modelled = Support.APPROXIMATE if move.callbacks else Support.SUPPORTED
    if raw.get("status"):
        return MoveProfile(move.id, MoveKind.INFLICT_STATUS, modelled, None, status=raw["status"])
    if raw.get("heal"):
        return MoveProfile(move.id, MoveKind.HEAL, modelled, None, heal_fraction=_frac(raw["heal"]))
    if "heal" in move.flags and move.target == "self" and "onHit" in move.callbacks:
        # Healing computed by a callback (e.g. weather-dependent): base amount 1/2 assumed.
        return MoveProfile(
            move.id, MoveKind.HEAL, Support.APPROXIMATE, None,
            ("heal amount from callback: 1/2 assumed",), heal_fraction=0.5,
        )  # fmt: skip
    if raw.get("boosts") and move.target == "self":
        return MoveProfile(move.id, MoveKind.BOOST, modelled, None, boosts=dict(raw["boosts"]))
    if raw.get("weather"):
        return MoveProfile(move.id, MoveKind.WEATHER, Support.UNSUPPORTED, None, ("weather",))
    if raw.get("terrain"):
        return MoveProfile(move.id, MoveKind.TERRAIN, Support.UNSUPPORTED, None, ("terrain",))
    if raw.get("pseudoWeather"):
        return MoveProfile(
            move.id, MoveKind.FIELD, Support.UNSUPPORTED, None, (raw["pseudoWeather"],)
        )
    return MoveProfile(move.id, MoveKind.OTHER_STATUS, Support.UNSUPPORTED, None)


# ---------------------------------------------------------------- immunities
def ability_immunity(move_type: str, ability_id: str | None) -> bool:
    return bool(ability_id) and ABILITY_TYPE_IMMUNITY.get(to_id(ability_id)) == move_type


def item_immunity(move_type: str, item_id: str | None) -> bool:
    return bool(item_id) and ITEM_TYPE_IMMUNITY.get(to_id(item_id)) == move_type


def status_immune(status: str, defender_types: tuple[str, ...] | list[str]) -> bool:
    return bool(STATUS_TYPE_IMMUNITY.get(status, set()) & set(defender_types))


def type_immunity_applies(move: MoveInfo) -> bool:
    """Showdown: status moves ignore type immunity unless `ignoreImmunity: false`."""
    if move.category == "Status":
        return move.raw.get("ignoreImmunity") is False
    return not move.raw.get("ignoreImmunity")


def validate_tables(catalog: Catalog) -> list[str]:
    """Problems with the hand-listed behaviour tables (should be empty)."""
    problems = []
    for aid, t in ABILITY_TYPE_IMMUNITY.items():
        if not catalog.type_chart.types or t.lower() not in catalog.type_chart.types:
            problems.append(f"type {t} unknown")
        try:
            catalog.get_ability(aid)
        except KeyError:
            problems.append(f"ability {aid} not in Champions data")
    for iid in ITEM_TYPE_IMMUNITY:
        try:
            catalog.get_item(iid)
        except KeyError:
            problems.append(f"item {iid} not in Champions data")
    return problems


# ---------------------------------------------------------- stats / damage
def boost_multiplier(stage: int) -> float:
    stage = max(-6, min(6, stage))
    return (2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)


def champions_stat(base: int, stat_points: int = 0, nature: float = 1.0) -> int:
    """Non-HP stat at level 50 in Champions: floor((base + SP + 20) * nature)."""
    return math.floor((base + stat_points + 20) * nature)


def champions_hp(base: int, stat_points: int = 0) -> int:
    return base + stat_points + 75


def estimate_damage(
    *,
    power: float,
    attack: float,
    defense: float,
    stab: bool,
    effectiveness: float,
    burned_physical: bool = False,
) -> float:
    """Average-roll damage (HP) from the standard formula; heuristic only."""
    if power <= 0 or effectiveness == 0 or defense <= 0:
        return 0.0
    base = math.floor(math.floor((2 * LEVEL / 5 + 2) * power * attack / defense) / 50) + 2
    dmg = base * AVERAGE_RANDOM * (STAB if stab else 1.0) * effectiveness
    if burned_physical:
        dmg *= 0.5
    return dmg
