"""Supported item / ability effects for speed and damage likelihoods.

Every value below was read from the pinned Showdown source (data/items.ts,
data/abilities.ts; none of these entries is overridden by data/mods/champions,
except where noted). Effects not listed here are *unsupported*: a hypothesis
holding an item / ability whose Showdown callbacks touch the quantity in question
is evaluated with an approximate (mixture) likelihood instead of an exact one.

Integer arithmetic follows sim/battle.ts:
- `modify(value, m)`: tr((tr(value * tr(m * 4096)) + 2047) / 4096)
- `chainModify` combines 4096-based modifiers: (prev * next + 2048) >> 12
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# 4096-based modifiers
M_1_5 = 6144
M_2 = 8192
M_0_5 = 2048
M_0_75 = 3072


def to4096(num: float, den: float = 1.0) -> int:
    return int(num * 4096 / den)


def chain(mods: Iterable[int]) -> int:
    m = 4096
    for nxt in mods:
        m = (m * nxt + 2048) >> 12
    return m


def modify(value: int, mod4096: int) -> int:
    """sim/battle.ts `modify` with a 4096-based modifier."""
    if mod4096 == 4096:
        return value
    return (value * mod4096 + 2047) // 4096


# ----------------------------------------------------------------- speed
SPEED_CALLBACK = re.compile(r"ModifySpe")
PRIORITY_CALLBACK = re.compile(r"ModifyPriority|FractionalPriority")

# item -> 4096 modifier applied in ModifySpe (only while the item is held)
SPEED_ITEMS = {"choicescarf": M_1_5, "ironball": M_0_5}
# ability -> (condition, modifier); condition evaluated by speed_evidence
SPEED_ABILITIES = {
    "swiftswim": ("weather:raindance", M_2),
    "chlorophyll": ("weather:sunnyday", M_2),
    "sandrush": ("weather:sandstorm", M_2),
    "slushrush": ("weather:snowscape", M_2),
    "surgesurfer": ("terrain:electricterrain", M_2),
    "quickfeet": ("status", M_1_5),  # also cancels the paralysis halving
}

# ----------------------------------------------------------------- damage
DAMAGE_CALLBACK = re.compile(
    r"BasePower|ModifyAtk|ModifySpA|ModifyDef|ModifySpD|ModifyDamage|ModifySTAB|"
    r"ModifyType|Effectiveness|ModifyBoost|onAnyModify|AnyBasePower"
)

TYPE_BOOST_ITEMS = {
    "charcoal": "Fire",
    "mysticwater": "Water",
    "miracleseed": "Grass",
    "magnet": "Electric",
    "nevermeltice": "Ice",
    "blackbelt": "Fighting",
    "poisonbarb": "Poison",
    "softsand": "Ground",
    "sharpbeak": "Flying",
    "twistedspoon": "Psychic",
    "silverpowder": "Bug",
    "hardstone": "Rock",
    "spelltag": "Ghost",  # champions mod only re-legalises it
    "dragonfang": "Dragon",
    "blackglasses": "Dark",
    "metalcoat": "Steel",
    "silkscarf": "Normal",
    "fairyfeather": "Fairy",
}

SUPPORTED_DAMAGE_ITEMS = frozenset(
    {
        "choiceband",
        "choicespecs",
        "lifeorb",
        "expertbelt",
        "assaultvest",
        "muscleband",
        "wiseglasses",
        *TYPE_BOOST_ITEMS,
    }
)
SUPPORTED_DAMAGE_ABILITIES = frozenset(
    {
        "hugepower",
        "purepower",
        "adaptability",
        "technician",
        "toughclaws",
        "ironfist",
        "strongjaw",
        "sharpness",
        "megalauncher",
        "sheerforce",
        "multiscale",
        "thickfat",
        "furcoat",
        "filter",
        "solidrock",
    }
)


@dataclass(frozen=True)
class HitContext:
    """Public facts of one hit that the modifiers depend on."""

    move_type: str
    category: str  # Physical / Special
    base_power: int
    flags: frozenset[str]
    has_secondaries: bool
    type_mod: int  # +1/+2 super effective, -1/-2 resisted, 0 neutral
    defender_full_hp: bool | None  # None = unknown
    attacker_status: str | None


def damage_relevant(callbacks: Iterable[str]) -> bool:
    return any(DAMAGE_CALLBACK.search(c) for c in callbacks)


def attacker_mods(
    item: str | None, ability: str | None, hit: HitContext
) -> tuple[list[int], list[int], list[int], int | None]:
    """(base-power mods, attack-stat mods, final-damage mods, STAB override)."""
    bp: list[int] = []
    atk: list[int] = []
    final: list[int] = []
    stab: int | None = None
    phys = hit.category == "Physical"
    if (item == "choiceband" and phys) or (item == "choicespecs" and not phys):
        atk.append(M_1_5)
    elif item == "lifeorb":
        final.append(5324)
    elif item == "expertbelt" and hit.type_mod > 0:
        final.append(4915)
    elif (item == "muscleband" and phys) or (item == "wiseglasses" and not phys):
        bp.append(4505)
    elif item in TYPE_BOOST_ITEMS and TYPE_BOOST_ITEMS[item] == hit.move_type:
        bp.append(4915)
    if ability in ("hugepower", "purepower") and phys:
        atk.append(M_2)
    elif ability == "adaptability":
        stab = M_2
    elif ability == "technician" and hit.base_power <= 60:
        bp.append(M_1_5)
    elif ability == "toughclaws" and "contact" in hit.flags:
        bp.append(5325)
    elif ability == "ironfist" and "punch" in hit.flags:
        bp.append(4915)
    elif (
        (ability == "strongjaw" and "bite" in hit.flags)
        or (ability == "sharpness" and "slicing" in hit.flags)
        or (ability == "megalauncher" and "pulse" in hit.flags)
    ):
        bp.append(M_1_5)
    elif ability == "sheerforce" and hit.has_secondaries:
        bp.append(5325)
    return bp, atk, final, stab


def defender_mods(
    item: str | None, ability: str | None, hit: HitContext
) -> tuple[list[int], list[int], list[int]] | None:
    """(attack-stat mods from the defender, defense-stat mods, final mods); None = unknown."""
    atk: list[int] = []
    dfn: list[int] = []
    final: list[int] = []
    phys = hit.category == "Physical"
    if item == "assaultvest" and not phys:
        dfn.append(M_1_5)
    if ability == "multiscale":
        if hit.defender_full_hp is None:
            return None
        if hit.defender_full_hp:
            final.append(M_0_5)
    elif ability == "thickfat" and hit.move_type in ("Fire", "Ice"):
        atk.append(M_0_5)
    elif ability == "furcoat" and phys:
        dfn.append(M_2)
    elif ability in ("filter", "solidrock") and hit.type_mod > 0:
        final.append(M_0_75)
    return atk, dfn, final


def unsupported_damage_effect(item: str | None, ability: str | None, catalog) -> list[str]:
    """Names of the given item / ability whose damage effect is not modelled."""
    out = []
    if item and item not in SUPPORTED_DAMAGE_ITEMS:
        info = catalog._items.get(item)
        # berries that weaken a hit announce themselves; when silent they did nothing
        if info is not None and damage_relevant(info.callbacks) and not info.is_berry:
            out.append(f"item:{item}")
    if ability and ability not in SUPPORTED_DAMAGE_ABILITIES:
        info = catalog._abilities.get(ability)
        if info is not None and damage_relevant(info.callbacks):
            out.append(f"ability:{ability}")
    return out
