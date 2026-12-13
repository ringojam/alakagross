"""Heuristic evaluation helpers shared by the rule-based policies.

These are *estimates* for ranking actions, not a damage calculator: the
opponent's stats are approximated from base stats with fixed, recorded
assumptions (`Assumptions`), damage uses the average roll, and many effects
(most abilities and items, crits...) are ignored. Weather is applied (sun / rain
damage, sand / snow defence, weather-dependent two-turn and solar moves). Only observation-level
information is used (see decision_ai.battle.state_view).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, TypeVar

from decision_ai.battle.state_view import MoveOption, OppMon, OwnMon, StateView
from decision_ai.champions.catalog import Catalog, MoveInfo, SpeciesInfo
from decision_ai.champions.mechanics import (
    CHARGE_SKIPPED_IN,
    SOLAR_MOVES,
    SOLAR_WEAK_WEATHERS,
    WEATHER_NEGATING_ABILITIES,
    WEATHER_OVERRIDE_ABILITIES,
    MoveKind,
    MoveProfile,
    ability_immunity,
    boost_multiplier,
    champions_hp,
    champions_stat,
    classify_move,
    estimate_damage,
    holder_weather,
    item_immunity,
    type_immunity_applies,
    weather_damage_factor,
    weather_defense_factor,
    weather_kind,
)
from decision_ai.ids import to_id

T = TypeVar("T")
EPS = 1e-9


@dataclass(frozen=True)
class Assumptions:
    """Fixed values standing in for unknown opponent data (recorded in run metadata)."""

    opponent_stat_points: int = 0  # SP assumed in every opponent stat (Champions: 0..32)
    opponent_nature: float = 1.0  # neutral nature for every opponent stat
    unevaluable_power: float = 60.0  # power used for attacks whose power is unknown
    threat_power: float = 80.0  # fixed STAB threat when no attacking move was revealed
    unknown_defender_base: int = 80  # base stats when the defender's species is unknown
    # Speed SP for the opponent (None = opponent_stat_points). A separate, usually
    # pessimistic, value avoids assuming we outspeed by default.
    opponent_speed_stat_points: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_ASSUMPTIONS = Assumptions()


@dataclass(frozen=True)
class OpponentSet:
    """Phase 2B: one hypothesis for the opponent's *active* Pokémon, in the form the
    heuristics need: final stats (nature, stat points; item / ability speed factors
    folded in), its four moves, item and ability. Used instead of the fixed
    assumptions when evaluating against that hypothesis."""

    species_id: str  # current forme the stats were computed for
    stats: dict[str, float]  # atk/def/spa/spd/spe
    max_hp: float
    move_ids: tuple[str, ...]
    item: str | None
    ability: str | None


@dataclass(frozen=True)
class SetAssumptions(Assumptions):
    """Assumptions plus a hypothesis for the opponent's active Pokémon (Phase 2B)."""

    opponent_set: OpponentSet | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("opponent_set", None)
        return d


def _set_for(opp: OppMon, a: Assumptions) -> OpponentSet | None:
    s = getattr(a, "opponent_set", None)
    if s is None or opp.species is None or s.species_id != opp.species.id:
        return None
    return s


def pick_best(scored: Sequence[tuple[float, T]], rng: random.Random) -> T:
    """Highest score; ties (within EPS) are broken uniformly with the policy's seeded RNG."""
    if not scored:
        raise ValueError("nothing to choose from")
    best = max(s for s, _ in scored)
    tied = [item for s, item in scored if s >= best - EPS]
    return tied[0] if len(tied) == 1 else rng.choice(tied)


def accuracy(move: MoveInfo) -> float:
    return 1.0 if move.accuracy is None else float(move.accuracy)


def move_power(profile: MoveProfile, assumptions: Assumptions) -> tuple[float, bool]:
    """(comparable power, evaluable). Unevaluable attacks get an explicit fallback power."""
    if profile.estimated_power is not None and profile.estimated_power > 0:
        return float(profile.estimated_power), True
    return assumptions.unevaluable_power, False


def effectiveness(
    catalog: Catalog,
    move: MoveInfo,
    defender_types: Sequence[str] | None,
    defender_ability: str | None = None,
    defender_item: str | None = None,
) -> float:
    """Type chart product, plus *known* ability/item immunities. Unknown types -> 1.0."""
    if ability_immunity(move.type, defender_ability):
        return 0.0
    if move.is_attack and item_immunity(move.type, defender_item):
        return 0.0
    if not defender_types:
        return 1.0
    mult = catalog.get_type_effectiveness(move.type, defender_types)
    if not move.is_attack:  # status moves only care about (applicable) immunity
        return 0.0 if mult == 0 and type_immunity_applies(move) else 1.0
    if mult == 0 and not type_immunity_applies(move):
        return 1.0  # `ignoreImmunity` attacks: approximated as neutral
    return mult


# ------------------------------------------------------------------- stats
def opp_stat(species: SpeciesInfo | None, stat: str, a: Assumptions) -> float:
    base = species.base_stats[stat] if species is not None else a.unknown_defender_base
    sp = a.opponent_stat_points
    if stat == "spe" and a.opponent_speed_stat_points is not None:
        sp = a.opponent_speed_stat_points
    return float(champions_stat(base, sp, a.opponent_nature))


def opp_max_hp(species: SpeciesInfo | None, a: Assumptions) -> float:
    base = species.base_stats["hp"] if species is not None else a.unknown_defender_base
    return float(champions_hp(base, a.opponent_stat_points))


@dataclass(frozen=True)
class Combatant:
    """One side of a damage estimate: known stats (own) or approximated ones (opponent)."""

    types: tuple[str, ...]
    stats: dict[str, float]  # atk/def/spa/spd/spe (boosts NOT applied)
    boosts: dict[str, int]
    max_hp: float
    hp_fraction: float
    status: str | None = None
    ability: str | None = None
    item: str | None = None

    def stat(self, name: str) -> float:
        return self.stats.get(name, 1.0) * boost_multiplier(self.boosts.get(name, 0))

    def speed(self) -> float:
        """Effective speed (boosts, paralysis halving)."""
        return self.stat("spe") * (0.5 if self.status == "par" else 1.0)


def own_combatant(
    mon: OwnMon, boosts: dict[str, int] | None = None, forme: SpeciesInfo | None = None
) -> Combatant:
    """Own Pokémon from request values. `forme` (mega) only changes the types: the
    request's stats are the pre-evolution ones and are not re-derived."""
    types = tuple(forme.types) if forme is not None else mon.types
    return Combatant(
        types=types,
        stats={k: float(v) for k, v in mon.stats.items()},
        boosts=dict(boosts or {}),
        max_hp=float(mon.max_hp or 1),
        hp_fraction=mon.hp_fraction,
        status=mon.status,
        ability=mon.ability,
        item=mon.item,
    )


def opp_combatant(opp: OppMon, a: Assumptions) -> Combatant:
    s = _set_for(opp, a)
    if s is not None:
        # public facts win over the hypothesis (current item after Trick, revealed ability)
        return Combatant(
            types=opp.types or (),
            stats=dict(s.stats),
            boosts=dict(opp.boosts),
            max_hp=s.max_hp,
            hp_fraction=opp.hp_fraction,
            status=opp.status,
            ability=opp.ability or s.ability,
            item=(opp.item or None) if opp.item is not None else s.item,
        )
    return Combatant(
        types=opp.types or (),
        stats={s: opp_stat(opp.species, s, a) for s in ("atk", "def", "spa", "spd", "spe")},
        boosts=dict(opp.boosts),
        max_hp=opp_max_hp(opp.species, a),
        hp_fraction=opp.hp_fraction,
        status=opp.status,
        ability=opp.ability,
        item=opp.item or None,
    )


# ------------------------------------------------------------------ damage
@dataclass(frozen=True)
class AttackEstimate:
    move_id: str
    power: float
    evaluable: bool
    accuracy: float
    effectiveness: float
    stab: bool
    damage_fraction: float  # of the defender's (estimated) max HP, average roll, if it hits
    expected_fraction: float  # damage_fraction x accuracy, capped at the defender's HP

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def view_weather(view: StateView) -> str | None:
    """Weather kind on the field (observation-level), see mechanics.weather_kind."""
    return weather_kind((view.field or {}).get("weather"))


def _weathers(
    weather: str | None, attacker: Combatant, defender: Combatant
) -> tuple[str | None, str | None, str | None]:
    """(attacker's, defender's for the damage modifier, defender's for its defence
    stat) weather. Cloud Nine / Air Lock on either side negate it; Mega Sol makes the
    attacker's move act as in sun; Utility Umbrella drops sun / rain for its holder."""
    abilities = {to_id(x) for x in (attacker.ability, defender.ability) if x}
    if abilities & WEATHER_NEGATING_ABILITIES:
        weather = None
    override = WEATHER_OVERRIDE_ABILITIES.get(to_id(attacker.ability or ""))
    if override is not None:
        return override, override, override
    return (
        holder_weather(weather, attacker.item),
        holder_weather(weather, defender.item),
        weather,
    )


def estimate_attack(
    catalog: Catalog,
    move: MoveInfo,
    attacker: Combatant,
    defender: Combatant,
    a: Assumptions,
    profile: MoveProfile | None = None,
    weather: str | None = None,
) -> AttackEstimate:
    """`weather`: weather kind on the field (`view_weather`), None for none."""
    profile = profile or classify_move(move)
    acc = accuracy(move)
    eff = effectiveness(catalog, move, defender.types or None, defender.ability, defender.item)
    stab = move.type in attacker.types
    if not move.is_attack:
        return AttackEstimate(move.id, 0.0, True, acc, eff, False, 0.0, 0.0)
    if profile.kind is MoveKind.FIXED_DAMAGE and profile.notes and eff > 0:
        dmg_raw = move.raw.get("damage")
        hp = 50.0 if dmg_raw == "level" else float(dmg_raw or 0)
        frac = hp / defender.max_hp if hp else 0.0
        if frac:
            return AttackEstimate(
                move.id, 0.0, True, acc, eff, stab, frac, min(frac * acc, defender.hp_fraction)
            )
    power, evaluable = move_power(profile, a)
    w_att, w_def, w_stat = _weathers(weather, attacker, defender)
    if profile.kind is MoveKind.CHARGE and CHARGE_SKIPPED_IN.get(move.id) == w_att:
        power = float(move.base_power)  # no charge turn in its weather
    if move.id in SOLAR_MOVES and w_att in SOLAR_WEAK_WEATHERS:
        power *= 0.5
    raw = move.raw
    physical = move.category == "Physical"
    off_name = raw.get("overrideOffensiveStat") or ("atk" if physical else "spa")
    def_name = raw.get("overrideDefensiveStat") or ("def" if physical else "spd")
    off_source = defender if raw.get("overrideOffensivePokemon") == "target" else attacker
    dmg = estimate_damage(
        power=power,
        attack=off_source.stat(off_name),
        defense=defender.stat(def_name) * weather_defense_factor(defender.types, def_name, w_stat),
        stab=stab,
        effectiveness=eff,
        burned_physical=physical and attacker.status == "brn",
    ) * weather_damage_factor(move.type, w_def)
    frac = dmg / defender.max_hp if defender.max_hp > 0 else 0.0
    return AttackEstimate(
        move.id, power, evaluable, acc, eff, stab, frac, min(frac * acc, defender.hp_fraction)
    )


def option_estimate(
    view: StateView, opt: MoveOption, a: Assumptions, *, mega: bool = False
) -> AttackEstimate | None:
    """Estimate for one of our legal moves against the opponent's active Pokémon."""
    if opt.move is None or view.me is None:
        return None
    attacker = own_combatant(view.me, view.my_boosts, view.mega_forme if mega else None)
    defender = (
        opp_combatant(view.opp, a) if view.opp is not None else opp_combatant(_unknown_opp(), a)
    )
    return estimate_attack(
        view.catalog, opt.move, attacker, defender, a, opt.profile, view_weather(view)
    )


def _unknown_opp() -> OppMon:
    return OppMon(None, None, None, 1.0, None, False, True, {}, (), (), None, None, False)


def opp_known_moves(opp: OppMon, a: Assumptions) -> tuple[str, ...]:
    """Moves of the opponent's active: the hypothesis' four moves when a set applies
    (Phase 2B), otherwise only the revealed ones."""
    s = _set_for(opp, a)
    return tuple(s.move_ids) if s is not None else tuple(opp.revealed_moves)


def threat_moves(catalog: Catalog, opp: OppMon, a: Assumptions) -> list[MoveInfo]:
    """Revealed attacking moves; with none, one fixed-power STAB threat per known type
    in both categories (a fixed assumption, never the opponent's real set)."""
    s = _set_for(opp, a)
    revealed = []
    for mid in s.move_ids if s is not None else opp.revealed_moves:
        try:
            mv = catalog.get_move(mid)
        except KeyError:
            continue
        if mv.is_attack:
            revealed.append(mv)
    if revealed or s is not None:
        return revealed  # a hypothesis without attacks threatens nothing directly
    out = []
    for t in opp.types or ():
        for cat in ("Physical", "Special"):
            out.append(_synthetic_move(t, cat, a.threat_power))
    return out


def _synthetic_move(type_: str, category: str, power: float) -> MoveInfo:
    return MoveInfo(
        id=f"threat{type_.lower()}{category.lower()}",
        name=f"{type_} {category} threat",
        type=type_,
        category=category,
        base_power=int(power),
        accuracy=1.0,
        pp=0,
        max_pp=0,
        priority=0,
        target="normal",
        flags=frozenset(),
        secondary=None,
        secondaries=(),
        legal=True,
        callbacks=(),
        raw={},
    )


def max_threat(
    catalog: Catalog,
    opp: OppMon,
    defender: Combatant,
    a: Assumptions,
    weather: str | None = None,
) -> tuple[float, str | None]:
    """Largest expected damage fraction the opponent's active could deal to `defender`."""
    attacker = opp_combatant(opp, a)
    best, best_id = 0.0, None
    for mv in threat_moves(catalog, opp, a):
        est = estimate_attack(catalog, mv, attacker, defender, a, weather=weather)
        frac = est.damage_fraction * est.accuracy
        if frac > best:
            best, best_id = frac, mv.id
    return best, best_id


def best_attack_vs(
    catalog: Catalog,
    mon: OwnMon,
    opp: OppMon,
    a: Assumptions,
    boosts: dict[str, int] | None = None,
    weather: str | None = None,
) -> float:
    """Best expected damage fraction of `mon`'s known moves against `opp`."""
    attacker = own_combatant(mon, boosts)
    defender = opp_combatant(opp, a)
    best = 0.0
    for mid in mon.move_ids:
        try:
            mv = catalog.get_move(mid)
        except KeyError:
            continue
        if mv.is_attack:
            est = estimate_attack(catalog, mv, attacker, defender, a, weather=weather)
            best = max(best, est.expected_fraction)
    return best


def matchup(
    catalog: Catalog,
    mon: OwnMon,
    opp: OppMon,
    a: Assumptions,
    boosts: dict[str, int] | None = None,
    weather: str | None = None,
) -> dict[str, float]:
    """Offense (our best expected damage) minus defense (their max threat), HP fractions."""
    offense = best_attack_vs(catalog, mon, opp, a, boosts, weather)
    threat, _ = max_threat(catalog, opp, own_combatant(mon, boosts), a, weather)
    return {"offense": offense, "threat": threat, "score": offense - threat}
