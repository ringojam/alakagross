"""Typed, read-only view over an observation + legal actions, joined with the Catalog.

Pure function of (observation, legal actions, catalog): no network, no files, no
hidden information. Policies use it instead of digging through the observation
dict. Unknown data stays `None` (an unknown species or move is never replaced by
a guess or by S/V data).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from decision_ai.battle.actions import Action, ActionType, RequestKind
from decision_ai.champions.catalog import Catalog, MoveInfo, SpeciesInfo
from decision_ai.champions.mechanics import MoveProfile, classify_move

BOOST_KEYS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")


def _species(catalog: Catalog, details_or_species: str | None) -> SpeciesInfo | None:
    if not details_or_species:
        return None
    try:
        return catalog.species_from_details(details_or_species)
    except KeyError:
        return None


def _move(catalog: Catalog, move_id: str | None) -> MoveInfo | None:
    if not move_id:
        return None
    try:
        return catalog.get_move(move_id)
    except KeyError:
        return None


@dataclass(frozen=True)
class OwnMon:
    slot: int
    ident: str
    species: SpeciesInfo | None
    types: tuple[str, ...]
    hp: int | None
    max_hp: int | None
    hp_fraction: float
    status: str | None
    fainted: bool
    active: bool
    stats: dict[str, int]
    move_ids: tuple[str, ...]
    item: str | None
    ability: str | None


@dataclass(frozen=True)
class OppMon:
    ident: str | None
    species: SpeciesInfo | None  # public forme (or preview species)
    types: tuple[str, ...] | None  # None = unknown
    hp_fraction: float
    status: str | None
    fainted: bool
    active: bool
    boosts: dict[str, int]
    volatiles: tuple[str, ...]
    revealed_moves: tuple[str, ...]
    item: str | None  # revealed item; "" = known none; None = unknown
    ability: str | None  # revealed, else derived (single possible ability), else None
    is_mega: bool


@dataclass(frozen=True)
class MoveOption:
    action: Action  # the non-mega variant
    mega_action: Action | None
    move_id: str
    move: MoveInfo | None  # None = unknown to the catalog (e.g. 'recharge')
    profile: MoveProfile | None
    pp: int | None
    max_pp: int | None


@dataclass(frozen=True)
class SwitchOption:
    action: Action
    mon: OwnMon


@dataclass
class StateView:
    kind: RequestKind
    turn: int
    catalog: Catalog
    party: list[OwnMon]
    me: OwnMon | None  # active Pokémon
    my_boosts: dict[str, int]
    my_volatiles: tuple[str, ...]
    my_last_move: str | None
    can_mega: bool
    mega_forme: SpeciesInfo | None  # forme we would become (catalog: species + held stone)
    trapped: bool
    maybe_trapped: bool
    opp: OppMon | None  # opponent active
    opp_seen: list[OppMon]
    opp_unrevealed: int | None
    my_side: dict[str, dict[str, Any]]
    opp_side: dict[str, dict[str, Any]]
    field: dict[str, Any]
    moves: list[MoveOption] = field(default_factory=list)
    switches: list[SwitchOption] = field(default_factory=list)
    opp_last_move: str | None = None
    my_switch_turns: tuple[int, ...] = ()  # own non-replacement switches (protocol)

    def move_option(self, action: Action) -> MoveOption | None:
        for m in self.moves:
            if m.action.slots == action.slots:
                return m
        return None


def _own(catalog: Catalog, p: dict[str, Any]) -> OwnMon:
    species = _species(catalog, p.get("details"))
    types = p.get("types") or (list(species.types) if species else [])
    return OwnMon(
        slot=p["slot"],
        ident=p.get("ident", ""),
        species=species,
        types=tuple(types),
        hp=p.get("hp"),
        max_hp=p.get("max_hp"),
        hp_fraction=float(p.get("hp_fraction") or 0.0),
        status=p.get("status"),
        fainted=bool(p.get("fainted")),
        active=bool(p.get("active")),
        stats=dict(p.get("stats") or {}),
        move_ids=tuple(p.get("moves") or ()),
        item=p.get("item"),
        ability=p.get("ability"),
    )


def _opp(catalog: Catalog, m: dict[str, Any]) -> OppMon:
    types = m.get("derived_types")
    return OppMon(
        ident=m.get("ident"),
        species=_species(catalog, m.get("details") or m.get("species")),
        types=tuple(types) if types else None,
        hp_fraction=float(m.get("hp_fraction") or 0.0),
        status=m.get("status"),
        fainted=bool(m.get("fainted")),
        active=bool(m.get("active")),
        boosts=dict(m.get("boosts") or {}),
        volatiles=tuple(m.get("volatiles") or ()),
        revealed_moves=tuple(m.get("revealed_moves") or ()),
        item=m.get("revealed_item"),
        ability=m.get("revealed_ability") or m.get("derived_ability"),
        is_mega=bool(m.get("is_mega")),
    )


def build_view(
    observation: dict[str, Any],
    legal: tuple[Action, ...] | list[Action],
    kind: RequestKind,
    catalog: Catalog,
) -> StateView:
    if observation.get("version", 1) < 2:
        raise ValueError("StateView needs an observation of version 2 or later")
    me_obs = observation["self"]
    opp_obs = observation["opponent"]
    party = [_own(catalog, p) for p in me_obs["party"]]
    me = next((p for p in party if p.active), None)
    active = me_obs.get("active") or {}
    opp_seen = [_opp(catalog, m) for m in opp_obs["revealed"] if m.get("ident")]
    opp_active_raw = next((m for m in opp_obs["revealed"] if m.get("active")), None)
    opp = next((o for o in opp_seen if o.active), None)

    mega_forme = None
    if active.get("can_mega_evo") and me is not None and me.species is not None and me.item:
        mega_forme = catalog.mega_forme_for(me.species.id, me.item)

    view = StateView(
        kind=kind,
        turn=int(observation.get("turn") or 0),
        catalog=catalog,
        party=party,
        me=me,
        my_boosts=dict(active.get("boosts") or {}),
        my_volatiles=tuple(active.get("volatiles") or ()),
        my_last_move=active.get("last_move"),
        can_mega=bool(active.get("can_mega_evo")),
        mega_forme=mega_forme,
        trapped=bool(active.get("trapped")),
        maybe_trapped=bool(active.get("maybe_trapped")),
        opp=opp,
        opp_seen=opp_seen,
        opp_unrevealed=opp_obs.get("unrevealed_slots"),
        my_side=dict(me_obs.get("side_conditions") or {}),
        opp_side=dict(opp_obs.get("side_conditions") or {}),
        field=dict(observation.get("field") or {}),
    )
    view.my_switch_turns = tuple(me_obs.get("switch_turns") or ())
    view.opp_last_move = opp_active_raw.get("last_move") if opp_active_raw else None

    req_moves = active.get("moves") or []
    by_slot: dict[tuple[int, ...], dict[str, Action]] = {}
    for a in legal:
        if a.type is ActionType.MOVE:
            by_slot.setdefault(a.slots, {})[a.mega or ""] = a
        elif a.type is ActionType.SWITCH:
            mon = party[a.slots[0] - 1]
            view.switches.append(SwitchOption(a, mon))
    for slots, variants in by_slot.items():
        base = variants.get("") or next(iter(variants.values()))
        mega = next((v for k, v in variants.items() if k), None)
        i = slots[0] - 1
        raw = req_moves[i] if i < len(req_moves) else {}
        move_id = str(raw.get("id") or base.label)
        info = _move(catalog, move_id)
        view.moves.append(
            MoveOption(
                action=base,
                mega_action=mega,
                move_id=move_id,
                move=info,
                profile=classify_move(info) if info is not None else None,
                pp=raw.get("pp"),
                max_pp=raw.get("maxpp"),
            )
        )
    return view
