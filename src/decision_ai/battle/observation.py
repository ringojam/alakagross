"""Player-observable observation built at each decision point.

Sources, and nothing else:
- `request`: the server's request to *this* player (our own side, fully known:
  HP, stats, moves/PP, item, ability, trap flags). Server values are used as-is;
  poke-env's S/V-based PP/stat recalculation is never used.
- poke-env `Battle`: built only from protocol messages this player received
  (public events + our own private lines). Used for boosts, status, volatiles,
  revealed opponent moves/items/abilities, field and side conditions.
- `PublicTracker` (filled by ChampionsPlayer from the same protocol): public
  formes, mega evolutions, type changes, last move used.
- `Catalog`: deterministic data lookups (types of a *publicly known* forme).

Value provenance conventions (see OBSERVATION_PROVENANCE):
- `revealed_*`: shown by the protocol.
- `derived_*`: deterministic from public information + game data (e.g. the
  types of a publicly announced forme, an ability when the forme has only one).
- No assumed/estimated values are stored in observations; policies record their
  own assumptions separately.
Unknown values are `None`.

Never read: the opponent's team file, stat points, nature, unused moves, the
opponent's request, or debug data.

Version history:
- 1 (Phase 0): self.party/active from request; opponent revealed list (no types),
  field weather/fields names only.
- 2 (Phase 1): adds HP/max HP, current types, boosts, status, volatiles, trap flags,
  bench/fainted, last move, opponent derived types/ability, unrevealed slot count,
  structured side conditions and field. Version-1 records are kept as they are
  (missing fields are not back-filled).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from poke_env.battle import AbstractBattle, Pokemon
from poke_env.battle.side_condition import STACKABLE_CONDITIONS

from decision_ai.ids import to_id

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog

OBSERVATION_VERSION = 2

OBSERVATION_PROVENANCE = {
    "self.*": "request (server) or own protocol lines",
    "opponent.revealed[].revealed_*": "revealed by protocol",
    "opponent.revealed[].{hp_fraction,status,boosts,volatiles,fainted,active}": "protocol",
    "opponent.revealed[].details": "revealed by protocol (switch/detailschange)",
    "opponent.revealed[].derived_types": "derived: catalog types of the public forme, "
    "or protocol typechange",
    "opponent.revealed[].derived_ability": "derived: the public forme has exactly one ability",
    "opponent.unrevealed_slots": "derived: picked team size - opponent Pokémon seen",
    "field.*": "revealed by protocol; durations unknown (None)",
}


@dataclass
class PublicTracker:
    """Public per-battle facts gathered from the protocol by ChampionsPlayer."""

    details: dict[str, str] = field(
        default_factory=dict
    )  # "p2: Metagross" -> "Metagross-Mega, L50"
    mega: set[str] = field(default_factory=set)
    mega_stones: dict[str, str] = field(default_factory=dict)  # `-mega` names the stone
    type_changes: dict[str, list[str]] = field(default_factory=dict)
    last_move: dict[str, str] = field(default_factory=dict)  # active ident -> move id
    # (ident, ability id) pairs the protocol announced (`-ability`, `[from] ability:`)
    abilities: set[tuple[str, str]] = field(default_factory=set)
    turn: int = 0
    # side ("p1"/"p2") -> turns in which that side switched while its active had not
    # fainted (voluntary switches and pivot moves; not drags, not replacements)
    switch_turns: dict[str, list[int]] = field(default_factory=dict)
    _fainted_active: set[str] = field(default_factory=set)

    def on_message(self, msg: list[str]) -> None:
        if len(msg) < 3:
            return
        kind = msg[1]
        self._note_ability(msg)
        if kind == "turn":
            self.turn = int(msg[2])
        elif kind == "faint":
            self._fainted_active.add(msg[2][:2])
        if kind == "switch" and len(msg) > 3:
            side = msg[2][:2]
            if side in self._fainted_active:
                self._fainted_active.discard(side)
            elif self.turn > 0:
                self.switch_turns.setdefault(side, []).append(self.turn)
        if kind in ("switch", "drag", "replace", "detailschange") and len(msg) > 3:
            ident = slotless(msg[2])
            if kind in ("switch", "drag"):
                side = ident[:2]
                for key in [k for k in self.type_changes if k.startswith(side)]:
                    del self.type_changes[key]
                for key in [k for k in self.last_move if k.startswith(side)]:
                    del self.last_move[key]
            self.details[ident] = msg[3]
        elif kind == "-mega":
            self.mega.add(slotless(msg[2]))
            if len(msg) > 4 and msg[4]:
                self.mega_stones[slotless(msg[2])] = to_id(msg[4])
        elif kind == "-start" and len(msg) > 4 and msg[3] == "typechange":
            self.type_changes[slotless(msg[2])] = [t for t in msg[4].split("/") if t]
        elif kind == "move" and len(msg) > 3:
            self.last_move[slotless(msg[2])] = to_id(msg[3])

    def _note_ability(self, msg: list[str]) -> None:
        kind = msg[1]
        if kind == "-ability" and len(msg) > 3 and ": " in msg[2]:
            self.abilities.add((slotless(msg[2]), to_id(msg[3])))
        source = next((p for p in msg[2:] if p.startswith("[from] ability:")), None)
        if source is None:
            return
        of = next((p[5:] for p in msg[2:] if p.startswith("[of] ")), None)
        owner = of or msg[2]
        if ": " in owner:
            self.abilities.add((slotless(owner), to_id(source.split(":", 1)[1])))


def slotless(ident: str) -> str:
    """'p2a: Metagross' -> 'p2: Metagross' (poke-env's team key format)."""
    side, _, name = ident.partition(": ")
    return f"{side[:2]}: {name}"


def _parse_condition(cond: str | None) -> tuple[int | None, int | None, str | None]:
    """'157/180 tox' -> (157, 180, 'tox'); '0 fnt' -> (0, None, 'fnt')."""
    if not cond:
        return None, None, None
    parts = cond.split()
    status = parts[1] if len(parts) > 1 else None
    hp_part = parts[0]
    if "/" in hp_part:
        cur, mx = hp_part.split("/")
        return int(cur), int(mx), status
    return int(hp_part), None, status


def _forme_types(catalog: Catalog | None, details: str | None) -> list[str] | None:
    if catalog is None or not details:
        return None
    try:
        return list(catalog.species_from_details(details).types)
    except KeyError:
        return None  # unknown forme: do not guess


def _current_types(
    catalog: Catalog | None, details: str | None, key: str, tracker: PublicTracker
) -> list[str] | None:
    if key in tracker.type_changes:
        return list(tracker.type_changes[key])
    return _forme_types(catalog, details)


def _volatiles(mon: Pokemon | None) -> list[str]:
    if mon is None:
        return []
    return sorted(e.name.lower() for e in mon.effects)


def _side_conditions(conditions: dict) -> dict[str, dict[str, int | None]]:
    out: dict[str, dict[str, int | None]] = {}
    for cond, value in conditions.items():
        name = to_id(cond.name)
        if cond in STACKABLE_CONDITIONS:
            out[name] = {"layers": int(value), "started_turn": None, "turns_left": None}
        else:
            out[name] = {"layers": 1, "started_turn": int(value), "turns_left": None}
    return out


def _own_party(
    request: dict[str, Any], battle: AbstractBattle, catalog: Catalog | None, tracker: PublicTracker
) -> list[dict[str, Any]]:
    party = request.get("side", {}).get("pokemon", [])
    out = []
    for slot, mon in enumerate(party, start=1):
        hp, max_hp, status = _parse_condition(mon.get("condition"))
        key = mon.get("ident", "")
        if max_hp is None and key in battle.team:  # fainted: "0 fnt" has no max HP
            max_hp = battle.team[key].max_hp or None
        details = mon.get("details")
        out.append(
            {
                "slot": slot,
                "ident": key,
                "details": details,
                "species": to_id(str(details).split(",")[0]) if details else None,
                "condition": mon.get("condition"),
                "hp": hp,
                "max_hp": max_hp,
                "hp_fraction": round(hp / max_hp, 4) if hp is not None and max_hp else 0.0,
                "status": None if status == "fnt" else status,
                "fainted": status == "fnt",
                "active": bool(mon.get("active")),
                "types": _current_types(catalog, details, key, tracker),
                "stats": mon.get("stats"),
                "moves": mon.get("moves"),
                "item": mon.get("item") or None,
                "ability": mon.get("ability") or mon.get("baseAbility"),
            }
        )
    return out


def _own_active(
    request: dict[str, Any], battle: AbstractBattle, tracker: PublicTracker, party: list[dict]
) -> dict[str, Any] | None:
    active = request.get("active")
    if not active:
        return None
    a = active[0]
    me = next((p for p in party if p["active"]), None)
    mon = battle.active_pokemon if hasattr(battle, "active_pokemon") else None
    return {
        "slot": me["slot"] if me else None,
        "moves": [
            {k: m.get(k) for k in ("id", "pp", "maxpp", "disabled", "target")}
            for m in a.get("moves", [])
        ],
        "can_mega_evo": bool(a.get("canMegaEvo") or a.get("canMegaEvoX") or a.get("canMegaEvoY")),
        "trapped": bool(a.get("trapped")),
        "maybe_trapped": bool(a.get("maybeTrapped")),
        "boosts": dict(mon.boosts) if mon is not None else None,
        "volatiles": _volatiles(mon),
        "is_mega": bool(me and me["ident"] in tracker.mega),
        "last_move": tracker.last_move.get(me["ident"]) if me else None,
    }


def _revealed_item(key: str, mon: Pokemon, tracker: PublicTracker) -> str | None:
    item = mon.item
    if item == "unknown_item":
        # poke-env does not record the stone announced by `-mega`
        return tracker.mega_stones.get(key)
    return item if item is not None else ""  # "" = known to hold nothing (e.g. consumed)


def _opponent_mon(
    key: str, mon: Pokemon, catalog: Catalog | None, tracker: PublicTracker
) -> dict[str, Any]:
    details = tracker.details.get(key)
    known_details = details or mon.species  # preview species when not yet switched in
    derived_ability = None
    if catalog is not None:
        try:
            abilities = catalog.species_from_details(known_details).ability_ids
            if len(set(abilities)) == 1:
                derived_ability = abilities[0]
        except KeyError:
            pass
    return {
        "ident": key if key in tracker.details else None,
        "species": mon.species,
        "details": details,
        "level": mon.level,
        "hp_fraction": round(mon.current_hp_fraction, 4),
        "status": mon.status.name.lower() if mon.status and mon.status.name != "FNT" else None,
        "fainted": mon.fainted,
        "active": bool(mon.active),
        "boosts": dict(mon.boosts),
        "volatiles": _volatiles(mon) if mon.active else [],
        "revealed_moves": sorted(mon.moves.keys()),
        "revealed_item": _revealed_item(key, mon, tracker),
        # poke-env fills `ability` for single-ability species too; only keep it when
        # the protocol actually announced it (that case is `derived_ability`).
        "revealed_ability": mon.ability if (key, mon.ability) in tracker.abilities else None,
        "derived_ability": derived_ability,
        "derived_types": _current_types(catalog, known_details, key, tracker),
        "is_mega": key in tracker.mega,
        "last_move": tracker.last_move.get(key),
    }


def build_observation(
    battle: AbstractBattle,
    request: dict[str, Any],
    tracker: PublicTracker | None = None,
    catalog: Catalog | None = None,
    picked_team_size: int = 3,
) -> dict[str, Any]:
    tracker = tracker or PublicTracker()
    party = _own_party(request, battle, catalog, tracker)
    opp = [_opponent_mon(k, m, catalog, tracker) for k, m in battle.opponent_team.items()]
    seen = [m for m in opp if m["ident"] is not None]
    weather = {
        to_id(w.name): {"started_turn": int(t), "turns_left": None}
        for w, t in battle.weather.items()
    }
    fields = {
        to_id(f.name): {"started_turn": int(t), "turns_left": None}
        for f, t in battle.fields.items()
    }
    return {
        "version": OBSERVATION_VERSION,
        "turn": battle.turn,
        "player_role": battle.player_role,
        "self": {
            "party": party,
            "active": _own_active(request, battle, tracker, party),
            "bench_available": [p["slot"] for p in party if not p["active"] and not p["fainted"]],
            "fainted_count": sum(p["fainted"] for p in party),
            "side_conditions": _side_conditions(battle.side_conditions),
            "used_mega": bool(battle.used_mega_evolve),
            "switch_turns": list(tracker.switch_turns.get(battle.player_role or "", [])),
        },
        "opponent": {
            "preview_species": [m.species for m in battle.teampreview_opponent_team],
            "revealed": opp,
            "unrevealed_slots": max(0, picked_team_size - len(seen)) if seen else None,
            "fainted_count": sum(m["fainted"] for m in seen),
            "side_conditions": _side_conditions(battle.opponent_side_conditions),
            "used_mega": bool(battle.opponent_used_mega_evolve),
        },
        "field": {
            "weather": weather,
            "fields": fields,
            "trick_room": "trickroom" in fields,
        },
    }
