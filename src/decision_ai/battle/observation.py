"""Player-observable observation built at each decision point.

Sources:
- `request` (the server's request to *this* player): our own side, fully known.
- poke-env `Battle` state, which is built only from the protocol messages this
  player received (public events + our own private split lines).

The opponent section is built from an explicit whitelist of *revealed*
attributes. Nothing from the opponent's team file, stat points, unrevealed
moves/items/abilities, or the opponent's request is ever read here. A debug
"full state" (both teams) is not part of the observation; if needed it must be
stored separately (see recording.DecisionRecord.debug).
"""

from __future__ import annotations

from typing import Any

from poke_env.battle import AbstractBattle, Pokemon

OBSERVATION_VERSION = 1
UNKNOWN = None


def _own_side(request: dict[str, Any]) -> list[dict[str, Any]]:
    party = request.get("side", {}).get("pokemon", [])
    out = []
    for slot, mon in enumerate(party, start=1):
        out.append(
            {
                "slot": slot,
                "ident": mon.get("ident"),
                "details": mon.get("details"),
                "condition": mon.get("condition"),
                "active": bool(mon.get("active")),
                "stats": mon.get("stats"),
                "moves": mon.get("moves"),
                "item": mon.get("item"),
                "ability": mon.get("ability") or mon.get("baseAbility"),
            }
        )
    return out


def _own_active(request: dict[str, Any]) -> dict[str, Any] | None:
    active = request.get("active")
    if not active:
        return None
    a = active[0]
    return {
        "moves": [
            {k: m.get(k) for k in ("id", "pp", "maxpp", "disabled", "target")}
            for m in a.get("moves", [])
        ],
        "can_mega_evo": bool(a.get("canMegaEvo") or a.get("canMegaEvoX") or a.get("canMegaEvoY")),
        "trapped": bool(a.get("trapped")),
        "maybe_trapped": bool(a.get("maybeTrapped")),
    }


def _revealed_item(mon: Pokemon) -> str | None:
    item = mon.item
    if item in ("unknown_item", None):
        return UNKNOWN if item == "unknown_item" else ""  # "" = known to have no item
    return item


def _public_mon(
    key: str, mon: Pokemon, public_details: dict[str, str], mega_idents: set[str]
) -> dict[str, Any]:
    """Opponent Pokémon: only information revealed through the protocol."""
    details = public_details.get(key)
    return {
        "ident": key if key in public_details else None,
        "species": mon.species,
        # Current public forme as announced by the server (switch/detailschange);
        # poke-env keeps `species` at the base forme after mega evolution.
        "details": details,
        "level": mon.level,
        "hp_fraction": round(mon.current_hp_fraction, 4),
        "status": mon.status.name.lower() if mon.status else None,
        "fainted": mon.fainted,
        "active": bool(mon.active),
        "boosts": dict(mon.boosts),
        "revealed_moves": sorted(mon.moves.keys()),
        "revealed_item": _revealed_item(mon),
        "revealed_ability": mon.ability,
        "is_mega": key in mega_idents,
    }


def build_observation(
    battle: AbstractBattle,
    request: dict[str, Any],
    public_details: dict[str, str] | None = None,
    mega_idents: set[str] | None = None,
) -> dict[str, Any]:
    public_details = public_details or {}
    mega_idents = mega_idents or set()
    opp_revealed = [
        _public_mon(key, m, public_details, mega_idents) for key, m in battle.opponent_team.items()
    ]
    return {
        "version": OBSERVATION_VERSION,
        "turn": battle.turn,
        "player_role": battle.player_role,
        "self": {
            "party": _own_side(request),
            "active": _own_active(request),
            "side_conditions": sorted(str(c.name).lower() for c in battle.side_conditions),
            "used_mega": bool(battle.used_mega_evolve),
        },
        "opponent": {
            "preview_species": [m.species for m in battle.teampreview_opponent_team],
            "revealed": opp_revealed,
            "side_conditions": sorted(str(c.name).lower() for c in battle.opponent_side_conditions),
            "used_mega": bool(battle.opponent_used_mega_evolve),
        },
        "field": {
            "weather": sorted(str(w.name).lower() for w in battle.weather),
            "fields": sorted(str(f.name).lower() for f in battle.fields),
        },
    }
