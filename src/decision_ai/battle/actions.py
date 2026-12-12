"""Legal action enumeration from Showdown `|request|` JSON (singles).

The server's request is the authority on what is legal. Actions are expressed
with Showdown's index-based choice syntax (`/choose move 2 mega`,
`/choose switch 4`, `/team 123`), never by name, so no client-side data is
needed to build them.

Request kinds are kept distinct:
- TEAM_PREVIEW: choose which Pokémon to bring (and the lead)
- MOVE: normal turn (moves, optional mega evolution, voluntary switch)
- FORCE_SWITCH: replacement after a faint / forced switch-out
- REVIVAL: Revival Blessing target selection (fainted party member)
- WAIT: nothing to choose
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class RequestKind(StrEnum):
    TEAM_PREVIEW = "team_preview"
    MOVE = "move"
    FORCE_SWITCH = "force_switch"
    REVIVAL = "revival"
    WAIT = "wait"


class ActionType(StrEnum):
    TEAM = "team"
    MOVE = "move"
    SWITCH = "switch"


MEGA_FLAGS = {"canMegaEvo": "mega", "canMegaEvoX": "megax", "canMegaEvoY": "megay"}


@dataclass(frozen=True)
class Action:
    type: ActionType
    # TEAM: 1-based party slots in order (lead first). MOVE: (move slot,). SWITCH: (party slot,)
    slots: tuple[int, ...]
    mega: str = ""  # "", "mega", "megax" or "megay"
    label: str = ""  # human-readable (move id / species); not used to build the command

    def command(self) -> str:
        if self.type is ActionType.TEAM:
            return "/team " + ",".join(str(s) for s in self.slots)
        if self.type is ActionType.MOVE:
            cmd = f"/choose move {self.slots[0]}"
            return f"{cmd} {self.mega}" if self.mega else cmd
        return f"/choose switch {self.slots[0]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "slots": list(self.slots),
            "mega": self.mega,
            "label": self.label,
            "command": self.command(),
        }


def request_kind(request: dict[str, Any]) -> RequestKind:
    if request.get("wait"):
        return RequestKind.WAIT
    if request.get("teamPreview"):
        return RequestKind.TEAM_PREVIEW
    if request.get("forceSwitch"):
        side = request.get("side", {}).get("pokemon", [])
        if side and side[0].get("reviving"):
            return RequestKind.REVIVAL
        return RequestKind.FORCE_SWITCH
    if request.get("active"):
        return RequestKind.MOVE
    return RequestKind.WAIT


def _fainted(mon: dict[str, Any]) -> bool:
    return str(mon.get("condition", "")).endswith(" fnt") or mon.get("condition") == "0 fnt"


def _species(mon: dict[str, Any]) -> str:
    return str(mon.get("details", mon.get("ident", "?"))).split(",")[0]


def switch_targets(request: dict[str, Any]) -> list[Action]:
    """Bench Pokémon that can be switched in (not active, not fainted)."""
    party = request.get("side", {}).get("pokemon", [])
    return [
        Action(ActionType.SWITCH, (i,), label=_species(mon))
        for i, mon in enumerate(party, start=1)
        if not mon.get("active") and not _fainted(mon)
    ]


def revival_targets(request: dict[str, Any]) -> list[Action]:
    party = request.get("side", {}).get("pokemon", [])
    return [
        Action(ActionType.SWITCH, (i,), label=_species(mon))
        for i, mon in enumerate(party, start=1)
        if not mon.get("active") and _fainted(mon)
    ]


def move_actions(request: dict[str, Any]) -> list[Action]:
    active = (request.get("active") or [{}])[0]
    moves = active.get("moves", [])
    usable: list[Action] = []
    for i, move in enumerate(moves, start=1):
        if move.get("disabled"):
            continue
        if "pp" in move and move["pp"] <= 0 and len(moves) > 1:
            continue
        usable.append(Action(ActionType.MOVE, (i,), label=str(move.get("id", move.get("move")))))
    # A locked move (e.g. Outrage, recharge) is sent as a single entry.
    actions = list(usable)
    for flag, keyword in MEGA_FLAGS.items():
        if active.get(flag):
            actions.extend(
                Action(ActionType.MOVE, a.slots, mega=keyword, label=a.label) for a in usable
            )
    return actions


def legal_actions(request: dict[str, Any]) -> list[Action]:
    """All legal non-team-preview actions for a singles request."""
    kind = request_kind(request)
    if kind is RequestKind.FORCE_SWITCH:
        return switch_targets(request)
    if kind is RequestKind.REVIVAL:
        return revival_targets(request)
    if kind is RequestKind.MOVE:
        active = (request.get("active") or [{}])[0]
        actions = move_actions(request)
        if not active.get("trapped"):
            actions.extend(switch_targets(request))
        return actions
    return []


def team_preview_size(request: dict[str, Any]) -> int:
    """Number of Pokémon to bring, from the request (`maxChosenTeamSize`)."""
    party = request.get("side", {}).get("pokemon", [])
    return int(request.get("maxChosenTeamSize") or len(party))


def team_action(slots: list[int] | tuple[int, ...], request: dict[str, Any]) -> Action:
    """Validate a team-preview selection against the request and build the action."""
    party = request.get("side", {}).get("pokemon", [])
    size = team_preview_size(request)
    slots = tuple(int(s) for s in slots)
    if len(slots) != size:
        raise ValueError(f"Team preview requires exactly {size} Pokémon, got {slots}")
    if len(set(slots)) != len(slots):
        raise ValueError(f"Duplicate slot in team selection {slots}")
    if any(s < 1 or s > len(party) for s in slots):
        raise ValueError(f"Slot out of range in {slots} (party size {len(party)})")
    label = "/".join(_species(party[s - 1]) for s in slots)
    return Action(ActionType.TEAM, slots, label=label)
