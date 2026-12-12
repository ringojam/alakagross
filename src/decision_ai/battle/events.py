"""Player-view protocol lines -> structured `BattleEvent`s.

Input is exactly what one player received (ChampionsPlayer's `tracker.protocol`,
or the saved `protocol/<battle>.<side>.log`). `protocol_index` is the 0-based line
index in that list, so a decision recorded with `protocol_index = n` saw lines
`[0, n)`. Events are produced in protocol order and each line is parsed once by
`EventStream` (replaying a prefix twice yields no duplicates).

`|request|` lines (our own private request) are not turned into events: own-side
information reaches inference through the observation.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EventType(StrEnum):
    TEAM_PREVIEW = "team_preview"  # |poke|
    START = "start"
    TURN = "turn"
    SWITCH = "switch"  # |switch| (voluntary or replacement; see payload.forced)
    DRAG = "drag"  # forced by the opponent (Roar, Dragon Tail, Red Card...)
    REPLACE = "replace"  # Illusion broken
    DETAILS_CHANGE = "details_change"  # permanent forme change (mega)
    FORME_CHANGE = "forme_change"  # -formechange (temporary)
    MEGA = "mega"
    MOVE = "move"
    CANT = "cant"
    DAMAGE = "damage"
    HEAL = "heal"
    SET_HP = "set_hp"
    CRIT = "crit"
    MISS = "miss"
    FAIL = "fail"
    IMMUNE = "immune"
    SUPER_EFFECTIVE = "super_effective"
    RESISTED = "resisted"
    HIT_COUNT = "hit_count"
    ABILITY = "ability"
    END_ABILITY = "end_ability"
    ITEM = "item"
    END_ITEM = "end_item"
    BOOST = "boost"
    UNBOOST = "unboost"
    SET_BOOST = "set_boost"
    CLEAR_BOOST = "clear_boost"  # any boost reset/copy/swap/invert
    STATUS = "status"
    CURE_STATUS = "cure_status"
    VOLATILE_START = "volatile_start"
    VOLATILE_END = "volatile_end"
    ACTIVATE = "activate"
    TRANSFORM = "transform"
    TYPE_CHANGE = "type_change"
    WEATHER = "weather"
    FIELD_START = "field_start"
    FIELD_END = "field_end"
    SIDE_START = "side_start"
    SIDE_END = "side_end"
    FAINT = "faint"
    REJECTION = "rejection"  # |error|[Unavailable choice] (our choice was refused)
    INVALID_CHOICE = "invalid_choice"
    WIN = "win"
    TIE = "tie"
    UPKEEP = "upkeep"
    OTHER = "other"


_DIRECT = {
    "poke": EventType.TEAM_PREVIEW,
    "start": EventType.START,
    "turn": EventType.TURN,
    "switch": EventType.SWITCH,
    "drag": EventType.DRAG,
    "replace": EventType.REPLACE,
    "detailschange": EventType.DETAILS_CHANGE,
    "-formechange": EventType.FORME_CHANGE,
    "-mega": EventType.MEGA,
    "move": EventType.MOVE,
    "cant": EventType.CANT,
    "-damage": EventType.DAMAGE,
    "-heal": EventType.HEAL,
    "-sethp": EventType.SET_HP,
    "-crit": EventType.CRIT,
    "-miss": EventType.MISS,
    "-fail": EventType.FAIL,
    "-immune": EventType.IMMUNE,
    "-supereffective": EventType.SUPER_EFFECTIVE,
    "-resisted": EventType.RESISTED,
    "-hitcount": EventType.HIT_COUNT,
    "-ability": EventType.ABILITY,
    "-endability": EventType.END_ABILITY,
    "-item": EventType.ITEM,
    "-enditem": EventType.END_ITEM,
    "-boost": EventType.BOOST,
    "-unboost": EventType.UNBOOST,
    "-setboost": EventType.SET_BOOST,
    "-clearboost": EventType.CLEAR_BOOST,
    "-clearallboost": EventType.CLEAR_BOOST,
    "-clearpositiveboost": EventType.CLEAR_BOOST,
    "-clearnegativeboost": EventType.CLEAR_BOOST,
    "-invertboost": EventType.CLEAR_BOOST,
    "-swapboost": EventType.CLEAR_BOOST,
    "-copyboost": EventType.CLEAR_BOOST,
    "-status": EventType.STATUS,
    "-curestatus": EventType.CURE_STATUS,
    "-start": EventType.VOLATILE_START,
    "-end": EventType.VOLATILE_END,
    "-activate": EventType.ACTIVATE,
    "-transform": EventType.TRANSFORM,
    "-weather": EventType.WEATHER,
    "-fieldstart": EventType.FIELD_START,
    "-fieldend": EventType.FIELD_END,
    "-sidestart": EventType.SIDE_START,
    "-sideend": EventType.SIDE_END,
    "faint": EventType.FAINT,
    "win": EventType.WIN,
    "tie": EventType.TIE,
    "upkeep": EventType.UPKEEP,
}

# Lines without information for inference (chat, timers, layout).
_SKIP = {
    "",
    "request",
    "t:",
    "j",
    "J",
    "l",
    "L",
    "n",
    "N",
    "c",
    "chat",
    "raw",
    "html",
    "uhtml",
    "inactive",
    "inactiveoff",
    "timer",
    "init",
    "title",
    "split",
    "gametype",
    "gen",
    "tier",
    "rule",
    "clearpoke",
    "teampreview",
    "teamsize",
    "player",
    "badge",
    "rated",
    "seed",
    "-message",
    "-hint",
    "-center",
    "-anim",
    "-nothing",
    "-notarget",
    "bigerror",
    "-waiting",
    "-prepare",
    "-singlemove",
    "-singleturn",
    "-clearallboost-silent",
}


@dataclass(frozen=True)
class ParsedLine:
    kind: str
    args: tuple[str, ...]  # positional arguments (no [tag] parts)
    tags: dict[str, str]  # "[from] item: Life Orb" -> {"from": "item: Life Orb"}
    raw: str


def parse_line(line: str) -> ParsedLine | None:
    if not line.startswith("|"):
        return None
    parts = line.split("|")[1:]
    if not parts:
        return None
    kind = parts[0]
    args: list[str] = []
    tags: dict[str, str] = {}
    for p in parts[1:]:
        if p.startswith("[") and "]" in p:
            name, _, value = p[1:].partition("]")
            tags[name.strip()] = value.strip()
        else:
            args.append(p)
    return ParsedLine(kind, tuple(args), tags, line)


@dataclass(frozen=True)
class BattleEvent:
    battle_id: str
    player_role: str  # the observing player ("p1"/"p2")
    turn: int  # turn the event happened in (0 = before turn 1: leads)
    event_index: int  # 0-based, consecutive per (battle, player) stream
    protocol_index: int  # 0-based line index in the player's protocol
    event_type: EventType
    payload: dict[str, Any] = field(default_factory=dict)

    @property
    def uid(self) -> tuple[str, str, int]:
        """Unique per battle and observer (turn numbers are not unique)."""
        return (self.battle_id, self.player_role, self.protocol_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "battle_id": self.battle_id,
            "player_role": self.player_role,
            "turn": self.turn,
            "event_index": self.event_index,
            "protocol_index": self.protocol_index,
            "event_type": self.event_type.value,
            "payload": self.payload,
        }


def side_of(ident: str) -> str | None:
    """'p2a: Metagross' -> 'p2'."""
    return ident[:2] if ident[:2] in ("p1", "p2") else None


def _event_type(p: ParsedLine) -> EventType | None:
    if p.kind in _SKIP:
        return None
    if p.kind == "error":
        text = p.raw.split("|", 2)[2] if p.raw.count("|") >= 2 else ""
        if text.startswith("[Unavailable choice]"):
            return EventType.REJECTION
        if text.startswith("[Invalid choice]"):
            return EventType.INVALID_CHOICE
        return EventType.OTHER
    if p.kind == "-start" and len(p.args) > 1 and p.args[1] == "typechange":
        return EventType.TYPE_CHANGE
    return _DIRECT.get(p.kind, EventType.OTHER)


class EventStream:
    """Incremental parser for one (battle, observer) protocol stream.

    `feed(lines, start)` accepts the protocol from index `start`; lines already
    parsed are skipped, so feeding overlapping windows never duplicates events.
    """

    def __init__(self, battle_id: str, player_role: str) -> None:
        self.battle_id = battle_id
        self.player_role = player_role
        self.next_index = 0  # next protocol index to parse
        self.turn = 0
        self.event_count = 0
        self._fainted_sides: set[str] = set()

    def feed(self, lines: Iterable[str], start: int = 0) -> list[BattleEvent]:
        out: list[BattleEvent] = []
        for offset, line in enumerate(lines):
            idx = start + offset
            if idx < self.next_index:
                continue  # already parsed
            if idx > self.next_index:
                raise ValueError(f"protocol gap: expected index {self.next_index}, got {idx}")
            self.next_index = idx + 1
            ev = self._event(idx, line)
            if ev is not None:
                out.append(ev)
        return out

    def _event(self, idx: int, line: str) -> BattleEvent | None:
        p = parse_line(line)
        if p is None:
            return None
        etype = _event_type(p)
        if etype is None:
            return None
        payload: dict[str, Any] = {"kind": p.kind, "args": list(p.args)}
        if p.tags:
            payload["tags"] = dict(p.tags)
        if etype is EventType.TURN:
            with contextlib.suppress(IndexError, ValueError):
                self.turn = int(p.args[0])
        elif etype is EventType.FAINT and p.args:
            self._fainted_sides.add(p.args[0][:2])
        elif etype is EventType.SWITCH and p.args:
            side = p.args[0][:2]
            # replacement after a faint (forced) vs switch during the turn
            payload["forced"] = side in self._fainted_sides
            self._fainted_sides.discard(side)
        ev = BattleEvent(
            self.battle_id,
            self.player_role,
            self.turn,
            self.event_count,
            idx,
            etype,
            payload,
        )
        self.event_count += 1
        return ev


def iter_events(battle_id: str, player_role: str, lines: list[str]) -> Iterator[BattleEvent]:
    yield from EventStream(battle_id, player_role).feed(lines, 0)
