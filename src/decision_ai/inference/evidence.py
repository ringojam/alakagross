"""BattleEvents -> Evidence about the opponent's hidden state.

The extractor is fed, in order, the events of one player's protocol plus that
player's own observations (own set data, which the player legitimately knows).
It never sees the opponent's request, team file or any future line.

Every evidence item carries a precision class:
- deterministic: a fact (item / ability / move revealed); contradicting hypotheses
  get likelihood 0.
- probabilistic: a likelihood over hypotheses (speed order, damage, trapping).
- ambiguous: could be about another Pokémon / state (Illusion, Transform, copied
  or changed ability, called moves); applied softly or not at all (see reason).
- unsupported: recognised but not modelled; never changes the posterior, the
  reason is recorded.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from decision_ai.battle.events import BattleEvent, EventType
from decision_ai.ids import to_id
from decision_ai.inference.pokemon.damage_evidence import parse_shown
from decision_ai.inference.pokemon.modifiers import (
    DAMAGE_CALLBACK,
    PRIORITY_CALLBACK,
    SPEED_ABILITIES,
    SPEED_CALLBACK,
    SPEED_ITEMS,
    unsupported_damage_effect,
)
from decision_ai.inference.pokemon.speed_evidence import SpeedField, effective_speed

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog


class Precision(StrEnum):
    DETERMINISTIC = "deterministic"
    PROBABILISTIC = "probabilistic"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"


class EvidenceKind(StrEnum):
    POKEMON_SELECTED = "pokemon_selected"
    MOVE_REVEALED = "move_revealed"
    ITEM_REVEALED = "item_revealed"  # initial item (data.item; "" = held nothing)
    ABILITY_REVEALED = "ability_revealed"  # initial ability
    MEGA_EVOLUTION = "mega_evolution"
    SPEED_ORDER = "speed_order"
    DAMAGE = "damage"
    SWITCH_REJECTED = "switch_rejected"
    ITEM_USE = "item_use"  # move choices an item forbids (Choice lock, Assault Vest)


@dataclass
class Evidence:
    kind: EvidenceKind
    precision: Precision
    target: str | None  # opponent preview species id
    turn: int
    protocol_index: int
    data: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
    quality: str | None = None  # speed / damage: exact | approximate | unsupported

    @property
    def uid(self) -> tuple[str, int, str | None]:
        return (self.kind.value, self.protocol_index, self.target)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "precision": self.precision.value,
            "quality": self.quality,
            "target": self.target,
            "turn": self.turn,
            "protocol_index": self.protocol_index,
            "data": self.data,
            "reason": self.reason,
        }


# volatiles whose damage / speed effect is not modelled
_DAMAGE_VOLATILES = (
    "flashfire",
    "charge",
    "tarshot",
    "glaiverush",
    "powertrick",
    "powershift",
    "protosynthesis",
    "quarkdrive",
    "minimize",
    "electrify",
    "helpinghand",
    "typechange",
    "transform",
    "dynamax",
)
_SPEED_VOLATILES = ("protosynthesis", "quarkdrive", "unburden", "slowstart", "transform")
_TRICK_MOVES = ("move: trick", "move: switcheroo")
_BENIGN_IN_HIT = {EventType.CRIT, EventType.SUPER_EFFECTIVE, EventType.RESISTED}


@dataclass
class OppMon:
    key: str
    ident: str | None = None
    species: str | None = None  # current forme species id (public)
    is_mega: bool = False
    item_initial_held: bool = True  # no item change seen: holds its initial item
    item_current: str | None = None  # known current item when not initial ("" = none)
    ability_changed: bool = False  # until it switches out
    transformed: bool = False
    shown: tuple[int, str, bool] = (100, "", False)
    boosts: dict[str, int] = field(default_factory=dict)
    boosts_known: bool = True
    status: str | None = None
    volatiles: set[str] = field(default_factory=set)
    types_changed: bool = False
    # publicly revealed initial-set facts (for evaluation grouping; the engine uses Evidence)
    revealed_item: str | None = None
    revealed_ability: str | None = None
    revealed_moves: set[str] = field(default_factory=set)
    # Phase 2B: own-choice moves since the last switch-in (Choice lock evidence)
    moves_since_switch: list[str] = field(default_factory=list)
    item_use_emitted: set[str] = field(default_factory=set)  # constraints already used


@dataclass
class OwnMon:
    ident: str
    species: str | None = None
    stats: dict[str, int] = field(default_factory=dict)
    max_hp: int | None = None
    hp: int | None = None
    item: str | None = None
    ability: str | None = None
    types: tuple[str, ...] = ()
    boosts: dict[str, int] = field(default_factory=dict)
    boosts_known: bool = True
    status: str | None = None
    volatiles: set[str] = field(default_factory=set)
    stale: bool = False  # forme changed since the last observation (stats outdated)


@dataclass
class _TurnLog:
    turn: int
    actions: list[tuple[str, str, int, str]] = field(default_factory=list)
    # (side, move id, protocol index, opponent key) for move lines
    blocked: list[str] = field(default_factory=list)
    snapshot: dict[str, Any] | None = None


@dataclass
class _Hit:
    attacker_side: str
    move: str
    protocol_index: int
    crit: bool = False
    type_mod_seen: int = 0
    invalid: str | None = None
    snapshot: dict[str, Any] | None = None
    done: bool = False


class EvidenceExtractor:
    def __init__(self, catalog: Catalog, observer_role: str, battle_id: str = "") -> None:
        self.catalog = catalog
        self.own_role = observer_role
        self.opp_role = "p2" if observer_role == "p1" else "p1"
        self.battle_id = battle_id
        self.preview: list[str] = []  # opponent species ids in preview order
        self.opp: dict[str, OppMon] = {}
        self.ident_key: dict[str, str] = {}  # "p2: Name" -> preview key
        self.opp_active: str | None = None
        self.own: dict[str, OwnMon] = {}  # "p1: Name" -> OwnMon
        self.own_active: str | None = None
        self.weather: str | None = None
        self.terrain: str | None = None
        self.trick_room = False
        self.magic_room = False
        self.side_conditions: dict[str, set[str]] = {"p1": set(), "p2": set()}
        self.turn = 0
        self._turn_log = _TurnLog(0)
        self._hit: _Hit | None = None
        self.illusion_keys: set[str] = set()
        self.illusion_ruled_out = False
        self.unsupported_counts: dict[str, int] = {}

    # ------------------------------------------------------------ own info
    def sync(self, observation: dict[str, Any]) -> None:
        """Own set data and current boosts/status from the player's observation."""
        me = observation.get("self", {})
        for p in me.get("party", []):
            ident = p.get("ident")
            if not ident:
                continue
            mon = self.own.setdefault(ident, OwnMon(ident))
            mon.species = p.get("species")
            mon.stats = dict(p.get("stats") or {})
            mon.max_hp = p.get("max_hp")
            mon.hp = p.get("hp")
            mon.item = p.get("item") or None
            mon.ability = p.get("ability")
            mon.types = tuple(p.get("types") or ())
            mon.status = p.get("status")
            mon.stale = False
            if p.get("active"):
                self.own_active = ident
                act = me.get("active") or {}
                if act.get("boosts") is not None:
                    mon.boosts = {k: int(v) for k, v in act["boosts"].items()}
                    mon.boosts_known = True
                mon.volatiles = set(act.get("volatiles") or ())
        for o in observation.get("opponent", {}).get("revealed", []):
            ident = o.get("ident")
            key = self.ident_key.get(ident) if ident else None
            if key is None or not o.get("active"):
                continue
            mon = self.opp[key]
            mon.boosts = {k: int(v) for k, v in (o.get("boosts") or {}).items()}
            mon.boosts_known = True
            mon.status = o.get("status")
            mon.volatiles = set(o.get("volatiles") or ())
        fld = observation.get("field", {})
        self.trick_room = bool(fld.get("trick_room"))

    # ------------------------------------------------------------ events
    def process(self, events: Iterable[BattleEvent]) -> list[Evidence]:
        out: list[Evidence] = []
        for ev in events:
            out.extend(self._event(ev))
        return out

    def _count_unsupported(self, reason: str) -> None:
        self.unsupported_counts[reason] = self.unsupported_counts.get(reason, 0) + 1

    def _ev(
        self,
        kind: EvidenceKind,
        precision: Precision,
        target: str | None,
        ev: BattleEvent,
        data: dict[str, Any],
        reason: str = "",
        quality: str | None = None,
    ) -> Evidence:
        return Evidence(
            kind, precision, target, self.turn, ev.protocol_index, data, reason, quality
        )

    def _side(self, ident: str) -> str | None:
        return ident[:2] if ident[:2] in ("p1", "p2") else None

    @staticmethod
    def _slotless(ident: str) -> str:
        side, _, name = ident.partition(": ")
        return f"{side[:2]}: {name}"

    def _opp_key(self, ident: str) -> str | None:
        return self.ident_key.get(self._slotless(ident))

    def _preview_key(self, species_name: str) -> str | None:
        sid = to_id(species_name)
        if sid in self.preview:
            return sid
        try:
            base = to_id(self.catalog.get_species(sid).base_species)
        except KeyError:
            return None
        matches = [k for k in self.preview if k == base or self._base(k) == base]
        return matches[0] if len(matches) == 1 else None

    def _base(self, key: str) -> str:
        try:
            return to_id(self.catalog.get_species(key).base_species)
        except KeyError:
            return key

    def _illusion_possible(self) -> bool:
        if self.illusion_ruled_out or not self.illusion_keys:
            return False
        seen = {m.key for m in self.opp.values() if m.ident}
        if seen & self.illusion_keys:
            return False
        return len(seen) < 3

    def _per_mon_precision(self, mon: OppMon) -> tuple[Precision, str]:
        if self._illusion_possible():
            return Precision.AMBIGUOUS, "illusion user among the unrevealed opponents"
        return Precision.DETERMINISTIC, ""

    def _event(self, ev: BattleEvent) -> list[Evidence]:
        t = ev.event_type
        args: list[str] = ev.payload.get("args", [])
        tags: dict[str, str] = ev.payload.get("tags", {})
        out: list[Evidence] = []
        if t is EventType.TEAM_PREVIEW and len(args) >= 2 and args[0] == self.opp_role:
            sid = to_id(args[1].split(",")[0])
            self.preview.append(sid)
            self.opp[sid] = OppMon(sid)
            try:
                if "illusion" in self.catalog.get_species(sid).ability_ids:
                    self.illusion_keys.add(sid)
            except KeyError:
                pass
            return out
        if t is EventType.TURN:
            out.extend(self._finish_turn())
            self.turn = ev.turn
            self._turn_log = _TurnLog(ev.turn)
            self._hit = None
            return out
        if t in (EventType.WIN, EventType.TIE):
            out.extend(self._finish_turn())
            return out
        # hit tracking (damage evidence) before state changes of this line
        out.extend(self._hit_line(ev, t, args, tags))
        if t in (EventType.SWITCH, EventType.DRAG, EventType.REPLACE):
            out.extend(self._switch(ev, t, args))
        elif t is EventType.DETAILS_CHANGE and args:
            if self._side(args[0]) == self.own_role:
                own = self._own_mon(args[0])
                if own is not None:
                    own.stale = True
            if self._side(args[0]) == self.opp_role:
                key = self._opp_key(args[0])
                if key:
                    self.opp[key].species = to_id(args[1].split(",")[0])
        elif t is EventType.MEGA and len(args) >= 3 and self._side(args[0]) == self.opp_role:
            key = self._opp_key(args[0])
            if key:
                mon = self.opp[key]
                mon.is_mega = True
                stone = to_id(args[2])
                self._turn_log.blocked.append("mega evolution this turn")
                prec, why = self._per_mon_precision(mon)
                out.append(
                    self._ev(EvidenceKind.MEGA_EVOLUTION, prec, key, ev, {"item": stone}, why)
                )
                if mon.item_initial_held:
                    mon.revealed_item = stone
        elif t is EventType.MEGA:
            self._turn_log.blocked.append("mega evolution this turn")
        elif t is EventType.MOVE and args:
            out.extend(self._move(ev, args, tags))
        elif t is EventType.CANT and args:
            self._turn_log.actions.append((self._side(args[0]) or "", "", ev.protocol_index, ""))
        elif t in (EventType.DAMAGE, EventType.HEAL, EventType.SET_HP) and len(args) >= 2:
            self._hp_line(args)
        elif t is EventType.FAINT and args:
            self._hp_line([args[0], "0 fnt"])
        elif t in (EventType.BOOST, EventType.UNBOOST, EventType.SET_BOOST) and len(args) >= 3:
            self._boost(t, args)
        elif t is EventType.CLEAR_BOOST:
            for a in args[:2]:
                self._boosts_unknown(a)
        elif t is EventType.STATUS and len(args) >= 2:
            self._set_status(args[0], args[1])
        elif t is EventType.CURE_STATUS and args:
            self._set_status(args[0], None)
        elif t in (EventType.VOLATILE_START, EventType.TYPE_CHANGE) and len(args) >= 2:
            self._volatile(args[0], args[1], start=True, typechange=t is EventType.TYPE_CHANGE)
        elif t is EventType.VOLATILE_END and len(args) >= 2:
            self._volatile(args[0], args[1], start=False)
        elif t is EventType.TRANSFORM and args:
            if self._side(args[0]) == self.opp_role:
                key = self._opp_key(args[0])
                if key:
                    self.opp[key].transformed = True
        elif t is EventType.WEATHER and args:
            w = to_id(args[0])
            self.weather = None if w in ("none", "") else w
        elif t is EventType.FIELD_START and args:
            self._field(args[0], True)
        elif t is EventType.FIELD_END and args:
            self._field(args[0], False)
        elif t in (EventType.SIDE_START, EventType.SIDE_END) and len(args) >= 2:
            side = args[0][:2]
            cond = to_id(args[1].split(":", 1)[-1])
            if t is EventType.SIDE_START:
                self.side_conditions.setdefault(side, set()).add(cond)
            else:
                self.side_conditions.setdefault(side, set()).discard(cond)
        elif t is EventType.REJECTION:
            out.extend(self._rejection(ev))
        if t is EventType.ACTIVATE and len(args) >= 2:
            low = args[1].lower()
            if low.startswith("item: quick claw") or low.startswith("ability: quick draw"):
                self._turn_log.blocked.append("quick claw / quick draw activated")
        if t is EventType.END_ITEM and len(args) >= 2 and to_id(args[1]) == "custapberry":
            self._turn_log.blocked.append("custap berry")
        out.extend(self._item_ability(ev, t, args, tags))
        return out

    # ------------------------------------------------------------ helpers
    def _field(self, name: str, start: bool) -> None:
        fid = to_id(name.split(":", 1)[-1])
        if fid == "trickroom":
            self.trick_room = start
        elif fid == "magicroom":
            self.magic_room = start
        elif fid.endswith("terrain"):
            self.terrain = fid if start else None

    def _own_mon(self, ident: str) -> OwnMon | None:
        return self.own.get(self._slotless(ident))

    def _mon_of(self, ident: str) -> OppMon | OwnMon | None:
        side = self._side(ident)
        if side == self.opp_role:
            key = self._opp_key(ident)
            return self.opp.get(key) if key else None
        if side == self.own_role:
            return self._own_mon(ident)
        return None

    def _boost(self, t: EventType, args: list[str]) -> None:
        mon = self._mon_of(args[0])
        if mon is None:
            return
        try:
            n = int(args[2])
        except ValueError:
            mon.boosts_known = False
            return
        stat = args[1]
        cur = mon.boosts.get(stat, 0)
        if t is EventType.BOOST:
            mon.boosts[stat] = min(6, cur + n)
        elif t is EventType.UNBOOST:
            mon.boosts[stat] = max(-6, cur - n)
        else:
            mon.boosts[stat] = n

    def _boosts_unknown(self, ident: str) -> None:
        if ": " in ident:
            mon = self._mon_of(ident)
            if mon is not None:
                mon.boosts_known = False

    def _set_status(self, ident: str, status: str | None) -> None:
        mon = self._mon_of(ident)
        if mon is not None:
            mon.status = status if status != "fnt" else None

    def _volatile(self, ident: str, name: str, *, start: bool, typechange: bool = False) -> None:
        mon = self._mon_of(ident)
        if mon is None:
            return
        vid = to_id(name.split(":", 1)[-1])
        if typechange and isinstance(mon, OppMon):
            mon.types_changed = True
        if start:
            mon.volatiles.add(vid)
        else:
            mon.volatiles.discard(vid)

    def _hp_line(self, args: list[str]) -> None:
        ident, cond = args[0], args[1]
        side = self._side(ident)
        shown = parse_shown(cond)
        if shown is None:
            return
        if side == self.opp_role:
            key = self._opp_key(ident)
            if key:
                self.opp[key].shown = shown
        elif side == self.own_role:
            mon = self._own_mon(ident)
            if mon is not None:
                head = cond.split()[0]
                if "/" in head:
                    cur, mx = head.split("/", 1)
                    mon.hp = int(cur)
                    mx_digits = "".join(c for c in mx if c.isdigit())
                    if mx_digits:
                        mon.max_hp = int(mx_digits)
                else:
                    mon.hp = 0

    def _switch(self, ev: BattleEvent, t: EventType, args: list[str]) -> list[Evidence]:
        out: list[Evidence] = []
        if len(args) < 2:
            return out
        ident = self._slotless(args[0])
        side = self._side(args[0])
        if t is EventType.SWITCH and self.turn > 0 and not ev.payload.get("forced"):
            self._turn_log.blocked.append(f"{side} switched")
        if side == self.own_role:
            prev = self.own.get(self.own_active) if self.own_active else None
            if prev is not None:
                prev.boosts = {}
                prev.volatiles = set()
            mon = self.own.setdefault(ident, OwnMon(ident))
            mon.boosts, mon.boosts_known, mon.volatiles = {}, True, set()
            self.own_active = ident
            if len(args) > 2:
                self._hp_line([args[0], args[2]])
            return out
        if side != self.opp_role:
            return out
        species = args[1].split(",")[0]
        key = self._preview_key(species)
        if t is EventType.REPLACE:
            self.illusion_ruled_out = True
        if key is None:
            self._count_unsupported("switch species not matched to preview")
            out.append(
                self._ev(
                    EvidenceKind.POKEMON_SELECTED,
                    Precision.UNSUPPORTED,
                    None,
                    ev,
                    {"species": to_id(species)},
                    "species not matched to a preview slot",
                )
            )
            return out
        if self.opp_active and self.opp_active in self.opp:
            old = self.opp[self.opp_active]
            old.boosts, old.volatiles = {}, set()
            old.ability_changed = False
            old.transformed = False
            old.types_changed = False
        self.ident_key[ident] = key
        mon = self.opp[key]
        mon.ident = ident
        mon.species = to_id(species)
        mon.boosts, mon.boosts_known, mon.volatiles = {}, True, set()
        mon.moves_since_switch = []
        self.opp_active = key
        if len(args) > 2:
            self._hp_line([args[0], args[2]])
        out.append(self._ev(EvidenceKind.POKEMON_SELECTED, Precision.DETERMINISTIC, key, ev, {}))
        return out

    def _rejection(self, ev: BattleEvent) -> list[Evidence]:
        key = self.opp_active
        if key is None:
            return []
        mon = self.opp[key]
        if mon.is_mega or mon.ability_changed:
            reason = "opponent ability is not its initial ability (mega / changed)"
            self._count_unsupported(reason)
            return [
                self._ev(EvidenceKind.SWITCH_REJECTED, Precision.UNSUPPORTED, key, ev, {}, reason)
            ]
        own = self.own.get(self.own_active or "")
        return [
            self._ev(
                EvidenceKind.SWITCH_REJECTED,
                Precision.PROBABILISTIC,
                key,
                ev,
                {"own_types": list(own.types) if own else []},
            )
        ]

    # ------------------------------------------------------------ reveals
    def _reveal_item(self, ev: BattleEvent, key: str | None, item: str) -> list[Evidence]:
        if key is None:
            return []
        mon = self.opp[key]
        if not mon.item_initial_held:
            return []
        mon.revealed_item = item
        prec, why = self._per_mon_precision(mon)
        return [self._ev(EvidenceKind.ITEM_REVEALED, prec, key, ev, {"item": item}, why)]

    def _reveal_ability(self, ev: BattleEvent, ident: str, ability: str) -> list[Evidence]:
        if self._side(ident) != self.opp_role:
            return []
        key = self._opp_key(ident)
        if key is None:
            return []
        mon = self.opp[key]
        aid = to_id(ability)
        if mon.is_mega or mon.ability_changed or mon.transformed:
            return [
                self._ev(
                    EvidenceKind.ABILITY_REVEALED,
                    Precision.AMBIGUOUS,
                    key,
                    ev,
                    {"ability": aid},
                    "current ability is not the initial one (mega / changed / transformed)",
                )
            ]
        try:
            legal = aid in self.catalog.get_species(key).ability_ids
        except KeyError:
            legal = False
        if not legal:
            return [
                self._ev(
                    EvidenceKind.ABILITY_REVEALED,
                    Precision.AMBIGUOUS,
                    key,
                    ev,
                    {"ability": aid},
                    "ability not available to the species",
                )
            ]
        prec, why = self._per_mon_precision(mon)
        if prec is Precision.DETERMINISTIC:
            mon.revealed_ability = aid
        return [self._ev(EvidenceKind.ABILITY_REVEALED, prec, key, ev, {"ability": aid}, why)]

    def _item_ability(
        self, ev: BattleEvent, t: EventType, args: list[str], tags: dict[str, str]
    ) -> list[Evidence]:
        out: list[Evidence] = []
        src = tags.get("from", "")
        low = src.lower()
        # ---- items
        if t is EventType.ITEM and len(args) >= 2:
            holder, item = args[0], to_id(args[1])
            hside = self._side(holder)
            if low in _TRICK_MOVES:
                if hside == self.own_role and self.opp_active:
                    out += self._reveal_item(ev, self.opp_active, item)
                    self.opp[self.opp_active].item_initial_held = False
                elif hside == self.opp_role:
                    key = self._opp_key(holder)
                    if key:
                        self.opp[key].item_initial_held = False
                        self.opp[key].item_current = item
            elif hside == self.opp_role:
                key = self._opp_key(holder)
                if not src or low.startswith("ability: frisk"):
                    out += self._reveal_item(ev, key, item)
                elif key:
                    self.opp[key].item_initial_held = False
                    self.opp[key].item_current = item
        elif t is EventType.END_ITEM and len(args) >= 2:
            holder, item = args[0], to_id(args[1])
            hside = self._side(holder)
            if low in _TRICK_MOVES:
                if hside == self.own_role and self.opp_active:
                    # we lost our item and received nothing: the opponent held nothing
                    out += self._reveal_item(ev, self.opp_active, "")
                    self.opp[self.opp_active].item_initial_held = False
                elif hside == self.opp_role:
                    key = self._opp_key(holder)
                    out += self._reveal_item(ev, key, item)
                    if key:
                        self.opp[key].item_initial_held = False
            elif hside == self.opp_role:
                key = self._opp_key(holder)
                out += self._reveal_item(ev, key, item)
                if key:
                    self.opp[key].item_initial_held = False
                    self.opp[key].item_current = ""
            elif hside == self.own_role:
                mon = self._own_mon(holder)
                if mon is not None:
                    mon.item = None
        elif low.startswith("item:"):
            owner = tags.get("of") or (args[0] if args else "")
            if self._side(owner) == self.opp_role:
                out += self._reveal_item(ev, self._opp_key(owner), to_id(src.split(":", 1)[1]))
        if (
            t is EventType.ACTIVATE
            and len(args) >= 2
            and args[1].lower().startswith("item:")
            and self._side(args[0]) == self.opp_role
        ):
            out += self._reveal_item(ev, self._opp_key(args[0]), to_id(args[1].split(":", 1)[1]))
        # ---- abilities
        if t is EventType.ABILITY and len(args) >= 2:
            target, ability = args[0], args[1]
            if low.startswith("ability:"):
                source_ability = to_id(src.split(":", 1)[1])
                if source_ability == "trace":
                    out += self._reveal_ability(ev, target, "trace")
                    self._mark_ability_changed(target)
                    if "of" in tags:
                        out += self._reveal_ability(ev, tags["of"], ability)
                else:
                    self._mark_ability_changed(target)
            elif low.startswith("move:"):
                self._mark_ability_changed(target)
            else:
                out += self._reveal_ability(ev, target, ability)
        elif t is EventType.ACTIVATE and len(args) >= 2:
            what = args[1].lower()
            if what.startswith("move: skill swap") and len(args) >= 4:
                other = tags.get("of", "")
                out += self._reveal_ability(ev, args[0], args[3])
                if other:
                    out += self._reveal_ability(ev, other, args[2])
                    self._mark_ability_changed(other)
                self._mark_ability_changed(args[0])
            elif what.startswith("ability:"):
                name = args[1].split(":", 1)[1].strip()
                out += self._reveal_ability(ev, args[0], name)
                if to_id(name) in ("mummy", "lingeringaroma", "wanderingspirit"):
                    other = tags.get("of", "")
                    if other and len(args) >= 3:
                        out += self._reveal_ability(ev, other, args[2])
                        self._mark_ability_changed(other)
                        if to_id(name) == "wanderingspirit":
                            self._mark_ability_changed(args[0])
        elif low.startswith("ability:") and t is not EventType.ABILITY:
            owner = tags.get("of") or (args[0] if args else "")
            if ": " in owner:
                out += self._reveal_ability(ev, owner, src.split(":", 1)[1].strip())
        return out

    def _mark_ability_changed(self, ident: str) -> None:
        if self._side(ident) == self.opp_role:
            key = self._opp_key(ident)
            if key:
                self.opp[key].ability_changed = True

    # ------------------------------------------------------------ moves
    def _move(self, ev: BattleEvent, args: list[str], tags: dict[str, str]) -> list[Evidence]:
        out: list[Evidence] = []
        ident = args[0]
        side = self._side(ident)
        move_id = to_id(args[1]) if len(args) > 1 else ""
        src = tags.get("from", "")
        called = bool(src) and to_id(src) != "lockedmove"
        if not called and side in ("p1", "p2"):
            key = self._opp_key(ident) if side == self.opp_role else ""
            if not any(a[0] == side for a in self._turn_log.actions):
                if self._turn_log.snapshot is None:
                    self._turn_log.snapshot = self._speed_snapshot()
                self._turn_log.actions.append((side, move_id, ev.protocol_index, key or ""))
        # damage tracking: a new hit block
        self._hit = None
        if len(args) > 2 and args[2] and not called:
            target_side = self._side(args[2])
            if target_side and target_side != side:
                self._hit = _Hit(side or "", move_id, ev.protocol_index)
                self._hit.snapshot = self._hit_snapshot(side or "", move_id)
        if side != self.opp_role:
            return out
        key = self._opp_key(ident)
        if key is None:
            return out
        mon = self.opp[key]
        if move_id == "struggle":
            return out
        if called:
            reason = f"move called by another effect ({src})"
            out.append(
                self._ev(
                    EvidenceKind.MOVE_REVEALED,
                    Precision.AMBIGUOUS,
                    key,
                    ev,
                    {"move": move_id},
                    reason,
                )
            )
            return out
        if mon.transformed:
            out.append(
                self._ev(
                    EvidenceKind.MOVE_REVEALED,
                    Precision.AMBIGUOUS,
                    key,
                    ev,
                    {"move": move_id},
                    "transformed: moves are copied",
                )
            )
            return out
        if move_id not in self.catalog.learnset(key):
            out.append(
                self._ev(
                    EvidenceKind.MOVE_REVEALED,
                    Precision.AMBIGUOUS,
                    key,
                    ev,
                    {"move": move_id},
                    "move not in the species learnset (copied?)",
                )
            )
            return out
        prec, why = self._per_mon_precision(mon)
        if prec is Precision.DETERMINISTIC:
            mon.revealed_moves.add(move_id)
        out.append(self._ev(EvidenceKind.MOVE_REVEALED, prec, key, ev, {"move": move_id}, why))
        if prec is Precision.DETERMINISTIC:
            out.extend(self._item_use(ev, key, mon, move_id))
        mon.moves_since_switch.append(move_id)
        return out

    def _item_use(self, ev: BattleEvent, key: str, mon: OppMon, move_id: str) -> list[Evidence]:
        """Move *choice* evidence about the held item (Phase 2B), distinct from the
        set-membership fact of MOVE_REVEALED: a Choice item locks the user into one
        move until it switches out; Assault Vest forbids status moves. Each constraint
        is emitted at most once per Pokémon (one piece of information about the item).
        Unsupported when the initial item may be gone or suppressed (item changed,
        Magic Room, Embargo); Klutz is handled per hypothesis by the likelihood."""
        constraints = []
        prev = [m for m in mon.moves_since_switch if m != "struggle"]
        if prev and prev[-1] != move_id and "choice" not in mon.item_use_emitted:
            constraints.append(("choice", {"moves": [prev[-1], move_id]}))
        try:
            status_move = self.catalog.get_move(move_id).category == "Status"
        except KeyError:
            status_move = False
        if status_move and "assaultvest" not in mon.item_use_emitted:
            constraints.append(("assaultvest", {"move": move_id}))
        if not constraints:
            return []
        # one evidence per move line (its uid is per line); it lists every constraint
        data: dict[str, Any] = {"constraints": [name for name, _ in constraints]}
        for name, extra in constraints:
            mon.item_use_emitted.add(name)
            data.update(extra)
        if not mon.item_initial_held:
            reason = "item changed or removed since the battle start"
        elif self.magic_room or "embargo" in mon.volatiles:
            reason = "item effects suppressed (Magic Room / Embargo)"
        else:
            reason = ""
        if reason:
            self._count_unsupported(f"item_use: {reason}")
            return [self._ev(EvidenceKind.ITEM_USE, Precision.UNSUPPORTED, key, ev, data, reason)]
        return [self._ev(EvidenceKind.ITEM_USE, Precision.PROBABILISTIC, key, ev, data)]

    # ------------------------------------------------------------ speed
    def _field_state(self) -> SpeedField:
        return SpeedField(self.weather, self.terrain, self.trick_room)

    def _speed_snapshot(self) -> dict[str, Any] | None:
        """State at the first action of the turn; None when not evaluable."""
        own = self.own.get(self.own_active or "")
        key = self.opp_active
        if own is None or key is None:
            return {"unsupported": "no active pair"}
        opp = self.opp[key]
        cat = self.catalog
        reasons = []
        if own.stale:
            reasons.append("own forme changed since the last request")
        if not own.boosts_known or not opp.boosts_known:
            reasons.append("boosts not tracked")
        if any(v.startswith(_SPEED_VOLATILES) for v in own.volatiles | opp.volatiles):
            reasons.append("speed volatile active")
        if opp.ability_changed or opp.transformed:
            reasons.append("opponent ability changed / transformed")
        for kind, name in (("item", own.item), ("ability", own.ability)):
            if not name:
                continue
            table = cat._items if kind == "item" else cat._abilities
            info = table.get(to_id(name))
            if info is None:
                continue
            cbs = info.callbacks
            if any(PRIORITY_CALLBACK.search(c) for c in cbs):
                reasons.append(f"own {kind} modifies priority")
            if any(SPEED_CALLBACK.search(c) for c in cbs) and to_id(name) not in (
                SPEED_ITEMS if kind == "item" else SPEED_ABILITIES
            ):
                reasons.append(f"own {kind} speed effect not modelled")
        if reasons:
            return {"unsupported": "; ".join(reasons)}
        own_tailwind = "tailwind" in self.side_conditions.get(self.own_role, set())
        own_speed = effective_speed(
            int(own.stats.get("spe", 0)),
            own.boosts.get("spe", 0),
            item=to_id(own.item) if own.item else None,
            ability=to_id(own.ability) if own.ability else None,
            status=own.status,
            tailwind=own_tailwind,
            field=self._field_state(),
        )
        mega_ability = None
        if opp.is_mega and opp.species:
            try:
                mega_ability = cat.get_species(opp.species).ability_ids[0]
            except (KeyError, IndexError):
                return {"unsupported": "mega forme unknown"}
        return {
            "own_speed": own_speed,
            "opp_key": key,
            "opp_species": opp.species,
            "opp_boost": opp.boosts.get("spe", 0),
            "opp_status": opp.status,
            "opp_tailwind": "tailwind" in self.side_conditions.get(self.opp_role, set()),
            "opp_item": None if opp.item_initial_held else (opp.item_current or ""),
            "opp_ability": mega_ability,
            "weather": self.weather,
            "terrain": self.terrain,
            "trick_room": self.trick_room,
        }

    def _finish_turn(self) -> list[Evidence]:
        log = self._turn_log
        self._turn_log = _TurnLog(self.turn)
        moves = [a for a in log.actions if a[1]]
        if len(log.actions) < 2 or log.turn == 0:
            return []
        first, second = log.actions[0], log.actions[1]
        key = first[3] or second[3]
        idx = second[2]
        if {first[0], second[0]} != {"p1", "p2"} or not key:
            return []

        def unsupported(reason: str) -> list[Evidence]:
            self._count_unsupported(f"speed: {reason}")
            return [
                Evidence(
                    EvidenceKind.SPEED_ORDER,
                    Precision.UNSUPPORTED,
                    key,
                    log.turn,
                    idx,
                    {},
                    reason,
                    "unsupported",
                )
            ]

        if len(moves) < 2 or not first[1] or not second[1]:
            return unsupported("an action was not a move (cant / unknown)")
        if log.blocked:
            return unsupported("; ".join(sorted(set(log.blocked))))
        snap = log.snapshot or {"unsupported": "no snapshot"}
        if "unsupported" in snap:
            return unsupported(snap["unsupported"])
        cat = self.catalog
        try:
            m1, m2 = cat.get_move(first[1]), cat.get_move(second[1])
        except KeyError:
            return unsupported("unknown move")
        for m in (m1, m2):
            if any(PRIORITY_CALLBACK.search(c) for c in m.callbacks) or any(
                "priorityChargeCallback" in c for c in m.callbacks
            ):
                return unsupported(f"move {m.id} changes its priority")
        if m1.priority != m2.priority:
            return []  # priority decided the order: no speed information
        opp_first = first[0] == self.opp_role
        data = dict(snap)
        data["opp_first"] = opp_first
        data["priority"] = m1.priority
        data["moves"] = [first[1], second[1]]
        return [
            Evidence(
                EvidenceKind.SPEED_ORDER,
                Precision.PROBABILISTIC,
                key,
                log.turn,
                idx,
                data,
                "",
                "exact",
            )
        ]

    # ------------------------------------------------------------ damage
    def _hit_snapshot(self, attacker_side: str, move_id: str) -> dict[str, Any]:
        own = self.own.get(self.own_active or "")
        key = self.opp_active
        if own is None or key is None:
            return {"unsupported": "no active pair"}
        opp = self.opp[key]
        cat = self.catalog
        try:
            move = cat.get_move(move_id)
        except KeyError:
            return {"unsupported": "unknown move"}
        r = []
        if not move.is_attack or move.base_power <= 0:
            return {"unsupported": "not a fixed-power attack"}
        raw = move.raw
        if any(
            k in raw
            for k in (
                "multihit",
                "damage",
                "ohko",
                "overrideOffensiveStat",
                "overrideOffensivePokemon",
                "overrideDefensiveStat",
                "overrideDefensivePokemon",
            )
        ):
            r.append("special move mechanics")
        if any(
            DAMAGE_CALLBACK.search(c) or "basePowerCallback" in c or "damageCallback" in c
            for c in move.callbacks
        ):
            r.append("move power/type callback")
        if self.weather:
            r.append(f"weather {self.weather}")
        if self.terrain:
            r.append(f"terrain {self.terrain}")
        defender_side = self.own_role if attacker_side == self.opp_role else self.opp_role
        screens = {"reflect", "lightscreen", "auroraveil"} & self.side_conditions.get(
            defender_side, set()
        )
        if screens:
            r.append("screens")
        if any(v.startswith(_DAMAGE_VOLATILES) for v in own.volatiles | opp.volatiles):
            r.append("damage-relevant volatile")
        if opp.types_changed or opp.transformed or opp.ability_changed:
            r.append("opponent type/ability changed")
        if not own.boosts_known or not opp.boosts_known:
            r.append("boosts not tracked")
        own_unsup = unsupported_damage_effect(
            to_id(own.item) if own.item else None,
            to_id(own.ability) if own.ability else None,
            cat,
        )
        if own_unsup:
            r.append("own " + ",".join(own_unsup))
        if not own.stats or own.max_hp is None:
            r.append("own stats unknown")
        if own.stale:
            r.append("own forme changed since the last request")
        if r:
            return {"unsupported": "; ".join(sorted(set(r)))}
        phys = move.category == "Physical"
        if attacker_side == self.opp_role:
            def_stat = "def" if phys else "spd"
            snap = {
                "direction": "opp_attacks",
                "own_def": int(own.stats[def_stat]),
                "own_def_boost": own.boosts.get(def_stat, 0),
                "own_hp_before": own.hp,
                "own_max_hp": own.max_hp,
                "own_types": list(own.types),
                "opp_atk_boost": opp.boosts.get("atk" if phys else "spa", 0),
                "opp_burned": opp.status == "brn",
            }
        else:
            atk_stat = "atk" if phys else "spa"
            snap = {
                "direction": "own_attacks",
                "own_atk": int(own.stats[atk_stat]),
                "own_atk_boost": own.boosts.get(atk_stat, 0),
                "own_burned": own.status == "brn",
                "own_types": list(own.types),
                "opp_def_boost": opp.boosts.get("def" if phys else "spd", 0),
                "opp_shown_before": list(opp.shown[:2]),
            }
        snap.update(
            {
                "move": move_id,
                "own_item": to_id(own.item) if own.item else None,
                "own_ability": to_id(own.ability) if own.ability else None,
                "opp_key": key,
                "opp_species": opp.species,
                "opp_item": None if opp.item_initial_held else (opp.item_current or ""),
                "opp_ability": (
                    cat.get_species(opp.species).ability_ids[0]
                    if opp.is_mega and opp.species
                    else None
                ),
            }
        )
        return snap

    def _hit_line(
        self, ev: BattleEvent, t: EventType, args: list[str], tags: dict[str, str]
    ) -> list[Evidence]:
        hit = self._hit
        if hit is None or hit.done or t is EventType.MOVE:
            return []
        if t is EventType.CRIT:
            hit.crit = True
            return []
        if t in (EventType.SUPER_EFFECTIVE, EventType.RESISTED):
            try:
                n = int(args[1]) if len(args) > 1 else 1
            except ValueError:
                n = 1
            hit.type_mod_seen = n if t is EventType.SUPER_EFFECTIVE else -n
            return []
        if t is EventType.DAMAGE and args and "from" not in tags:
            side = self._side(args[0])
            if side and side != hit.attacker_side:
                hit.done = True
                return self._damage_evidence(ev, hit, args)
        if t not in _BENIGN_IN_HIT:
            hit.invalid = hit.invalid or f"{t.value} before the damage line"
            if t in (EventType.TURN, EventType.SWITCH, EventType.DRAG, EventType.CANT):
                hit.done = True
        return []

    def _damage_evidence(self, ev: BattleEvent, hit: _Hit, args: list[str]) -> list[Evidence]:
        snap = hit.snapshot or {"unsupported": "no snapshot"}
        key = snap.get("opp_key") or self.opp_active

        def unsupported(reason: str) -> list[Evidence]:
            self._count_unsupported(f"damage: {reason.split(';')[0]}")
            return [
                self._ev(
                    EvidenceKind.DAMAGE, Precision.UNSUPPORTED, key, ev, {}, reason, "unsupported"
                )
            ]

        if hit.invalid:
            return unsupported(hit.invalid)
        if "unsupported" in snap:
            return unsupported(snap["unsupported"])
        data = dict(snap)
        data["crit"] = hit.crit
        data["type_mod_seen"] = hit.type_mod_seen
        cond = args[1] if len(args) > 1 else ""
        if data["direction"] == "opp_attacks":
            head = cond.split()[0] if cond else ""
            if head == "0" or cond.endswith("fnt"):
                data["own_hp_after"] = 0
            elif "/" in head:
                data["own_hp_after"] = int(head.split("/")[0])
            else:
                return unsupported("own HP not parsed")
            if data.get("own_hp_before") is None:
                return unsupported("own HP before unknown")
            quality = "exact"
        else:
            shown = parse_shown(cond)
            if shown is None:
                return unsupported("shown HP not parsed")
            data["opp_shown_after"] = list(shown)
            before = data["opp_shown_before"]
            quality = "exact" if before == [100, ""] else "approximate"
        return [self._ev(EvidenceKind.DAMAGE, Precision.PROBABILISTIC, key, ev, data, "", quality)]
