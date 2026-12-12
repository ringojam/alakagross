"""AI-facing, read-only view of the Champions data exported from Showdown.

All values come from the pinned Showdown commit's `champions` mod export
(`ShowdownExport`); nothing is re-typed by hand. Everything is loaded once at
construction; lookups never touch the filesystem.

Unknown ids raise `UnknownEntryError` (a KeyError) instead of silently falling
back to S/V data. Entries that exist in the data but are not usable in Champions
(`isNonstandard`) are returned with `legal=False` so callers can decide.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any

from decision_ai.champions.data import ShowdownExport
from decision_ai.champions.type_effectiveness import TypeChart
from decision_ai.ids import to_id

STAT_IDS = ("hp", "atk", "def", "spa", "spd", "spe")


class UnknownEntryError(KeyError):
    """Requested id does not exist in the Champions data."""


def _freeze(obj: Any) -> Any:
    if isinstance(obj, dict):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_freeze(v) for v in obj)
    return obj


def champions_max_pp(base_pp: int) -> int:
    """Max PP in Champions (data/mods/champions/scripts.ts `calculatePP`)."""
    return (base_pp // 5 + 1) * 4


@dataclass(frozen=True)
class SpeciesInfo:
    id: str
    name: str
    base_species: str
    forme: str
    types: tuple[str, ...]
    base_stats: Mapping[str, int]
    abilities: Mapping[str, str]  # slot ("0", "1", "H", "S") -> ability name
    required_item: str | None
    battle_only: str | tuple[str, ...] | None
    other_formes: tuple[str, ...]
    legal: bool

    @property
    def is_mega(self) -> bool:
        return self.forme.startswith("Mega")

    @property
    def ability_ids(self) -> tuple[str, ...]:
        return tuple(to_id(a) for a in self.abilities.values())


@dataclass(frozen=True)
class MoveInfo:
    id: str
    name: str
    type: str
    category: str  # "Physical" | "Special" | "Status"
    base_power: int
    accuracy: float | None  # 0..1; None = never misses (Showdown `accuracy: true`)
    pp: int
    max_pp: int  # Champions formula
    priority: int
    target: str
    flags: frozenset[str]
    secondary: Mapping[str, Any] | None
    secondaries: tuple[Mapping[str, Any], ...]
    legal: bool
    callbacks: tuple[str, ...]  # function-valued keys in Showdown (behaviour not in static data)
    raw: Mapping[str, Any] = field(repr=False)

    @property
    def always_hits(self) -> bool:
        return self.accuracy is None

    @property
    def is_attack(self) -> bool:
        return self.category in ("Physical", "Special")


@dataclass(frozen=True)
class ItemInfo:
    id: str
    name: str
    mega_stone: Mapping[str, str]  # base species name -> mega forme name
    is_berry: bool
    legal: bool
    callbacks: tuple[str, ...]
    raw: Mapping[str, Any] = field(repr=False)


@dataclass(frozen=True)
class AbilityInfo:
    id: str
    name: str
    rating: float | None
    flags: frozenset[str]
    legal: bool
    callbacks: tuple[str, ...]
    raw: Mapping[str, Any] = field(repr=False)


@dataclass(frozen=True)
class FormatInfo:
    format_id: str
    name: str
    showdown_commit: str
    mod: str
    game_type: str
    level: int
    picked_team_size: int
    team_size: int
    stat_point_total: int
    stat_point_per_stat: int
    rules: tuple[str, ...]


class Catalog:
    def __init__(self, export_root: Path) -> None:
        self.export = ShowdownExport(Path(export_root))
        ch = "champions"
        dex = self.export.table(ch, "pokedex")
        fdata = self.export.table(ch, "formatsdata")
        moves = self.export.table(ch, "moves")
        items = self.export.table(ch, "items")
        abilities = self.export.table(ch, "abilities")
        learnsets = self.export.table(ch, "learnsets")
        callbacks_path = self.export.root / ch / "callbacks.json"
        callbacks = self.export.table(ch, "callbacks") if callbacks_path.exists() else {}
        self.type_chart = TypeChart(self.export.table(ch, "typechart"))

        self._species = {sid: self._species_info(sid, e, fdata) for sid, e in dex.items()}
        self._moves = {
            mid: self._move_info(mid, e, callbacks.get("moves", {})) for mid, e in moves.items()
        }
        self._items = {
            iid: ItemInfo(
                id=iid,
                name=e["name"],
                mega_stone=_freeze(e.get("megaStone") or {}),
                is_berry=bool(e.get("isBerry")),
                legal=not e.get("isNonstandard"),
                callbacks=tuple(callbacks.get("items", {}).get(iid, ())),
                raw=_freeze(e),
            )
            for iid, e in items.items()
        }
        self._abilities = {
            aid: AbilityInfo(
                id=aid,
                name=e["name"],
                rating=e.get("rating"),
                flags=frozenset(e.get("flags", {})),
                legal=not e.get("isNonstandard"),
                callbacks=tuple(callbacks.get("abilities", {}).get(aid, ())),
                raw=_freeze(e),
            )
            for aid, e in abilities.items()
        }
        self._learnsets = {
            sid: frozenset(e.get("learnset", {}))
            for sid, e in learnsets.items()
            if e.get("learnset")
        }

    # ------------------------------------------------------------- builders
    @staticmethod
    def _species_info(sid: str, e: dict[str, Any], fdata: dict[str, Any]) -> SpeciesInfo:
        return SpeciesInfo(
            id=sid,
            name=e["name"],
            base_species=e.get("baseSpecies", e["name"]),
            forme=e.get("forme", ""),
            types=tuple(e.get("types", ())),
            base_stats=_freeze(e.get("baseStats", {})),
            abilities=_freeze(e.get("abilities", {})),
            required_item=e.get("requiredItem"),
            battle_only=_freeze(e.get("battleOnly")),
            other_formes=tuple(e.get("otherFormes", ())),
            legal=not e.get("isNonstandard") and not fdata.get(sid, {}).get("isNonstandard"),
        )

    @staticmethod
    def _move_info(mid: str, e: dict[str, Any], callbacks: dict[str, list[str]]) -> MoveInfo:
        acc = e.get("accuracy", True)
        return MoveInfo(
            id=mid,
            name=e["name"],
            type=e["type"],
            category=e["category"],
            base_power=int(e.get("basePower", 0)),
            accuracy=None if acc is True else float(acc) / 100.0,
            pp=int(e["pp"]),
            max_pp=int(e["pp"]) if e.get("noPPBoosts") else champions_max_pp(int(e["pp"])),
            priority=int(e.get("priority", 0)),
            target=e.get("target", "normal"),
            flags=frozenset(e.get("flags", {})),
            secondary=_freeze(e.get("secondary")),
            secondaries=tuple(_freeze(s) for s in e.get("secondaries") or ()),
            legal=not e.get("isNonstandard"),
            callbacks=tuple(callbacks.get(mid, ())),
            raw=_freeze(e),
        )

    # -------------------------------------------------------------- lookups
    @staticmethod
    def _get(table: Mapping[str, Any], key: object, kind: str) -> Any:
        kid = to_id(key)
        try:
            return table[kid]
        except KeyError:
            raise UnknownEntryError(
                f"Unknown {kind} {key!r} (id {kid!r}) in Champions data"
            ) from None

    def get_species(self, species: object) -> SpeciesInfo:
        return self._get(self._species, species, "species")

    def get_move(self, move: object) -> MoveInfo:
        return self._get(self._moves, move, "move")

    def get_item(self, item: object) -> ItemInfo:
        return self._get(self._items, item, "item")

    def get_ability(self, ability: object) -> AbilityInfo:
        return self._get(self._abilities, ability, "ability")

    def has_species(self, species: object) -> bool:
        return to_id(species) in self._species

    def has_move(self, move: object) -> bool:
        return to_id(move) in self._moves

    def species_from_details(self, details: str) -> SpeciesInfo:
        """Species of a protocol `details` string ('Dragonite-Mega, L50, F')."""
        return self.get_species(details.split(",")[0])

    def get_mega_forms(self, species: object) -> list[SpeciesInfo]:
        """Mega formes of a species (from `otherFormes`), legal or not."""
        base = self.get_species(species)
        root = self.get_species(base.base_species)
        return [
            self._species[to_id(f)]
            for f in root.other_formes
            if to_id(f) in self._species and self._species[to_id(f)].is_mega
        ]

    def mega_forme_for(self, species: object, item: object) -> SpeciesInfo | None:
        """Forme `species` turns into when mega evolving with `item`, else None."""
        sp = self.get_species(species)
        if not item:
            return None
        it = self.get_item(item)
        target = it.mega_stone.get(sp.name) or it.mega_stone.get(sp.base_species)
        return self.get_species(target) if target else None

    def learnset(self, species: object) -> frozenset[str]:
        """Moves the species (or its base forme) can learn in Champions."""
        sp = self.get_species(species)
        own = self._learnsets.get(sp.id)
        if own:
            return own
        return self._learnsets.get(to_id(sp.base_species), frozenset())

    def get_type_effectiveness(self, attack_type: str, defender_types: Iterable[str]) -> float:
        return self.type_chart.multiplier(attack_type, defender_types)

    @cached_property
    def format(self) -> FormatInfo:
        meta = self.export.meta
        fmt = meta["format"]
        return FormatInfo(
            format_id=fmt["id"],
            name=fmt["name"],
            showdown_commit=meta["showdown_commit"],
            mod=fmt["mod"],
            game_type=fmt["gameType"],
            level=int(fmt["adjustLevel"]),
            picked_team_size=int(fmt["pickedTeamSize"]),
            team_size=int(fmt["maxTeamSize"]),
            stat_point_total=int(fmt["evLimit"]),
            # Per-stat cap is enforced in sim/team-validator.ts (not in the ruleTable export).
            stat_point_per_stat=32,
            rules=tuple(fmt["rules"]),
        )

    # Sizes, for diagnostics.
    def counts(self) -> dict[str, int]:
        return {
            "species": len(self._species),
            "moves": len(self._moves),
            "items": len(self._items),
            "abilities": len(self._abilities),
            "learnsets": len(self._learnsets),
        }


_CATALOGS: dict[Path, Catalog] = {}


def get_catalog(export_root: Path) -> Catalog:
    """Process-wide cached Catalog (loaded once)."""
    key = Path(export_root).resolve()
    if key not in _CATALOGS:
        _CATALOGS[key] = Catalog(key)
    return _CATALOGS[key]
