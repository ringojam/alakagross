"""Opponent set hypotheses (initial set) and their derived stats.

A `PokemonSetHypothesis` describes the *initial* set chosen in the teambuilder. The
current in-battle state (item consumed / swapped, ability changed, mega forme...)
is public and is tracked separately (`inference.evidence.MonState`); it is never
written back into a hypothesis.

Partial hypotheses are allowed: any field may be None (= unspecified).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog, SpeciesInfo

STATS: tuple[str, ...] = ("hp", "atk", "def", "spa", "spd", "spe")
LEVEL = 50
IV = 31  # Champions: fixed, stat formula already includes it
SP_MAX_PER_STAT = 32
SP_MAX_TOTAL = 66
MAX_MOVES = 4

StatPoints = tuple[int, int, int, int, int, int]


@dataclass(frozen=True)
class Nature:
    id: str
    plus: str | None
    minus: str | None

    def factor(self, stat: str) -> int:
        """Nature multiplier in percent (110 / 100 / 90)."""
        if self.plus == self.minus:
            return 100
        if stat == self.plus:
            return 110
        if stat == self.minus:
            return 90
        return 100


@cache
def _natures_from(path: str) -> Mapping[str, Nature]:
    import json

    raw = json.loads(Path(path).read_text())
    return {nid: Nature(nid, e.get("plus"), e.get("minus")) for nid, e in sorted(raw.items())}


def natures(catalog: Catalog) -> Mapping[str, Nature]:
    return _natures_from(str(catalog.export.root / "champions" / "natures.json"))


def stat_value(stat: str, base: int, sp: int, nature: Nature | None) -> int:
    """Champions level-50 stat (data/mods/champions/scripts.ts `statModify`).

    HP = base + SP + 75; other = trunc(trunc((base + SP + 20) * pct, 16) / 100).
    Integer arithmetic (no float nature multiplier).
    """
    if stat == "hp":
        return base + sp + 75
    raw = base + sp + 20
    pct = nature.factor(stat) if nature is not None else 100
    return ((raw * pct) & 0xFFFF) // 100 if pct != 100 else raw


def compute_stats(base_stats: Mapping[str, int], sp: StatPoints, nature: Nature) -> StatPoints:
    return tuple(  # type: ignore[return-value]
        stat_value(s, int(base_stats[s]), sp[i], nature) for i, s in enumerate(STATS)
    )


@dataclass(frozen=True)
class PokemonSetHypothesis:
    species_id: str
    ability_id: str | None = None
    item_id: str | None = None  # "" = no item
    nature_id: str | None = None
    stat_points: StatPoints | None = None
    move_ids: tuple[str, ...] | None = None  # sorted; full set (<= 4) when not None

    @property
    def is_complete(self) -> bool:
        return None not in (
            self.ability_id,
            self.item_id,
            self.nature_id,
            self.stat_points,
            self.move_ids,
        )

    def key(self) -> tuple:
        return (
            self.species_id,
            self.ability_id,
            self.item_id,
            self.nature_id,
            self.stat_points,
            self.move_ids,
        )

    def to_dict(self) -> dict:
        return {
            "species": self.species_id,
            "ability": self.ability_id,
            "item": self.item_id,
            "nature": self.nature_id,
            "sp": dict(zip(STATS, self.stat_points, strict=True)) if self.stat_points else None,
            "moves": list(self.move_ids) if self.move_ids is not None else None,
        }


def make_hypothesis(
    species_id: str,
    ability_id: str | None,
    item_id: str | None,
    nature_id: str | None,
    stat_points: Iterable[int] | None,
    move_ids: Iterable[str] | None,
) -> PokemonSetHypothesis:
    return PokemonSetHypothesis(
        species_id,
        ability_id,
        item_id,
        nature_id,
        tuple(stat_points) if stat_points is not None else None,  # type: ignore[arg-type]
        tuple(sorted(set(move_ids))) if move_ids is not None else None,
    )


def check_constraints(h: PokemonSetHypothesis, catalog: Catalog) -> list[str]:
    """Format constraints that can be checked locally (full legality: Showdown validator)."""
    problems: list[str] = []
    try:
        sp = catalog.get_species(h.species_id)
    except KeyError:
        return [f"unknown species {h.species_id}"]
    if not sp.legal:
        problems.append(f"species {sp.id} not legal")
    if h.stat_points is not None:
        if len(h.stat_points) != 6:
            problems.append("stat points must have 6 entries")
        if any(v < 0 or v > SP_MAX_PER_STAT for v in h.stat_points):
            problems.append(f"stat points out of 0..{SP_MAX_PER_STAT}: {h.stat_points}")
        if sum(h.stat_points) > SP_MAX_TOTAL:
            problems.append(f"stat point total {sum(h.stat_points)} > {SP_MAX_TOTAL}")
    if h.nature_id is not None and h.nature_id not in natures(catalog):
        problems.append(f"unknown nature {h.nature_id}")
    if h.ability_id is not None and h.ability_id not in sp.ability_ids:
        problems.append(f"ability {h.ability_id} not available to {sp.id}")
    if h.item_id:
        try:
            item = catalog.get_item(h.item_id)
            if not item.legal:
                problems.append(f"item {h.item_id} not legal")
        except KeyError:
            problems.append(f"unknown item {h.item_id}")
    if h.move_ids is not None:
        if len(h.move_ids) > MAX_MOVES:
            problems.append(f"{len(h.move_ids)} moves > {MAX_MOVES}")
        learn = catalog.learnset(sp.id)
        for m in h.move_ids:
            if not catalog.has_move(m) or not catalog.get_move(m).legal:
                problems.append(f"move {m} not legal")
            elif m not in learn:
                problems.append(f"{sp.id} cannot learn {m}")
    return problems


def species_stats(
    species: SpeciesInfo, h: PokemonSetHypothesis, catalog: Catalog
) -> StatPoints | None:
    """Stats of `species` (a forme, e.g. the mega forme) under the set of `h`."""
    if h.stat_points is None or h.nature_id is None:
        return None
    return compute_stats(species.base_stats, h.stat_points, natures(catalog)[h.nature_id])
