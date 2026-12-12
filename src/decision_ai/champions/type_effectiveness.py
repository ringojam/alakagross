"""Type effectiveness from the Champions mod's TypeChart.

Only the *type chart* is modelled here. Ability / item based immunities or
damage modifiers (Levitate, Water Absorb, Air Balloon, ...) are NOT part of the
TypeChart; see `decision_ai.champions.mechanics` for those, which are kept
separate on purpose.

Showdown's TypeChart stores, per *defending* type, `damageTaken[attackingType]`:
0 = neutral, 1 = super effective (x2), 2 = resisted (x0.5), 3 = immune (x0).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from decision_ai.ids import to_id

_CODE_TO_MULTIPLIER = {0: 1.0, 1: 2.0, 2: 0.5, 3: 0.0}


class UnknownTypeError(KeyError):
    pass


class TypeChart:
    def __init__(self, raw: Mapping[str, Any]) -> None:
        # Display names ("Fire") keyed by id ("fire").
        self._names = {to_id(t): to_id(t).capitalize() for t in raw}
        self._table: dict[str, dict[str, float]] = {}
        for def_type, entry in raw.items():
            if entry.get("isNonstandard"):
                continue
            row: dict[str, float] = {}
            for atk_type, code in entry["damageTaken"].items():
                atk_id = to_id(atk_type)
                if atk_id in self._names:  # skip status keys like "brn", "sandstorm", "prankster"
                    row[atk_id] = _CODE_TO_MULTIPLIER[int(code)]
            self._table[to_id(def_type)] = row

    @property
    def types(self) -> list[str]:
        return sorted(self._table)

    def _check(self, type_id: str) -> str:
        tid = to_id(type_id)
        if tid not in self._table:
            raise UnknownTypeError(f"Unknown type {type_id!r} in Champions TypeChart")
        return tid

    def single(self, attack_type: str, defender_type: str) -> float:
        atk = self._check(attack_type)
        return self._table[self._check(defender_type)].get(atk, 1.0)

    def multiplier(self, attack_type: str, defender_types: Iterable[str]) -> float:
        """Product of the per-type multipliers (dual types: x4, x0.25, x0, ...)."""
        result = 1.0
        seen: set[str] = set()
        for t in defender_types:
            tid = self._check(t)
            if tid in seen:  # a type listed twice counts once
                continue
            seen.add(tid)
            result *= self.single(attack_type, tid)
        return result

    def is_immune(self, attack_type: str, defender_types: Iterable[str]) -> bool:
        return self.multiplier(attack_type, defender_types) == 0.0
