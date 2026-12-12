"""Opponent team-selection posterior over the C(6, 3) = 20 combinations.

Prior: uniform over combinations (each Pokémon's marginal is 3/6 = 0.5).
Evidence: an opponent Pokémon that appears in battle is selected (likelihood 0 for
combinations without it). Illusion does not break this (the disguise copies a
selected party member), but while an Illusion user is possible it may be selected
without having been seen; that case is already covered by the posterior over the
remaining combinations.

Ambiguous reveals (species not matched to a preview slot) are not applied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

from decision_ai.inference.probability import entropy, normalize


@dataclass
class SelectionBelief:
    preview: list[str]
    picked: int = 3
    revealed: list[str] = field(default_factory=list)
    unmatched: int = 0  # reveals that could not be attributed

    def combos(self) -> list[tuple[str, ...]]:
        return list(combinations(self.preview, self.picked))

    def reveal(self, key: str | None) -> None:
        if key is None:
            self.unmatched += 1
        elif key not in self.revealed:
            self.revealed.append(key)

    def distribution(self) -> dict[tuple[str, ...], float]:
        combos = self.combos()
        weights = [1.0 if set(self.revealed) <= set(c) else 0.0 for c in combos]
        norm = normalize(weights)
        if not norm.ok:
            # more distinct reveals than picks: contradictory, report it explicitly
            return {}
        return {c: p for c, p in zip(combos, norm.probs, strict=True) if p > 0}

    def marginals(self) -> dict[str, float]:
        dist = self.distribution()
        out = {k: 0.0 for k in self.preview}
        for c, p in dist.items():
            for k in c:
                out[k] += p
        return out

    def summary(self) -> dict[str, Any]:
        dist = self.distribution()
        return {
            "candidates": len(dist),
            "revealed": list(self.revealed),
            "unrevealed_slots": max(0, self.picked - len(self.revealed)),
            "marginals": {k: round(v, 6) for k, v in self.marginals().items()},
            "entropy_bits": round(entropy(dist.values()), 6),
            "contradiction": not dist,
            "unmatched_reveals": self.unmatched,
        }
