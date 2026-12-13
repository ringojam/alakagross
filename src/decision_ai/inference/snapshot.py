"""Read-only belief snapshot handed to policies (Phase 2B).

`BeliefState` holds live references to the engine's mutable hypothesis sets. A
policy must neither change them nor keep using them after the next update, so the
battle layer gives it a `BeliefSnapshot` instead: immutable copies of each opponent
Pokémon's mixture posterior (hypotheses are frozen dataclasses), its deterministic
facts and the selection marginals, stamped with the belief version and the protocol
index it was computed at. The snapshot never contains the opponent's real set.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

from decision_ai.inference.hypotheses import PokemonSetHypothesis
from decision_ai.inference.priors import Facts
from decision_ai.inference.probability import weighted_sample

if TYPE_CHECKING:
    from decision_ai.inference.belief_state import BeliefState


@dataclass(frozen=True)
class MonSnapshot:
    key: str
    hypotheses: tuple[PokemonSetHypothesis, ...]
    probs: tuple[float, ...]  # normalized mixture posterior (main + residual)
    facts: Facts
    residual_weight: float
    forme: str | None  # public current forme (mega), if different from the key

    def sample(self, rng: random.Random, k: int) -> list[PokemonSetHypothesis]:
        """k hypotheses by systematic weighted sampling (equal weights afterwards)."""
        if not self.hypotheses or k <= 0:
            return []
        return [self.hypotheses[i] for i in weighted_sample(rng, list(self.probs), k)]


@dataclass(frozen=True)
class BeliefSnapshot:
    battle_id: str
    version: int
    turn: int
    protocol_index: int
    config_hash: str
    mons: Mapping[str, MonSnapshot]
    selection_marginals: Mapping[str, float]
    revealed: tuple[str, ...]  # opponent keys seen in battle

    @classmethod
    def from_belief(cls, battle_id: str, b: BeliefState, config_hash: str) -> BeliefSnapshot:
        mons = {}
        for key, pb in b.mons.items():
            weighted = pb.weighted()
            total = sum(p for _, p in weighted) or 1.0
            mons[key] = MonSnapshot(
                key=key,
                hypotheses=tuple(h for h, _ in weighted),
                probs=tuple(p / total for _, p in weighted),
                facts=pb.facts,
                residual_weight=pb.residual_weight(),
                forme=b.current_forme.get(key),
            )
        sel = b.selection
        return cls(
            battle_id=battle_id,
            version=b.version,
            turn=b.turn,
            protocol_index=b.protocol_index,
            config_hash=config_hash,
            mons=MappingProxyType(mons),
            selection_marginals=MappingProxyType(dict(sel.marginals()) if sel.preview else {}),
            revealed=tuple(sorted(sel.revealed)) if sel.preview else (),
        )

    def key_for(self, species_id: str | None, base_species_id: str | None = None) -> str | None:
        """Belief key of an opponent species (current forme or its base species)."""
        for s in (species_id, base_species_id):
            if s and s in self.mons:
                return s
        for key, m in self.mons.items():
            if species_id and m.forme == species_id:
                return key
        return None
