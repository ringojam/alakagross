"""Decision-making interface. Policies never talk to the server directly.

A policy receives a `DecisionContext` (player-observable observation + the
legal actions derived from the server request) and returns one of those
actions. The battle layer (decision_ai.battle.player) owns all networking.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from decision_ai.battle.actions import Action, RequestKind


@dataclass(frozen=True)
class DecisionContext:
    battle_id: str
    turn: int
    kind: RequestKind
    observation: dict[str, Any]
    legal_actions: tuple[Action, ...]
    # Phase 2B: read-only belief over the opponent's hidden state, computed from this
    # decision's protocol prefix (None for policies that do not use beliefs, or when
    # inference failed). Never part of the observation.
    belief: Any = None  # decision_ai.inference.snapshot.BeliefSnapshot | None
    belief_ms: float | None = None  # time spent updating the belief for this decision


@dataclass(frozen=True)
class TeamPreviewContext:
    battle_id: str
    party_size: int
    pick: int  # how many Pokémon to bring
    observation: dict[str, Any]


class Policy(ABC):
    name: str = "policy"
    # Phase 2B: policies that read DecisionContext.belief set this; the battle layer
    # then runs inference *before* each decision with `inference_config()`.
    uses_belief: bool = False

    def inference_config(self) -> Any:
        """InferenceConfig for the belief this policy reads (only if uses_belief)."""
        return None

    def __init__(self) -> None:
        self.rng = random.Random()
        # Optional explanation of the last decision (score breakdown, assumptions),
        # recorded by the battle layer as DecisionRecord.policy_info when `explain`.
        self.explain = False
        self.last_info: dict[str, Any] | None = None

    def config(self) -> dict[str, Any]:
        """Settings that define this policy's behaviour (hashed into run metadata)."""
        return {"name": self.name}

    def reseed(self, seed: int | str | None) -> None:
        """Seed this policy's Python RNG (does not affect Showdown's battle RNG)."""
        self.rng = random.Random(seed)

    @abstractmethod
    def select_team(self, ctx: TeamPreviewContext) -> list[int]:
        """Return 1-based party slots to bring, lead first (exactly ctx.pick of them)."""

    @abstractmethod
    def choose(self, ctx: DecisionContext) -> Action:
        """Return one of ctx.legal_actions."""


class FixedSelectionMixin:
    """Team preview: always bring the same slots (default: first `pick` slots)."""

    selection: tuple[int, ...] | None = None

    def select_team(self, ctx: TeamPreviewContext) -> list[int]:
        if self.selection is None:
            return list(range(1, ctx.pick + 1))
        return list(self.selection)
