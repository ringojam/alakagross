"""Uniform random policy over server-legal actions, with fixed team selection."""

from __future__ import annotations

from collections.abc import Sequence

from decision_ai.agents.base import DecisionContext, FixedSelectionMixin, Policy
from decision_ai.battle.actions import Action


class RandomPolicy(FixedSelectionMixin, Policy):
    """Chooses uniformly among the legal actions of each request.

    Normal turns: every usable move, every usable move with mega evolution (when
    the request allows it) and every legal voluntary switch.
    Forced switches: every non-fainted bench Pokémon.
    """

    name = "random"

    def __init__(self, selection: Sequence[int] | None = None) -> None:
        super().__init__()
        self.selection = tuple(selection) if selection is not None else None

    def choose(self, ctx: DecisionContext) -> Action:
        if not ctx.legal_actions:
            raise RuntimeError(f"No legal actions for {ctx.kind} in {ctx.battle_id}")
        return self.rng.choice(ctx.legal_actions)
