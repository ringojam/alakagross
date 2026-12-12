"""Common plumbing for the Phase 1 rule-based policies.

Every rule-based policy:
- keeps fixed team selection (FixedSelectionMixin; no selection optimisation),
- builds a StateView from the observation (no network, no files),
- returns an element of `ctx.legal_actions` (checked here),
- breaks ties with its own seeded RNG (`scoring.pick_best`), so a decision is
  reproducible from (observation, legal actions, seed),
- applies an explicit mega rule:
    "always": evolve at the first opportunity (the move is chosen as the mega
              forme: its types count for STAB; stats stay the request's values),
    "never":  never evolve.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from decision_ai.agents.base import DecisionContext, FixedSelectionMixin, Policy
from decision_ai.agents.scoring import DEFAULT_ASSUMPTIONS, Assumptions
from decision_ai.battle.actions import Action, RequestKind
from decision_ai.battle.state_view import MoveOption, StateView, build_view
from decision_ai.champions.catalog import Catalog

MEGA_RULES = ("always", "never")


class RuleBasedPolicy(FixedSelectionMixin, Policy):
    name = "rule_based"

    def __init__(
        self,
        catalog: Catalog,
        selection: Sequence[int] | None = None,
        mega: str = "always",
        assumptions: Assumptions = DEFAULT_ASSUMPTIONS,
    ) -> None:
        super().__init__()
        if mega not in MEGA_RULES:
            raise ValueError(f"mega rule must be one of {MEGA_RULES}, got {mega!r}")
        self.catalog = catalog
        self.selection = tuple(selection) if selection is not None else None
        self.mega = mega
        self.assumptions = assumptions

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "mega": self.mega, "assumptions": self.assumptions.to_dict()}

    @property
    def use_mega(self) -> bool:
        return self.mega == "always"

    def move_action(self, opt: MoveOption) -> Action:
        if self.use_mega and opt.mega_action is not None:
            return opt.mega_action
        return opt.action

    def choose(self, ctx: DecisionContext) -> Action:
        if not ctx.legal_actions:
            raise RuntimeError(f"No legal actions for {ctx.kind} in {ctx.battle_id}")
        self.last_info = None
        view = build_view(ctx.observation, ctx.legal_actions, ctx.kind, self.catalog)
        if ctx.kind is RequestKind.MOVE:
            action = self.choose_move(view, ctx)
        elif ctx.kind is RequestKind.FORCE_SWITCH and view.switches:
            action = self.choose_forced_switch(view, ctx)
        else:  # revival target etc.: no rule, uniform
            action = self.rng.choice(ctx.legal_actions)
        if action not in ctx.legal_actions:  # programming error: never send it
            raise RuntimeError(f"{self.name} produced non-legal action {action}")
        return action

    def choose_move(self, view: StateView, ctx: DecisionContext) -> Action:
        raise NotImplementedError

    def choose_forced_switch(self, view: StateView, ctx: DecisionContext) -> Action:
        return self.rng.choice([s.action for s in view.switches])

    def explain_with(self, info: dict[str, Any]) -> None:
        if self.explain:
            self.last_info = info
