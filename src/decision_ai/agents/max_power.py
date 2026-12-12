"""Highest expected power: score = power x accuracy, normalised to 0..1.

- power: Catalog base power via `classify_move` (multi-hit: expected hits,
  two-turn: halved). Attacks whose power cannot be determined (variable power,
  OHKO, damageCallback) use the explicit fallback `Assumptions.unevaluable_power`.
- accuracy: Catalog accuracy (0..1); moves that never miss count as 1.0.
- status moves and moves unknown to the Catalog score 0.
- normalisation: divided by the best score of the turn (best = 1.0).
- if every move scores 0: uniform among the legal moves.
- ties: seeded RNG. Never switches voluntarily; forced switch: uniform.
"""

from __future__ import annotations

from decision_ai.agents.base import DecisionContext
from decision_ai.agents.rule_based import RuleBasedPolicy
from decision_ai.agents.scoring import accuracy, move_power, pick_best
from decision_ai.battle.actions import Action
from decision_ai.battle.state_view import MoveOption, StateView


class MaxPowerPolicy(RuleBasedPolicy):
    name = "max_power"

    def raw_score(self, opt: MoveOption) -> tuple[float, bool]:
        if opt.move is None or opt.profile is None or not opt.move.is_attack:
            return 0.0, True
        power, evaluable = move_power(opt.profile, self.assumptions)
        return power * accuracy(opt.move), evaluable

    def scores(self, view: StateView) -> list[tuple[float, MoveOption, bool]]:
        raw = [(*self.raw_score(m), m) for m in view.moves]
        top = max((s for s, _, _ in raw), default=0.0)
        return [(s / top if top > 0 else 0.0, m, ev) for s, ev, m in raw]

    def choose_move(self, view: StateView, ctx: DecisionContext) -> Action:
        if not view.moves:
            return self.rng.choice(ctx.legal_actions)
        scored = self.scores(view)
        if all(s <= 0 for s, _, _ in scored):
            opt = self.rng.choice(view.moves)
            fallback = "no positive score: uniform among moves"
        else:
            opt = pick_best([(s, m) for s, m, _ in scored], self.rng)
            fallback = None
        self.explain_with(
            {
                "scores": {m.move_id: round(s, 4) for s, m, _ in scored},
                "unevaluable": [m.move_id for _, m, ev in scored if not ev],
                "fallback": fallback,
            }
        )
        return self.move_action(opt)
