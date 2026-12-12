"""Random among attacking moves.

Normal turn: uniform among legal damaging moves (Physical/Special in the
Catalog). Fallback when there is none (status-only set, locked move unknown to
the catalog...): uniform among the legal moves; with no legal move at all,
uniform among the legal actions. Never switches voluntarily.
Forced switch: uniform. Mega: rule "always" by default.
"""

from __future__ import annotations

from decision_ai.agents.base import DecisionContext
from decision_ai.agents.rule_based import RuleBasedPolicy
from decision_ai.battle.actions import Action
from decision_ai.battle.state_view import StateView


class AttackRandomPolicy(RuleBasedPolicy):
    name = "attack_random"

    def choose_move(self, view: StateView, ctx: DecisionContext) -> Action:
        attacks = [m for m in view.moves if m.move is not None and m.move.is_attack]
        pool = attacks or view.moves
        if not pool:
            self.explain_with({"fallback": "no legal move"})
            return self.rng.choice(ctx.legal_actions)
        opt = self.rng.choice(pool)
        self.explain_with({"pool": [m.move_id for m in pool], "fallback": not attacks})
        return self.move_action(opt)
