"""Type-aware heuristic (not an exact damage calculation).

Move score: estimated *expected damage fraction* of the opponent's max HP
(`scoring.estimate_attack`): power, accuracy, STAB, type effectiveness (incl.
publicly known ability/item immunities), our request stats with our boosts, and
the opponent's stats approximated from public-forme base stats under fixed
`Assumptions`, with the opponent's public boosts. Capped at the opponent's
remaining HP fraction. Status moves score 0.

Switching: each Pokémon gets a matchup score against the opponent's active
Pokémon = offense (best expected damage fraction of its known moves) − threat
(largest expected damage fraction of the opponent's revealed attacking moves, or
of fixed-power STAB threats when none is revealed). A voluntary switch is made
when the best bench matchup beats the active one by more than `switch_margin`
and also beats our best move score; boosts are lost on switching (bench matchup
uses no boosts, the active matchup uses current boosts).

Forced switch: best matchup (uniform when the opponent is unknown).
Mega: rule "always" by default (STAB evaluated with the mega forme's types).
Ties: seeded RNG.
"""

from __future__ import annotations

from collections.abc import Sequence

from decision_ai.agents.base import DecisionContext
from decision_ai.agents.rule_based import RuleBasedPolicy
from decision_ai.agents.scoring import (
    DEFAULT_ASSUMPTIONS,
    Assumptions,
    matchup,
    option_estimate,
    pick_best,
    view_weather,
)
from decision_ai.battle.actions import Action
from decision_ai.battle.state_view import StateView
from decision_ai.champions.catalog import Catalog


class TypeAwarePolicy(RuleBasedPolicy):
    name = "type_aware"

    def __init__(
        self,
        catalog: Catalog,
        selection: Sequence[int] | None = None,
        mega: str = "always",
        assumptions: Assumptions = DEFAULT_ASSUMPTIONS,
        switch_margin: float = 0.3,
    ) -> None:
        super().__init__(catalog, selection, mega, assumptions)
        self.switch_margin = switch_margin

    def config(self) -> dict:
        return {**super().config(), "switch_margin": self.switch_margin}

    def move_scores(self, view: StateView) -> list[tuple[float, object]]:
        out = []
        for opt in view.moves:
            mega = self.use_mega and opt.mega_action is not None
            est = option_estimate(view, opt, self.assumptions, mega=mega)
            out.append((est.expected_fraction if est else 0.0, opt))
        return out

    def choose_move(self, view: StateView, ctx: DecisionContext) -> Action:
        scored = self.move_scores(view)
        best_move = max((s for s, _ in scored), default=0.0)
        info: dict = {"moves": {o.move_id: round(s, 4) for s, o in scored}}

        if view.switches and view.opp is not None and view.me is not None:
            wx = view_weather(view)
            cur = matchup(self.catalog, view.me, view.opp, self.assumptions, view.my_boosts, wx)
            bench = [
                (matchup(self.catalog, s.mon, view.opp, self.assumptions, weather=wx)["score"], s)
                for s in view.switches
            ]
            best_bench = max(s for s, _ in bench)
            info["matchup"] = {"active": round(cur["score"], 4)} | {
                s.mon.ident: round(v, 4) for v, s in bench
            }
            if best_bench - cur["score"] > self.switch_margin and best_bench > best_move:
                choice = pick_best(bench, self.rng)
                self.explain_with(info | {"decision": "switch"})
                return choice.action

        if not view.moves:
            self.explain_with(info | {"fallback": "no legal move"})
            return self.rng.choice(ctx.legal_actions)
        if best_move <= 0:
            self.explain_with(info | {"fallback": "no damaging move: uniform among moves"})
            return self.move_action(self.rng.choice(view.moves))
        self.explain_with(info | {"decision": "move"})
        return self.move_action(pick_best(scored, self.rng))

    def choose_forced_switch(self, view: StateView, ctx: DecisionContext) -> Action:
        if view.opp is None:
            return self.rng.choice([s.action for s in view.switches])
        wx = view_weather(view)
        scored = [
            (matchup(self.catalog, s.mon, view.opp, self.assumptions, weather=wx)["score"], s)
            for s in view.switches
        ]
        self.explain_with({"forced_switch": {s.mon.ident: round(v, 4) for v, s in scored}})
        return pick_best(scored, self.rng).action
