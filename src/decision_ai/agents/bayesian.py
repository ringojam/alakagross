"""Phase 2B belief-based policies (one-turn expected-value decisions).

- `belief_prior`  (BeliefPriorPolicy): expected Tactical score under a belief built
  from the prior and deterministic facts only (no speed / damage / item-use updates).
- `bayesian`      (BayesianPolicy): expected Tactical score under the latest posterior,
      score(a) = sum_theta P(theta | h) tactical_score(a, theta),
  estimated with `evaluation_samples` hypotheses of the opponent's active Pokémon
  drawn by systematic weighted sampling. Every own action is scored on the *same*
  draws (common random numbers); each draw is evaluated as a full set (stats, moves,
  item, ability), never as an average set.
- `bayesian_predictive` (BayesianPredictivePolicy): also predicts the opponent's
  action, P(theta, b | h) = P(theta | h) P(b | theta, h), and scores
      score(a) = sum_theta sum_b P(theta, b | h) utility(a, b, theta)
  with a one-turn exchange model (who moves first, damage dealt / taken, KO chances,
  the opponent switching into our attack, our switch-in taking their hit). The
  non-damage parts (setup, recovery, status, field, switch value, mega) come from
  the Tactical evaluation under theta.

Scores are heuristic utilities in fractions of a Pokémon's HP, not win
probabilities. The belief is the read-only `DecisionContext.belief` snapshot; the
policy never changes the engine and never sees the opponent's real set. When the
belief is missing, the opponent is unknown, or the time budget runs out before any
hypothesis was evaluated, the policy falls back to plain Tactical (recorded).
The time budget is a soft limit: it is checked between hypotheses, so one
evaluation can overrun it.
"""

from __future__ import annotations

import math
import random
import time
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from decision_ai.agents.base import DecisionContext
from decision_ai.agents.belief_support import (
    ActionModelConfig,
    OppAction,
    OpponentModel,
    belief_key,
    ko_probability,
    marginalize,
    opponent_set,
    speed_field,
    with_set,
)
from decision_ai.agents.registry import config_hash
from decision_ai.agents.scoring import (
    Combatant,
    estimate_attack,
    opp_combatant,
    option_estimate,
    own_combatant,
    pick_best,
    view_weather,
)
from decision_ai.agents.tactical import Breakdown, TacticalConfig, TacticalPolicy
from decision_ai.battle.actions import Action
from decision_ai.battle.state_view import MoveOption, StateView, SwitchOption
from decision_ai.champions.catalog import Catalog
from decision_ai.config import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "policies" / "bayesian.toml"
NON_DAMAGE_PARTS = ("setup", "recovery", "status", "field", "switch", "mega")


@dataclass(frozen=True)
class BayesianConfig:
    raw: dict[str, Any]
    path: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> BayesianConfig:
        p = Path(path) if path is not None else DEFAULT_CONFIG
        with open(p, "rb") as f:
            return cls(tomllib.load(f), str(p))

    @property
    def decision(self) -> dict[str, Any]:
        return self.raw.get("decision", {})

    @property
    def evaluation_samples(self) -> int:
        return int(self.decision.get("evaluation_samples", 32))

    @property
    def prediction_samples(self) -> int:
        return int(self.decision.get("prediction_samples", 32))

    @property
    def budget_ms(self) -> float:
        return float(self.decision.get("decision_budget_ms", 2000))

    @property
    def risk_aversion(self) -> float:
        return float(self.decision.get("risk_aversion", 0.0))

    @property
    def utility(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.raw.get("utility", {}).items()}

    def hash(self) -> str:
        return config_hash(self.raw)


class BayesianPolicy(TacticalPolicy):
    name = "bayesian"
    uses_belief = True
    # evidence switched off for this policy's belief (none: full posterior)
    disabled_evidence: tuple[str, ...] = ()

    def __init__(
        self,
        catalog: Catalog,
        selection: Sequence[int] | None = None,
        config: TacticalConfig | None = None,
        bayes: BayesianConfig | None = None,
        inference_config_path: Path | None = None,
    ) -> None:
        super().__init__(catalog, selection, config)
        self.bayes = bayes or BayesianConfig.load()
        self._inference_path = inference_config_path or self.bayes.raw.get("inference", {}).get(
            "config"
        )
        self._inference_cfg: Any = None
        self.model = OpponentModel(
            catalog, ActionModelConfig.from_raw(self.bayes.raw.get("action_model", {}))
        )
        self._ctx: DecisionContext | None = None

    # ---------------------------------------------------------------- config
    def inference_config(self) -> Any:
        if self._inference_cfg is None:
            from decision_ai.inference.config import load_inference_config

            path = self._inference_path
            if path is not None and not Path(path).is_absolute():
                path = REPO_ROOT / path
            overrides = (
                {"evidence": dict.fromkeys(self.disabled_evidence, False)}
                if self.disabled_evidence
                else None
            )
            self._inference_cfg = load_inference_config(path, overrides)
        return self._inference_cfg

    def config(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tactical_config": self.cfg.raw,
            "bayesian_config_path": self.bayes.path,
            "bayesian_config": self.bayes.raw,
            "inference_config_hash": self.inference_config().hash,
            "disabled_evidence": list(self.disabled_evidence),
        }

    # ---------------------------------------------------------------- entry points
    def choose(self, ctx: DecisionContext) -> Action:
        self._ctx = ctx
        try:
            return super().choose(ctx)
        finally:
            self._ctx = None

    def choose_move(self, view: StateView, ctx: DecisionContext) -> Action:
        return self._decide_belief(view, ctx, forced=False)

    def choose_forced_switch(self, view: StateView, ctx: DecisionContext) -> Action:
        return self._decide_belief(view, ctx, forced=True)

    # ---------------------------------------------------------------- core
    def _samples(self, view: StateView, ctx: DecisionContext, k: int) -> tuple[list, dict]:
        """(hypotheses of the opponent's active, info) or ([], info with a fallback)."""
        snap = ctx.belief
        info: dict[str, Any] = {}
        if snap is None:
            info["fallback"] = "no belief (inference disabled or failed)"
            return [], info
        info.update(
            belief_version=snap.version,
            protocol_index=snap.protocol_index,
            inference_config_hash=snap.config_hash,
        )
        if view.opp is None or view.opp.species is None:
            info["fallback"] = "opponent active unknown"
            return [], info
        key = belief_key(view.opp, frozenset(snap.mons))
        mon = snap.mons.get(key or "")
        if mon is None or not mon.hypotheses:
            info["fallback"] = f"no hypotheses for {key}"
            return [], info
        rng = random.Random(self.rng.random())
        info.update(
            key=key, hypotheses=len(mon.hypotheses), residual_weight=round(mon.residual_weight, 4)
        )
        return mon.sample(rng, k), info

    def _over_budget(self, ctx: DecisionContext, t0: float) -> bool:
        spent = (ctx.belief_ms or 0.0) + (time.perf_counter() - t0) * 1000
        return spent >= self.bayes.budget_ms

    def _decide_belief(self, view: StateView, ctx: DecisionContext, forced: bool) -> Action:
        t0 = time.perf_counter()
        samples, info = self._samples(view, ctx, self.bayes.evaluation_samples)
        per_action: dict[str, list[float]] = {}
        ko: dict[str, list[float]] = {}
        faint: dict[str, list[float]] = {}
        actions: dict[str, Breakdown] = {}
        base = self.assumptions
        sfield = speed_field(view)
        used = skipped = 0
        try:
            for h in samples:
                if self._over_budget(ctx, t0):
                    info["budget"] = f"stopped after {used} of {len(samples)} hypotheses"
                    break
                oset = opponent_set(self.catalog, h, view.opp.species, sfield, view.opp.status)
                if oset is None:
                    skipped += 1
                    continue
                self.assumptions = with_set(base, oset)
                for b, p_ko, p_faint in self._score_hypothesis(view, forced, h, info):
                    cmd = b.action.command()
                    actions.setdefault(cmd, b)
                    per_action.setdefault(cmd, []).append(b.total)
                    ko.setdefault(cmd, []).append(p_ko)
                    faint.setdefault(cmd, []).append(p_faint)
                used += 1
        finally:
            self.assumptions = base
        info.update(samples=used, skipped_partial=skipped)
        info["evaluate_ms"] = round((time.perf_counter() - t0) * 1000, 3)
        info["belief_ms"] = round(ctx.belief_ms, 3) if ctx.belief_ms is not None else None
        if used == 0:
            info.setdefault("fallback", "no hypothesis evaluated within the budget")
            return self._fallback(view, ctx, forced, info)
        lam = self.bayes.risk_aversion
        rows = []
        for cmd, vals in per_action.items():
            mean = sum(vals) / len(vals)
            var = sum((v - mean) ** 2 for v in vals) / len(vals)
            rows.append(
                {
                    "action": cmd,
                    "label": actions[cmd].action.label,
                    "expected": round(mean, 4),
                    "std": round(math.sqrt(var), 4),
                    "p_ko": round(sum(ko[cmd]) / len(ko[cmd]), 3),
                    "p_survive": round(1 - sum(faint[cmd]) / len(faint[cmd]), 3),
                    "_score": mean - lam * math.sqrt(var),
                }
            )
        best = pick_best([(r["_score"], r) for r in rows], self.rng)
        info["total_ms"] = round((ctx.belief_ms or 0.0) + (time.perf_counter() - t0) * 1000, 3)
        for r in rows:
            r.pop("_score")
        self.explain_with(
            {
                "policy": self.name,
                "config_hash": self.bayes.hash(),
                "chosen": best["action"],
                **info,
                "candidates": sorted(rows, key=lambda r: -r["expected"]),
            }
        )
        return actions[best["action"]].action

    def _score_hypothesis(
        self, view: StateView, forced: bool, h: Any, info: dict[str, Any]
    ) -> list[tuple[Breakdown, float, float]]:
        """(Tactical breakdown, KO indicator, faint indicator) per own action, with the
        opponent's active = hypothesis h (the assumptions carry its set)."""
        return [
            (b, float(b.parts["knockout"] > 0), float(b.parts["survival"] < 0))
            for b in self.evaluate(view, forced)
        ]

    def _fallback(
        self, view: StateView, ctx: DecisionContext, forced: bool, info: dict[str, Any]
    ) -> Action:
        evals = self.evaluate(view, forced)
        if not evals:
            return self.rng.choice(ctx.legal_actions)
        choice = pick_best([(e.total, e) for e in evals], self.rng)
        self.explain_with(
            {
                "policy": self.name,
                "chosen": choice.action.command(),
                **info,
                "fallback_policy": "tactical",
                "candidates": [e.to_dict() for e in evals],
            }
        )
        return choice.action


class BeliefPriorPolicy(BayesianPolicy):
    """Comparison policy: prior + deterministic facts (reveals, selection, Item
    Clause); probabilistic evidence (speed, damage, trapping, item use) is off."""

    name = "belief_prior"
    disabled_evidence = ("speed", "damage", "switch_rejected", "item_use", "ambiguous_soft")


class BayesianPredictivePolicy(BayesianPolicy):
    name = "bayesian_predictive"

    def _samples(self, view: StateView, ctx: DecisionContext, k: int) -> tuple[list, dict]:
        return super()._samples(view, ctx, min(k, self.bayes.prediction_samples))

    def _decide_belief(self, view: StateView, ctx: DecisionContext, forced: bool) -> Action:
        self._predictions: list[dict[OppAction, float]] = []
        self._predict_ms = 0.0
        action = super()._decide_belief(view, ctx, forced)
        if self.explain and self.last_info is not None and self._predictions:
            dist = marginalize(self._predictions)
            top = sorted(dist.items(), key=lambda kv: -kv[1])[:10]
            self.last_info["opponent_actions"] = {k: round(v, 4) for k, v in top}
            self.last_info["predict_ms"] = round(self._predict_ms, 3)
        return action

    def _score_hypothesis(
        self, view: StateView, forced: bool, h: Any, info: dict[str, Any]
    ) -> list[tuple[Breakdown, float, float]]:
        if forced or view.me is None or view.opp is None:
            # replacement: no simultaneous exchange this turn
            return super()._score_hypothesis(view, forced, h, info)
        evals = self.evaluate(view, forced)
        t0 = time.perf_counter()
        a = self.assumptions
        snap = self._ctx.belief if self._ctx is not None else None
        keys = frozenset(snap.mons) if snap is not None else frozenset()
        me = own_combatant(view.me, view.my_boosts)
        opp = opp_combatant(view.opp, a)
        targets = self._switch_targets(view, snap, keys)
        my_threat = {"active": self._best_vs(view, opp)}
        for key, comb in targets.items():
            my_threat[key] = self._best_vs(view, comb)
        used_mega = (
            bool((self._ctx.observation.get("opponent") or {}).get("used_mega"))
            if self._ctx
            else True
        )
        cands = self.model.candidates(
            view, h, mega_available=not used_mega, forced=False, keys=keys
        )
        probs = self.model.probabilities(view, cands, opp, a, my_threat)
        self._predictions.append(probs)
        self._predict_ms += (time.perf_counter() - t0) * 1000
        opts = self._options(view)
        out = []
        for e in evals:
            u, pko, pfaint = self._expected_exchange(view, e, opts, probs, me, opp, targets)
            b = Breakdown(e.action, dict(e.parts), list(e.notes))
            for part in ("knockout", "survival", "risk_penalty"):
                b.parts[part] = 0.0
            b.parts["attack"] = u  # exchange utility replaces the damage parts
            out.append((b, pko, pfaint))
        return out

    # -------------------------------------------------- exchange model
    def _options(self, view: StateView) -> dict[str, MoveOption | SwitchOption]:
        out: dict[str, MoveOption | SwitchOption] = {}
        for opt in view.moves:
            out[self.move_action(opt).command()] = opt
        for sw in view.switches:
            out[sw.action.command()] = sw
        return out

    def _best_vs(self, view: StateView, target: Combatant) -> float:
        if view.me is None:
            return 0.0
        me = own_combatant(view.me, view.my_boosts)
        wx = view_weather(view)
        best = 0.0
        for opt in view.moves:
            if opt.move is None or not opt.move.is_attack:
                continue
            est = estimate_attack(
                self.catalog, opt.move, me, target, self.assumptions, opt.profile, wx
            )
            best = max(best, est.expected_fraction)
        return best

    def _switch_targets(
        self, view: StateView, snap: Any, keys: frozenset[str]
    ) -> dict[str, Combatant]:
        """One hypothesis per possible opponent switch-in (revealed bench, and one
        unrevealed slot drawn from the selection marginals)."""
        out: dict[str, Combatant] = {}
        if snap is None:
            return out
        rng = random.Random(self.rng.random())
        sfield = speed_field(view)
        for m in view.opp_seen:
            if m.fainted or m.active or m.species is None:
                continue
            key = belief_key(m, keys)
            mon = snap.mons.get(key or "")
            hs = mon.sample(rng, 1) if mon else []
            s = opponent_set(self.catalog, hs[0], m.species, sfield) if hs else None
            if s is not None and key:
                out[key] = Combatant(m.types or (), dict(s.stats), {}, s.max_hp, m.hp_fraction,
                                     m.status, m.ability or s.ability, s.item)  # fmt: skip
        if view.opp_unrevealed:
            hidden = {k: p for k, p in snap.selection_marginals.items() if k not in snap.revealed}
            total = sum(hidden.values())
            if total > 0:
                r, acc, pick = rng.random() * total, 0.0, None
                for k, p in sorted(hidden.items()):
                    acc += p
                    if r <= acc:
                        pick = k
                        break
                mon = snap.mons.get(pick or "")
                if mon is not None and mon.hypotheses:
                    sp = self.catalog.get_species(pick)
                    s = opponent_set(self.catalog, mon.sample(rng, 1)[0], sp, sfield)
                    if s is not None:
                        out["unrevealed"] = Combatant(tuple(sp.types), dict(s.stats), {}, s.max_hp,
                                                      1.0, None, s.ability, s.item)  # fmt: skip
        return out

    def _expected_exchange(
        self,
        view: StateView,
        e: Breakdown,
        opts: dict[str, MoveOption | SwitchOption],
        probs: dict[OppAction, float],
        me: Combatant,
        opp: Combatant,
        targets: dict[str, Combatant],
    ) -> tuple[float, float, float]:
        """sum_b P(b | theta) utility(a, b, theta) and (P(we KO), P(we faint))."""
        w, u_cfg = self.cfg.w, self.bayes.utility
        w_att, w_ko, w_faint = w["attack"], w["knockout"], w["survival"]
        w_taken = u_cfg.get("taken", 1.0)
        opt = opts.get(e.action.command())
        tr = bool(view.field.get("trick_room"))
        wx = view_weather(view)
        total = pko_total = pfaint_total = 0.0
        for b, p in probs.items():
            if p <= 0:
                continue
            u = pko = pfaint = 0.0
            if isinstance(opt, SwitchOption):
                if b.kind == "move" and b.move_id:
                    incoming = own_combatant(opt.mon)
                    dt, kx = self._hit(b.move_id, opp, incoming, wx)
                    u = -w_taken * dt - w_faint * kx
                    pfaint = kx
            elif isinstance(opt, MoveOption) and opt.move is not None:
                mega = e.action.mega
                protect = bool(opt.move.raw.get("stallingMove"))
                target = opp
                if b.kind == "switch":
                    target = targets.get(b.target or "", opp)
                dealt = kopp = 0.0
                if opt.move.is_attack:
                    est = option_estimate(view, opt, self.assumptions, mega=mega)
                    if target is not opp:
                        est = estimate_attack(
                            self.catalog,
                            opt.move,
                            own_combatant(
                                view.me, view.my_boosts, view.mega_forme if mega else None
                            ),
                            target,
                            self.assumptions,
                            opt.profile,
                            wx,
                        )
                    if est is not None:
                        dealt = min(est.damage_fraction, target.hp_fraction) * est.accuracy
                        kopp = est.accuracy * ko_probability(
                            est.damage_fraction, target.hp_fraction
                        )
                dt = kme = 0.0
                if b.kind == "move" and b.move_id and not protect:
                    dt, kme = self._hit(b.move_id, opp, me, wx)
                    q = self._p_first(opt.move.priority, b.move_id, me, opp, tr)
                    # first: their hit only lands if we did not KO; second: ours only
                    # if they did not KO us (q mixes the two orders; 0.5 on a speed tie)
                    dt, kme, dealt, kopp = (
                        dt * (q * (1 - kopp) + (1 - q)),
                        kme * (q * (1 - kopp) + (1 - q)),
                        dealt * (q + (1 - q) * (1 - kme)),
                        kopp * (q + (1 - q) * (1 - kme)),
                    )
                if protect:
                    dealt = kopp = 0.0
                u = w_att * dealt + w_ko * kopp - w_taken * dt - w_faint * kme
                pko, pfaint = kopp, kme
            total += p * u
            pko_total += p * pko
            pfaint_total += p * pfaint
        return total, pko_total, pfaint_total

    def _hit(
        self, move_id: str, attacker: Combatant, defender: Combatant, weather: str | None = None
    ) -> tuple[float, float]:
        """(expected damage fraction incl. accuracy, P(KO)) of an opponent move."""
        try:
            mv = self.catalog.get_move(move_id)
        except KeyError:
            return 0.0, 0.0
        if not mv.is_attack:
            return 0.0, 0.0
        est = estimate_attack(
            self.catalog, mv, attacker, defender, self.assumptions, weather=weather
        )
        dealt = min(est.damage_fraction, defender.hp_fraction) * est.accuracy
        return dealt, est.accuracy * ko_probability(est.damage_fraction, defender.hp_fraction)

    def _p_first(
        self, my_priority: int, opp_move: str, me: Combatant, opp: Combatant, tr: bool
    ) -> float:
        """P(we move first): priority, then speed (Trick Room reverses); tie 0.5."""
        try:
            op = self.catalog.get_move(opp_move).priority
        except KeyError:
            op = 0
        if my_priority != op:
            return float(my_priority > op)
        mine, theirs = me.speed(), opp.speed()
        if mine == theirs:
            return 0.5
        return float(mine < theirs if tr else mine > theirs)
