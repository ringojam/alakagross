"""BeliefState: posterior over the opponent's hidden state at one decision point.

Queries keep the hypotheses' joint structure (no independence assumption): every
marginal is computed from the weighted joint set hypotheses. Categorical
marginals keep an explicit `other` mass for legal values that no hypothesis
represents (`inference.other_mass`), unless the value is a known fact; it is
reported and used (never silently dropped) when scoring the truth.

Cross-Pokémon constraints: only Item Clause is modelled, and only as a fact
(a revealed item is excluded for the teammates). Joint item assignments of
unrevealed teammates are not modelled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from decision_ai.inference.hypotheses import STATS, compute_stats, natures
from decision_ai.inference.probability import (
    credible_interval,
    entropy,
    expectation,
    variance,
)

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog
    from decision_ai.inference.particles import PokemonBelief
    from decision_ai.inference.priors import PriorModel
    from decision_ai.inference.selection.estimator import SelectionBelief


@dataclass
class Categorical:
    probs: dict[str, float]  # represented values (already scaled by 1 - other)
    other: float  # mass for the legal values not represented
    other_values: int  # how many legal values share `other`

    def p(self, value: str) -> float:
        if value in self.probs:
            return self.probs[value]
        return self.other / self.other_values if self.other_values else 0.0

    def top(self, k: int) -> list[tuple[str, float]]:
        return sorted(self.probs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]

    def entropy(self) -> float:
        h = entropy(self.probs.values())
        if self.other > 0 and self.other_values:
            each = self.other / self.other_values
            h += entropy([each] * self.other_values)
        return h

    def to_dict(self, k: int) -> dict[str, Any]:
        return {
            "top": [[v, round(p, 6)] for v, p in self.top(k)],
            "other": round(self.other, 6),
            "other_values": self.other_values,
            "represented": len(self.probs),
            "entropy_bits": round(self.entropy(), 4),
        }


def _categorical(
    values: dict[str, float], legal: list[str], known: str | None, other_mass: float
) -> Categorical:
    if known is not None:
        return Categorical({known: 1.0}, 0.0, 0)
    missing = [v for v in legal if v not in values]
    om = other_mass if missing else 0.0
    return Categorical({k: v * (1 - om) for k, v in values.items()}, om, len(missing))


@dataclass
class StatSummary:
    mean: float
    sd: float
    ci90: tuple[float, float]
    ci95: tuple[float, float]
    values: list[int] = field(repr=False, default_factory=list)
    probs: list[float] = field(repr=False, default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": round(self.mean, 3),
            "sd": round(self.sd, 3),
            "ci90": list(self.ci90),
            "ci95": list(self.ci95),
        }


class MonView:
    """Query view on one PokemonBelief."""

    def __init__(
        self, belief: PokemonBelief, catalog: Catalog, prior: PriorModel, other_mass: float
    ) -> None:
        self.b = belief
        self.catalog = catalog
        self.prior = prior
        self.other_mass = other_mass
        self.weighted = belief.weighted()

    @property
    def ok(self) -> bool:
        return bool(self.weighted)

    def _marg(self, attr: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for h, p in self.weighted:
            v = getattr(h, attr)
            out[v] = out.get(v, 0.0) + p
        return out

    def item(self) -> Categorical:
        pool = self.prior._pool(self.b.key)
        legal = [i for i in [*pool.items, ""] if i not in self.b.facts.excluded_items]
        return _categorical(self._marg("item_id"), legal, self.b.facts.item, self.other_mass)

    def ability(self) -> Categorical:
        pool = self.prior._pool(self.b.key)
        return _categorical(
            self._marg("ability_id"), pool.abilities, self.b.facts.ability, self.other_mass
        )

    def nature(self) -> Categorical:
        return _categorical(
            self._marg("nature_id"), list(natures(self.catalog)), None, self.other_mass
        )

    def moves(self) -> dict[str, float]:
        """P(move in the set) for every legal move (other mass spread uniformly)."""
        known = self.b.facts.moves
        pool = [m.id for m in self.prior._pool(self.b.key).moves]
        unknown = [m for m in pool if m not in known]
        slots = max(0, 4 - len(known))
        base = slots / len(unknown) if unknown else 0.0
        rep: dict[str, float] = {}
        for h, p in self.weighted:
            for m in h.move_ids or ():
                rep[m] = rep.get(m, 0.0) + p
        om = self.other_mass
        out = {}
        for m in pool:
            if m in known:
                out[m] = 1.0
            else:
                out[m] = (1 - om) * rep.get(m, 0.0) + om * base
        return out

    def stats(self, forme: str | None = None) -> dict[str, StatSummary]:
        sp = self.catalog.get_species(forme or self.b.key)
        nat = natures(self.catalog)
        vals: dict[str, list[int]] = {s: [] for s in STATS}
        probs: list[float] = []
        for h, p in self.weighted:
            if h.stat_points is None or h.nature_id is None:
                continue
            st = compute_stats(sp.base_stats, h.stat_points, nat[h.nature_id])
            for i, s in enumerate(STATS):
                vals[s].append(st[i])
            probs.append(p)
        return {s: _summary(vals[s], probs) for s in STATS if probs}

    def stat_points(self) -> dict[str, StatSummary]:
        vals: dict[str, list[int]] = {s: [] for s in STATS}
        probs: list[float] = []
        for h, p in self.weighted:
            if h.stat_points is None:
                continue
            for i, s in enumerate(STATS):
                vals[s].append(h.stat_points[i])
            probs.append(p)
        return {s: _summary(vals[s], probs) for s in STATS if probs}

    def entropy(self) -> float:
        return entropy(p for _, p in self.weighted)

    def top_hypotheses(self, k: int) -> list[dict[str, Any]]:
        top = sorted(self.weighted, key=lambda hp: -hp[1])[:k]
        return [{"p": round(p, 6), **h.to_dict()} for h, p in top]


def _summary(values: list[int], probs: list[float]) -> StatSummary:
    total = sum(probs)
    ps = [p / total for p in probs]
    mu = expectation(values, ps)
    return StatSummary(
        mu,
        variance(values, ps) ** 0.5,
        credible_interval(values, ps, 0.90),
        credible_interval(values, ps, 0.95),
        values,
        ps,
    )


@dataclass
class BeliefState:
    version: int
    turn: int
    protocol_index: int
    selection: SelectionBelief
    mons: dict[str, PokemonBelief]
    catalog: Catalog
    prior: PriorModel
    other_mass: float
    current_forme: dict[str, str] = field(default_factory=dict)  # key -> public forme id

    def view(self, key: str) -> MonView:
        return MonView(self.mons[key], self.catalog, self.prior, self.other_mass)

    def to_dict(self, top_values: int = 5, top_hypotheses: int = 3) -> dict[str, Any]:
        mons = {}
        for key, b in self.mons.items():
            v = self.view(key)
            if not v.ok:
                mons[key] = {"ok": False, "diagnostics": b.diag.to_dict()}
                continue
            stats = v.stats(self.current_forme.get(key))
            moves = sorted(v.moves().items(), key=lambda kv: (-kv[1], kv[0]))[:top_values]
            mons[key] = {
                "ok": True,
                "count": len(b.hyps),
                "ess": round(b.ess(), 3),
                "residual_weight": round(b.residual_weight(), 4),
                "entropy_bits": round(v.entropy(), 4),
                "facts": b.facts.to_dict(),
                "item": v.item().to_dict(top_values),
                "ability": v.ability().to_dict(top_values),
                "moves_top": [[m, round(p, 6)] for m, p in moves],
                "stats": {s: st.to_dict() for s, st in stats.items()},
                "top_hypotheses": v.top_hypotheses(top_hypotheses) if top_hypotheses else [],
                "regenerations": b.diag.regenerations,
                "fallbacks": len(b.diag.fallbacks),
                "wipeouts": len(b.diag.wipeouts),
            }
        return {
            "version": self.version,
            "turn": self.turn,
            "protocol_index": self.protocol_index,
            "selection": self.selection.summary(),
            "pokemon": mons,
        }
