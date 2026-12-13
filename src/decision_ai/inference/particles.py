"""Weighted hypothesis sets for one opponent Pokémon (importance sampling).

- Hypotheses are drawn from the prior conditioned on the current deterministic
  facts; identical draws are merged (weight = log count).
- Deterministic facts zero out contradicting hypotheses (never revived).
- Probabilistic evidence multiplies the weights and is kept, so that regenerated
  hypotheses can be weighted by the full evidence history.
- When the effective sample size falls below `regenerate_ess_fraction * N` (or
  every weight is 0), the set is regenerated from prior | facts and reweighted.
  If even then no hypothesis explains the probabilistic evidence, the evidence is
  re-applied with a floor and the fallback is recorded (never silently uniform).

Residual component (Phase 2B). The prior is the mixture
    (1 - eps) * main prior + eps * wide prior
where the wide prior (`PriorModel.sample_wide`) covers unusual stat-point spreads,
natures, items and moves. Each component has its own hypothesis set; both see the
same facts and evidence, so a residual hypothesis that contradicts a fact is removed
like any other. The posterior weight of the residual component is
    eps * Z_r / ((1 - eps) * Z_m + eps * Z_r)
with Z the component's marginal likelihood of the facts and evidence so far,
estimated from its own hypothesis set (sequential importance-sampling estimate,
re-estimated from fresh draws at each regeneration). Every query
(`weighted()`, hence items / moves / stats / stat points) uses the mixture, so the
mass outside the main prior reaches the stat distributions without widening any
interval by hand.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from decision_ai.inference.evidence import Evidence
from decision_ai.inference.hypotheses import PokemonSetHypothesis
from decision_ai.inference.priors import Facts, PriorModel
from decision_ai.inference.probability import (
    NEG_INF,
    Normalized,
    ess,
    logsumexp,
    normalize_log,
    weighted_sample,
)

LogLik = Callable[[Evidence, PokemonSetHypothesis], float]
Sampler = Callable[[str, random.Random, Facts], tuple[PokemonSetHypothesis, str]]
FLOOR_LL = math.log(1e-3)


@dataclass
class ParticleDiagnostics:
    initial_count: int = 0
    regenerations: int = 0
    resamples: int = 0
    added: int = 0
    duplicates_merged: int = 0
    wipeouts: list[str] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)
    contradictions: list[str] = field(default_factory=list)
    components: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict[str, Any]:
        return {
            "initial_count": self.initial_count,
            "regenerations": self.regenerations,
            "resamples": self.resamples,
            "added": self.added,
            "duplicates_merged": self.duplicates_merged,
            "wipeouts": list(self.wipeouts),
            "fallbacks": list(self.fallbacks),
            "contradictions": list(self.contradictions),
            "components": dict(self.components),
        }


class _Set:
    """One component's weighted hypotheses and log marginal-likelihood estimate."""

    def __init__(self, name: str, sampler: Sampler, n: int) -> None:
        self.name = name
        self.sampler = sampler
        self.n = n
        self.hyps: list[PokemonSetHypothesis] = []
        self.logw: list[float] = []
        self.log_z_facts = 0.0  # log P(facts | component), accumulated as facts arrive
        self.log_z_prob = 0.0  # log P(probabilistic evidence | facts, component)
        self._norm: Normalized | None = None

    @property
    def log_z(self) -> float:
        return self.log_z_facts + self.log_z_prob

    def posterior(self) -> Normalized:
        if self._norm is None:
            self._norm = normalize_log(self.logw)
        return self._norm

    def set(self, hyps: list[PokemonSetHypothesis], logw: list[float]) -> None:
        self.hyps, self.logw, self._norm = hyps, logw, None


class PokemonBelief:
    def __init__(
        self,
        key: str,
        prior: PriorModel,
        n: int,
        rng: random.Random,
        loglik: LogLik,
        regenerate_fraction: float = 0.1,
        multiplier: int = 4,
        *,
        residual_count: int = 0,
        residual_mass: float = 0.0,
    ) -> None:
        self.key = key
        self.prior = prior
        self.n = n
        self.rng = rng
        self.loglik = loglik
        self.regenerate_fraction = regenerate_fraction
        self.multiplier = max(1, multiplier)
        self.facts = Facts()
        self.prob_evidence: list[Evidence] = []
        self.floored = False  # fallback: probabilistic evidence applied with a floor
        self.diag = ParticleDiagnostics()
        self.residual_mass = residual_mass if residual_count > 0 else 0.0
        self.main = _Set("main", prior.sample, n)
        self.sets = [self.main]
        if self.residual_mass > 0:
            self.sets.append(_Set("residual", prior.sample_wide, residual_count))
        for s in self.sets:
            s.set(*self._draw(s, s.n))
        self.diag.initial_count = len(self.main.hyps)

    # ------------------------------------------------------------ compatibility
    @property
    def hyps(self) -> list[PokemonSetHypothesis]:
        return self.main.hyps

    @property
    def logw(self) -> list[float]:
        return self.main.logw

    # ------------------------------------------------------------ generation
    def _draw(self, s: _Set, n: int) -> tuple[list[PokemonSetHypothesis], list[float]]:
        counts: Counter = Counter()
        for _ in range(n):
            h, comp = s.sampler(self.key, self.rng, self.facts)
            counts[h] += 1
            self.diag.components[comp] += 1
        self.diag.duplicates_merged += n - len(counts)
        self.diag.added += n
        hyps = list(counts)
        return hyps, [math.log(counts[h]) for h in hyps]

    def _ll(self, e: Evidence, h: PokemonSetHypothesis) -> float:
        ll = self.loglik(e, h)
        if math.isnan(ll):
            raise ValueError(f"NaN likelihood for {e.kind}")
        if self.floored and ll == NEG_INF:
            return FLOOR_LL
        return ll

    def _history(self, h: PokemonSetHypothesis) -> float:
        total = 0.0
        for e in self.prob_evidence:
            total += self._ll(e, h)
            if total == NEG_INF:
                break
        return total

    def _facts_fraction(self, s: _Set, facts: Facts) -> float:
        """P(new facts | old facts, component): weighted share of consistent hypotheses.
        With none left, a fresh estimate from unconditioned draws (Laplace-smoothed)."""
        norm = s.posterior()
        if norm.ok:
            share = sum(p for h, p in zip(s.hyps, norm.probs, strict=True) if facts.consistent(h))
            if share > 0:
                return share
        m = s.n * self.multiplier
        hits = sum(facts.consistent(s.sampler(self.key, self.rng, Facts())[0]) for _ in range(m))
        return (hits + 1) / (m + 2)

    def regenerate(self, reason: str, s: _Set | None = None) -> None:
        """Draw `multiplier * N` hypotheses from prior | facts, weight them by the
        probabilistic evidence history and resample N (systematic). The component's
        evidence likelihood is re-estimated from these fresh draws."""
        s = s or self.main
        hyps, base = self._draw(s, s.n * self.multiplier)
        logw = [w + self._history(h) for h, w in zip(hyps, base, strict=True)]
        self.diag.regenerations += 1
        if max(logw, default=NEG_INF) == NEG_INF and self.prob_evidence and not self.floored:
            self.diag.wipeouts.append(f"{reason}: regenerated set does not explain the evidence")
            self.floored = True
            self.diag.fallbacks.append(
                f"{reason}: probabilistic evidence re-applied with floor 1e-3 after a wipeout"
            )
            logw = [w + self._history(h) for h, w in zip(hyps, base, strict=True)]
        total = sum(math.exp(w) for w in base)
        if self.prob_evidence:
            s.log_z_prob = logsumexp(logw) - math.log(total)
        norm = normalize_log(logw)
        if norm.ok and len(hyps) > s.n:
            counts = Counter(weighted_sample(self.rng, norm.probs, s.n))
            self.diag.resamples += 1
            hyps = [hyps[i] for i in counts]
            logw = [math.log(c) for c in counts.values()]
        s.set(hyps, logw)

    # ------------------------------------------------------------ updates
    def add_fact(self, facts: Facts, reason: str) -> None:
        for s in self.sets:
            s.log_z_facts += math.log(self._facts_fraction(s, facts))
        self.facts = facts
        for s in self.sets:
            s.set(
                s.hyps,
                [
                    w if (w != NEG_INF and facts.consistent(h)) else NEG_INF
                    for h, w in zip(s.hyps, s.logw, strict=True)
                ],
            )
        self._maybe_regenerate(reason)

    def apply(self, e: Evidence) -> None:
        self.prob_evidence.append(e)
        for s in self.sets:
            norm = s.posterior()
            lls = [
                self._ll(e, h) if w != NEG_INF else NEG_INF
                for h, w in zip(s.hyps, s.logw, strict=True)
            ]
            if norm.ok:
                inc = logsumexp(
                    [math.log(p) + ll for p, ll in zip(norm.probs, lls, strict=True) if p > 0]
                )
                if inc != NEG_INF:
                    s.log_z_prob += inc
            s.set(
                s.hyps,
                [w + ll if ll != NEG_INF else NEG_INF for w, ll in zip(s.logw, lls, strict=True)],
            )
        self._maybe_regenerate(f"{e.kind.value}@{e.protocol_index}")

    def _maybe_regenerate(self, reason: str) -> None:
        for s in self.sets:
            norm = s.posterior()
            if not norm.ok:
                if s is self.main:
                    self.diag.wipeouts.append(f"{reason}: {norm.status.value}")
                self.regenerate(reason, s)
            elif ess(norm.probs) < self.regenerate_fraction * s.n:
                self.regenerate(reason, s)

    # ------------------------------------------------------------ queries
    def posterior(self) -> Normalized:
        """Main component only (diagnostics, ESS)."""
        return self.main.posterior()

    def ess(self) -> float:
        norm = self.posterior()
        return ess(norm.probs) if norm.ok else 0.0

    def residual_weight(self) -> float:
        """Posterior weight of the residual (wide-prior) component."""
        if len(self.sets) < 2:
            return 0.0
        main, res = self.sets
        if not res.posterior().ok:
            return 0.0
        if not main.posterior().ok:
            return 1.0
        a = math.log1p(-self.residual_mass) + main.log_z
        b = math.log(self.residual_mass) + res.log_z
        top = max(a, b)
        return math.exp(b - top) / (math.exp(a - top) + math.exp(b - top))

    def weighted(self) -> list[tuple[PokemonSetHypothesis, float]]:
        """Mixture posterior over both components (identical hypotheses merged)."""
        r = self.residual_weight()
        out: dict[PokemonSetHypothesis, float] = {}
        for s, share in ((self.main, 1.0 - r), *((x, r) for x in self.sets[1:])):
            norm = s.posterior()
            if share <= 0 or not norm.ok:
                continue
            for h, p in zip(s.hyps, norm.probs, strict=True):
                if p > 0:
                    out[h] = out.get(h, 0.0) + share * p
        return list(out.items())
