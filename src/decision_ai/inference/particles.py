"""Weighted hypothesis set for one opponent Pokémon (importance sampling).

- Hypotheses are drawn from the prior conditioned on the current deterministic
  facts; identical draws are merged (weight = log count).
- Deterministic facts zero out contradicting hypotheses (never revived).
- Probabilistic evidence multiplies the weights and is kept, so that regenerated
  hypotheses can be weighted by the full evidence history.
- When the effective sample size falls below `regenerate_ess_fraction * N` (or
  every weight is 0), the set is regenerated from prior | facts and reweighted.
  If even then no hypothesis explains the probabilistic evidence, the evidence is
  re-applied with a floor and the fallback is recorded (never silently uniform).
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
    normalize_log,
    weighted_sample,
)

LogLik = Callable[[Evidence, PokemonSetHypothesis], float]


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
        self.hyps, self.logw = self._draw(n)
        self.diag.initial_count = len(self.hyps)
        self._norm: Normalized | None = None

    # ------------------------------------------------------------ generation
    def _draw(self, n: int) -> tuple[list[PokemonSetHypothesis], list[float]]:
        counts: Counter = Counter()
        for _ in range(n):
            h, comp = self.prior.sample(self.key, self.rng, self.facts)
            counts[h] += 1
            self.diag.components[comp] += 1
        self.diag.duplicates_merged += n - len(counts)
        self.diag.added += n
        hyps = list(counts)
        return hyps, [math.log(counts[h]) for h in hyps]

    def _history(self, h: PokemonSetHypothesis) -> float:
        total = 0.0
        for e in self.prob_evidence:
            ll = self.loglik(e, h)
            if self.floored and ll == NEG_INF:
                ll = math.log(1e-3)
            total += ll
            if total == NEG_INF:
                break
        return total

    def regenerate(self, reason: str) -> None:
        """Draw `multiplier * N` hypotheses from prior | facts, weight them by the
        probabilistic evidence history and resample N (systematic)."""
        hyps, base = self._draw(self.n * self.multiplier)
        logw = [w + self._history(h) for h, w in zip(hyps, base, strict=True)]
        self.diag.regenerations += 1
        if max(logw, default=NEG_INF) == NEG_INF and self.prob_evidence and not self.floored:
            self.diag.wipeouts.append(f"{reason}: regenerated set does not explain the evidence")
            self.floored = True
            self.diag.fallbacks.append(
                f"{reason}: probabilistic evidence re-applied with floor 1e-3 after a wipeout"
            )
            logw = [w + self._history(h) for h, w in zip(hyps, base, strict=True)]
        norm = normalize_log(logw)
        if norm.ok and len(hyps) > self.n:
            counts = Counter(weighted_sample(self.rng, norm.probs, self.n))
            self.diag.resamples += 1
            hyps = [hyps[i] for i in counts]
            logw = [math.log(c) for c in counts.values()]
        self.hyps, self.logw = hyps, logw
        self._norm = None

    # ------------------------------------------------------------ updates
    def add_fact(self, facts: Facts, reason: str) -> None:
        self.facts = facts
        self.logw = [
            w if (w != NEG_INF and facts.consistent(h)) else NEG_INF
            for h, w in zip(self.hyps, self.logw, strict=True)
        ]
        self._norm = None
        self._maybe_regenerate(reason)

    def apply(self, e: Evidence) -> None:
        self.prob_evidence.append(e)
        new = []
        for h, w in zip(self.hyps, self.logw, strict=True):
            if w == NEG_INF:
                new.append(w)
                continue
            ll = self.loglik(e, h)
            if math.isnan(ll):
                raise ValueError(f"NaN likelihood for {e.kind}")
            if self.floored and ll == NEG_INF:
                ll = math.log(1e-3)
            new.append(w + ll if ll != NEG_INF else NEG_INF)
        self.logw = new
        self._norm = None
        self._maybe_regenerate(f"{e.kind.value}@{e.protocol_index}")

    def _maybe_regenerate(self, reason: str) -> None:
        norm = self.posterior()
        if not norm.ok:
            self.diag.wipeouts.append(f"{reason}: {norm.status.value}")
            self.regenerate(reason)
            return
        if ess(norm.probs) < self.regenerate_fraction * self.n:
            self.regenerate(reason)

    # ------------------------------------------------------------ queries
    def posterior(self) -> Normalized:
        if self._norm is None:
            self._norm = normalize_log(self.logw)
        return self._norm

    def ess(self) -> float:
        norm = self.posterior()
        return ess(norm.probs) if norm.ok else 0.0

    def weighted(self) -> list[tuple[PokemonSetHypothesis, float]]:
        norm = self.posterior()
        if not norm.ok:
            return []
        return [(h, p) for h, p in zip(self.hyps, norm.probs, strict=True) if p > 0]
