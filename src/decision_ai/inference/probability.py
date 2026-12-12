"""Generic log-space probability utilities (no Pokémon knowledge).

Conventions:
- Log weights are floats; `-inf` means probability 0. NaN is never a valid weight.
- Functions never fall back to a uniform distribution on their own. Degenerate
  inputs (empty, all `-inf`, NaN) are reported through `Normalized.status` and the
  caller decides how to recover (and records why).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TypeVar

K = TypeVar("K", bound=Hashable)
T = TypeVar("T")

NEG_INF = float("-inf")


class NormStatus(StrEnum):
    OK = "ok"
    EMPTY = "empty"  # no candidates
    ALL_ZERO = "all_zero"  # every weight is 0 (log -inf): contradictory evidence
    INVALID = "invalid"  # NaN or +inf among the weights


@dataclass(frozen=True)
class Normalized:
    probs: tuple[float, ...]  # all zeros unless status is OK
    log_z: float  # log of the normaliser (-inf when ALL_ZERO / EMPTY, nan when INVALID)
    status: NormStatus
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.status is NormStatus.OK


def logsumexp(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        return NEG_INF
    if any(math.isnan(v) for v in vals):
        return math.nan
    m = max(vals)
    if m == NEG_INF:
        return NEG_INF
    if m == math.inf:
        return math.inf
    return m + math.log(math.fsum(math.exp(v - m) for v in vals))


def safe_log(p: float) -> float:
    """log(p) with log(0) = -inf; negative or NaN input is an error."""
    if math.isnan(p) or p < 0:
        raise ValueError(f"invalid probability {p!r}")
    return math.log(p) if p > 0 else NEG_INF


def normalize_log(log_weights: Sequence[float]) -> Normalized:
    n = len(log_weights)
    if n == 0:
        return Normalized((), NEG_INF, NormStatus.EMPTY, "no candidates")
    bad = [w for w in log_weights if math.isnan(w) or w == math.inf]
    if bad:
        return Normalized(
            (0.0,) * n, math.nan, NormStatus.INVALID, f"{len(bad)} NaN/+inf log weights"
        )
    log_z = logsumexp(log_weights)
    if log_z == NEG_INF:
        return Normalized((0.0,) * n, NEG_INF, NormStatus.ALL_ZERO, "all weights are zero")
    probs = tuple(math.exp(w - log_z) if w != NEG_INF else 0.0 for w in log_weights)
    return Normalized(probs, log_z, NormStatus.OK)


def normalize(weights: Sequence[float]) -> Normalized:
    """Normalise linear-space non-negative weights."""
    for w in weights:
        if math.isnan(w) or w < 0 or w == math.inf:
            return Normalized(
                (0.0,) * len(weights), math.nan, NormStatus.INVALID, f"invalid weight {w!r}"
            )
    return normalize_log([safe_log(w) for w in weights])


def bayes_update(log_prior: Sequence[float], log_likelihood: Sequence[float]) -> list[float]:
    """Unnormalised log posterior; -inf + anything stays -inf (no NaN from -inf - -inf)."""
    if len(log_prior) != len(log_likelihood):
        raise ValueError("prior / likelihood length mismatch")
    out = []
    for p, ll in zip(log_prior, log_likelihood, strict=True):
        if math.isnan(ll) or ll == math.inf:
            raise ValueError(f"invalid log likelihood {ll!r}")
        out.append(NEG_INF if p == NEG_INF or ll == NEG_INF else p + ll)
    return out


def entropy(probs: Iterable[float], base: float = 2.0) -> float:
    """Shannon entropy (bits by default); 0·log 0 = 0."""
    h = 0.0
    for p in probs:
        if p > 0:
            h -= p * math.log(p)
    return h / math.log(base)


def ess(probs: Sequence[float]) -> float:
    """Effective sample size 1 / sum(w^2) of normalised weights (0 for an empty set)."""
    s = math.fsum(p * p for p in probs)
    return 1.0 / s if s > 0 else 0.0


def expectation(values: Sequence[float], probs: Sequence[float]) -> float:
    return math.fsum(v * p for v, p in zip(values, probs, strict=True))


def variance(values: Sequence[float], probs: Sequence[float]) -> float:
    mu = expectation(values, probs)
    return max(0.0, math.fsum(p * (v - mu) ** 2 for v, p in zip(values, probs, strict=True)))


def marginal(items: Sequence[T], probs: Sequence[float], key: Callable[[T], K]) -> dict[K, float]:
    out: dict[K, float] = {}
    for it, p in zip(items, probs, strict=True):
        if p > 0:
            k = key(it)
            out[k] = out.get(k, 0.0) + p
    return out


def conditional(
    items: Sequence[T], probs: Sequence[float], given: Callable[[T], bool]
) -> Normalized:
    """P(item | given(item)) as a renormalised vector over `items`."""
    return normalize([p if given(it) else 0.0 for it, p in zip(items, probs, strict=True)])


def weighted_quantile(values: Sequence[float], probs: Sequence[float], q: float) -> float:
    """Smallest value v with P(X <= v) >= q (discrete, no interpolation)."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must be in [0, 1]")
    pairs = sorted((v, p) for v, p in zip(values, probs, strict=True) if p > 0)
    if not pairs:
        raise ValueError("empty distribution")
    total = math.fsum(p for _, p in pairs)
    acc = 0.0
    for v, p in pairs:
        acc += p / total
        if acc >= q - 1e-12:
            return v
    return pairs[-1][0]


def credible_interval(
    values: Sequence[float], probs: Sequence[float], mass: float
) -> tuple[float, float]:
    """Central interval [lo, hi] with P(X < lo) <= tail and P(X > hi) <= tail,
    tail = (1 - mass) / 2, so it holds at least `mass` probability."""
    tail = (1.0 - mass) / 2.0
    pairs = sorted((v, p) for v, p in zip(values, probs, strict=True) if p > 0)
    if not pairs:
        raise ValueError("empty distribution")
    total = math.fsum(p for _, p in pairs)
    acc = 0.0
    lo = pairs[0][0]
    for v, p in pairs:
        if acc / total > tail + 1e-12:
            break
        lo = v
        acc += p
    # lo: largest value with P(X < lo) <= tail
    return lo, weighted_quantile(values, probs, 1.0 - tail)


def weighted_sample(rng: random.Random, probs: Sequence[float], k: int) -> list[int]:
    """k indices drawn with replacement (systematic resampling: low variance)."""
    norm = normalize(probs)
    if not norm.ok:
        raise ValueError(f"cannot sample: {norm.status} ({norm.reason})")
    if k <= 0:
        return []
    u0 = rng.random() / k
    out: list[int] = []
    acc = 0.0
    i = 0
    n = len(norm.probs)
    for j in range(k):
        u = u0 + j / k
        while i < n - 1 and acc + norm.probs[i] < u:
            acc += norm.probs[i]
            i += 1
        out.append(i)
    return out
