"""Accuracy metrics for opponent inference (pure functions + an accumulator).

Conventions:
- NLL uses natural log. A truth with probability 0 is never dropped: it is
  clipped at `NLL_CLIP_P` and counted (`*_nll_clipped`).
- Categorical Brier: sum over all values of (p - y)^2, including the `other`
  mass spread uniformly over the values it stands for.
- Calibration: expected calibration error over 10 equal-width bins.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

NLL_CLIP_P = 1e-6


def categorical_scores(
    probs: Mapping[str, float], other: float, other_values: int, truth: str
) -> dict[str, float]:
    """Top-1/Top-3 hit, NLL, Brier and P(truth) for a categorical with other-mass."""
    each = other / other_values if other_values else 0.0
    p_true = probs.get(truth, each if truth not in probs else 0.0)
    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    top = [v for v, _ in ranked]
    if not probs and other_values:
        # uniform (no model): expected top-k under random tie-breaking
        return {
            "top1": 1.0 / other_values,
            "top3": min(3, other_values) / other_values,
            "nll": -math.log(max(each, NLL_CLIP_P)),
            "nll_clipped": float(each < NLL_CLIP_P),
            "brier": (other_values - 1) * each * each + (each - 1.0) ** 2,
            "p_true": each,
            "truth_represented": 0.0,
        }
    brier = sum((p - (1.0 if v == truth else 0.0)) ** 2 for v, p in probs.items())
    brier += other_values * each * each
    if truth not in probs and other_values:
        brier += (each - 1.0) ** 2 - each * each
    elif truth not in probs:
        brier += 1.0
    clipped = p_true < NLL_CLIP_P
    return {
        "top1": float(bool(top) and top[0] == truth),
        "top3": float(truth in top[:3]),
        "nll": -math.log(max(p_true, NLL_CLIP_P)),
        "nll_clipped": float(clipped),
        "brier": brier,
        "p_true": p_true,
        "truth_represented": float(truth in probs),
    }


def binary_brier(pairs: Iterable[tuple[float, bool]]) -> float:
    vals = [(p - (1.0 if y else 0.0)) ** 2 for p, y in pairs]
    return sum(vals) / len(vals) if vals else math.nan


class Calibration:
    def __init__(self, bins: int = 10) -> None:
        self.bins = bins
        self.n = [0] * bins
        self.p = [0.0] * bins
        self.y = [0.0] * bins

    def add(self, p: float, y: bool) -> None:
        b = min(self.bins - 1, int(p * self.bins))
        self.n[b] += 1
        self.p[b] += p
        self.y[b] += 1.0 if y else 0.0

    def ece(self) -> float:
        total = sum(self.n)
        if not total:
            return math.nan
        return sum(abs(self.p[i] - self.y[i]) for i in range(self.bins) if self.n[i]) / total

    def table(self) -> list[dict[str, float]]:
        return [
            {
                "bin": i,
                "n": self.n[i],
                "mean_p": self.p[i] / self.n[i],
                "freq": self.y[i] / self.n[i],
            }
            for i in range(self.bins)
            if self.n[i]
        ]


def interval_scores(ci: tuple[float, float], truth: float) -> dict[str, float]:
    lo, hi = ci
    return {"covered": float(lo <= truth <= hi), "width": hi - lo}


class Accumulator:
    """Means of named metrics per group key; counts kept for every metric."""

    def __init__(self) -> None:
        self.sum: dict[tuple, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.cnt: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.calib: dict[tuple, Calibration] = defaultdict(Calibration)

    def add(self, group: tuple, name: str, value: float) -> None:
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        self.sum[group][name] += float(value)
        self.cnt[group][name] += 1

    def add_many(self, group: tuple, values: Mapping[str, float], prefix: str = "") -> None:
        for k, v in values.items():
            self.add(group, prefix + k, v)

    def summary(self) -> dict[str, dict[str, dict[str, float]]]:
        out: dict[str, dict[str, dict[str, float]]] = {}
        for group in sorted(self.sum, key=str):
            key = "|".join(map(str, group))
            out[key] = {
                name: {"mean": self.sum[group][name] / self.cnt[group][name], "n": n}
                for name, n in sorted(self.cnt[group].items())
            }
        for group, cal in self.calib.items():
            key = "|".join(map(str, group))
            out.setdefault(key, {})["calibration_ece"] = {"mean": cal.ece(), "n": sum(cal.n)}
        return out


def selection_scores(
    dist: Mapping[tuple[str, ...], float],
    marginals: Mapping[str, float],
    truth: set[str],
    revealed: set[str],
) -> dict[str, Any]:
    ranked = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
    combos = [frozenset(c) for c, _ in ranked]
    t = frozenset(truth)
    brier = sum((p - (1.0 if frozenset(c) == t else 0.0)) ** 2 for c, p in dist.items())
    if t not in {frozenset(c) for c in dist}:
        brier += 1.0
    marg_brier = sum((p - (1.0 if k in truth else 0.0)) ** 2 for k, p in marginals.items()) / max(
        1, len(marginals)
    )
    out: dict[str, Any] = {
        "top1": float(bool(combos) and combos[0] == t),
        "top3": float(t in combos[:3]),
        "brier": brier,
        "marginal_brier": marg_brier,
        "p_true": sum(p for c, p in dist.items() if frozenset(c) == t),
        "candidates": len(dist),
    }
    hidden = truth - revealed
    if hidden:
        cands = sorted(
            (k for k in marginals if k not in revealed), key=lambda k: (-marginals[k], k)
        )
        picks = set(cands[: len(hidden)])
        out["unrevealed_accuracy"] = len(picks & hidden) / len(hidden)
    return out
