"""Evaluation statistics: score confidence intervals, percentiles, per-policy metrics.

Conventions
- score = (wins + 0.5 x draws) / games; a draw counts as half a win.
- 95% CI: Wilson score interval on the score (draws as half-wins). This is
  the usual binomial approximation; with draws it is slightly conservative.
- Failed battles (error or no result) are excluded from W/L/D and reported
  separately with their count and cause.
- Percentiles: linear interpolation between closest ranks (numpy's default).
- Aggregates over pairs or teams are plain sums over battles (every battle has
  weight 1); this weighting is stated in metrics.json.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

Z95 = 1.959963984540054


def wilson_interval(score_sum: float, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = score_sum / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def percentile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    pos = (len(xs) - 1) * q / 100
    lo = math.floor(pos)
    hi = min(lo + 1, len(xs) - 1)
    return float(xs[lo] + (xs[hi] - xs[lo]) * (pos - lo))


def wld(results: Iterable[float]) -> dict[str, Any]:
    """Results are 1.0 / 0.5 / 0.0 from one player's perspective."""
    rs = list(results)
    w = sum(1 for r in rs if r == 1.0)
    d = sum(1 for r in rs if r == 0.5)
    lo = sum(1 for r in rs if r == 0.0)
    n = len(rs)
    score_sum = w + 0.5 * d
    ci = wilson_interval(score_sum, n)
    return {
        "games": n,
        "wins": w,
        "losses": lo,
        "draws": d,
        "win_rate": round(w / n, 4) if n else None,
        "score": round(score_sum / n, 4) if n else None,
        "ci95_low": round(ci[0], 4),
        "ci95_high": round(ci[1], 4),
    }


def player_metrics(entries: list[dict[str, Any]], failures: list[dict[str, Any]]) -> dict[str, Any]:
    """Metrics for one policy (or one policy x team...) from its per-battle entries.

    `entries` are completed battles seen from that player (see matchup.player_entries);
    `failures` are this player's battles without a usable result.
    """
    total = len(entries) + len(failures)
    times = [t for e in entries for t in e["decision_times_ms"]]
    actions: Counter[str] = Counter()
    for e in entries:
        actions.update(e["action_types"])
    n_actions = sum(actions.values())
    out = wld(e["result"] for e in entries)
    out.update(
        {
            "battles_total": total,
            "completion_rate": round(len(entries) / total, 4) if total else None,
            "failed": len(failures),
            "failure_causes": dict(Counter(f.get("error") or "no result" for f in failures)),
            "invalid_choices": sum(e["invalid_choices"] for e in entries + failures),
            "server_rejections": sum(e["server_rejections"] for e in entries + failures),
            "mean_turns": _mean([e["turns"] for e in entries]),
            "decision_time_ms": {
                "mean": _mean(times),
                "p50": _round(percentile(times, 50)),
                "p95": _round(percentile(times, 95)),
                "p99": _round(percentile(times, 99)),
                "n": len(times),
            },
            "voluntary_switches_per_battle": _mean([e["voluntary_switches"] for e in entries]),
            "forced_switches_per_battle": _mean([e["forced_switches"] for e in entries]),
            "mega_rate": _mean([float(e["mega_evolved"]) for e in entries]),
            "action_frequency": {k: round(v / n_actions, 4) for k, v in sorted(actions.items())}
            if n_actions
            else {},
            "action_counts": dict(sorted(actions.items())),
        }
    )
    return out


def _mean(xs: Sequence[float]) -> float | None:
    return round(sum(xs) / len(xs), 4) if xs else None


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 4)
