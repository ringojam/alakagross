"""Bradley-Terry ratings from pairwise results (a summary, never the only metric).

Model: P(i beats j) = p_i / (p_i + p_j). Draws count as half a win for each
side. Fitted with the MM algorithm (Hunter, 2004) on the pooled results of all
non-self pairs, then reported on an Elo-like scale
    rating_i = 400 * log10(p_i / p_anchor)
with the anchor policy (default `random`) at 0. The numbers only compare the
policies of one evaluation under its teams and settings; they are not
comparable to human ladder ratings.

A small prior (`prior_games` virtual draws against a reference of strength 1,
default 0.5) keeps the fit finite when a policy wins or loses every game.
"""

from __future__ import annotations

import math
from collections.abc import Iterable


def bradley_terry(
    results: Iterable[tuple[str, str, float]],
    *,
    anchor: str | None = "random",
    iterations: int = 2000,
    tol: float = 1e-10,
    prior_games: float = 0.5,
) -> dict[str, float]:
    """results: (player_i, player_j, score_i in {0, 0.5, 1}). Returns Elo-scale ratings."""
    wins: dict[str, float] = {}
    games: dict[tuple[str, str], float] = {}
    players: set[str] = set()
    for i, j, s in results:
        if i == j:
            continue
        players.update((i, j))
        wins[i] = wins.get(i, 0.0) + s
        wins[j] = wins.get(j, 0.0) + (1 - s)
        key = (i, j) if i < j else (j, i)
        games[key] = games.get(key, 0.0) + 1
    if not players:
        return {}
    p = dict.fromkeys(players, 1.0)
    for _ in range(iterations):
        new = {}
        for i in players:
            denom = prior_games / (p[i] + 1.0)
            for (a, b), n in games.items():
                if i in (a, b):
                    other = b if i == a else a
                    denom += n / (p[i] + p[other])
            new[i] = (wins.get(i, 0.0) + prior_games / 2) / denom
        # normalise (geometric mean 1)
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        new = {k: v / g for k, v in new.items()}
        delta = max(abs(new[k] - p[k]) for k in players)
        p = new
        if delta < tol:
            break
    ref = p.get(anchor, 1.0) if anchor is not None else 1.0
    return {k: 400 * math.log10(v / ref) for k, v in sorted(p.items())}


def expected_score(r_i: float, r_j: float) -> float:
    return 1 / (1 + 10 ** ((r_j - r_i) / 400))
