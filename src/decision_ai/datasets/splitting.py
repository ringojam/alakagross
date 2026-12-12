"""Train/validation/test assignment. A battle is never split across sets.

Strategies
- "battle": each battle (run_id, battle_id) goes to a split chosen by a seeded
  hash of its key, so the assignment is deterministic and independent of
  file order or of which runs are merged.
- "team": groups are team combinations (the unordered pair of team hashes);
  groups are shuffled with the seed and filled greedily into the splits by
  battle count, so a team combination never appears in two splits.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable

SPLITS = ("train", "val", "test")
DEFAULT_FRACTIONS = (0.8, 0.1, 0.1)


def battle_key(run_id: str, battle_id: str) -> str:
    return f"{run_id}/{battle_id}"


def split_for_battle(key: str, seed: int, fractions=DEFAULT_FRACTIONS) -> str:
    h = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    u = int.from_bytes(h[:8], "big") / 2**64
    acc = 0.0
    for name, frac in zip(SPLITS, fractions, strict=True):
        acc += frac
        if u < acc:
            return name
    return SPLITS[-1]


def team_group(team_hash_a: str, team_hash_b: str) -> str:
    return "|".join(sorted((team_hash_a, team_hash_b)))


def assign_groups(
    group_sizes: dict[str, int], seed: int, fractions=DEFAULT_FRACTIONS
) -> dict[str, str]:
    """Groups -> splits. With at least as many groups as splits, every split gets one:
    the smallest groups (ties in seeded order) seed val and test, then the rest go
    (seeded order) to the split furthest below its target fraction."""
    groups = sorted(group_sizes)
    random.Random(seed).shuffle(groups)
    total = sum(group_sizes.values()) or 1
    filled = dict.fromkeys(SPLITS, 0)
    out: dict[str, str] = {}
    if len(groups) >= len(SPLITS):
        smallest = sorted(groups, key=lambda g: group_sizes[g])  # stable: seeded ties
        for split, g in zip(SPLITS[1:], smallest, strict=False):
            out[g] = split
            filled[split] += group_sizes[g]
    for g in groups:
        if g in out:
            continue
        deficits = {s: fractions[i] - filled[s] / total for i, s in enumerate(SPLITS)}
        target = max(SPLITS, key=lambda s: (deficits[s], -SPLITS.index(s)))
        out[g] = target
        filled[target] += group_sizes[g]
    return out


def check_disjoint(keys_by_split: dict[str, Iterable[str]]) -> list[str]:
    """Problems if any key appears in more than one split."""
    seen: dict[str, str] = {}
    problems = []
    for split, keys in keys_by_split.items():
        for k in keys:
            if k in seen and seen[k] != split:
                problems.append(f"{k} in {seen[k]} and {split}")
            seen.setdefault(k, split)
    return problems
