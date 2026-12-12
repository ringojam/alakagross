"""Build a decision dataset from run directories (read-only on the source logs).

Inputs per run (outputs/runs/<run_id>/): run_meta.json, battles.jsonl,
decisions.jsonl (summary.json is read when present). Decisions are joined to
battles on (run_id, battle_id). Team-preview decisions are not rows (the
selection is fixed, not a policy choice); they are counted in the manifest.

Output directory:
  train.jsonl / val.jsonl / test.jsonl   rows (see decision_ai.datasets.schema)
  quarantine.jsonl                       excluded decisions with the reason
  manifest.json                          sources, conditions, seed, counts, hashes
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from decision_ai.datasets import schema
from decision_ai.datasets.splitting import (
    DEFAULT_FRACTIONS,
    SPLITS,
    assign_groups,
    battle_key,
    split_for_battle,
    team_group,
)
from decision_ai.recording.records import utc_now

SUPPORTED_OBSERVATION_VERSIONS = (1, 2)


@dataclass
class RunSource:
    run_dir: Path
    meta: dict[str, Any]
    battles: dict[str, dict[str, Any]]  # battle_id -> battle record

    @property
    def run_id(self) -> str:
        return self.meta["run_id"]

    def player_info(self, player: str) -> dict[str, Any]:
        """Policy/team of side 'a' or 'b'. Missing data stays None (Phase 0 runs)."""
        team = self.meta.get(f"team_{player}") or {}
        return {
            "policy_id": self.meta.get(f"policy_{player}"),
            "policy_config_hash": self.meta.get(f"policy_config_hash_{player}"),
            "team_hash": team.get("sha256"),
        }


def load_run(run_dir: Path) -> RunSource:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run_meta.json").read_text())
    battles = {}
    with open(run_dir / "battles.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                b = json.loads(line)
                if b.get("battle_id"):
                    battles[b["battle_id"]] = b
    return RunSource(run_dir, meta, battles)


def find_runs(paths: list[Path]) -> list[Path]:
    """Each path is a run dir, or a directory containing run dirs."""
    out: list[Path] = []
    for p in paths:
        p = Path(p)
        if (p / "run_meta.json").exists():
            out.append(p)
        else:
            out.extend(sorted(d for d in p.iterdir() if (d / "run_meta.json").exists()))
    seen, uniq = set(), []
    for d in out:
        if d.resolve() not in seen:
            seen.add(d.resolve())
            uniq.append(d)
    return uniq


@dataclass
class BuildStats:
    rows: Counter = field(default_factory=Counter)
    battles: dict[str, set] = field(default_factory=lambda: {s: set() for s in SPLITS})
    quarantine: Counter = field(default_factory=Counter)
    team_preview: int = 0
    observation_versions: Counter = field(default_factory=Counter)
    policies: Counter = field(default_factory=Counter)
    request_kinds: Counter = field(default_factory=Counter)


def battle_problem(b: dict[str, Any] | None) -> str | None:
    if b is None:
        return "no_battle_record"
    if b.get("error"):
        return "battle_failed"
    if b.get("winner") is None:
        return "no_result"
    if b.get("invalid_action_count"):
        return "battle_has_invalid_choice"
    return None


def make_row(
    d: dict[str, Any], run: RunSource, battle: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Decision record -> dataset row, or (None, quarantine reason)."""
    obs = d.get("observation") or {}
    version = obs.get("version")
    if version not in SUPPORTED_OBSERVATION_VERSIONS:
        return None, "unsupported_observation_version"
    if d.get("server_rejected"):
        return None, "server_rejected"
    legal = [schema.clean_action(a) for a in d.get("legal_actions") or []]
    keys = [schema.action_key(a) for a in legal]
    chosen = schema.clean_action(d["action"])
    try:
        index = keys.index(schema.action_key(chosen))
    except ValueError:
        return None, "action_not_in_legal"
    player = d["player"]
    outcome = schema.outcome_for(battle.get("winner"), player)
    if outcome is None:
        return None, "no_result"
    info = run.player_info(player)
    row = {
        "dataset_version": schema.DATASET_VERSION,
        "observation_version": version,
        "run_id": d["run_id"],
        "battle_id": d["battle_id"],
        "player": player,
        "seq": d["seq"],
        "turn": d["turn"],
        "request_kind": d["request_kind"],
        "format_id": run.meta.get("format_id"),
        "showdown_commit": run.meta.get("showdown_commit"),
        **info,
        "protocol_index": d.get("protocol_index"),
        # Only the observation and the legal actions: no debug, no policy_info, no
        # timings, no opponent data beyond what the observation already holds.
        "input": {"observation": obs, "legal_actions": legal},
        "label": {
            "selected_action": chosen,
            "selected_action_index": index,
            "outcome": outcome,
            "terminal_value": schema.OUTCOME_VALUE[outcome],
        },
    }
    return row, None


def build(
    run_paths: list[Path],
    output: Path,
    *,
    split: str = "battle",
    seed: int = 0,
    fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
) -> dict[str, Any]:
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output} is not empty")
    output.mkdir(parents=True, exist_ok=True)
    runs = [load_run(p) for p in find_runs(run_paths)]
    if not runs:
        raise FileNotFoundError(f"no run directories under {run_paths}")
    if split not in ("battle", "team"):
        raise ValueError("split must be 'battle' or 'team'")

    group_of: dict[str, str] = {}
    group_split: dict[str, str] = {}
    if split == "team":
        sizes: Counter = Counter()
        for run in runs:
            g = team_group(
                (run.meta.get("team_a") or {}).get("sha256", ""),
                (run.meta.get("team_b") or {}).get("sha256", ""),
            )
            for bid in run.battles:
                group_of[battle_key(run.run_id, bid)] = g
            sizes[g] += len(run.battles)
        group_split = assign_groups(dict(sizes), seed, fractions)

    stats = BuildStats()
    files = {s: open(output / f"{s}.jsonl", "w", encoding="utf-8") for s in SPLITS}  # noqa: SIM115
    qfile = open(output / "quarantine.jsonl", "w", encoding="utf-8")  # noqa: SIM115
    seen: set[tuple] = set()
    try:
        for run in runs:
            dpath = run.run_dir / "decisions.jsonl"
            if not dpath.exists():
                continue
            with open(dpath, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    if d.get("request_kind") == "team_preview":
                        stats.team_preview += 1
                        continue
                    key = (d.get("run_id"), d.get("battle_id"), d.get("player"), d.get("seq"))
                    battle = run.battles.get(d.get("battle_id"))
                    reason = "duplicate" if key in seen else battle_problem(battle)
                    seen.add(key)
                    row = None
                    if reason is None:
                        row, reason = make_row(d, run, battle)
                    if reason is not None:
                        stats.quarantine[reason] += 1
                        qfile.write(json.dumps({
                            "reason": reason, "run_id": key[0], "battle_id": key[1],
                            "player": key[2], "seq": key[3], "request_kind": d.get("request_kind"),
                            "rejection": d.get("rejection"),
                        }, ensure_ascii=False) + "\n")  # fmt: skip
                        continue
                    bkey = battle_key(row["run_id"], row["battle_id"])
                    s = (
                        group_split[group_of[bkey]]
                        if split == "team"
                        else split_for_battle(bkey, seed, fractions)
                    )
                    files[s].write(json.dumps(row, ensure_ascii=False) + "\n")
                    stats.rows[s] += 1
                    stats.battles[s].add(bkey)
                    stats.observation_versions[row["observation_version"]] += 1
                    stats.policies[row["policy_id"] or "unknown"] += 1
                    stats.request_kinds[row["request_kind"]] += 1
    finally:
        for f in files.values():
            f.close()
        qfile.close()

    manifest = {
        "dataset_version": schema.DATASET_VERSION,
        "created_at": utc_now(),
        "split": {
            "strategy": split,
            "seed": seed,
            "fractions": dict(zip(SPLITS, fractions, strict=True)),
            "team_groups": group_split if split == "team" else None,
        },
        "sources": [
            {
                "run_id": r.run_id,
                "run_dir": str(r.run_dir),
                "format_id": r.meta.get("format_id"),
                "showdown_commit": r.meta.get("showdown_commit"),
                "policy_a": r.meta.get("policy_a"),
                "policy_b": r.meta.get("policy_b"),
                "policy_config_hash_a": r.meta.get("policy_config_hash_a"),
                "policy_config_hash_b": r.meta.get("policy_config_hash_b"),
                "team_a": (r.meta.get("team_a") or {}).get("sha256"),
                "team_b": (r.meta.get("team_b") or {}).get("sha256"),
                "evaluation_id": r.meta.get("evaluation_id"),
                "battles": len(r.battles),
            }
            for r in runs
        ],
        "warnings": [f"split '{s}' is empty" for s in SPLITS if not stats.rows[s]],
        "counts": {
            "rows": {s: stats.rows[s] for s in SPLITS},
            "rows_total": sum(stats.rows.values()),
            "battles": {s: len(stats.battles[s]) for s in SPLITS},
            "quarantined": dict(stats.quarantine),
            "team_preview_decisions_excluded": stats.team_preview,
            "observation_versions": {str(k): v for k, v in stats.observation_versions.items()},
            "policies": dict(stats.policies),
            "request_kinds": dict(stats.request_kinds),
        },
        "schema": {
            "meta_fields": list(schema.META_FIELDS),
            "input_fields": list(schema.INPUT_FIELDS),
            "label_fields": list(schema.LABEL_FIELDS),
            "terminal_value": "observed result of this one battle for this player "
            "(win 1.0 / tie 0.5 / loss 0.0); not a win probability",
            "selected_action": "action chosen by the logged policy (behaviour data); "
            "random/heuristic choices are not optimal-action labels",
        },
        "files": {
            name: _sha256(output / name)
            for name in [f"{s}.jsonl" for s in SPLITS] + ["quarantine.jsonl"]
        },
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
