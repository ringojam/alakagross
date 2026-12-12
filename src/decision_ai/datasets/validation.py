"""Validate a built dataset: schema, labels, leakage, split separation, manifest."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from decision_ai.datasets import schema
from decision_ai.datasets.builder import _sha256
from decision_ai.datasets.splitting import SPLITS, battle_key, check_disjoint, team_group

MAX_EXAMPLES = 20


def find_forbidden_keys(obj: Any, path: str = "") -> list[str]:
    hits = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if k in schema.FORBIDDEN_INPUT_KEYS:
                hits.append(p)
            hits.extend(find_forbidden_keys(v, p))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            hits.extend(find_forbidden_keys(v, f"{path}[{i}]"))
    return hits


def row_problems(row: dict[str, Any]) -> list[str]:
    probs = []
    expected = set(schema.META_FIELDS) | {"input", "label"}
    if set(row) != expected:
        probs.append(f"fields {sorted(set(row) ^ expected)}")
        return probs
    if row["dataset_version"] != schema.DATASET_VERSION:
        probs.append("dataset_version")
    inp, lab = row["input"], row["label"]
    if set(inp) != set(schema.INPUT_FIELDS):
        probs.append(f"input fields {sorted(inp)}")
    if set(lab) != set(schema.LABEL_FIELDS):
        probs.append(f"label fields {sorted(lab)}")
    if probs:
        return probs
    legal = inp["legal_actions"]
    idx = lab["selected_action_index"]
    if not isinstance(idx, int) or not 0 <= idx < len(legal):
        probs.append("selected_action_index out of range")
    elif schema.action_key(legal[idx]) != schema.action_key(lab["selected_action"]):
        probs.append("selected_action != legal_actions[index]")
    if schema.OUTCOME_VALUE.get(lab["outcome"]) != lab["terminal_value"]:
        probs.append("terminal_value inconsistent with outcome")
    obs = inp["observation"]
    version = obs.get("version")
    if version != row["observation_version"]:
        probs.append("observation_version mismatch")
    leaks = find_forbidden_keys(inp)
    if leaks:
        probs.append(f"forbidden keys in input: {leaks[:5]}")
    opp = obs.get("opponent") or {}
    allowed_section = schema.OPPONENT_SECTION_KEYS.get(version)
    allowed_mon = schema.OPPONENT_KEYS.get(version)
    if allowed_section is None:
        probs.append(f"unknown observation version {version}")
    else:
        if set(opp) - allowed_section:
            probs.append(f"opponent section keys {sorted(set(opp) - allowed_section)}")
        for mon in opp.get("revealed") or []:
            extra = set(mon) - allowed_mon
            if extra:
                probs.append(f"opponent keys {sorted(extra)}")
                break
    return probs


def validate(dataset_dir: Path) -> dict[str, Any]:
    dataset_dir = Path(dataset_dir)
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    report: dict[str, Any] = {"dataset": str(dataset_dir), "ok": True, "problems": []}
    battles = {s: set() for s in SPLITS}
    groups = {s: set() for s in SPLITS}
    team_hashes: dict[tuple[str, str], dict[str, str]] = {}
    counts = Counter()
    bad_rows = Counter()
    examples: list[str] = []
    keys = set()
    duplicates = 0
    for s in SPLITS:
        path = dataset_dir / f"{s}.jsonl"
        with open(path, encoding="utf-8") as f:
            for n, line in enumerate(f, start=1):
                row = json.loads(line)
                counts[s] += 1
                key = (row.get("run_id"), row.get("battle_id"), row.get("player"), row.get("seq"))
                if key in keys:
                    duplicates += 1
                keys.add(key)
                probs = row_problems(row)
                if probs:
                    bad_rows[s] += 1
                    if len(examples) < MAX_EXAMPLES:
                        examples.append(f"{s}:{n}: {probs}")
                    continue
                bkey = battle_key(row["run_id"], row["battle_id"])
                battles[s].add(bkey)
                team_hashes.setdefault((row["run_id"], row["battle_id"]), {})[row["player"]] = (
                    row["team_hash"] or ""
                )
    for (run_id, battle_id), th in team_hashes.items():
        bkey = battle_key(run_id, battle_id)
        split = next(s for s in SPLITS if bkey in battles[s])
        groups[split].add(team_group(th.get("a", ""), th.get("b", "")))

    overlap = check_disjoint(battles)
    report["rows"] = dict(counts)
    report["rows_total"] = sum(counts.values())
    report["battles"] = {s: len(battles[s]) for s in SPLITS}
    report["bad_rows"] = dict(bad_rows)
    report["bad_row_examples"] = examples
    report["duplicates"] = duplicates
    report["battle_overlap"] = overlap[:MAX_EXAMPLES]
    if manifest["split"]["strategy"] == "team":
        report["team_group_overlap"] = check_disjoint(groups)[:MAX_EXAMPLES]
    expected_rows = manifest["counts"]["rows"]
    report["manifest_rows_match"] = {s: counts[s] == expected_rows[s] for s in SPLITS}
    report["file_hashes_match"] = {
        name: _sha256(dataset_dir / name) == h for name, h in manifest["files"].items()
    }
    report["quarantined"] = manifest["counts"]["quarantined"]
    report["observation_versions"] = manifest["counts"]["observation_versions"]
    problems = []
    if bad_rows:
        problems.append(f"{sum(bad_rows.values())} rows failed schema/leak checks")
    if duplicates:
        problems.append(f"{duplicates} duplicate decision keys")
    if overlap:
        problems.append(f"{len(overlap)} battles appear in more than one split")
    if report.get("team_group_overlap"):
        problems.append("team combinations appear in more than one split")
    if not all(report["manifest_rows_match"].values()):
        problems.append("row counts differ from manifest")
    if not all(report["file_hashes_match"].values()):
        problems.append("file hashes differ from manifest")
    report["problems"] = problems
    report["ok"] = not problems
    return report
