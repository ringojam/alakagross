"""Offline inference from saved logs (protocol + decision records).

For each decision of one player, the engine receives exactly the protocol lines
`[previous protocol_index, protocol_index)` and the recorded observation - the
same inputs the online engine had. Logs are only read, never modified.
A battle without a saved protocol log is reported as unavailable (no guessing).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from decision_ai.battle.events import EventStream
from decision_ai.inference.belief_state import BeliefState
from decision_ai.inference.engine import InferenceEngine


class ReplayUnavailable(Exception):
    pass


@dataclass
class ReplayStep:
    decision: dict[str, Any] | None  # None for the final (end of battle) step
    belief: BeliefState
    new_evidence: int
    update_ms: float


def protocol_path(run_dir: Path, battle_id: str, side: str) -> Path:
    return Path(run_dir) / "protocol" / f"{battle_id}.{side}.log"


def load_protocol(run_dir: Path, battle_id: str, side: str) -> list[str]:
    p = protocol_path(run_dir, battle_id, side)
    if not p.exists():
        raise ReplayUnavailable(f"no protocol log {p.name} (protocol saving was off)")
    text = p.read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def iter_decisions(run_dir: Path) -> Iterator[dict[str, Any]]:
    with open(Path(run_dir) / "decisions.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def decisions_by_battle(run_dir: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in iter_decisions(run_dir):
        out.setdefault((d["battle_id"], d["player"]), []).append(d)
    for v in out.values():
        v.sort(key=lambda d: d["seq"])
    return out


def replay(
    engine: InferenceEngine,
    battle_id: str,
    lines: list[str],
    decisions: list[dict[str, Any]],
    *,
    final: bool = True,
) -> Iterator[ReplayStep]:
    if not decisions:
        return
    first_obs = decisions[0]["observation"]
    role = first_obs.get("player_role") or "p1"
    stream = EventStream(battle_id, role)
    engine.battle_id = battle_id
    engine.initialize(first_obs, battle_id)
    last = 0
    for d in decisions:
        idx = int(d["protocol_index"])
        events = stream.feed(lines[last:idx], last)
        last = max(last, idx)
        n0 = len(engine.log)
        belief = engine.update(d["observation"], events, idx)
        yield ReplayStep(d, belief, len(engine.log) - n0, engine.stats.update_ms[-1])
    if final and last < len(lines):
        events = stream.feed(lines[last:], last)
        n0 = len(engine.log)
        belief = engine.update(decisions[-1]["observation"], events, len(lines))
        yield ReplayStep(None, belief, len(engine.log) - n0, engine.stats.update_ms[-1])
