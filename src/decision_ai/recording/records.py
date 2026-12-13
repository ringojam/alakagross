"""Battle / decision records and the per-run JSONL writer.

Layout of one run (outputs/runs/<run_id>/):
  run_meta.json        versions, format, teams, seed, settings
  battles.jsonl        one BattleRecord per battle (the Phase 0 result schema)
  decisions.jsonl      one DecisionRecord per decision (observation -> action)
  protocol/<battle_id>.<side>.log   raw protocol as received by that player
  replays/             optional poke-env HTML replays
  summary.json         aggregate counts (written at the end)

Decision records join to battles through (run_id, battle_id). Observations
contain player-observable information only; the optional `debug` field is kept
separate and is never fed to a policy.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


@dataclass
class BattleRecord:
    run_id: str
    battle_id: str | None
    format_id: str
    showdown_commit: str
    poke_env_version: str
    player_a: str
    player_b: str
    team_a_hash: str
    team_b_hash: str
    selected_team_a: list[str]
    selected_team_b: list[str]
    winner: str | None  # "a", "b", "tie" or None (no result)
    turn_count: int
    duration_ms: float
    action_count: int
    invalid_action_count: int
    error: str | None
    timestamp: str
    seed: int | str
    # Additional diagnostics (not part of the required schema).
    battle_index: int = 0
    action_count_a: int = 0
    action_count_b: int = 0
    unavailable_choice_count: int = 0
    mega_evolved_a: bool = False
    mega_evolved_b: bool = False
    forced_switch_count: int = 0
    voluntary_switch_count: int = 0
    selected_idents_a: list[str] = field(default_factory=list)
    selected_idents_b: list[str] = field(default_factory=list)
    active_participants_a: list[str] = field(default_factory=list)
    active_participants_b: list[str] = field(default_factory=list)
    decision_time_ms_mean: float = 0.0
    username_a: str = ""
    username_b: str = ""
    # "turn_limit" when the battle was adjudicated a tie at the turn limit
    end_reason: str | None = None
    # Phase 1: per-side statistics, {"a": {...}, "b": {...}} (see runner.side_stats).
    sides: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionRecord:
    run_id: str
    battle_id: str
    player: str  # "a" or "b"
    username: str
    seq: int  # decision index within the battle for this player
    turn: int
    request_kind: str
    rqid: int | None
    observation: dict[str, Any]
    legal_actions: list[dict[str, Any]]
    action: dict[str, Any]
    decision_time_ms: float
    # Number of protocol lines this player had received when deciding: the
    # observation corresponds to protocol[:protocol_index].
    protocol_index: int = 0
    timestamp: str = field(default_factory=utc_now)
    debug: dict[str, Any] | None = None  # never used as policy input
    # Phase 1. The server answered this choice with `[Unavailable choice]` (e.g. a
    # switch out of a hidden trap): the player then decided again on the updated
    # request, which is a separate record.
    server_rejected: bool = False
    rejection: str | None = None
    # Optional policy explanation (score breakdown, assumptions). Output only:
    # never part of an observation and never a dataset input.
    policy_info: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RunWriter:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        (self.run_dir / "protocol").mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._battles = open(self.run_dir / "battles.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._decisions = open(self.run_dir / "decisions.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    @property
    def replay_dir(self) -> Path:
        return self.run_dir / "replays"

    def write_meta(self, meta: dict[str, Any]) -> None:
        (self.run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    def write_battle(self, record: BattleRecord) -> None:
        with self._lock:
            self._battles.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            self._battles.flush()

    def write_decisions(self, records: list[DecisionRecord]) -> None:
        with self._lock:
            for r in records:
                self._decisions.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
            self._decisions.flush()

    def write_protocol(self, battle_id: str, side: str, lines: list[str]) -> Path:
        path = self.run_dir / "protocol" / f"{battle_id}.{side}.log"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def write_summary(self, summary: dict[str, Any]) -> None:
        (self.run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False)
        )

    def close(self) -> None:
        self._battles.close()
        self._decisions.close()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
