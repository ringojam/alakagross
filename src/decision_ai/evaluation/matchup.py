"""One pairing (policy X vs policy Y) under swapped team assignments and sides.

The evaluation layer never plays battles itself: every battle is run by
`decision_ai.runner` (one run per assignment, with its own run_id), and the
battle records are converted here into evaluation match records.

Assignments for teams (T1, T2):
  X with T1 vs Y with T2, and X with T2 vs Y with T1  (team swap),
each with X as the challenger (runner side "a") and as the challenged side
("b") when `swap_sides` is on. Every assignment gets the same battle count, so
each team assignment and each side carries equal weight.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from decision_ai.recording.records import BattleRecord


@dataclass(frozen=True)
class Assignment:
    x_side: str  # runner side of policy X: "a" (challenger) or "b"
    team_x: str
    team_y: str

    @property
    def label(self) -> str:
        return f"x:{self.team_x}@{self.x_side}|y:{self.team_y}"

    def to_dict(self) -> dict[str, str]:
        return asdict(self) | {"label": self.label}


def assignments(team1: str, team2: str, *, swap_sides: bool = True) -> list[Assignment]:
    out: list[Assignment] = []
    sides = ("a", "b") if swap_sides else ("a",)
    for side in sides:
        for tx, ty in ((team1, team2), (team2, team1)):
            a = Assignment(side, tx, ty)
            if a not in out:
                out.append(a)
    return out


def _result(winner: str | None, side: str) -> float | None:
    if winner is None:
        return None
    if winner == "tie":
        return 0.5
    return 1.0 if winner == side else 0.0


def match_record(
    rec: BattleRecord,
    *,
    evaluation_id: str,
    pair: tuple[str, str],
    assignment: Assignment,
) -> dict[str, Any]:
    """Battle record -> evaluation match (perspective of X)."""
    xs = assignment.x_side
    ys = "b" if xs == "a" else "a"
    ok = rec.error is None and rec.winner is not None
    result_x = _result(rec.winner, xs) if ok else None
    winner = None
    if result_x is not None:
        winner = {1.0: "x", 0.0: "y", 0.5: "tie"}[result_x]
    return {
        "evaluation_id": evaluation_id,
        "pair": f"{pair[0]}__vs__{pair[1]}",
        "policy_x": pair[0],
        "policy_y": pair[1],
        "assignment": assignment.label,
        "run_id": rec.run_id,
        "battle_id": rec.battle_id,
        "battle_index": rec.battle_index,
        "ok": ok,
        "winner": winner,
        "result_x": result_x,
        "turns": rec.turn_count,
        "duration_ms": rec.duration_ms,
        "error": rec.error,
        "x": rec.sides.get(xs, {}) | {"side": xs},
        "y": rec.sides.get(ys, {}) | {"side": ys},
    }


def player_entries(match: dict[str, Any]) -> list[dict[str, Any]]:
    """The two players of a match, each with its own result and opponent."""
    out = []
    for me, other, res in (
        ("x", "y", match["result_x"]),
        ("y", "x", None if match["result_x"] is None else 1.0 - match["result_x"]),
    ):
        p = match[me]
        out.append(
            p
            | {
                "result": res,
                "turns": match["turns"],
                "opponent_policy": match[other].get("policy"),
                "opponent_team": match[other].get("team"),
                "error": match["error"],
                "ok": match["ok"],
            }
        )
    return out
