from __future__ import annotations

import asyncio
import json
from dataclasses import fields
from types import SimpleNamespace

import pytest

from decision_ai.agents.base import DecisionContext, TeamPreviewContext
from decision_ai.agents.random_agent import RandomPolicy
from decision_ai.battle.actions import Action, ActionType, RequestKind
from decision_ai.recording.records import BattleRecord, DecisionRecord, RunWriter, read_jsonl
from decision_ai.runner import RunConfig, run_one, summarize
from decision_ai.teams import load_default_teams

REQUIRED_BATTLE_FIELDS = [
    "run_id", "battle_id", "format_id", "showdown_commit", "poke_env_version", "player_a",
    "player_b", "team_a_hash", "team_b_hash", "selected_team_a", "selected_team_b", "winner",
    "turn_count", "duration_ms", "action_count", "invalid_action_count", "error", "timestamp",
    "seed",
]  # fmt: skip

LEGAL = (
    *(Action(ActionType.MOVE, (i,)) for i in range(1, 5)),
    Action(ActionType.SWITCH, (2,)),
    Action(ActionType.SWITCH, (3,)),
)


def ctx(legal=LEGAL):
    return DecisionContext("b", 1, RequestKind.MOVE, {}, legal)


def test_random_policy_only_legal_and_seeded():
    p1, p2 = RandomPolicy(), RandomPolicy()
    p1.reseed("7:0:a")
    p2.reseed("7:0:a")
    seq1 = [p1.choose(ctx()) for _ in range(50)]
    seq2 = [p2.choose(ctx()) for _ in range(50)]
    assert seq1 == seq2
    assert all(a in LEGAL for a in seq1)
    assert {a.type for a in seq1} == {ActionType.MOVE, ActionType.SWITCH}


def test_random_policy_no_legal_actions_raises():
    with pytest.raises(RuntimeError):
        RandomPolicy().choose(ctx(()))


def test_fixed_selection():
    tp = TeamPreviewContext("b", 6, 3, {})
    assert RandomPolicy().select_team(tp) == [1, 2, 3]
    assert RandomPolicy(selection=(4, 1, 6)).select_team(tp) == [4, 1, 6]


def make_record(i, winner, error=None, turns=10):
    return BattleRecord(
        run_id="r", battle_id=f"b{i}", format_id="f", showdown_commit="c",
        poke_env_version="0.17.0", player_a="random", player_b="random", team_a_hash="ha",
        team_b_hash="hb", selected_team_a=["x"] * 3, selected_team_b=["y"] * 3, winner=winner,
        turn_count=turns, duration_ms=100.0, action_count=20, invalid_action_count=0,
        error=error, timestamp="t", seed=0, battle_index=i, decision_time_ms_mean=0.5,
    )  # fmt: skip


def test_battle_record_schema():
    names = {f.name for f in fields(BattleRecord)}
    assert set(REQUIRED_BATTLE_FIELDS) <= names


def test_summary_counts():
    recs = [
        make_record(0, "a"), make_record(1, "b"), make_record(2, "b"), make_record(3, "tie"),
        make_record(4, None, error="timeout after 1s"),
    ]  # fmt: skip
    s = summarize(recs, wall_time_s=2.0)
    assert (s["wins_a"], s["wins_b"], s["ties"]) == (1, 2, 1)
    assert s["battles_ok"] == 4 and s["battles_failed"] == 1
    assert s["wins_a"] + s["wins_b"] + s["ties"] == s["battles_ok"]
    assert s["battles_per_s"] == 2.0
    assert s["errors"] == ["timeout after 1s"]


def test_writer_outputs(tmp_path):
    w = RunWriter(tmp_path / "run")
    w.write_meta({"run_id": "r"})
    w.write_battle(make_record(0, "a"))
    w.write_decisions(
        [
            DecisionRecord(
                run_id="r", battle_id="b0", player="a", username="u", seq=0, turn=1,
                request_kind="move", rqid=1, observation={"turn": 1},
                legal_actions=[a.to_dict() for a in LEGAL], action=LEGAL[0].to_dict(),
                decision_time_ms=0.1, protocol_index=12,
            )
        ]
    )  # fmt: skip
    w.write_protocol("b0", "a", ["|init|battle", "|turn|1"])
    w.write_summary({"battles_total": 1})
    w.close()
    battles = read_jsonl(tmp_path / "run" / "battles.jsonl")
    decisions = read_jsonl(tmp_path / "run" / "decisions.jsonl")
    assert set(REQUIRED_BATTLE_FIELDS) <= set(battles[0])
    assert decisions[0]["battle_id"] == battles[0]["battle_id"]
    assert decisions[0]["action"]["command"] == "/choose move 1"
    assert (tmp_path / "run" / "protocol" / "b0.a.log").read_text().startswith("|init|")
    assert json.loads((tmp_path / "run" / "run_meta.json").read_text())["run_id"] == "r"


class _HangingPlayer:
    def __init__(self, name):
        self.username = name
        self.policy = RandomPolicy()
        self.battles = {}
        self._battles = self.battles
        self.trackers = {}

    async def battle_against(self, other, n_battles=1):
        await asyncio.sleep(3600)


async def test_run_one_timeout(tmp_path, teams_dir):
    team_a, team_b = load_default_teams(teams_dir)
    cfg = RunConfig(
        count=1, concurrency=1, seed=0, ws_url="ws://showdown:8000/showdown/websocket",
        format_id="gen9championsbssregmd", team_a=team_a, team_b=team_b,
        policy_a=RandomPolicy, policy_b=RandomPolicy, run_id="unit-timeout",
        showdown_commit="c", timeout_s=0.2,
    )  # fmt: skip
    forfeited = []

    async def forfeit():
        forfeited.append(True)

    pair = SimpleNamespace(a=_HangingPlayer("A"), b=_HangingPlayer("B"), forfeit_unfinished=forfeit)
    writer = RunWriter(tmp_path / "run")
    rec, usable = await asyncio.wait_for(run_one(cfg, writer, pair, 0), 5)
    writer.close()
    assert usable is False
    assert forfeited == [True]
    assert rec.error is not None and rec.error.startswith("timeout after")
    assert rec.winner is None
    assert read_jsonl(tmp_path / "run" / "battles.jsonl")[0]["error"] == rec.error
