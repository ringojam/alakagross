"""Phase 2B integration: the belief-based policies against the live server (smoke)."""

from __future__ import annotations

import pytest

from decision_ai.agents.registry import make_policy
from decision_ai.recording.records import RunWriter, read_jsonl
from decision_ai.runner import RunConfig, new_run_id, run_battles
from decision_ai.teams import resolve_team

pytestmark = pytest.mark.integration


async def _run(
    settings, tmp_path, policy_a, policy_b, *, count, concurrency, team_a, team_b, max_turns=20
):
    cfg = RunConfig(
        count=count, concurrency=concurrency, seed=11, ws_url=settings.ws_url,
        format_id=settings.format_id,
        team_a=resolve_team(settings.teams_dir, team_a),
        team_b=resolve_team(settings.teams_dir, team_b),
        policy_a=lambda: make_policy(policy_a, (1, 2, 3), explain=True),
        policy_b=lambda: make_policy(policy_b, (1, 2, 3), explain=True),
        run_id=new_run_id("itest2b"), showdown_commit=settings.showdown_commit,
        timeout_s=180.0, save_protocol=True, max_turns=max_turns,
    )  # fmt: skip
    writer = RunWriter(tmp_path / cfg.run_id)
    try:
        result = await run_battles(cfg, writer)
    finally:
        writer.close()
    return result, writer.run_dir


@pytest.mark.parametrize(
    ("policy_a", "policy_b", "count", "concurrency"),
    [
        ("bayesian", "tactical", 4, 2),
        ("bayesian_predictive", "bayesian", 4, 2),
        ("belief_prior", "max_power", 2, 1),
    ],
)
async def test_belief_policies_play_legal_battles(
    settings, tmp_path, policy_a, policy_b, count, concurrency
):
    result, run_dir = await _run(
        settings, tmp_path, policy_a, policy_b, count=count, concurrency=concurrency,
        team_a="team_c", team_b="team_d",
    )  # fmt: skip
    assert all(r.error is None and r.invalid_action_count == 0 for r in result.records)
    battles = read_jsonl(run_dir / "battles.jsonl")
    assert len(battles) == count
    belief_sides = ["a"] + (["b"] if policy_b in ("bayesian", "bayesian_predictive") else [])
    for b in battles:
        for s in belief_sides:
            assert b["sides"][s]["belief_error"] is None
            assert b["sides"][s]["belief_ms_mean"] is not None
    kinds = set()
    for d in read_jsonl(run_dir / "decisions.jsonl"):
        assert "belief" not in d["observation"]
        info = d.get("policy_info") or {}
        kinds.add(d["request_kind"])
        if d["player"] in belief_sides and d["request_kind"] in ("move", "force_switch"):
            assert info.get("policy") == (policy_a if d["player"] == "a" else policy_b)
            if "belief_version" in info:
                # the policy read the belief of *this* decision's protocol prefix
                assert info["protocol_index"] == d["protocol_index"]
                assert info.get("fallback") is None or info.get("samples", 0) == 0
    assert "move" in kinds


async def test_belief_policies_handle_mega_and_forced_switches(settings, tmp_path):
    result, run_dir = await _run(
        settings, tmp_path, "bayesian_predictive", "tactical", count=6, concurrency=2,
        team_a="team_c", team_b="team_d",
    )  # fmt: skip
    assert all(r.error is None and r.invalid_action_count == 0 for r in result.records)
    decs = [d for d in read_jsonl(run_dir / "decisions.jsonl") if d["player"] == "a"]
    assert any(d["request_kind"] == "force_switch" for d in decs)
    assert any(d["action"].get("mega") for d in decs)
    # separate battles never share a belief: versions restart per battle
    first = {}
    for d in decs:
        info = d.get("policy_info") or {}
        if "belief_version" in info and d["battle_id"] not in first:
            first[d["battle_id"]] = info["belief_version"]
    assert first and max(first.values()) <= 3


async def test_turn_limit_is_a_tie(settings, tmp_path):
    """Game rule: a battle still running when turn max_turns+1 starts is a tie; side A
    closes the server battle, no choice is sent after the limit."""
    result, run_dir = await _run(
        settings, tmp_path, "tactical", "bayesian", count=2, concurrency=2,
        team_a="team_c", team_b="team_d", max_turns=2,
    )  # fmt: skip
    assert all(r.error is None and r.invalid_action_count == 0 for r in result.records)
    for r in result.records:
        assert (r.winner, r.end_reason, r.turn_count) == ("tie", "turn_limit", 2)
    assert max(d["turn"] for d in read_jsonl(run_dir / "decisions.jsonl")) <= 2
