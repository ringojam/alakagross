"""Evaluation layer: assignments, perspective conversion, matrix, CI, ratings."""

from __future__ import annotations

import csv
import json

import pytest

from decision_ai.evaluation import report
from decision_ai.evaluation.matchup import Assignment, assignments, match_record, player_entries
from decision_ai.evaluation.metrics import percentile, wilson_interval, wld
from decision_ai.evaluation.rating import bradley_terry, expected_score
from decision_ai.recording.records import BattleRecord


def side(policy: str, team: str, *, role="p1", challenger=True) -> dict:
    return {
        "policy": policy, "team": team, "team_hash": team * 4, "role": role,
        "challenger": challenger, "selection": [1, 2, 3], "decisions": 5,
        "action_types": {"team": 1, "move": 3, "switch": 1}, "voluntary_switches": 1,
        "forced_switches": 0, "mega_evolved": True, "invalid_choices": 0,
        "server_rejections": 0, "policy_error": None, "decision_times_ms": [0.1, 0.2, 0.3],
    }  # fmt: skip


def record(winner, *, a=("p", "team_a"), b=("q", "team_b"), error=None, index=0) -> BattleRecord:
    return BattleRecord(
        run_id="run-1", battle_id=f"battle-{index}", format_id="f", showdown_commit="c",
        poke_env_version="0.17.0", player_a=a[0], player_b=b[0], team_a_hash="ha",
        team_b_hash="hb", selected_team_a=[], selected_team_b=[], winner=winner, turn_count=10,
        duration_ms=1.0, action_count=10, invalid_action_count=0, error=error, timestamp="t",
        seed=0, battle_index=index,
        sides={"a": side(*a), "b": side(*b, role="p2", challenger=False)},
    )  # fmt: skip


def test_assignments_swap_teams_and_sides():
    asg = assignments("team_a", "team_b")
    assert len(asg) == 4
    assert {(x.team_x, x.team_y) for x in asg} == {("team_a", "team_b"), ("team_b", "team_a")}
    assert {x.x_side for x in asg} == {"a", "b"}
    # every team assignment appears once per side: equal weight
    for tx, ty in (("team_a", "team_b"), ("team_b", "team_a")):
        assert sorted(x.x_side for x in asg if (x.team_x, x.team_y) == (tx, ty)) == ["a", "b"]
    assert len(assignments("team_a", "team_a")) == 2  # mirror: only the side swap remains
    assert len(assignments("team_a", "team_b", swap_sides=False)) == 2


def test_match_record_perspective_when_x_is_side_b():
    asg = Assignment("b", "team_b", "team_a")
    # runner side a = policy Y with team_a, side b = policy X with team_b; a wins
    rec = record("a", a=("random", "team_a"), b=("tactical", "team_b"))
    m = match_record(rec, evaluation_id="e", pair=("tactical", "random"), assignment=asg)
    assert m["result_x"] == 0.0 and m["winner"] == "y"
    assert m["x"]["policy"] == "tactical" and m["x"]["team"] == "team_b"
    assert m["y"]["policy"] == "random" and m["x"]["side"] == "b"
    xs, ys = player_entries(m)
    assert (xs["result"], ys["result"]) == (0.0, 1.0)
    assert xs["opponent_policy"] == "random"


def test_match_record_tie_and_failure():
    asg = Assignment("a", "team_a", "team_b")
    tie = match_record(record("tie"), evaluation_id="e", pair=("p", "q"), assignment=asg)
    assert tie["result_x"] == 0.5 and tie["winner"] == "tie"
    bad = match_record(
        record(None, error="timeout after 300s"), evaluation_id="e", pair=("p", "q"),
        assignment=asg,
    )  # fmt: skip
    assert bad["ok"] is False and bad["result_x"] is None


def test_wilson_interval_known_values():
    lo, hi = wilson_interval(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-4) and hi == pytest.approx(0.5962, abs=1e-4)
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and hi == pytest.approx(0.2775, abs=1e-4)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wld_draw_counts_half():
    m = wld([1.0, 0.0, 0.5, 0.5])
    assert (m["wins"], m["losses"], m["draws"], m["games"]) == (1, 1, 2, 4)
    assert m["score"] == 0.5 and m["win_rate"] == 0.25


def test_percentile_linear():
    xs = list(range(1, 101))
    assert percentile(xs, 50) == pytest.approx(50.5)
    assert percentile(xs, 99) == pytest.approx(99.01)
    assert percentile([], 50) is None


def test_bradley_terry_orders_and_anchors():
    results = [("a", "b", 1.0)] * 75 + [("a", "b", 0.0)] * 25
    results += [("b", "c", 1.0)] * 75 + [("b", "c", 0.0)] * 25
    r = bradley_terry(results, anchor="c")
    assert r["c"] == 0.0
    assert r["a"] > r["b"] > r["c"]
    assert expected_score(r["a"], r["b"]) == pytest.approx(0.75, abs=0.02)
    # an undefeated player stays finite thanks to the prior
    r2 = bradley_terry([("x", "y", 1.0)] * 10, anchor="y")
    assert 0 < r2["x"] < 2000


def test_matrix_and_report_files(tmp_path):
    asg = assignments("team_a", "team_b")
    matches = []
    i = 0
    for pair, wins in ((("p", "q"), "a"), (("p", "p"), "b"), (("q", "q"), "tie")):
        for g in asg:
            a_pol, b_pol = (pair[0], pair[1]) if g.x_side == "a" else (pair[1], pair[0])
            rec = record(wins, a=(a_pol, g.team_x if g.x_side == "a" else g.team_y),
                         b=(b_pol, g.team_y if g.x_side == "a" else g.team_x), index=i)  # fmt: skip
            i += 1
            matches.append(match_record(rec, evaluation_id="e", pair=pair, assignment=g))
    failed = record(None, error="timeout", index=99)
    matches.append(match_record(failed, evaluation_id="e", pair=("p", "q"), assignment=asg[0]))
    meta = {
        "evaluation_id": "e", "format_id": "f", "showdown_commit": "c" * 40,
        "team_pairs": [["team_a", "team_b"]], "count_per_assignment": 1, "concurrency": 1,
        "seed": 0, "battles_total": len(matches), "wall_time_s": 1.0,
        "policies": {"p": {}, "q": {}},
        "runs": [{"run_id": "run-1", "battles_ok": len(matches) - 1, "wall_time_s": 2.0}],
    }  # fmt: skip
    metrics = report.write(tmp_path, meta, matches)
    with open(tmp_path / "matchup_matrix.csv") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["policy", "p", "q"]
    # p vs q: side a always wins; X=p is side a in 2 of 4 assignments -> 0.5
    assert float(rows[1][2]) == 0.5 and float(rows[2][1]) == 0.5
    assert float(rows[2][2]) == 0.5  # q self-play: all ties
    assert metrics["failures"] == {"count": 1, "causes": {"timeout": 1}}
    # p self-play: side b (challenged) always won -> split by side, not a trivial 0.5
    sp = metrics["by_policy_self_play"]["p"]
    assert sp["battles"] == 4
    assert sp["by_side"]["challenger"]["score"] == 0.0
    assert sp["by_side"]["challenged"]["score"] == 1.0
    assert sp["by_team"]["team_a"]["score"] == 0.5
    assert metrics["by_policy_vs_others"]["p"]["failed"] == 1
    for name in ("evaluation_meta.json", "matches.jsonl", "matchup_details.csv", "ratings.csv",
                 "metrics.json", "report.md"):  # fmt: skip
        assert (tmp_path / name).stat().st_size > 0
    assert json.loads((tmp_path / "metrics.json").read_text())["throughput"]["battles_ok"] == 12
