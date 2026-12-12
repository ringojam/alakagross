"""Phase 2A integration tests: observation-only inference against the live server."""

from __future__ import annotations

import json
import math

import pytest

from decision_ai.agents.registry import make_policy
from decision_ai.champions.catalog import get_catalog
from decision_ai.config import REPO_ROOT
from decision_ai.ids import to_id
from decision_ai.inference.config import load_inference_config
from decision_ai.inference.engine import InferenceEngine
from decision_ai.inference.evidence import Precision
from decision_ai.inference.hypotheses import compute_stats, natures
from decision_ai.inference.priors import parse_team_sets
from decision_ai.inference.records import InferenceWriter
from decision_ai.inference.replay import decisions_by_battle, load_protocol, replay
from decision_ai.inference.runtime import InferenceRuntime
from decision_ai.inference.tasks import compare_belief_logs, replay_run
from decision_ai.recording.records import RunWriter, read_jsonl
from decision_ai.runner import RunConfig, new_run_id, run_battles
from decision_ai.teams import resolve_team

pytestmark = pytest.mark.integration

EVAL_DIR = REPO_ROOT / "teams" / "champions" / "reg_md_eval"


@pytest.fixture
def inference_run(settings, tmp_path, export_dir):
    async def _run(team_a, team_b, *, count=3, policy_a="tactical", policy_b="max_power",
                   sel_a=(1, 2, 3), sel_b=(1, 2, 3), concurrency=1):  # fmt: skip
        catalog = get_catalog(export_dir)
        config = load_inference_config(None, {"inference": {"hypothesis_count": 64}})
        inf_writer = InferenceWriter(tmp_path / "inference" / "online")
        rt = InferenceRuntime(catalog, config, run_id="itest", writer=inf_writer)
        cfg = RunConfig(
            count=count, concurrency=concurrency, seed=5, ws_url=settings.ws_url,
            format_id=settings.format_id,
            team_a=resolve_team(settings.teams_dir, team_a),
            team_b=resolve_team(settings.teams_dir, team_b),
            policy_a=lambda: make_policy(policy_a, sel_a),
            policy_b=lambda: make_policy(policy_b, sel_b),
            run_id=new_run_id("itest2a"), showdown_commit=settings.showdown_commit,
            timeout_s=120.0, save_protocol=True, inference=rt,
        )  # fmt: skip
        writer = RunWriter(tmp_path / cfg.run_id)
        try:
            result = await run_battles(cfg, writer)
        finally:
            writer.close()
            inf_writer.close()
        meta = {
            "run_id": cfg.run_id,
            "team_a": {"path": str(cfg.team_a.path), "sha256": cfg.team_a.sha256},
            "team_b": {"path": str(cfg.team_b.path), "sha256": cfg.team_b.sha256},
        }
        (writer.run_dir / "run_meta.json").write_text(json.dumps(meta))
        return result, writer.run_dir, inf_writer.dir, catalog, config

    return _run


async def test_online_inference_runs_and_matches_offline_replay(inference_run, tmp_path):
    result, run_dir, online_dir, catalog, config = await inference_run(
        "team_c", EVAL_DIR / "eval_d.txt", sel_b=(4, 1, 2)
    )
    assert all(r.error is None for r in result.records)
    battles = read_jsonl(run_dir / "battles.jsonl")
    assert all(b["sides"][s]["inference_error"] is None for b in battles for s in "ab")
    beliefs = read_jsonl(online_dir / "beliefs.jsonl")
    n_decisions = len(read_jsonl(run_dir / "decisions.jsonl"))
    finals = [r for r in beliefs if r["decision_seq"] is None]
    assert len(beliefs) == n_decisions + len(finals)  # one per decision (+ battle end)
    assert all(r["role"] in ("p1", "p2") for r in beliefs)
    off = replay_run(catalog, config, run_dir, tmp_path, "offline")
    cmp = compare_belief_logs(online_dir / "beliefs.jsonl", tmp_path / "inference" / "offline" /
                              "beliefs.jsonl")  # fmt: skip
    assert off["replayed"] == 2 * len(battles)
    assert cmp["mismatches"] == 0 and cmp["only_a"] == 0 and cmp["only_b"] == 0


async def test_exact_evidence_never_excludes_the_true_set(inference_run):
    """Showdown comparison: exact speed / damage likelihoods of the TRUE opponent
    set (team file, evaluation only) are never 0."""
    _result, run_dir, _, catalog, config = await inference_run(
        EVAL_DIR / "eval_b.txt",
        EVAL_DIR / "eval_d.txt",
        count=4,
        sel_a=(2, 5, 6),
        sel_b=(1, 4, 5),
    )
    teams = {
        "a": {h.species_id: h for h in parse_team_sets(
            (EVAL_DIR / "eval_b.txt").read_text(), catalog)},
        "b": {h.species_id: h for h in parse_team_sets(
            (EVAL_DIR / "eval_d.txt").read_text(), catalog)},
    }  # fmt: skip
    rt = InferenceRuntime(catalog, config)
    checked = 0
    for (bid, side), decs in decisions_by_battle(run_dir).items():
        eng = InferenceEngine(catalog, config, rt.prior)
        for _ in replay(eng, bid, load_protocol(run_dir, bid, side), decs):
            pass
        opp = teams["b" if side == "a" else "a"]
        for a in eng.log:
            e = a.evidence
            if a.applied and e.precision is Precision.PROBABILISTIC and e.quality == "exact":
                assert eng.lik.loglik(e, opp[e.target]) > -math.inf, e.to_dict()
                checked += 1
    assert checked > 0


async def test_request_stats_match_stat_formula(inference_run, settings):
    """Own stats reported by the pinned server equal the Champions formula,
    including the mega forme after mega evolution."""
    _, run_dir, _, catalog, _ = await inference_run(
        "team_a", "team_b", count=2, policy_a="max_power", policy_b="max_power"
    )
    nat = natures(catalog)
    sets = {h.species_id: h for h in parse_team_sets(
        resolve_team(settings.teams_dir, "team_a").text, catalog)}  # fmt: skip
    seen_mega = 0
    for d in read_jsonl(run_dir / "decisions.jsonl"):
        if d["player"] != "a":
            continue
        for p in d["observation"]["self"]["party"]:
            forme = catalog.species_from_details(p["details"])
            base = catalog.get_species(forme.base_species).id
            h = sets[base]
            st = compute_stats(forme.base_stats, h.stat_points, nat[h.nature_id])
            assert p["max_hp"] in (st[0], None) or p["fainted"]
            assert [p["stats"][s] for s in ("atk", "def", "spa", "spd", "spe")] == list(st[1:])
            seen_mega += forme.is_mega
    assert seen_mega > 0


async def test_parallel_battles_fresh_state_and_public_facts(inference_run):
    """Concurrent battles: every battle-side starts from a fresh belief, beliefs only
    move forward in protocol order, revealed facts agree with the true team (team
    file read here for checking only) and the policy still acts legally."""
    result, run_dir, inf_dir, catalog, _ = await inference_run(
        EVAL_DIR / "eval_e.txt", EVAL_DIR / "eval_a.txt", count=4, concurrency=2
    )
    assert all(r.error is None and r.invalid_action_count == 0 for r in result.records)
    battles = {b["battle_id"]: b for b in read_jsonl(run_dir / "battles.jsonl")}
    assert len(battles) == 4
    assert all(b["sides"][s]["inference_error"] is None for b in battles.values() for s in "ab")

    def sets(name: str) -> dict:
        text = (EVAL_DIR / name).read_text()
        return {h.species_id: h for h in parse_team_sets(text, catalog)}

    # the opponent of player a is team_b (eval_a); of player b, team_a (eval_e)
    truth = {"a": sets("eval_a.txt"), "b": sets("eval_e.txt")}
    by_side: dict[tuple[str, str], list[dict]] = {}
    for r in read_jsonl(inf_dir / "beliefs.jsonl"):
        assert r["battle_id"] in battles
        by_side.setdefault((r["battle_id"], r["player"]), []).append(r)
    assert len(by_side) == 8
    for (bid, player), recs in by_side.items():
        first, last = recs[0], recs[-1]
        assert first["belief_version"] == 1 and first["turn"] == 0
        assert all(not any(m["facts"]["moves"]) and m["facts"]["item"] is None
                   for m in first["belief"]["pokemon"].values())  # fmt: skip
        idx = [r["protocol_index"] for r in recs]
        assert idx == sorted(idx)
        assert last["decision_seq"] is None  # battle-end record
        opp = "b" if player == "a" else "a"
        opp_selected = {to_id(s) for s in battles[bid][f"selected_team_{opp}"]}
        sel = last["belief"]["selection"]
        assert not sel["contradiction"]
        assert set(sel["revealed"]) <= opp_selected
        for key, mon in last["belief"]["pokemon"].items():
            facts, true_set = mon["facts"], truth[player][key]
            assert set(facts["moves"]) <= set(true_set.move_ids or ())
            assert facts["ability"] in (None, true_set.ability_id)
    for r in read_jsonl(run_dir / "decisions.jsonl"):
        assert "belief" not in r["observation"] and "inference" not in r["observation"]
