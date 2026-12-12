"""Dataset builder / validation / splitting on synthetic run directories."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from decision_ai.datasets import schema
from decision_ai.datasets.builder import build
from decision_ai.datasets.splitting import (
    assign_groups,
    battle_key,
    check_disjoint,
    split_for_battle,
)
from decision_ai.datasets.validation import find_forbidden_keys, row_problems, validate

MOVE1 = {"type": "move", "slots": [1], "mega": "", "label": "earthquake", "command": "/x"}
MOVE2 = {"type": "move", "slots": [2], "mega": "", "label": "dragonclaw", "command": "/y"}
SWITCH = {"type": "switch", "slots": [2], "mega": "", "label": "Rotom", "command": "/z"}


def obs_v2() -> dict:
    return {
        "version": 2, "turn": 1, "player_role": "p1",
        "self": {"party": [], "active": None, "bench_available": [], "fainted_count": 0,
                 "side_conditions": {}, "used_mega": False, "switch_turns": []},
        "opponent": {"preview_species": [], "revealed": [{
            "ident": "p2: Kingambit", "species": "kingambit", "details": "Kingambit, L50",
            "level": 50, "hp_fraction": 1.0, "status": None, "fainted": False, "active": True,
            "boosts": {}, "volatiles": [], "revealed_moves": [], "revealed_item": None,
            "revealed_ability": None, "derived_ability": None,
            "derived_types": ["Dark", "Steel"], "is_mega": False, "last_move": None}],
            "unrevealed_slots": 2, "fainted_count": 0, "side_conditions": {},
            "used_mega": False},
        "field": {"weather": {}, "fields": {}, "trick_room": False},
    }  # fmt: skip


def obs_v1() -> dict:
    """Phase 0 observation shape (version 1): no v2 fields."""
    return {
        "version": 1, "turn": 1, "player_role": "p1",
        "self": {"party": [], "active": None, "side_conditions": [], "used_mega": False},
        "opponent": {"preview_species": [], "revealed": [{
            "ident": "p2: Kingambit", "species": "kingambit", "details": "Kingambit, L50",
            "level": 50, "hp_fraction": 1.0, "status": None, "fainted": False, "active": True,
            "boosts": {}, "revealed_moves": [], "revealed_item": None,
            "revealed_ability": None, "is_mega": False}],
            "side_conditions": [], "used_mega": False},
        "field": {"weather": [], "fields": []},
    }  # fmt: skip


def decision(battle_id, player, seq, action, *, kind="move", obs=None, phase0=False, **extra):
    d = {
        "run_id": "run-x", "battle_id": battle_id, "player": player, "username": "u",
        "seq": seq, "turn": seq, "request_kind": kind, "rqid": seq,
        "observation": obs or obs_v2(),
        "legal_actions": [] if kind == "team_preview" else [MOVE1, MOVE2, SWITCH],
        "action": action, "decision_time_ms": 0.1, "protocol_index": 10 + seq,
        "timestamp": "t", "debug": {"secret": "opponent request"},
    }  # fmt: skip
    if not phase0:
        d.update(server_rejected=False, rejection=None, policy_info={"scores": {"x": 1}})
    d.update(extra)
    return d


def battle(battle_id, winner, *, error=None, invalid=0) -> dict:
    return {"run_id": "run-x", "battle_id": battle_id, "winner": winner, "error": error,
            "invalid_action_count": invalid, "turn_count": 5}  # fmt: skip


def write_run(root: Path, name: str, battles: list[dict], decisions: list[dict], *, phase0=False):
    d = root / name
    d.mkdir(parents=True)
    meta = {"run_id": "run-x", "format_id": "gen9championsbssregmd", "showdown_commit": "c",
            "policy_a": "random", "policy_b": "tactical",
            "team_a": {"path": "team_a.txt", "sha256": "ha"},
            "team_b": {"path": "team_b.txt", "sha256": "hb"}}  # fmt: skip
    if not phase0:
        meta.update(policy_config_hash_a="pa", policy_config_hash_b="pb")
    for b in battles + decisions:
        b["run_id"] = name
    meta["run_id"] = name
    (d / "run_meta.json").write_text(json.dumps(meta))
    (d / "battles.jsonl").write_text("".join(json.dumps(b) + "\n" for b in battles))
    (d / "decisions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in decisions))
    return d


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def all_rows(out: Path) -> list[dict]:
    return [r for s in ("train", "val", "test") for r in read(out / f"{s}.jsonl")]


@pytest.fixture
def run_dir(tmp_path):
    battles = [
        battle("b1", "a"),
        battle("b2", "b"),
        battle("b3", "tie"),
        battle("b4", None, error="timeout after 300s"),
        battle("b5", "a", invalid=1),
    ]
    decisions = []
    for b in ("b1", "b2", "b3", "b4", "b5"):
        for p in ("a", "b"):
            decisions.append(decision(b, p, 0, {"type": "team", "slots": [1, 2, 3], "mega": "",
                                                "label": "x"}, kind="team_preview"))  # fmt: skip
            decisions.append(decision(b, p, 1, MOVE2))
            decisions.append(decision(b, p, 2, SWITCH))
    decisions.append(decision("b1", "a", 3, {**MOVE1, "slots": [4]}))  # not legal
    decisions.append(decision("b2", "b", 3, SWITCH, server_rejected=True,
                              rejection="[Unavailable choice] Can't switch: trapped"))  # fmt: skip
    decisions.append(decision("b9", "a", 1, MOVE1))  # no battle record
    decisions.append(decision("b1", "a", 1, MOVE2))  # duplicate key
    return write_run(tmp_path / "runs", "run-x", battles, decisions)


def test_outcome_perspective():
    assert schema.outcome_for("a", "a") == "win"
    assert schema.outcome_for("a", "b") == "loss"
    assert schema.outcome_for("tie", "b") == "tie"
    assert schema.outcome_for(None, "a") is None


def test_build_rows_labels_and_perspective(run_dir, tmp_path):
    out = tmp_path / "ds"
    manifest = build([run_dir], out, seed=3)
    rows = all_rows(out)
    assert len(rows) == 3 * 2 * 2  # b1..b3, both players, 2 decisions each
    for r in rows:
        assert set(r) == set(schema.META_FIELDS) | {"input", "label"}
        lab = r["label"]
        legal = r["input"]["legal_actions"]
        assert legal[lab["selected_action_index"]] == lab["selected_action"]
        assert "command" not in lab["selected_action"]
        assert r["policy_id"] == {"a": "random", "b": "tactical"}[r["player"]]
        assert r["team_hash"] == {"a": "ha", "b": "hb"}[r["player"]]
    by = {(r["battle_id"], r["player"]): r["label"]["terminal_value"] for r in rows}
    assert by[("b1", "a")] == 1.0 and by[("b1", "b")] == 0.0
    assert by[("b2", "a")] == 0.0 and by[("b2", "b")] == 1.0
    assert by[("b3", "a")] == 0.5 and by[("b3", "b")] == 0.5
    assert manifest["counts"]["team_preview_decisions_excluded"] == 10
    assert manifest["counts"]["rows_total"] == 12


def test_abnormal_records_are_quarantined_with_reasons(run_dir, tmp_path):
    out = tmp_path / "ds"
    manifest = build([run_dir], out)
    q = manifest["counts"]["quarantined"]
    assert q == {
        "battle_failed": 4, "battle_has_invalid_choice": 4, "action_not_in_legal": 1,
        "server_rejected": 1, "no_battle_record": 1, "duplicate": 1,
    }  # fmt: skip
    reasons = {r["reason"] for r in read(out / "quarantine.jsonl")}
    assert reasons == set(q)
    assert {r["battle_id"] for r in all_rows(out)} == {"b1", "b2", "b3"}


def test_no_hidden_or_post_decision_data_in_inputs(run_dir, tmp_path):
    out = tmp_path / "ds"
    build([run_dir], out)
    for r in all_rows(out):
        assert find_forbidden_keys(r["input"]) == []
        text = json.dumps(r)
        assert "opponent request" not in text  # debug field dropped
        assert "policy_info" not in text and "decision_time_ms" not in text
    bad = all_rows(out)[0]
    bad["input"]["observation"]["debug"] = {"x": 1}
    assert any("forbidden" in p for p in row_problems(bad))
    bad = all_rows(out)[0]
    bad["input"]["observation"]["opponent"]["revealed"][0]["moves"] = ["swordsdance"]
    assert any("opponent keys" in p for p in row_problems(bad))


def test_validate_ok_and_detects_tampering(run_dir, tmp_path):
    out = tmp_path / "ds"
    build([run_dir], out, seed=1)
    rep = validate(out)
    assert rep["ok"], rep["problems"]
    assert rep["battle_overlap"] == []
    # move one battle's row into another split -> overlap + manifest mismatch
    rows = read(out / "train.jsonl") + read(out / "val.jsonl") + read(out / "test.jsonl")
    target = next(s for s in ("val", "test", "train") if read(out / f"{s}.jsonl"))
    victim = read(out / f"{target}.jsonl")[0]
    other = next(s for s in ("train", "val", "test") if s != target)
    with open(out / f"{other}.jsonl", "a") as f:
        f.write(json.dumps(victim) + "\n")
    rep = validate(out)
    assert not rep["ok"] and rep["battle_overlap"]
    assert len(rows) == 12


def test_battle_split_is_deterministic_and_whole(tmp_path):
    keys = [battle_key("run", f"b{i}") for i in range(2000)]
    s1 = [split_for_battle(k, 7) for k in keys]
    assert s1 == [split_for_battle(k, 7) for k in keys]
    frac = {s: s1.count(s) / len(s1) for s in ("train", "val", "test")}
    assert frac["train"] == pytest.approx(0.8, abs=0.03)
    assert frac["val"] == pytest.approx(0.1, abs=0.02)
    assert s1 != [split_for_battle(k, 8) for k in keys]
    by = {s: [k for k, x in zip(keys, s1, strict=True) if x == s] for s in ("train", "val", "test")}
    assert check_disjoint(by) == []


def test_team_split_keeps_combinations_apart():
    sizes = {f"g{i}": 100 + i for i in range(10)}
    out = assign_groups(sizes, seed=0)
    assert set(out) == set(sizes)
    assert set(out.values()) == {"train", "val", "test"}
    train = sum(sizes[g] for g, s in out.items() if s == "train") / sum(sizes.values())
    assert 0.6 < train < 0.9
    # few, unequal groups: every split still gets one when possible
    few = assign_groups({"big": 340, "mid": 100, "small": 60}, seed=0)
    assert sorted(few.values()) == ["test", "train", "val"] and few["big"] == "train"
    assert set(assign_groups({"x": 5, "y": 5}, seed=0).values()) <= {"train", "val", "test"}


def test_team_split_build(tmp_path):
    runs = tmp_path / "runs"
    for i in range(5):
        r = write_run(runs, f"run-{i}", [battle("b1", "a")],
                      [decision("b1", "a", 1, MOVE1), decision("b1", "b", 1, MOVE2)])  # fmt: skip
        meta = json.loads((r / "run_meta.json").read_text())
        meta["team_a"]["sha256"] = f"t{i}"
        (r / "run_meta.json").write_text(json.dumps(meta))
    out = tmp_path / "ds"
    manifest = build([runs], out, split="team", seed=0)  # parent dir: runs are merged
    assert len(manifest["sources"]) == 5
    rep = validate(out)
    assert rep["ok"], rep["problems"]
    assert rep["team_group_overlap"] == []


def test_phase0_observation_version_1_is_kept_as_is(tmp_path):
    runs = tmp_path / "runs"
    v1 = obs_v1()
    r = write_run(runs, "phase0", [battle("b1", "b")],
                  [decision("b1", "a", 1, MOVE1, obs=v1, phase0=True)], phase0=True)  # fmt: skip
    out = tmp_path / "ds"
    manifest = build([r], out)
    rows = all_rows(out)
    assert len(rows) == 1
    row = rows[0]
    assert row["observation_version"] == 1
    assert row["input"]["observation"] == v1  # no back-filled v2 fields
    assert row["policy_config_hash"] is None  # not recorded in Phase 0: stays unknown
    assert row["label"]["terminal_value"] == 0.0
    assert manifest["counts"]["observation_versions"] == {"1": 1}
    assert validate(out)["ok"]


def test_build_refuses_non_empty_output(run_dir, tmp_path):
    out = tmp_path / "ds"
    out.mkdir()
    (out / "x").write_text("keep")
    with pytest.raises(FileExistsError):
        build([run_dir], out)


def test_source_logs_untouched(run_dir, tmp_path):
    before = {p.name: p.read_bytes() for p in run_dir.iterdir()}
    build([run_dir], tmp_path / "ds")
    assert {p.name: p.read_bytes() for p in run_dir.iterdir()} == before
