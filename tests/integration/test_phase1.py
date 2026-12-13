"""Phase 1 integration tests against the live local Showdown server."""

from __future__ import annotations

import dataclasses
import json
import re

import pytest

from decision_ai.agents.base import DecisionContext, FixedSelectionMixin, Policy
from decision_ai.agents.registry import POLICY_NAMES, make_policy
from decision_ai.battle.actions import Action, ActionType
from decision_ai.datasets.builder import build
from decision_ai.datasets.validation import validate
from decision_ai.evaluation import report
from decision_ai.evaluation.tournament import EvaluationSpec, evaluation_meta, run_evaluation
from decision_ai.recording.records import RunWriter, read_jsonl
from decision_ai.runner import RunConfig, new_run_id, run_battles
from decision_ai.teams import load_registry, resolve_team
from tests.integration.conftest import MegaFirstPolicy, decisions, protocol

pytestmark = pytest.mark.integration


class AlwaysSwitchPolicy(FixedSelectionMixin, Policy):
    """Switches whenever a switch is offered (to hit hidden trapping on purpose)."""

    name = "always_switch"

    def choose(self, ctx: DecisionContext) -> Action:
        switches = [a for a in ctx.legal_actions if a.type is ActionType.SWITCH]
        return (switches or list(ctx.legal_actions))[0]


class StatusFirstPolicy(FixedSelectionMixin, Policy):
    """Uses a support move of the given kinds whenever one is legal (to exercise
    status conditions and hazards on purpose)."""

    name = "status_first"
    kinds = ("inflict_status",)

    def choose(self, ctx: DecisionContext) -> Action:
        from decision_ai.champions.catalog import get_catalog
        from decision_ai.champions.data import installed_export_root
        from decision_ai.champions.mechanics import classify_move

        cat = get_catalog(installed_export_root())
        status = [
            a for a in ctx.legal_actions
            if a.type is ActionType.MOVE and not a.mega and cat.has_move(a.label)
            and classify_move(cat.get_move(a.label)).kind.value in self.kinds
        ]  # fmt: skip
        moves = [a for a in ctx.legal_actions if a.type is ActionType.MOVE]
        return (status or moves or list(ctx.legal_actions))[0]


class HazardFirstPolicy(StatusFirstPolicy):
    name = "hazard_first"
    kinds = ("hazard", "inflict_status")
    selection = (4, 5, 1)  # team_b: Glimmora (Stealth Rock, Spikes) leads


@pytest.fixture
def battle_run(settings, tmp_path):
    async def _run(policy_a, policy_b, *, team_a="team_a", team_b="team_b", count=4,
                   concurrency=2, explain=False):  # fmt: skip
        ta = resolve_team(settings.teams_dir, team_a)
        tb = resolve_team(settings.teams_dir, team_b)

        def factory(p):
            if isinstance(p, str):
                return lambda: make_policy(p, (1, 2, 3), explain=explain)
            return p

        cfg = RunConfig(
            count=count, concurrency=concurrency, seed=11, ws_url=settings.ws_url,
            format_id=settings.format_id, team_a=ta, team_b=tb, policy_a=factory(policy_a),
            policy_b=factory(policy_b), run_id=new_run_id("itest"),
            showdown_commit=settings.showdown_commit, timeout_s=120.0, save_protocol=True,
            max_turns=None,  # scripted policies (e.g. "first move") need not finish in 20 turns
        )  # fmt: skip
        writer = RunWriter(tmp_path / "runs" / cfg.run_id)
        try:
            from decision_ai.runner import run_meta

            writer.write_meta(run_meta(cfg))
            result = await run_battles(cfg, writer)
        finally:
            writer.close()
        return result, writer.run_dir

    return _run


def assert_clean(result) -> None:
    for rec in result.records:
        assert rec.error is None, rec.error
        assert rec.winner in ("a", "b", "tie")
        assert rec.invalid_action_count == 0


def assert_actions_legal(run_dir) -> list[dict]:
    ds = decisions(run_dir)
    for d in ds:
        if d["request_kind"] == "team_preview":
            continue
        keys = [(a["type"], a["slots"], a["mega"]) for a in d["legal_actions"]]
        assert (d["action"]["type"], d["action"]["slots"], d["action"]["mega"]) in keys
    return ds


# --------------------------------------------------------------- every AI
@pytest.mark.parametrize("policy", POLICY_NAMES)
async def test_each_policy_plays_legal_battles(battle_run, policy):
    result, run_dir = await battle_run(policy, "random", explain=True)
    assert_clean(result)
    ds = assert_actions_legal(run_dir)
    assert all(r.player_a == policy for r in result.records)
    mine = [d for d in ds if d["player"] == "a" and d["request_kind"] == "move"]
    assert mine
    if policy != "random":
        assert all(d["policy_info"] is not None for d in mine if d["policy_info"] is not None)
        assert all(r.mega_evolved_a for r in result.records)  # rule "always"
        megas = [d for d in mine if d["action"]["mega"]]
        assert len(megas) == len(result.records)  # exactly one mega per battle


async def test_forced_switch_by_rule_based_policies(battle_run):
    result, run_dir = await battle_run("tactical", "type_aware", count=6, concurrency=3)
    assert_clean(result)
    ds = assert_actions_legal(run_dir)
    forced = [d for d in ds if d["request_kind"] == "force_switch"]
    assert forced and all(d["action"]["type"] == "switch" for d in forced)
    assert {d["player"] for d in forced} == {"a", "b"}


# --------------------------------------------------------------- teams
async def test_all_registered_teams_battle(battle_run, settings):
    registry = load_registry(settings.teams_dir)
    assert len(registry) >= 6
    names = sorted(registry)
    for t1, t2 in zip(names, names[1:] + names[:1], strict=True):
        result, run_dir = await battle_run("tactical", "random", team_a=t1, team_b=t2, count=2)
        assert_clean(result)
        assert_actions_legal(run_dir)
        sel = registry[t1].selection
        rec = result.records[0]
        species = [registry[t1].team.species[s - 1] for s in sel]
        assert rec.selected_team_a == species
        assert rec.sides["a"]["team"] == t1 and rec.sides["b"]["team"] == t2


# ------------------------------------------- status / support / field observed
def _last_hp(lines: list[str], ident: str) -> float | None:
    hp = None
    for ln in lines:
        m = ln.split("|")
        if len(m) > 3 and m[1] in ("switch", "drag", "-damage", "-heal", "-sethp") and \
                m[2].split(": ")[1:] == [ident]:  # fmt: skip
            cond = m[4] if m[1] in ("switch", "drag") else m[3]
            cur = cond.split()[0]
            if "/" in cur:
                a, b = cur.split("/")
                # the max part may carry an HP-bar colour suffix ("20/100y")
                hp = int(a) / int(re.sub(r"[^0-9]", "", b))
            elif cur == "0":
                hp = 0.0
    return hp


async def test_status_support_and_observation_protocol_consistency(battle_run):
    # hazards (Stealth Rock, Spikes x3) vs a side that uses Toxic / Will-O-Wisp when it can
    result, run_dir = await battle_run(HazardFirstPolicy, StatusFirstPolicy, team_a="team_b",
                                       team_b="team_a", count=6, concurrency=3)  # fmt: skip
    assert_clean(result)
    ds = assert_actions_legal(run_dir)
    seen_status = seen_side = seen_layers = 0
    for d in ds:
        if d["request_kind"] == "team_preview":
            continue
        obs = d["observation"]
        prefix = protocol(run_dir, d["battle_id"], d["player"])[: d["protocol_index"]]
        opp_role = "p2" if obs["player_role"] == "p1" else "p1"
        # opponent HP fraction == last public HP of that Pokémon
        for mon in obs["opponent"]["revealed"]:
            if mon["ident"] is None:
                continue
            hp = _last_hp(prefix, mon["ident"].split(": ", 1)[1])
            if hp is not None:
                assert mon["hp_fraction"] == pytest.approx(hp, abs=0.011), (mon, hp)
            if mon["status"]:
                seen_status += 1
                name = mon["ident"].split(": ", 1)[1]
                assert any(ln.startswith(f"|-status|{opp_role}a: {name}|") for ln in prefix)
        # side conditions == -sidestart minus -sideend in the protocol
        for who, role in (("self", obs["player_role"]), ("opponent", opp_role)):
            sc = obs[who]["side_conditions"]
            for name, v in sc.items():
                seen_side += 1
                starts = [ln for ln in prefix if ln.startswith(f"|-sidestart|{role}: ")
                          and re.sub(r"[^a-z]", "", ln.split("|")[3].lower().replace("move", ""))
                          == name]  # fmt: skip
                assert starts, (name, role)
                if name in ("spikes", "toxicspikes"):
                    seen_layers += 1
                    ends = [ln for ln in prefix if ln.startswith(f"|-sideend|{role}: ")
                            and name in ln.lower().replace(" ", "")]  # fmt: skip
                    assert v["layers"] <= len(starts), (name, v, len(starts))
                    if not ends:
                        assert v["layers"] == len(starts)
    assert seen_status > 0, "no status condition was observed"
    assert seen_side > 0, "no side condition was observed"
    assert seen_layers > 0, "no layered hazard was observed"


async def test_support_moves_are_used(battle_run):
    result, run_dir = await battle_run("tactical", "random", team_a="team_f", team_b="team_c",
                                       count=6, concurrency=3)  # fmt: skip
    assert_clean(result)
    ds = assert_actions_legal(run_dir)
    used = {d["action"]["label"] for d in ds if d["player"] == "a"}
    assert used & {"recover", "moonlight", "roost", "rest"}, used
    assert used & {"toxic", "thunderwave", "saltcure", "toxicspikes", "spikes"}, used
    assert used & {"protect", "banefulbunker"}, used


# ---------------------------------------- hidden trapping (maybeTrapped) on purpose
async def test_maybe_trapped_rejection_is_recorded_and_redecided(battle_run):
    # A: Mega Gengar (Shadow Tag) leads and evolves on turn 1. B always tries to switch:
    # B's request shows maybeTrapped (the trap is hidden), the server rejects the switch.
    result, run_dir = await battle_run(MegaFirstPolicy, AlwaysSwitchPolicy, team_a="team_d",
                                       team_b="team_c", count=3, concurrency=1)  # fmt: skip
    assert_clean(result)
    ds = decisions(run_dir)
    rejected = [d for d in ds if d["server_rejected"]]
    assert rejected, "expected at least one [Unavailable choice] rejection"
    assert sum(r.unavailable_choice_count for r in result.records) == len(rejected)
    for d in rejected:
        assert d["player"] == "b" and d["action"]["type"] == "switch"
        assert d["observation"]["self"]["active"]["maybe_trapped"] is True
        assert d["rejection"].startswith("[Unavailable choice] Can't switch")
        nxt = next(x for x in ds if x["battle_id"] == d["battle_id"] and x["player"] == "b"
                   and x["seq"] == d["seq"] + 1)  # fmt: skip
        assert nxt["turn"] == d["turn"]
        assert nxt["observation"]["self"]["active"]["trapped"] is True
        assert all(a["type"] == "move" for a in nxt["legal_actions"])
        assert not nxt["server_rejected"]
    # rejections are not invalid choices
    assert all(r.invalid_action_count == 0 for r in result.records)


# ---------------------------------------------------------- parallel / evaluation
async def test_parallel_rule_based(battle_run):
    result, run_dir = await battle_run("tactical", "max_power", count=16, concurrency=4)
    assert_clean(result)
    assert len({r.battle_id for r in result.records}) == 16
    assert_actions_legal(run_dir)


async def test_small_round_robin_and_dataset(settings, tmp_path):
    settings = dataclasses.replace(settings, output_dir=tmp_path)
    spec = EvaluationSpec(
        policies=["random", "max_power"],
        team_pairs=[("team_a", "team_b")],
        count_per_assignment=2,
        concurrency=2,
        evaluation_id="itest-eval",
    )
    res = await run_evaluation(settings, spec)
    # 3 pairs (incl. 2 self-pairs) x 4 assignments x 2 battles
    assert len(res.matches) == 24
    assert all(m["ok"] for m in res.matches)
    out = tmp_path / "evaluations" / spec.evaluation_id
    metrics = report.write(out, evaluation_meta(settings, res), res.matches)
    assert metrics["failures"]["count"] == 0
    for name in ("evaluation_meta.json", "matches.jsonl", "matchup_matrix.csv",
                 "matchup_details.csv", "ratings.csv", "metrics.json", "report.md"):  # fmt: skip
        assert (out / name).exists()
    meta = json.loads((out / "evaluation_meta.json").read_text())
    run_ids = {r["run_id"] for r in meta["runs"]}
    assert run_ids == {m["run_id"] for m in read_jsonl(out / "matches.jsonl")}
    # team swap: each policy played both teams
    teams = {(m["x"]["policy"], m["x"]["team"]) for m in res.matches}
    assert {("random", "team_a"), ("random", "team_b")} <= teams
    # dataset from the evaluation's runs
    ds_dir = tmp_path / "dataset"
    manifest = build([tmp_path / "runs"], ds_dir, seed=0)
    assert manifest["counts"]["rows_total"] > 0
    assert {s["run_id"] for s in manifest["sources"]} == run_ids
    rep = validate(ds_dir)
    assert rep["ok"], rep["problems"]
