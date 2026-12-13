"""Integration tests against the live local Showdown server (docker compose).

Numbers refer to the Phase 0H minimum test list.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from decision_ai.battle.actions import RequestKind
from decision_ai.recording.records import read_jsonl
from decision_ai.runner import PlayerPair, run_one
from decision_ai.showdown.client import ShowdownClient, handshake
from tests.integration.conftest import (
    MegaFirstPolicy,
    MovesOnlyPolicy,
    SwitchFirstTurnPolicy,
    decisions,
    protocol,
)

pytestmark = pytest.mark.integration


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


# 1. Showdown is up / 3. format exists
async def test_01_03_showdown_up_and_format_listed(settings):
    hs = await handshake(settings.ws_url)
    assert hs.connected
    assert hs.formats.get("gen9championsbssregmd") == "[Gen 9 Champions] BSS Reg M-D"


# 2. WebSocket connection + guest login (no authentication server involved)
async def test_02_websocket_guest_login(settings):
    async with ShowdownClient(settings.ws_url) as client:
        await client.login_guest("itestlogin")


# 5. Team legality (server-side Team Validator), plus negative control
async def test_05_team_legality(settings, teams_dir):
    from decision_ai.teams import load_default_teams

    async with ShowdownClient(settings.ws_url) as client:
        await client.login_guest("itestvalid")
        for team in load_default_teams(teams_dir):
            ok, msg = await client.validate_team(team.packed, settings.format_id)
            assert ok, msg
        bad = load_default_teams(teams_dir)[0].packed.replace("haze", "scald", 1)
        ok, msg = await client.validate_team(bad, settings.format_id)
        assert not ok and "can't learn Scald" in msg


# 6. Six registered, exactly three selected and battling; 11. win/loss
async def test_06_11_three_of_six_and_result(make_cfg, run):
    result, run_dir = await run(make_cfg(count=2))
    for rec in result.records:
        assert rec.error is None, rec.error
        assert rec.invalid_action_count == 0
        assert rec.selected_team_a == ["Dragonite", "Gengar", "Toxapex"]
        assert rec.selected_team_b == ["Metagross", "Rotom-Wash", "Corviknight"]
        assert set(rec.active_participants_a) <= set(rec.selected_idents_a)
        assert set(rec.active_participants_b) <= set(rec.selected_idents_b)
        lines = protocol(run_dir, rec.battle_id, "a")
        assert "|teamsize|p1|3" in lines and "|teamsize|p2|3" in lines
        assert "|tier|[Gen 9 Champions] BSS Reg M-D" in lines
        # every post-preview request lists exactly the 3 brought Pokémon
        reqs = [json.loads(ln[len("|request|") :]) for ln in lines if ln.startswith("|request|{")]
        assert len(reqs[0]["side"]["pokemon"]) == 6 and reqs[0]["maxChosenTeamSize"] == 3
        for req in reqs[1:]:
            assert len(req["side"]["pokemon"]) == 3
        # result: protocol |win| line agrees with the record
        win = [ln for ln in lines if ln.startswith("|win|")]
        assert len(win) == 1
        winner_name = win[0].split("|")[2]
        expected = {rec.username_a: "a", rec.username_b: "b"}[winner_name]
        if rec.end_reason == "turn_limit":  # A closed the battle at the turn limit: a tie
            assert (expected, rec.winner, rec.turn_count) == ("b", "tie", 20)
        else:
            assert rec.winner == expected


# 7. Move selection
async def test_07_move_selection(make_cfg, run):
    result, run_dir = await run(make_cfg(MovesOnlyPolicy, MovesOnlyPolicy))
    rec = result.records[0]
    assert rec.error is None and rec.invalid_action_count == 0
    ds = [d for d in decisions(run_dir) if d["request_kind"] == "move"]
    assert ds and all(d["action"]["type"] == "move" for d in ds)
    lines = protocol(run_dir, rec.battle_id)
    for d in ds[:3]:
        assert d["action"] in d["legal_actions"]
    assert any(ln.startswith("|move|p1a:") for ln in lines)
    assert rec.voluntary_switch_count == 0


# 8. Voluntary switch
async def test_08_voluntary_switch(make_cfg, run):
    result, run_dir = await run(make_cfg(SwitchFirstTurnPolicy, MovesOnlyPolicy))
    rec = result.records[0]
    assert rec.error is None and rec.invalid_action_count == 0
    first_move_decision = next(
        d for d in decisions(run_dir) if d["player"] == "a" and d["request_kind"] == "move"
    )
    assert first_move_decision["action"]["type"] == "switch"
    target = first_move_decision["action"]["label"]  # species of the slot switched to
    lines = protocol(run_dir, rec.battle_id)
    turn1 = lines.index("|turn|1")
    turn2 = lines.index("|turn|2")
    switches = [ln for ln in lines[turn1:turn2] if ln.startswith("|switch|p1a:")]
    assert switches and switches[0].split("|")[3].startswith(target)
    assert rec.voluntary_switch_count >= 1


# 9. Forced switch after a faint
async def test_09_forced_switch(make_cfg, run):
    result, run_dir = await run(make_cfg(MovesOnlyPolicy, MovesOnlyPolicy, count=2))
    for rec in result.records:
        assert rec.error is None and rec.invalid_action_count == 0
        # the loser loses 3 Pokémon: the first two faints require forced switches
        assert rec.forced_switch_count >= 2
    forced = [d for d in decisions(run_dir) if d["request_kind"] == RequestKind.FORCE_SWITCH]
    assert forced
    for d in forced:
        assert d["action"]["type"] == "switch"
        assert all(a["type"] == "switch" for a in d["legal_actions"])
        slot = d["action"]["slots"][0]
        chosen = d["observation"]["self"]["party"][slot - 1]
        assert not chosen["active"] and not chosen["condition"].endswith("fnt")


# 10. Mega evolution (explicitly requested, both sides)
async def test_10_mega_evolution(make_cfg, run):
    result, run_dir = await run(make_cfg(MegaFirstPolicy, MegaFirstPolicy))
    rec = result.records[0]
    assert rec.error is None and rec.invalid_action_count == 0
    assert rec.mega_evolved_a and rec.mega_evolved_b
    ds = decisions(run_dir)
    first_a = next(d for d in ds if d["player"] == "a" and d["request_kind"] == "move")
    assert first_a["action"]["mega"] == "mega"
    assert first_a["observation"]["self"]["active"]["can_mega_evo"] is True
    lines = protocol(run_dir, rec.battle_id)
    assert "|-mega|p1a: Dragonite|Dragonite|Dragoninite" in lines
    assert "|-mega|p2a: Metagross|Metagross|Metagrossite" in lines
    assert any(ln.startswith("|detailschange|p1a: Dragonite|Dragonite-Mega") for ln in lines)
    # after mega evolving, the request no longer offers mega
    later = [d for d in ds if d["player"] == "a" and d["request_kind"] == "move"][1:]
    assert later and all(not a["mega"] for d in later for a in d["legal_actions"])
    # the opponent's mega is visible (publicly) in later observations
    assert any(
        m["is_mega"] and m["details"].startswith("Metagross-Mega")
        for d in later
        for m in d["observation"]["opponent"]["revealed"]
    )


# 12. Log saving (battles.jsonl / decisions.jsonl / protocol / HTML replay)
async def test_12_logs_saved(make_cfg, run):
    result, run_dir = await run(make_cfg(count=1, save_replays=True))
    rec = result.records[0]
    battles = read_jsonl(run_dir / "battles.jsonl")
    assert battles[0]["battle_id"] == rec.battle_id and battles[0]["error"] is None
    assert battles[0]["format_id"] == "gen9championsbssregmd"
    assert battles[0]["showdown_commit"] == rec.showdown_commit != "unknown"
    ds = decisions(run_dir)
    assert len(ds) == rec.action_count
    assert {d["battle_id"] for d in ds} == {rec.battle_id}
    for d in ds:
        assert d["action"] in d["legal_actions"] or d["request_kind"] == "team_preview"
        assert d["protocol_index"] > 0
    assert (run_dir / "protocol" / f"{rec.battle_id}.a.log").exists()
    assert (run_dir / "protocol" / f"{rec.battle_id}.b.log").exists()
    replays = list((run_dir / "replays").glob("*.html"))
    assert len(replays) == 2


# 13. Timeout: a player that never answers; battle is aborted, next battle works
async def test_13_timeout_and_recovery(make_cfg, tmp_path):
    from decision_ai.recording.records import RunWriter

    cfg = make_cfg(timeout_s=3.0)
    writer = RunWriter(tmp_path / "timeout")
    pair = PlayerPair(cfg, writer, worker=9, generation=0)
    await pair.wait_logged_in(30)
    never = asyncio.get_running_loop().create_future()
    pair.b.choose_move = lambda battle: never  # awaitable that never resolves
    t0 = asyncio.get_running_loop().time()
    rec, usable = await run_one(cfg, writer, pair, 0)
    assert asyncio.get_running_loop().time() - t0 < 15
    assert not usable
    assert rec.error and rec.error.startswith("timeout after 3s")
    stuck_tag = rec.battle_id
    await asyncio.sleep(1.0)
    # the forfeit reached the server: the stuck battle ended there. Both players
    # send /forfeit on abort, so whichever arrives first decides the (discarded) result.
    assert stuck_tag in pair.a.battles
    assert pair.a.battles[stuck_tag].finished
    await pair.close()

    fresh = PlayerPair(cfg, writer, worker=9, generation=1)
    await fresh.wait_logged_in(30)
    rec2, usable2 = await run_one(cfg, writer, fresh, 1)
    await fresh.close()
    writer.close()
    assert usable2 and rec2.error is None and rec2.winner in ("a", "b", "tie")


# 14. Parallel battles
async def test_14_parallel(make_cfg, run):
    result, _ = await run(make_cfg(count=12, concurrency=4))
    assert len(result.records) == 12
    assert all(r.error is None and r.invalid_action_count == 0 for r in result.records)
    ids = [r.battle_id for r in result.records]
    assert len(set(ids)) == 12
    assert len({r.username_a for r in result.records}) == 4  # 4 concurrent pairs


# 16. No hidden opponent information in observations (against the real team file)
async def test_16_no_hidden_info(make_cfg, run, teams_dir):
    from decision_ai.teams import load_default_teams

    result, run_dir = await run(make_cfg(count=2))
    _, team_b = load_default_teams(teams_dir)
    opp_sets = {s.split("|")[1] or s.split("|")[0]: s.split("|") for s in team_b.packed.split("]")}
    for rec in result.records:
        lines = protocol(run_dir, rec.battle_id, "a")
        for d in (d for d in decisions(run_dir) if d["player"] == "a"):
            if d["battle_id"] != rec.battle_id:
                continue
            seen = [ln for ln in lines[: d["protocol_index"]] if not ln.startswith("|request|")]
            for mon in d["observation"]["opponent"]["revealed"]:
                assert "stats" not in mon and "moves" not in mon
                for mv in mon["revealed_moves"]:
                    assert any(
                        ln.startswith("|move|p2a:") and to_id(ln.split("|")[3]) == mv for ln in seen
                    ), (mv, d["seq"])
            # stat points / natures of the opponent never appear anywhere in the observation
            blob = json.dumps(d["observation"]["opponent"])
            for fields in opp_sets.values():
                if len(fields) > 6 and fields[6]:
                    assert fields[6] not in blob  # packed stat points, e.g. "2,32,,,,32"
                if len(fields) > 5 and fields[5]:
                    assert fields[5].lower() not in blob.lower()  # nature
