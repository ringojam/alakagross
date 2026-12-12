"""Observation built by replaying a recorded player-perspective protocol log.

The fixture is p1's view of a real battle on the pinned server. At every
request we rebuild the observation exactly as ChampionsPlayer does and check
that the opponent section only contains information revealed so far.
"""

from __future__ import annotations

import json
import logging
import re

import pytest
from poke_env.battle import Battle
from poke_env.player import Player

from decision_ai.battle.actions import RequestKind, request_kind
from decision_ai.battle.observation import build_observation
from decision_ai.battle.player import _slotless
from tests.conftest import FIXTURES

OPP_KEYS = {
    "ident", "species", "details", "level", "hp_fraction", "status", "fainted", "active",
    "boosts", "revealed_moves", "revealed_item", "revealed_ability", "is_mega",
}  # fmt: skip


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def replay(lines: list[str]):
    """Yield (protocol_prefix, request, observation) at each request, like the Player."""
    username = next(line.split("|")[3] for line in lines if line.startswith("|player|p1|"))
    battle = Battle("battle-fixture", username, logging.getLogger("fixture"), gen=9,
                    infer_abilities=False)  # fmt: skip
    details: dict[str, str] = {}
    megas: set[str] = set()
    for i, line in enumerate(lines):
        msg = line.split("|")
        if len(msg) < 2:
            continue
        kind = msg[1]
        if kind in ("switch", "drag", "detailschange", "replace") and len(msg) > 3:
            details[_slotless(msg[2])] = msg[3]
        if kind == "-mega":
            megas.add(_slotless(msg[2]))
        if kind == "request":
            if msg[2]:
                req = json.loads("|".join(msg[2:]))
                battle.parse_request(req)
                if request_kind(req) is not RequestKind.WAIT:
                    yield lines[: i + 1], req, build_observation(battle, req, details, megas)
        elif kind == "win":
            battle.won_by(msg[2])
        elif kind == "tie":
            battle.tied()
        elif kind in Player.MESSAGES_TO_IGNORE or kind in ("error", "bigerror"):
            continue
        else:
            battle.parse_message(msg)


@pytest.fixture(scope="module")
def snapshots(champions_data):
    lines = (FIXTURES / "battle_p1_view.log").read_text().splitlines()
    snaps = list(replay(lines))
    assert len(snaps) > 10
    return snaps


def test_own_side_matches_request(snapshots):
    for _, req, obs in snapshots:
        party = obs["self"]["party"]
        assert [p["ident"] for p in party] == [m["ident"] for m in req["side"]["pokemon"]]


def test_after_team_preview_only_three_own_pokemon(snapshots):
    kinds = [request_kind(req) for _, req, _ in snapshots]
    assert kinds[0] is RequestKind.TEAM_PREVIEW
    assert len(snapshots[0][2]["self"]["party"]) == 6
    for _, _req, obs in snapshots[1:]:
        assert len(obs["self"]["party"]) == 3


def test_opponent_section_is_whitelisted(snapshots):
    for _, _, obs in snapshots:
        for mon in obs["opponent"]["revealed"]:
            assert set(mon) == OPP_KEYS
        expected = {"preview_species", "revealed", "side_conditions", "used_mega"}
        assert set(obs["opponent"]) == expected


def assert_only_revealed(prefix: list[str], obs: dict, dex: dict) -> int:
    """Fail if the opponent section holds a move/item/ability not yet revealed.

    Returns how many revealed attributes were checked.
    """
    public = [line for line in prefix if not line.startswith("|request|")]
    opp_role = "p2" if obs["player_role"] == "p1" else "p1"
    used: dict[str, set[str]] = {}
    for line in prefix:
        m = line.split("|")
        if len(m) > 3 and m[1] == "move" and m[2].startswith(f"{opp_role}a:"):
            used.setdefault(m[2].split(": ", 1)[1], set()).add(to_id(m[3]))
    checked = 0
    for mon in obs["opponent"]["revealed"]:
        if mon["ident"] is None:  # team-preview-only entry: species/level only
            assert mon["revealed_moves"] == [] and mon["revealed_item"] is None, mon
            continue
        name = mon["ident"].split(": ", 1)[1]
        # public lines that mention this opponent Pokémon
        text = to_id("\n".join(ln for ln in public if f"{opp_role}a: {name}" in ln))
        assert set(mon["revealed_moves"]) <= used.get(name, set()), mon
        checked += len(mon["revealed_moves"])
        item = mon["revealed_item"]
        if item:
            assert item in text, (item, mon)
            checked += 1
        ability = mon["revealed_ability"]
        if ability:
            forme = to_id((mon["details"] or mon["species"]).split(",")[0])
            sole = [to_id(a) for a in dex.get(forme, {}).get("abilities", {}).values()]
            assert ability in text or sole == [ability], mon
            checked += 1
    return checked


def test_opponent_moves_items_abilities_were_revealed(snapshots, champions_data):
    checked = sum(assert_only_revealed(p, obs, champions_data.pokedex) for p, _, obs in snapshots)
    assert checked > 50  # the check actually exercised revealed information


def test_leak_check_detects_injected_hidden_info(snapshots, champions_data):
    import copy

    prefix, _, obs = snapshots[3]
    tampered = copy.deepcopy(obs)
    target = next(m for m in tampered["opponent"]["revealed"] if m["ident"])
    target["revealed_moves"].append("swordsdance")  # never used by the opponent
    with pytest.raises(AssertionError):
        assert_only_revealed(prefix, tampered, champions_data.pokedex)
    tampered = copy.deepcopy(obs)
    target = next(m for m in tampered["opponent"]["revealed"] if m["ident"])
    target["revealed_item"] = "choicescarf"
    with pytest.raises(AssertionError):
        assert_only_revealed(prefix, tampered, champions_data.pokedex)


def test_mega_tracked_from_protocol(snapshots):
    last = snapshots[-1][2]
    text_megas = [m for m in last["opponent"]["revealed"] if m["is_mega"]]
    assert text_megas, "fixture battle contains an opponent mega evolution"
    assert all("-Mega" in m["details"] for m in text_megas)
