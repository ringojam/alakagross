"""Observation v2 (Phase 1): new fields, provenance rules and protocol tracking."""

from __future__ import annotations

import logging

import pytest
from poke_env.battle import Battle

from decision_ai.battle.observation import (
    PublicTracker,
    _side_conditions,
    build_observation,
)
from decision_ai.champions.catalog import get_catalog
from tests.conftest import FIXTURES
from tests.unit.test_observation import replay


@pytest.fixture(scope="module")
def catalog(champions_data, export_dir):
    return get_catalog(export_dir)


@pytest.fixture(scope="module")
def snaps(catalog):
    lines = (FIXTURES / "battle_p1_view.log").read_text().splitlines()
    return list(replay(lines, catalog))


def feed(tracker: PublicTracker, *lines: str) -> None:
    for line in lines:
        tracker.on_message(line.split("|"))


def test_own_hp_and_types_from_request_and_catalog(snaps, catalog):
    for _, req, obs in snaps:
        for mon, raw in zip(obs["self"]["party"], req["side"]["pokemon"], strict=True):
            assert mon["condition"] == raw["condition"]
            assert mon["stats"] == raw["stats"]
            if not mon["fainted"]:
                assert mon["hp"] / mon["max_hp"] == pytest.approx(mon["hp_fraction"], abs=1e-4)
            else:
                assert mon["hp"] == 0 and mon["max_hp"]  # max HP kept from earlier requests
            forme = catalog.species_from_details(raw["details"])
            assert mon["types"] == list(forme.types)


def test_own_active_moves_pp_from_request(snaps):
    for _, req, obs in snaps:
        if not req.get("active"):
            assert obs["self"]["active"] is None
            continue
        moves = obs["self"]["active"]["moves"]
        assert [m["id"] for m in moves] == [m["id"] for m in req["active"][0]["moves"]]
        assert [m["pp"] for m in moves] == [m.get("pp") for m in req["active"][0]["moves"]]
        assert [m["maxpp"] for m in moves] == [m.get("maxpp") for m in req["active"][0]["moves"]]


def test_opponent_types_follow_public_forme(snaps, catalog):
    last = snaps[-1][2]
    for mon in last["opponent"]["revealed"]:
        forme = catalog.species_from_details(mon["details"])
        assert mon["derived_types"] == list(forme.types)
    mega = next(m for m in last["opponent"]["revealed"] if m["is_mega"])
    assert mega["derived_types"] == list(catalog.get_species("Metagross-Mega").types)


def test_opponent_ability_revealed_vs_derived(snaps):
    for _, _, obs in snaps:
        for mon in obs["opponent"]["revealed"]:
            if mon["species"] == "corviknight":  # three possible abilities, none announced
                assert mon["revealed_ability"] is None and mon["derived_ability"] is None
            if mon["species"] == "rotomwash":  # single ability: derived, not "revealed"
                assert mon["derived_ability"] == "levitate"


def test_mega_stone_revealed_only_after_mega(snaps):
    for prefix, _, obs in snaps:
        announced = any(line.startswith("|-mega|p2a: Metagross") for line in prefix)
        meta = next((m for m in obs["opponent"]["revealed"] if m["species"] == "metagross"), None)
        if meta is None:
            continue
        assert (meta["revealed_item"] == "metagrossite") == announced


def test_unrevealed_slots(snaps):
    for prefix, _, obs in snaps:
        seen = {line.split("|")[2].split(": ")[1] for line in prefix
                if line.startswith(("|switch|p2a:", "|drag|p2a:"))}  # fmt: skip
        expected = 3 - len(seen) if seen else None
        assert obs["opponent"]["unrevealed_slots"] == expected


def test_last_move_from_protocol(snaps):
    for prefix, _, obs in snaps:
        active = next((m for m in obs["opponent"]["revealed"] if m["active"]), None)
        if active is None or active["last_move"] is None:
            continue
        name = active["ident"].split(": ", 1)[1]
        used = [ln.split("|")[3] for ln in prefix if ln.startswith(f"|move|p2a: {name}|")]
        assert used and active["last_move"] == used[-1].lower().replace(" ", "")


def test_tracker_typechange_cleared_on_switch():
    t = PublicTracker()
    feed(t, "|switch|p2a: Greninja|Greninja, L50|100/100",
         "|-start|p2a: Greninja|typechange|Water|[from] ability: Protean")  # fmt: skip
    assert t.type_changes["p2: Greninja"] == ["Water"]
    feed(t, "|switch|p2a: Kingambit|Kingambit, L50|100/100")
    assert "p2: Greninja" not in t.type_changes


def test_tracker_typechange_overrides_forme_types(catalog):
    t = PublicTracker()
    feed(t, "|-start|p1a: Gengar|typechange|Fire/Flying")
    battle = Battle("battle-x", "me", logging.getLogger("x"), gen=9)
    battle._player_role = "p1"
    req = {"side": {"id": "p1", "pokemon": [
        {"ident": "p1: Gengar", "details": "Gengar, L50", "condition": "100/150", "active": True,
         "stats": {}, "moves": [], "item": "", "ability": "cursedbody"}]}}  # fmt: skip
    obs = build_observation(battle, req, t, catalog)
    assert obs["self"]["party"][0]["types"] == ["Fire", "Flying"]
    assert obs["self"]["party"][0]["hp_fraction"] == pytest.approx(100 / 150, abs=1e-4)


def test_tracker_ability_attribution():
    t = PublicTracker()
    feed(t, "|-ability|p2a: Corviknight|Pressure",
         "|-damage|p1a: Garchomp|80/100|[from] ability: Rough Skin|[of] p2a: Garchomp",
         "|-immune|p1a: Rotom|[from] ability: Levitate")  # fmt: skip
    assert ("p2: Corviknight", "pressure") in t.abilities
    assert ("p2: Garchomp", "roughskin") in t.abilities
    assert ("p1: Garchomp", "roughskin") not in t.abilities
    assert ("p1: Rotom", "levitate") in t.abilities


def test_side_conditions_layers_and_unknown_duration(champions_data):
    battle = Battle("battle-y", "me", logging.getLogger("y"), gen=9)
    battle._player_role = "p1"
    battle.turn = 4
    lines = [
        "|-sidestart|p2: Opp|move: Spikes",
        "|-sidestart|p2: Opp|move: Spikes",
        "|-sidestart|p2: Opp|move: Stealth Rock",
        "|-sidestart|p2: Opp|Reflect",
    ]
    for line in lines:
        battle.parse_message(line.split("|"))
    out = _side_conditions(battle.opponent_side_conditions)
    assert out["spikes"]["layers"] == 2
    assert out["stealthrock"]["layers"] == 1
    assert out["reflect"]["started_turn"] == 4
    assert out["reflect"]["turns_left"] is None  # duration is not observable here


def test_tracker_switch_turns_exclude_leads_and_replacements():
    t = PublicTracker()
    feed(
        t,
        "|switch|p1a: Garchomp|Garchomp, L50|100/100",  # lead (turn 0)
        "|turn|1",
        "|switch|p1a: Rotom|Rotom-Wash, L50|100/100",  # voluntary
        "|turn|2",
        "|faint|p1a: Rotom",
        "|switch|p1a: Garchomp|Garchomp, L50|100/100",  # replacement after faint
        "|turn|3",
        "|drag|p1a: Rotom|Rotom-Wash, L50|50/100",  # forced out by the opponent
    )
    assert t.switch_turns == {"p1": [1]}


def test_observation_switch_turns_in_real_battle(snaps):
    for _, _, obs in snaps:
        assert all(t > 0 for t in obs["self"]["switch_turns"])
        assert obs["self"]["switch_turns"] == sorted(obs["self"]["switch_turns"])
    assert snaps[-1][2]["self"]["switch_turns"], "fixture contains a voluntary own switch"
