"""Phase 1A: Champions catalog, ID normalization, type effectiveness, move classification."""

from __future__ import annotations

import pytest

from decision_ai.champions.catalog import UnknownEntryError, champions_max_pp, get_catalog
from decision_ai.champions.data import ShowdownExport
from decision_ai.champions.mechanics import (
    MoveKind,
    Support,
    ability_immunity,
    champions_hp,
    champions_stat,
    classify_move,
    item_immunity,
    status_immune,
    type_immunity_applies,
    validate_tables,
)
from decision_ai.champions.type_effectiveness import UnknownTypeError
from decision_ai.ids import to_id


@pytest.fixture(scope="module")
def cat(export_dir):
    return get_catalog(export_dir)


@pytest.fixture(scope="module")
def raw(export_dir):
    exp = ShowdownExport(export_dir)
    return {t: exp.table("champions", t) for t in ("pokedex", "moves", "items", "abilities")}


# 1. data retrieval
def test_species_move_item_ability(cat):
    sp = cat.get_species("Dragonite")
    assert sp.types == ("Dragon", "Flying") and sp.base_stats["atk"] == 134
    assert sp.legal and "Multiscale" in sp.abilities.values()
    mv = cat.get_move("Earthquake")
    assert (mv.type, mv.category, mv.base_power, mv.priority, mv.target) == (
        "Ground", "Physical", 100, 0, "allAdjacent",
    )  # fmt: skip
    assert cat.get_item("Leftovers").legal
    assert cat.get_ability("Regenerator").name == "Regenerator"
    assert cat.format.format_id == "gen9championsbssregmd"
    assert (cat.format.level, cat.format.picked_team_size, cat.format.stat_point_total) == (
        50,
        3,
        66,
    )
    assert cat.format.showdown_commit == "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"


def test_unknown_ids_raise_explicitly(cat):
    with pytest.raises(UnknownEntryError):
        cat.get_move("notamove")
    with pytest.raises(UnknownEntryError):
        cat.get_species("agumon")
    with pytest.raises(UnknownTypeError):
        cat.get_type_effectiveness("Cosmic", ["Fire"])


def test_nonstandard_entries_flagged_not_hidden(cat):
    # Present in Showdown data, not usable in Champions: returned with legal=False.
    assert cat.get_species("Mewtwo").legal is False
    assert cat.get_item("Life Orb").legal is True
    assert cat.get_move("Tera Blast").legal is False


# 2. ID normalization
@pytest.mark.parametrize(
    ("text", "expected"),
    [("Rotom-Wash", "rotomwash"), ("U-turn", "uturn"), ("King's Rock", "kingsrock"),
     ("  Rock  Slide ", "rockslide"), ("DRAGON DANCE", "dragondance"), ("Flabébé", "flabb"),
     (None, "")],
)  # fmt: skip
def test_to_id(text, expected):
    assert to_id(text) == expected


def test_lookup_accepts_display_names(cat):
    assert cat.get_move("rock slide") is cat.get_move("Rock-Slide") is cat.get_move("rockslide")
    assert cat.get_species("rotom wash") is cat.get_species("Rotom-Wash")


# 3-5. type effectiveness
def test_single_type(cat):
    assert cat.get_type_effectiveness("Water", ["Fire"]) == 2.0
    assert cat.get_type_effectiveness("Fire", ["Water"]) == 0.5
    assert cat.get_type_effectiveness("Normal", ["Fire"]) == 1.0


def test_dual_type_is_product(cat):
    assert cat.get_type_effectiveness("Ice", ["Dragon", "Ground"]) == 4.0
    assert cat.get_type_effectiveness("Fire", ["Water", "Dragon"]) == 0.25
    assert cat.get_type_effectiveness("Ground", ["Electric", "Flying"]) == 0.0  # immune wins
    assert cat.get_type_effectiveness("Fighting", ["Steel", "Ghost"]) == 0.0


def test_type_immunity_vs_ability_immunity_are_separate(cat):
    assert cat.type_chart.is_immune("Ghost", ["Normal"])
    assert cat.type_chart.is_immune("Electric", ["Ground"])
    # Levitate / Water Absorb are not TypeChart facts:
    assert cat.get_type_effectiveness("Ground", ["Electric", "Water"]) == 2.0  # Rotom-Wash types
    assert ability_immunity("Ground", "Levitate") and not ability_immunity("Ground", "Pressure")
    assert ability_immunity("Water", "waterabsorb")
    assert item_immunity("Ground", "Air Balloon")
    assert validate_tables(cat) == []


def test_status_immunity_and_status_move_type_rules(cat):
    assert status_immune("brn", ["Fire"]) and status_immune("tox", ["Steel", "Flying"])
    assert not status_immune("par", ["Ground"])  # Ground is immune to Electric *moves*, not par
    assert type_immunity_applies(cat.get_move("Thunder Wave"))  # ignoreImmunity: false
    assert not type_immunity_applies(cat.get_move("Will-O-Wisp"))
    assert type_immunity_applies(cat.get_move("Earthquake"))


# 6. mega formes
def test_mega_forms(cat):
    names = [s.name for s in cat.get_mega_forms("Garchomp")]
    assert names == ["Garchomp-Mega", "Garchomp-Mega-Z"]
    assert cat.mega_forme_for("Dragonite", "Dragoninite").name == "Dragonite-Mega"
    assert cat.mega_forme_for("Garchomp", "Garchompite Z").name == "Garchomp-Mega-Z"
    assert cat.mega_forme_for("Garchomp", "Leftovers") is None
    assert cat.mega_forme_for("Dragonite", None) is None
    assert cat.get_species("Dragonite-Mega").is_mega
    assert cat.get_mega_forms("Toxapex") == []


# 7. move classification
@pytest.mark.parametrize(
    ("move", "kind", "support"),
    [
        ("earthquake", MoveKind.ATTACK, Support.SUPPORTED),
        ("seismictoss", MoveKind.FIXED_DAMAGE, Support.SUPPORTED),
        ("bulletseed", MoveKind.MULTI_HIT, Support.APPROXIMATE),
        ("dragondarts", MoveKind.MULTI_HIT, Support.SUPPORTED),
        ("gyroball", MoveKind.VARIABLE_POWER, Support.UNSUPPORTED),
        ("fissure", MoveKind.OHKO, Support.UNSUPPORTED),
        ("uturn", MoveKind.SELF_SWITCH_ATTACK, Support.SUPPORTED),
        ("bravebird", MoveKind.RECOIL_ATTACK, Support.APPROXIMATE),
        ("solarbeam", MoveKind.CHARGE, Support.APPROXIMATE),
        ("suckerpunch", MoveKind.CONDITIONAL_ATTACK, Support.APPROXIMATE),
        ("stealthrock", MoveKind.HAZARD, Support.SUPPORTED),
        ("reflect", MoveKind.SCREEN, Support.SUPPORTED),
        ("protect", MoveKind.PROTECT, Support.APPROXIMATE),
        ("willowisp", MoveKind.INFLICT_STATUS, Support.SUPPORTED),
        ("recover", MoveKind.HEAL, Support.SUPPORTED),
        ("swordsdance", MoveKind.BOOST, Support.SUPPORTED),
        ("trickroom", MoveKind.FIELD, Support.UNSUPPORTED),
    ],
)
def test_classify_move(cat, move, kind, support):
    p = classify_move(cat.get_move(move))
    assert (p.kind, p.support) == (kind, support)


def test_special_moves_are_not_power_zero_attacks(cat):
    for mid in ("seismictoss", "gyroball", "fissure"):
        p = classify_move(cat.get_move(mid))
        assert p.kind is not MoveKind.ATTACK and p.estimated_power is None
    assert classify_move(cat.get_move("bulletseed")).estimated_power == pytest.approx(25 * 3.1)
    assert classify_move(cat.get_move("bravebird")).recoil_fraction == pytest.approx(33 / 100)
    assert classify_move(cat.get_move("recover")).heal_fraction == 0.5
    assert classify_move(cat.get_move("swordsdance")).boosts == {"atk": 2}


# 8. accuracy normalization
def test_accuracy_normalized(cat):
    assert cat.get_move("Rock Slide").accuracy == pytest.approx(0.95)
    assert cat.get_move("Hydro Pump").accuracy == pytest.approx(0.80)
    assert cat.get_move("Swift").accuracy is None and cat.get_move("Swift").always_hits
    assert cat.get_move("Stealth Rock").always_hits


# Phase 0 regression: Champions vs SV differences, catalog == raw export
def test_phase0_regressions(cat, export_dir):
    sv = ShowdownExport(export_dir).table("gen9", "moves")
    assert cat.get_move("tackle").pp == 20 and sv["tackle"]["pp"] == 35
    assert cat.get_move("rockslide").accuracy == pytest.approx(0.95)
    assert sv["rockslide"]["accuracy"] == 90
    assert cat.get_move("dragonhammer").base_power == 100 and sv["dragonhammer"]["basePower"] == 90
    assert dict(cat.get_species("heatranmega").abilities) == {"0": "Water Compaction"}
    assert cat.get_species("dragonitemega").legal and cat.get_species("meganiummega").legal
    assert "scald" not in cat.learnset("toxapex") and "toxic" in cat.learnset("toxapex")


def test_catalog_matches_raw_export(cat, raw):
    for mid, e in raw["moves"].items():
        m = cat.get_move(mid)
        acc = None if e["accuracy"] is True else e["accuracy"] / 100
        assert (m.base_power, m.pp, m.type, m.category, m.priority, m.accuracy) == (
            e["basePower"], e["pp"], e["type"], e["category"], e.get("priority", 0), acc,
        )  # fmt: skip
    for sid, e in raw["pokedex"].items():
        s = cat.get_species(sid)
        assert s.types == tuple(e.get("types", ())) and dict(s.base_stats) == e.get("baseStats", {})
    for iid, e in raw["items"].items():
        assert dict(cat.get_item(iid).mega_stone) == (e.get("megaStone") or {})


def test_champions_pp_and_stat_formulas(cat):
    assert champions_max_pp(20) == 20 and champions_max_pp(5) == 8 and champions_max_pp(10) == 12
    assert cat.get_move("dragondance").max_pp == 20
    # Dragonite-Mega, 32 SP Atk, Adamant: 193 (value seen in a real server request)
    assert champions_stat(124, 32, 1.1) == 193
    assert champions_hp(91, 2) == 168  # Dragonite: HP 168/168 in the request


def test_callback_heal_and_boost_moves_are_approximate(cat):
    from decision_ai.champions.mechanics import MoveKind, Support, classify_move

    moonlight = classify_move(cat.get_move("moonlight"))  # heal amount depends on weather
    assert moonlight.kind is MoveKind.HEAL and moonlight.support is Support.APPROXIMATE
    assert moonlight.heal_fraction == 0.5
    assert classify_move(cat.get_move("recover")).support is Support.SUPPORTED
    growth = classify_move(cat.get_move("growth"))  # doubled in sun (onModifyMove)
    assert growth.kind is MoveKind.BOOST and growth.support is Support.APPROXIMATE
    assert classify_move(cat.get_move("swordsdance")).support is Support.SUPPORTED
