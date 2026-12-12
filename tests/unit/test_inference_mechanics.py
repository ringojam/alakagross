"""Stats, speed and damage arithmetic (pinned Showdown champions mod formulas)."""

import pytest

from decision_ai.champions.catalog import get_catalog
from decision_ai.champions.mechanics import champions_hp, champions_stat
from decision_ai.inference.hypotheses import (
    PokemonSetHypothesis,
    check_constraints,
    compute_stats,
    make_hypothesis,
    natures,
    stat_value,
)
from decision_ai.inference.pokemon.damage_evidence import (
    DamageInputs,
    boosted,
    damage_rolls,
    hp_candidates,
    likelihood_exact_hp,
    likelihood_shown_hp,
    parse_shown,
    shown_hp,
)
from decision_ai.inference.pokemon.modifiers import chain, modify
from decision_ai.inference.pokemon.speed_evidence import SpeedField, effective_speed, p_first


@pytest.fixture(scope="module")
def catalog(export_dir):
    return get_catalog(export_dir)


NO_FIELD = SpeedField(None, None, False)


def test_stat_formula_matches_phase1_and_integer_nature(catalog):
    nat = natures(catalog)
    # Dragonite: base 91/134/95/100/100/80, Adamant, 2/32/0/0/0/32
    sp = catalog.get_species("dragonite")
    st = compute_stats(sp.base_stats, (2, 32, 0, 0, 0, 32), nat["adamant"])
    assert st == (
        91 + 2 + 75,
        (134 + 32 + 20) * 110 // 100,
        95 + 20,
        (100 + 20) * 90 // 100,
        100 + 20,
        80 + 32 + 20,
    )
    for base in range(1, 200):
        for spv in (0, 17, 32):
            for n, f in (("adamant", 1.1), ("modest", 0.9)):
                assert stat_value("atk", base, spv, nat[n]) == champions_stat(base, spv, f)
    assert stat_value("hp", 100, 32, nat["hardy"]) == champions_hp(100, 32)


def test_constraints(catalog):
    good = make_hypothesis(
        "garchomp", "roughskin", "choicescarf", "jolly", (2, 32, 0, 0, 0, 32), ["earthquake"]
    )
    assert check_constraints(good, catalog) == []
    bad = PokemonSetHypothesis(
        "garchomp",
        "levitate",
        "choicescarf",
        "jolly",
        (33, 32, 2, 0, 0, 0),
        ("earthquake", "a", "b", "c", "d"),
    )
    problems = " ".join(check_constraints(bad, catalog))
    assert "out of 0..32" in problems and "total" in problems
    assert "ability levitate" in problems and "5 moves" in problems


def test_boost_and_modify_arithmetic():
    assert boosted(100, 1) == 150 and boosted(100, -1) == 66 and boosted(101, -2) == 50
    assert boosted(100, 6) == 400 and boosted(100, 7) == 400
    assert modify(100, 6144) == 150
    assert modify(101, 6144) == 151  # (101*6144 + 2047) // 4096
    assert chain([6144, 6144]) == 9216


def test_effective_speed_modifiers():
    base = dict(item=None, ability=None, status=None, tailwind=False, field=NO_FIELD)
    assert effective_speed(100, 0, **base) == 100
    assert effective_speed(100, 0, **{**base, "item": "choicescarf"}) == 150
    assert effective_speed(100, 1, **base) == 150
    assert effective_speed(100, 0, **{**base, "status": "par"}) == 50
    assert effective_speed(101, 0, **{**base, "item": "choicescarf", "status": "par"}) == 75
    assert effective_speed(100, 0, **{**base, "ability": "quickfeet", "status": "par"}) == 150
    rain = SpeedField("raindance", None, False)
    assert effective_speed(100, 0, **{**base, "ability": "swiftswim", "field": rain}) == 200
    assert effective_speed(100, 0, **{**base, "tailwind": True}) == 200
    assert effective_speed(100, 0, **{**base, "item": "ironball"}) == 50


def test_move_order_probability_tie_and_trick_room():
    assert p_first(120, 100, False) == 1.0
    assert p_first(120, 100, True) == 0.0
    assert p_first(100, 100, False) == 0.5
    assert p_first(100, 100, True) == 0.5


def _hand_rolls(bp, atk, dfn, stab, eff):
    base = (22 * bp * atk // dfn) // 50 + 2
    out = []
    for r in range(16):
        d = base * (100 - r) // 100
        if stab:
            d = (d * 6144 + 2047) // 4096
        d = d * eff if eff >= 1 else d // int(1 / eff)
        out.append(max(1, d))
    return out


def test_damage_rolls_match_hand_formula():
    x = DamageInputs(
        base_power=100,
        attack=182,
        atk_boost=0,
        defense=115,
        def_boost=0,
        crit=False,
        stab=True,
        type_mod=1,
        burned_physical=False,
    )
    assert damage_rolls(x) == _hand_rolls(100, 182, 115, True, 2)
    y = DamageInputs(
        base_power=80,
        attack=150,
        atk_boost=0,
        defense=150,
        def_boost=0,
        crit=False,
        stab=False,
        type_mod=-1,
        burned_physical=False,
    )
    assert damage_rolls(y) == _hand_rolls(80, 150, 150, False, 0.5)
    assert len(set(damage_rolls(x))) > 1  # 16 rolls, not one average


def test_damage_crit_burn_and_boosts():
    base = dict(base_power=90, attack=150, defense=120, stab=False, type_mod=0)
    plain = damage_rolls(
        DamageInputs(atk_boost=0, def_boost=0, crit=False, burned_physical=False, **base)
    )
    crit = damage_rolls(
        DamageInputs(atk_boost=-1, def_boost=2, crit=True, burned_physical=False, **base)
    )
    burned = damage_rolls(
        DamageInputs(atk_boost=0, def_boost=0, crit=False, burned_physical=True, **base)
    )
    assert crit[0] > plain[0]  # crit ignores -1 atk / +2 def and multiplies by 1.5
    assert all(b <= (p + 1) // 2 for b, p in zip(burned, plain, strict=True))
    boosted_atk = damage_rolls(
        DamageInputs(atk_boost=2, def_boost=0, crit=False, burned_physical=False, **base)
    )
    assert boosted_atk[0] > plain[0]


def test_shown_hp_matches_champions_getHealth():
    assert shown_hp(168, 168) == (100, "")
    assert shown_hp(167, 168) == (99, "")
    assert shown_hp(1, 300) == (1, "")  # floor 0 -> 1
    assert shown_hp(0, 300) == (0, "")
    assert shown_hp(34, 168) == (20, "y")  # 34*5 = 170 > 168
    assert shown_hp(33, 165) == (20, "r")  # exactly 1/5
    assert shown_hp(85, 168) == (50, "g")
    assert parse_shown("20/100y par") == (20, "y", False)
    assert parse_shown("0 fnt") == (0, "", True)
    assert parse_shown("100/100") == (100, "", False)
    assert hp_candidates(100, "", 168) == [168]
    assert all(shown_hp(h, 168) == (43, "") for h in hp_candidates(43, "", 168))


def test_damage_likelihoods_exact_and_shown():
    rolls = [10] * 8 + [12] * 8
    assert likelihood_exact_hp(rolls, 100, 90) == 0.5
    assert likelihood_exact_hp(rolls, 100, 89) == 0.0
    assert likelihood_exact_hp(rolls, 11, 0) == 0.5  # faint: damage >= remaining HP (overkill)
    lik, exact = likelihood_shown_hp(rolls, 100, (100, ""), (90, "", False))
    assert exact and lik == 0.5
    lik2, exact2 = likelihood_shown_hp(rolls, 100, (50, "y"), (0, "", True))
    assert exact2 and lik2 == 0.0  # 50/100y with max 100 = exactly 50 HP: 12 cannot faint it
