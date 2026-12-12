"""Rule-based policies (Phase 1C/1D) on synthetic v2 observations."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from decision_ai.agents.attack_random import AttackRandomPolicy
from decision_ai.agents.base import DecisionContext
from decision_ai.agents.max_power import MaxPowerPolicy
from decision_ai.agents.random_agent import RandomPolicy
from decision_ai.agents.registry import POLICY_NAMES, make_policy
from decision_ai.agents.scoring import (
    DEFAULT_ASSUMPTIONS,
    effectiveness,
    pick_best,
)
from decision_ai.agents.tactical import TacticalConfig, TacticalPolicy
from decision_ai.agents.type_aware import TypeAwarePolicy
from decision_ai.battle.actions import Action, ActionType, RequestKind, legal_actions
from decision_ai.battle.state_view import build_view
from decision_ai.champions.catalog import get_catalog

STATS = {"atk": 120, "def": 100, "spa": 120, "spd": 100, "spe": 100}


@pytest.fixture(scope="module")
def catalog(champions_data, export_dir):
    return get_catalog(export_dir)


def own(slot, details, moves, *, active=False, hp=150, max_hp=150, status=None, stats=None,
        item="", ability="", types=None, catalog=None):  # fmt: skip
    species = details.split(",")[0]
    cond = "0 fnt" if hp == 0 else f"{hp}/{max_hp}" + (f" {status}" if status else "")
    return {
        "slot": slot, "ident": f"p1: {species.split('-')[0]}", "details": details,
        "species": species.lower(), "condition": cond, "hp": hp, "max_hp": max_hp,
        "hp_fraction": hp / max_hp, "status": status, "fainted": hp == 0, "active": active,
        "types": types or list(catalog.species_from_details(details).types),
        "stats": stats or dict(STATS), "moves": moves, "item": item or None, "ability": ability,
    }  # fmt: skip


def opp(details, *, hp=1.0, status=None, moves=(), boosts=None, ability=None, catalog=None):
    sp = catalog.species_from_details(details)
    single = sp.ability_ids[0] if len(set(sp.ability_ids)) == 1 else None
    return {
        "ident": f"p2: {sp.base_species}", "species": sp.id, "details": f"{details}, L50",
        "level": 50, "hp_fraction": hp, "status": status, "fainted": hp == 0, "active": hp > 0,
        "boosts": boosts or {}, "volatiles": [], "revealed_moves": list(moves),
        "revealed_item": None, "revealed_ability": ability, "derived_ability": single,
        "derived_types": list(sp.types), "is_mega": False, "last_move": None,
    }  # fmt: skip


def situation(catalog, party, opponent, *, kind=RequestKind.MOVE, boosts=None, can_mega=False,
              my_side=None, opp_side=None, last_move=None, trapped=False, turn=5, pp=None,
              switch_turns=()):  # fmt: skip
    """(DecisionContext, request) built like the battle layer does."""
    active = next((p for p in party if p["active"]), None)
    keys = ("ident", "details", "condition", "active", "stats", "moves")
    req: dict[str, Any] = {
        "side": {"id": "p1", "pokemon": [{k: p[k] for k in keys} for p in party]}
    }
    obs_active = None
    if kind is RequestKind.MOVE:
        moves = [{"id": m, "pp": (pp or {}).get(m, 8), "maxpp": 8, "disabled": False,
                  "target": "normal"} for m in active["moves"]]  # fmt: skip
        req["active"] = [{"moves": moves, **({"canMegaEvo": True} if can_mega else {}),
                          **({"trapped": True} if trapped else {})}]  # fmt: skip
        obs_active = {
            "slot": active["slot"], "moves": moves, "can_mega_evo": can_mega,
            "trapped": trapped, "maybe_trapped": False,
            "boosts": boosts or dict.fromkeys(["atk", "def", "spa", "spd", "spe"], 0),
            "volatiles": [], "is_mega": False, "last_move": last_move,
        }  # fmt: skip
    else:
        req["forceSwitch"] = [True]
    opp_list = opponent if isinstance(opponent, list) else [opponent]
    obs = {
        "version": 2, "turn": turn, "player_role": "p1",
        "self": {"party": party, "active": obs_active,
                 "bench_available": [p["slot"] for p in party
                                     if not p["active"] and not p["fainted"]],
                 "fainted_count": sum(p["fainted"] for p in party),
                 "side_conditions": my_side or {}, "used_mega": False,
                 "switch_turns": list(switch_turns)},
        "opponent": {"preview_species": [], "revealed": opp_list, "unrevealed_slots": 1,
                     "fainted_count": 0, "side_conditions": opp_side or {}, "used_mega": False},
        "field": {"weather": {}, "fields": {}, "trick_room": False},
    }  # fmt: skip
    legal = tuple(legal_actions(req))
    return DecisionContext("battle-test", turn, kind, obs, legal), req


def tactical(catalog, **over) -> TacticalPolicy:
    cfg = TacticalConfig.load()
    if over:
        raw = copy.deepcopy(cfg.raw)
        for k, v in over.items():
            sec, key = k.split("__")
            raw[sec][key] = v
        cfg = TacticalConfig(raw, cfg.path)
    p = TacticalPolicy(catalog, None, cfg)
    p.reseed(0)
    p.explain = True
    return p


def all_policies(catalog):
    out = [RandomPolicy(), AttackRandomPolicy(catalog), MaxPowerPolicy(catalog),
           TypeAwarePolicy(catalog), tactical(catalog)]  # fmt: skip
    for p in out:
        p.reseed(1)
    return out


# ------------------------------------------------------------------ basics
def test_registry_builds_every_policy(champions_data):
    for name in POLICY_NAMES:
        p = make_policy(name, (1, 2, 3))
        assert p.name == name and p.selection == (1, 2, 3)


def test_every_policy_returns_a_legal_action(catalog):
    party = [own(1, "Garchomp, L50", ["earthquake", "dragonclaw", "swordsdance", "stoneedge"],
                 active=True, catalog=catalog),
             own(2, "Rotom-Wash, L50", ["hydropump", "thunderbolt", "willowisp", "voltswitch"],
                 catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Corviknight", catalog=catalog), can_mega=False)
    for p in all_policies(catalog):
        for seed in range(20):
            p.reseed(seed)
            assert p.choose(ctx) in ctx.legal_actions


def test_seed_reproducibility(catalog):
    party = [own(1, "Garchomp, L50", ["earthquake", "dragonclaw", "swordsdance", "stoneedge"],
                 active=True, catalog=catalog),
             own(2, "Rotom-Wash, L50", ["hydropump", "thunderbolt", "willowisp", "voltswitch"],
                 catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Corviknight", catalog=catalog))
    for p in all_policies(catalog):
        runs = []
        for _ in range(2):
            seq = []
            for seed in range(10):
                p.reseed(seed)
                seq.append(p.choose(ctx))
            runs.append(seq)
        assert runs[0] == runs[1], p.name


def test_pick_best_tie_break_is_seeded():
    import random

    items = [(1.0, "a"), (1.0, "b"), (0.5, "c")]
    picks = {pick_best(items, random.Random(s)) for s in range(30)}
    assert picks == {"a", "b"}
    assert pick_best(items, random.Random(3)) == pick_best(items, random.Random(3))


def test_policies_never_see_more_than_the_context(catalog):
    """Policies get only the DecisionContext: changing the hidden request has no effect."""
    party = [own(1, "Garchomp, L50", ["earthquake", "dragonclaw", "swordsdance", "stoneedge"],
                 active=True, catalog=catalog),
             own(2, "Rotom-Wash, L50", ["hydropump", "thunderbolt", "willowisp", "voltswitch"],
                 catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Corviknight", catalog=catalog))
    assert "revealed_moves" in ctx.observation["opponent"]["revealed"][0]
    for p in all_policies(catalog):
        p.reseed(5)
        a = p.choose(ctx)
        p.reseed(5)
        assert p.choose(copy.deepcopy(ctx)) == a


# ------------------------------------------------------------------ attack_random
def test_attack_random_prefers_attacks(catalog):
    party = [own(1, "Garchomp, L50", ["swordsdance", "protect", "earthquake", "substitute"],
                 active=True, catalog=catalog),
             own(2, "Rotom-Wash, L50", ["hydropump"], catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    p = AttackRandomPolicy(catalog)
    for s in range(30):
        p.reseed(s)
        assert p.choose(ctx).label == "earthquake"


def test_attack_random_fallback_without_attacks(catalog):
    moves = ["toxic", "recover", "haze", "banefulbunker"]
    party = [own(1, "Toxapex, L50", moves, active=True, catalog=catalog),
             own(2, "Garchomp, L50", ["earthquake"], catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    p = AttackRandomPolicy(catalog)
    picks = set()
    for s in range(40):
        p.reseed(s)
        a = p.choose(ctx)
        assert a.type is ActionType.MOVE  # falls back to moves, not switches
        picks.add(a.label)
    assert len(picks) > 1


# ------------------------------------------------------------------ max_power
def test_max_power_uses_power_times_accuracy(catalog):
    # Focus Blast 120 x 0.7 = 84 > Shadow Ball 80 x 1.0; Swift 60 never misses
    party = [own(1, "Gengar, L50", ["shadowball", "focusblast", "swift", "willowisp"], active=True,
                 catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    p = MaxPowerPolicy(catalog)
    view = build_view(ctx.observation, ctx.legal_actions, ctx.kind, catalog)
    scores = {m.move_id: s for s, m, _ in p.scores(view)}
    assert scores["focusblast"] == pytest.approx(1.0)
    assert scores["shadowball"] == pytest.approx(80 / 84)
    assert scores["swift"] == pytest.approx(60 / 84)
    assert scores["willowisp"] == 0.0
    assert p.choose(ctx).label == "focusblast"


def test_max_power_special_moves_have_explicit_fallback(catalog):
    # Seismic Toss: fixed damage, no base power -> fallback power, flagged unevaluable
    party = [own(1, "Toxapex, L50", ["seismictoss", "toxic"], active=True, catalog=catalog)]
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    p = MaxPowerPolicy(catalog)
    p.explain = True
    a = p.choose(ctx)
    assert a.label == "seismictoss"
    assert p.last_info["unevaluable"] == ["seismictoss"]


def test_mega_rule_always_uses_mega_variant(catalog):
    party = [own(1, "Garchomp, L50", ["earthquake", "dragonclaw"], active=True,
                 item="garchompite", catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog), can_mega=True)
    for p in (AttackRandomPolicy(catalog), MaxPowerPolicy(catalog), TypeAwarePolicy(catalog),
              tactical(catalog)):  # fmt: skip
        assert p.choose(ctx).mega == "mega", p.name
    never = MaxPowerPolicy(catalog, mega="never")
    assert never.choose(ctx).mega == ""


# ------------------------------------------------------------------ type_aware
def test_effectiveness_with_types_and_known_immunities(catalog):
    eq = catalog.get_move("earthquake")
    assert effectiveness(catalog, eq, ["Steel", "Dark"]) == 2.0
    assert effectiveness(catalog, eq, ["Fire", "Steel"]) == 4.0
    assert effectiveness(catalog, eq, ["Flying", "Steel"]) == 0.0
    assert effectiveness(catalog, eq, ["Electric", "Water"], defender_ability="levitate") == 0.0
    assert effectiveness(catalog, eq, None) == 1.0  # unknown types: neutral, not guessed
    tw = catalog.get_move("thunderwave")
    assert effectiveness(catalog, tw, ["Ground"]) == 0.0
    assert effectiveness(catalog, catalog.get_move("willowisp"), ["Water"]) == 1.0


def test_type_aware_picks_super_effective_move(catalog):
    party = [own(1, "Garchomp, L50", ["earthquake", "dragonclaw", "stoneedge", "firefang"],
                 active=True, catalog=catalog)]  # fmt: skip
    p = TypeAwarePolicy(catalog)
    ctx, _ = situation(catalog, party, opp("Corviknight", catalog=catalog))
    assert p.choose(ctx).label == "firefang"  # EQ is immune, Fire is 2x vs Steel/Flying
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    assert p.choose(ctx).label == "earthquake"  # 2x Ground vs Steel/Dark


def test_type_aware_switches_out_of_bad_matchup(catalog):
    party = [own(1, "Kingambit, L50", ["kowtowcleave", "suckerpunch", "ironhead"], active=True,
                 catalog=catalog),
             own(2, "Garchomp, L50", ["earthquake", "dragonclaw"], catalog=catalog)]  # fmt: skip
    # Revealed Fighting moves 4x into Kingambit; Garchomp hits Lucario 2x with Ground
    ctx, _ = situation(catalog, party, opp("Lucario", moves=["aurasphere", "closecombat"],
                                           catalog=catalog))  # fmt: skip
    a = TypeAwarePolicy(catalog).choose(ctx)
    assert a.type is ActionType.SWITCH and a.slots == (2,)


def test_forced_switch_picks_best_matchup(catalog):
    party = [own(1, "Kingambit, L50", ["kowtowcleave"], hp=0, catalog=catalog),
             own(2, "Corviknight, L50", ["bravebird"], catalog=catalog),
             own(3, "Garchomp, L50", ["earthquake", "dragonclaw"], catalog=catalog)]  # fmt: skip
    o = opp("Heatran", moves=["magmastorm"], catalog=catalog)
    ctx, _ = situation(catalog, party, o, kind=RequestKind.FORCE_SWITCH)
    assert all(a.type is ActionType.SWITCH for a in ctx.legal_actions)
    for p in (TypeAwarePolicy(catalog), tactical(catalog)):
        assert p.choose(ctx).slots == (3,), p.name
    r = RandomPolicy()
    assert {(r.reseed(s), r.choose(ctx))[1].slots for s in range(30)} == {(2,), (3,)}


# ------------------------------------------------------------------ tactical
def breakdown(p: TacticalPolicy, label: str) -> dict:
    return next(c for c in p.last_info["candidates"] if c["label"] == label)


def test_tactical_config_is_complete_and_hashed():
    cfg = TacticalConfig.load()
    assert cfg.mega_rule in ("always", "never")
    assert len(cfg.hash()) == 16
    assert cfg.assumptions.opponent_speed_stat_points == 32


def test_tactical_recovers_when_low_not_when_healthy(catalog):
    moves = ["recover", "scald", "toxic", "haze"]
    low = [own(1, "Toxapex, L50", moves, active=True, hp=40, max_hp=157, catalog=catalog)]
    p = tactical(catalog)
    ctx, _ = situation(catalog, low, opp("Kingambit", moves=["ironhead"], status="tox",
                                         catalog=catalog))  # fmt: skip
    assert p.choose(ctx).label == "recover"
    assert breakdown(p, "recover")["parts"]["recovery"] > 0
    full = [own(1, "Toxapex, L50", moves, active=True, hp=157, max_hp=157, catalog=catalog)]
    ctx, _ = situation(catalog, full, opp("Kingambit", moves=["ironhead"], catalog=catalog))
    p.choose(ctx)
    assert breakdown(p, "recover")["parts"]["recovery"] < 0  # useless, penalised, still legal
    assert any(a.label == "recover" for a in ctx.legal_actions)


def test_tactical_sets_up_when_safe_and_stops_at_cap(catalog):
    moves = ["swordsdance", "earthquake", "dragonclaw"]
    party = [own(1, "Garchomp, L50", moves, active=True, catalog=catalog)]
    p = tactical(catalog)
    # Blissey: very little threat (revealed Seismic Toss = fixed 50) -> safe to set up
    ctx, _ = situation(catalog, party, opp("Toxapex", moves=["toxic"], catalog=catalog))
    p.choose(ctx)
    assert breakdown(p, "swordsdance")["parts"]["setup"] > 0
    capped = dict.fromkeys(["atk", "def", "spa", "spd", "spe"], 0) | {"atk": 2}
    ctx, _ = situation(catalog, party, opp("Toxapex", moves=["toxic"], catalog=catalog),
                       boosts=capped)  # fmt: skip
    p.choose(ctx)
    assert breakdown(p, "swordsdance")["parts"]["setup"] < 0


def test_tactical_hazards_and_repeats(catalog):
    moves = ["stealthrock", "earthquake", "spikes"]
    party = [own(1, "Garchomp, L50", moves, active=True, catalog=catalog)]
    p = tactical(catalog)
    ctx, _ = situation(catalog, party, opp("Corviknight", catalog=catalog))
    p.choose(ctx)
    assert breakdown(p, "stealthrock")["parts"]["field"] > 0
    side = {"stealthrock": {"layers": 1, "started_turn": 2, "turns_left": None},
            "spikes": {"layers": 3, "started_turn": None, "turns_left": None}}  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Corviknight", catalog=catalog), opp_side=side)
    p.choose(ctx)
    assert breakdown(p, "stealthrock")["parts"]["field"] < 0
    assert breakdown(p, "spikes")["parts"]["field"] < 0


def test_tactical_status_not_repeated_on_statused_or_immune(catalog):
    party = [own(1, "Rotom-Wash, L50", ["willowisp", "thunderwave", "hydropump"], active=True,
                 catalog=catalog)]  # fmt: skip
    p = tactical(catalog)
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    p.choose(ctx)
    assert breakdown(p, "willowisp")["parts"]["status"] > 0
    ctx, _ = situation(catalog, party, opp("Kingambit", status="par", catalog=catalog))
    p.choose(ctx)
    assert breakdown(p, "willowisp")["parts"]["status"] < 0
    ctx, _ = situation(catalog, party, opp("Garchomp", catalog=catalog))
    p.choose(ctx)
    assert breakdown(p, "thunderwave")["parts"]["status"] < 0  # Ground is immune


def test_tactical_switches_out_and_avoids_loops(catalog):
    party = [own(1, "Kingambit, L50", ["kowtowcleave", "suckerpunch", "ironhead"], active=True,
                 catalog=catalog),
             own(2, "Garchomp, L50", ["earthquake", "dragonclaw"], catalog=catalog)]  # fmt: skip
    o = opp("Lucario", moves=["aurasphere", "closecombat"], catalog=catalog)
    p = tactical(catalog)
    ctx, _ = situation(catalog, party, o, turn=5)
    first = p.choose(ctx)
    assert first.type is ActionType.SWITCH
    sw = breakdown(p, "Garchomp")["parts"]["switch"]
    ctx, _ = situation(catalog, party, o, turn=6, switch_turns=[5])
    p.choose(ctx)
    assert breakdown(p, "Garchomp")["parts"]["switch"] < sw  # recent-switch penalty applied


def test_tactical_entry_hazard_cost(catalog):
    party = [own(1, "Kingambit, L50", ["kowtowcleave"], active=True, catalog=catalog),
             own(2, "Corviknight, L50", ["bravebird"], catalog=catalog)]  # fmt: skip
    o = opp("Lucario", moves=["aurasphere"], catalog=catalog)
    p = tactical(catalog)
    ctx, _ = situation(catalog, party, o)
    p.choose(ctx)
    clean = breakdown(p, "Corviknight")["parts"]["switch"]
    side = {"stealthrock": {"layers": 1, "started_turn": 1, "turns_left": None}}
    ctx, _ = situation(catalog, party, o, my_side=side)
    p.choose(ctx)
    # Stealth Rock vs Steel/Flying: 0.5 x 2 = 1x -> 1/8 of max HP
    assert breakdown(p, "Corviknight")["parts"]["switch"] == pytest.approx(clean - 1 / 8, abs=1e-3)


def test_tactical_protect_not_repeated(catalog):
    party = [own(1, "Garchomp, L50", ["protect", "earthquake"], active=True, catalog=catalog)]
    p = tactical(catalog)
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog), last_move="protect")
    p.choose(ctx)
    assert breakdown(p, "protect")["parts"]["field"] < 0


def test_tactical_explanation_sums_to_total(catalog):
    party = [own(1, "Garchomp, L50", ["earthquake", "swordsdance", "stoneedge"], active=True,
                 catalog=catalog),
             own(2, "Rotom-Wash, L50", ["hydropump"], catalog=catalog)]  # fmt: skip
    p = tactical(catalog)
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    a = p.choose(ctx)
    info = p.last_info
    assert info["chosen"] == a.command()
    for c in info["candidates"]:
        parts = dict(c["parts"])
        risk = parts.pop("risk_penalty", 0.0)
        assert sum(parts.values()) - risk == pytest.approx(c["total"], abs=1e-3)
    assert max(c["total"] for c in info["candidates"]) == next(
        c["total"] for c in info["candidates"] if c["action"] == a.command()
    )


def test_trapped_request_has_no_switch_and_policies_comply(catalog):
    party = [own(1, "Garchomp, L50", ["earthquake"], active=True, catalog=catalog),
             own(2, "Rotom-Wash, L50", ["hydropump"], catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Lucario", moves=["aurasphere"], catalog=catalog),
                       trapped=True)  # fmt: skip
    assert all(a.type is ActionType.MOVE for a in ctx.legal_actions)
    for p in all_policies(catalog):
        assert p.choose(ctx).type is ActionType.MOVE


def test_unknown_move_is_not_fatal(catalog):
    party = [own(1, "Garchomp, L50", ["recharge"], active=True, catalog=catalog)]
    ctx, _ = situation(catalog, party, opp("Kingambit", catalog=catalog))
    for p in all_policies(catalog):
        assert p.choose(ctx) == Action(ActionType.MOVE, (1,), label="recharge")


def test_default_assumptions_are_recorded():
    d = DEFAULT_ASSUMPTIONS.to_dict()
    assert {"opponent_stat_points", "opponent_nature", "unevaluable_power"} <= set(d)
