"""Phase 2B: wider priors, residual component, item-use evidence, opponent action
model, belief snapshot and the belief-based policies (synthetic inputs)."""

from __future__ import annotations

import dataclasses
import math
import random

import pytest

from decision_ai.agents.bayesian import BayesianConfig, BayesianPolicy, BayesianPredictivePolicy
from decision_ai.agents.belief_support import (
    OTHER,
    ActionModelConfig,
    OppAction,
    OpponentModel,
    ko_probability,
    marginalize,
    opponent_set,
    speed_field,
    with_set,
)
from decision_ai.agents.registry import BELIEF_POLICIES, make_policy
from decision_ai.agents.scoring import (
    DEFAULT_ASSUMPTIONS,
    Combatant,
    SetAssumptions,
    estimate_attack,
    opp_combatant,
    view_weather,
)
from decision_ai.agents.tactical import TacticalConfig, TacticalPolicy
from decision_ai.battle.events import EventStream
from decision_ai.battle.state_view import build_view
from decision_ai.champions.catalog import get_catalog
from decision_ai.champions.mechanics import weather_kind
from decision_ai.inference.config import load_inference_config
from decision_ai.inference.engine import InferenceEngine
from decision_ai.inference.evidence import Evidence, EvidenceKind, Precision
from decision_ai.inference.hypotheses import SP_MAX_PER_STAT, SP_MAX_TOTAL, make_hypothesis
from decision_ai.inference.likelihood import LikelihoodModel
from decision_ai.inference.particles import PokemonBelief
from decision_ai.inference.priors import Facts, PriorModel, speed_nature_factor, wide_sp
from decision_ai.inference.snapshot import BeliefSnapshot, MonSnapshot
from tests.unit.test_inference_engine import HEADER, LEADS, extract, kinds, obs
from tests.unit.test_policies import opp, own, situation


@pytest.fixture(scope="module")
def catalog(export_dir):
    return get_catalog(export_dir)


@pytest.fixture(scope="module")
def config():
    return load_inference_config(None, {"inference": {"hypothesis_count": 64}})


@pytest.fixture(scope="module")
def prior(catalog, config):
    return PriorModel(catalog, config)


def legal_sp(sp) -> bool:
    return all(0 <= v <= SP_MAX_PER_STAT for v in sp) and sum(sp) <= SP_MAX_TOTAL


# ------------------------------------------------------------------ priors
def test_wide_spreads_are_legal_and_cover_intermediate_speed():
    rng = random.Random(0)
    speeds = []
    for _ in range(3000):
        sp = wide_sp(rng, [1.0, 5.0, 1.0, 1.0, 2.0], 0.7, 0.4)
        assert legal_sp(sp)
        speeds.append(sp[5])
    assert {0, 32} <= set(speeds)
    mid = [s for s in speeds if 0 < s < 32]
    assert 0.3 < len(mid) / len(speeds) < 0.5 and len(set(mid)) > 20


def test_role_prior_draws_intermediate_speed_and_legal_sets(catalog, prior):
    rng = random.Random(1)
    spe = []
    for _ in range(1500):
        h, _ = prior.sample("garchomp", rng)
        assert legal_sp(h.stat_points)
        spe.append(h.stat_points[5])
    assert sum(4 <= s <= 28 for s in spe) / len(spe) > 0.1


def test_speed_nature_correlation():
    assert speed_nature_factor("spe", "spa", 32) > 1 > speed_nature_factor("spe", "spa", 0)
    assert speed_nature_factor("atk", "spe", 0) > 1 > speed_nature_factor("atk", "spe", 32)
    assert speed_nature_factor("atk", "atk", 0) == 1.0  # neutral nature


def test_item_follows_moves_in_the_set(catalog, prior):
    pool = prior._pool("garchomp")
    rng = random.Random(2)
    with_status = sum(
        prior._pick_item(pool, None, rng, Facts(), ["swordsdance", "earthquake"]) == "assaultvest"
        for _ in range(4000)
    )
    attacks_only = sum(
        prior._pick_item(pool, None, rng, Facts(), ["earthquake", "dragonclaw"]) == "assaultvest"
        for _ in range(4000)
    )
    assert attacks_only > 0 and with_status < 0.2 * attacks_only


# ------------------------------------------------------------------ residual
def _evidence(kind=EvidenceKind.SPEED_ORDER, idx=10):
    return Evidence(kind, Precision.PROBABILISTIC, "garchomp", 1, idx, {})


def test_residual_component_respects_facts(prior):
    b = PokemonBelief(
        "garchomp", prior, 64, random.Random(3), lambda e, h: 0.0,
        residual_count=32, residual_mass=0.05,
    )  # fmt: skip
    assert 0 < b.residual_weight() < 1
    b.add_fact(Facts(item="leftovers", moves=frozenset({"earthquake"})), "test")
    w = b.weighted()
    assert w and math.isclose(sum(p for _, p in w), 1.0)
    assert all(h.item_id == "leftovers" and "earthquake" in h.move_ids for h, _ in w)


def test_residual_weight_grows_when_evidence_favours_unusual_spreads(prior):
    def lik(e, h):  # evidence only explained by an intermediate speed investment
        return 0.0 if 10 <= h.stat_points[5] <= 20 else math.log(1e-6)

    b = PokemonBelief(
        "garchomp", prior, 128, random.Random(4), lik, residual_count=64, residual_mass=0.05
    )
    before = b.residual_weight()
    b.apply(_evidence())
    assert b.residual_weight() > before
    mass_mid = sum(p for h, p in b.weighted() if 10 <= h.stat_points[5] <= 20)
    assert mass_mid > 0.9


# ------------------------------------------------------------------ item-use evidence
GARCHOMP_EQ = "|move|p2a: Garchomp|Earthquake|p1a: Dragonite"
GARCHOMP_DC = "|move|p2a: Garchomp|Dragon Claw|p1a: Dragonite"
GARCHOMP_SD = "|move|p2a: Garchomp|Swords Dance|p2a: Garchomp"


def test_choice_lock_evidence_once_and_assault_vest(catalog):
    lines = [GARCHOMP_EQ, "|-immune|p1a: Dragonite", "|turn|2", GARCHOMP_DC,
             "|-damage|p1a: Dragonite|100/168", "|turn|3", GARCHOMP_EQ, "|-immune|p1a: Dragonite",
             "|turn|4", GARCHOMP_SD, "|-boost|p2a: Garchomp|atk|2", "|turn|5"]  # fmt: skip
    _, evs = extract(catalog, lines)
    use = kinds(evs, EvidenceKind.ITEM_USE)
    assert [e.data["constraints"] for e in use] == [["choice"], ["assaultvest"]]
    assert all(e.precision is Precision.PROBABILISTIC for e in use)


def test_item_use_unsupported_after_the_item_changed(catalog):
    lines = [GARCHOMP_EQ, "|-immune|p1a: Dragonite",
             "|-item|p2a: Garchomp|Choice Scarf|[from] move: Trick", "|turn|2",
             GARCHOMP_DC, "|-damage|p1a: Dragonite|100/168", "|turn|3"]  # fmt: skip
    _, evs = extract(catalog, lines)
    use = kinds(evs, EvidenceKind.ITEM_USE)
    assert use and use[0].precision is Precision.UNSUPPORTED


def test_item_use_likelihood_and_klutz(catalog, config):
    lik = LikelihoodModel(catalog, config)
    e = Evidence(EvidenceKind.ITEM_USE, Precision.PROBABILISTIC, "garchomp", 2, 5,
                 {"constraints": ["choice"]})  # fmt: skip
    sp = (2, 32, 0, 0, 0, 32)
    band = make_hypothesis("garchomp", "roughskin", "choiceband", "jolly", sp, ["earthquake"])
    sash = make_hypothesis("garchomp", "roughskin", "focussash", "jolly", sp, ["earthquake"])
    assert lik.loglik(e, sash) == 0.0
    assert lik.loglik(e, band) == pytest.approx(math.log(lik.item_use_eps))
    klutz = dataclasses.replace(band, ability_id="klutz")
    assert lik.loglik(e, klutz) == 0.0


# ------------------------------------------------------------------ snapshot / engine
def _engine(catalog, config, prior, lines):
    eng = InferenceEngine(catalog, config, prior, "battle-x")
    eng.initialize(obs(), "battle-x")
    stream = EventStream("battle-x", "p1")
    eng.update(obs(), stream.feed(lines, 0), len(lines))
    return eng, stream


def test_snapshot_is_a_frozen_copy_of_the_latest_belief(catalog, config, prior):
    base = HEADER + LEADS
    eng, stream = _engine(catalog, config, prior, base)
    snap = BeliefSnapshot.from_belief("battle-x", eng.get_belief(), config.hash)
    assert snap.protocol_index == len(base)
    assert not snap.mons["garchomp"].facts.moves  # nothing beyond the fed prefix
    with pytest.raises(TypeError):
        snap.mons["garchomp"] = None  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        snap.mons["garchomp"].probs = ()  # type: ignore[misc]
    before = snap.mons["garchomp"].probs
    more = [GARCHOMP_EQ, "|-immune|p1a: Dragonite", "|turn|2"]
    eng.update(obs(turn=2), stream.feed(more, len(base)), len(base) + len(more))
    later = BeliefSnapshot.from_belief("battle-x", eng.get_belief(), config.hash)
    assert later.version > snap.version and later.protocol_index > snap.protocol_index
    assert snap.mons["garchomp"].probs == before  # old snapshot unchanged
    assert all("earthquake" in h.move_ids for h in later.mons["garchomp"].hypotheses)


def test_item_use_evidence_is_applied_once(catalog, config, prior):
    lines = HEADER + LEADS + [GARCHOMP_EQ, "|-immune|p1a: Dragonite", "|turn|2"]
    lines += [GARCHOMP_DC, "|-damage|p1a: Dragonite|100/168", "|turn|3"]
    eng, _ = _engine(catalog, config, prior, lines)
    applied = [a for a in eng.log if a.evidence.kind is EvidenceKind.ITEM_USE and a.applied]
    assert len(applied) == 1
    for a in list(eng.log):
        eng._apply(a.evidence)  # re-applying the same evidence is skipped
    assert eng.stats.duplicates_skipped >= len(eng.log)
    w = eng.get_belief().view("garchomp").item()
    assert w.p("choicescarf") < 0.01 and w.p("choiceband") < 0.01


# ------------------------------------------------------------------ opponent model
def _model(catalog, **over):
    raw = {"models": {"uniform": 0.25, "attack_first": 0.25, "max_damage": 0.25, "tactical": 0.25}}
    raw.update(over)
    return OpponentModel(catalog, ActionModelConfig.from_raw(raw))


def _view(catalog, opponent, last_move=None):
    party = [own(1, "Dragonite, L50", ["dragonclaw", "extremespeed", "earthquake", "roost"],
                 active=True, catalog=catalog),
             own(2, "Gengar, L50", ["shadowball", "sludgebomb", "focusblast", "protect"],
                 catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opponent)
    view = build_view(ctx.observation, ctx.legal_actions, ctx.kind, catalog)
    if last_move is not None:
        view.opp_last_move = last_move
    return ctx, view


SETS = {
    "scarf": make_hypothesis("garchomp", "roughskin", "choicescarf", "jolly", (2, 32, 0, 0, 0, 32),
                             ["earthquake", "dragonclaw", "stoneedge", "firefang"]),
    "sd": make_hypothesis("garchomp", "roughskin", "lifeorb", "adamant", (2, 32, 0, 0, 0, 32),
                          ["earthquake", "dragonclaw", "swordsdance", "stoneedge"]),
    "bulky": make_hypothesis("garchomp", "roughskin", "leftovers", "impish", (32, 2, 32, 0, 0, 0),
                             ["earthquake", "dragontail", "stealthrock", "toxic"]),
}  # fmt: skip


def test_action_probabilities_are_normalised(catalog):
    _ctx, view = _view(catalog, opp("Garchomp", catalog=catalog))
    m = _model(catalog)
    for h in SETS.values():
        cands = m.candidates(view, h, mega_available=False, forced=False)
        s = opponent_set(catalog, h, view.opp.species)
        a = with_set(DEFAULT_ASSUMPTIONS, s)
        probs = m.probabilities(view, cands, opp_combatant(view.opp, a), a, {"active": 0.3})
        assert math.isclose(sum(probs.values()), 1.0) and probs[OTHER] > 0
        assert all(p > 0 for p in probs.values())


def test_choice_lock_restricts_predicted_moves(catalog):
    _ctx, view = _view(catalog, opp("Garchomp", catalog=catalog), last_move="earthquake")
    m = _model(catalog)
    locked = m.candidates(view, SETS["scarf"], mega_available=False, forced=False)
    free = m.candidates(view, SETS["sd"], mega_available=False, forced=False)
    assert [b.move_id for b in locked if b.kind == "move"] == ["earthquake"]
    assert len([b for b in free if b.kind == "move"]) == 4


def test_marginalisation_aggregates_by_action_id():
    eq = OppAction("move:earthquake", "move", "earthquake")
    dc = OppAction("move:dragonclaw", "move", "dragonclaw")
    d1 = {eq: 0.6, dc: 0.3, OTHER: 0.1}
    d2 = {OppAction("move:earthquake", "move", "earthquake"): 0.2, OTHER: 0.8}
    out = marginalize([d1, d2])
    assert out["move:earthquake"] == pytest.approx(0.4)
    assert out["move:dragonclaw"] == pytest.approx(0.15)
    assert sum(out.values()) == pytest.approx(1.0)


def test_ko_probability_over_rolls():
    assert ko_probability(0.0, 0.5) == 0.0
    assert ko_probability(1.0, 0.5) == 1.0
    assert 0.0 < ko_probability(0.5, 0.5) < 1.0  # average roll exactly the remaining HP


# ------------------------------------------------------------------ policies
def _snapshot(hyps, probs, key="garchomp"):
    mon = MonSnapshot(key, tuple(hyps), tuple(probs), Facts(), 0.0, None)
    return BeliefSnapshot("battle-test", 3, 5, 100, "h", {key: mon}, {key: 1.0}, (key,))


def _policy(cls, catalog, **decision):
    bc = BayesianConfig.load()
    if decision:
        raw = {**bc.raw, "decision": {**bc.raw["decision"], **decision}}
        bc = BayesianConfig(raw, bc.path)
    p = cls(catalog, None, TacticalConfig.load(), bc)
    p.reseed(0)
    p.explain = True
    return p


def _ctx_with(ctx, snap, ms=1.0):
    return dataclasses.replace(ctx, belief=snap, belief_ms=ms)


def test_expected_score_matches_hand_computation(catalog):
    ctx, view = _view(catalog, opp("Garchomp", hp=0.45, catalog=catalog))
    frail = make_hypothesis("garchomp", "roughskin", "focussash", "jolly", (0, 32, 2, 0, 0, 32),
                            ["earthquake", "dragonclaw", "stoneedge", "firefang"])  # fmt: skip
    bulky = SETS["bulky"]
    p = _policy(BayesianPolicy, catalog)
    p.choose(_ctx_with(ctx, _snapshot([frail, bulky], [0.5, 0.5])))
    rows = {r["action"]: r for r in p.last_info["candidates"]}
    assert p.last_info["samples"] == 32
    # hand computation: Tactical scores under each set, averaged with weights 1/2
    t = TacticalPolicy(catalog, None, TacticalConfig.load())
    base = t.assumptions
    expected: dict[str, float] = {}
    for h in (frail, bulky):
        s = opponent_set(catalog, h, view.opp.species, speed_field(view), view.opp.status)
        t.assumptions = with_set(base, s)
        for b in t.evaluate(view):
            expected[b.action.command()] = expected.get(b.action.command(), 0.0) + 0.5 * b.total
    for cmd, val in expected.items():
        assert rows[cmd]["expected"] == pytest.approx(val, abs=1e-3)


def test_expectation_is_not_the_average_set(catalog):
    """With a 50/50 belief over a fast frail set and a slow bulky set, the fast set
    outspeeds and KOs our Dragonite while the bulky one does not: the expected survival
    of an attacking move is 0.5, which no single (average) set yields."""
    ctx, _ = _view(catalog, opp("Garchomp", hp=0.45, catalog=catalog))
    frail = make_hypothesis("garchomp", "roughskin", "focussash", "jolly", (0, 32, 2, 0, 0, 32),
                            ["earthquake", "dragonclaw", "stoneedge", "firefang"])  # fmt: skip
    p = _policy(BayesianPolicy, catalog)
    p.choose(_ctx_with(ctx, _snapshot([frail, SETS["bulky"]], [0.5, 0.5])))
    surv = {r["action"]: r["p_survive"] for r in p.last_info["candidates"]}
    assert surv["/choose move 1"] == pytest.approx(0.5)


@pytest.mark.parametrize("name", BELIEF_POLICIES)
def test_belief_policies_return_legal_actions(catalog, champions_data, name):
    ctx, _ = _view(catalog, opp("Garchomp", catalog=catalog))
    p = make_policy(name)
    for seed in range(5):
        p.reseed(seed)
        for snap in (None, _snapshot(list(SETS.values()), [0.5, 0.3, 0.2])):
            assert p.choose(_ctx_with(ctx, snap)) in ctx.legal_actions


def test_predictive_policy_logs_opponent_action_distribution(catalog):
    ctx, _ = _view(catalog, opp("Garchomp", catalog=catalog))
    p = _policy(BayesianPredictivePolicy, catalog)
    p.choose(_ctx_with(ctx, _snapshot(list(SETS.values()), [0.5, 0.3, 0.2])))
    dist = p.last_info["opponent_actions"]
    assert dist and sum(dist.values()) <= 1.0 + 1e-6
    assert all(k.startswith(("move:", "switch:", "other")) for k in dist)


def test_budget_exhausted_falls_back_to_tactical(catalog):
    ctx, view = _view(catalog, opp("Garchomp", catalog=catalog))
    p = _policy(BayesianPolicy, catalog, decision_budget_ms=0)
    action = p.choose(_ctx_with(ctx, _snapshot(list(SETS.values()), [0.5, 0.3, 0.2])))
    assert p.last_info["fallback_policy"] == "tactical" and p.last_info["samples"] == 0
    totals = {b.action.command(): b.total for b in TacticalPolicy(catalog).evaluate(view)}
    assert action in ctx.legal_actions
    assert totals[action.command()] == pytest.approx(max(totals.values()))


def test_no_belief_falls_back_and_never_reads_hidden_info(catalog):
    ctx, _ = _view(catalog, opp("Garchomp", catalog=catalog))
    p = _policy(BayesianPolicy, catalog)
    p.choose(ctx)  # belief None
    assert "no belief" in p.last_info["fallback"]
    assert "belief" not in ctx.observation and "hypotheses" not in str(ctx.observation)


def test_tactical_is_unchanged_without_a_set(catalog):
    a = with_set(DEFAULT_ASSUMPTIONS, None)
    assert a is DEFAULT_ASSUMPTIONS
    sa = SetAssumptions()
    assert sa.to_dict() == DEFAULT_ASSUMPTIONS.to_dict()
    _ctx, view = _view(catalog, opp("Garchomp", catalog=catalog))
    assert opp_combatant(view.opp, sa) == opp_combatant(view.opp, DEFAULT_ASSUMPTIONS)


def test_belief_policy_inference_configs(catalog, champions_data):
    prior_p = make_policy("belief_prior")
    bayes_p = make_policy("bayesian")
    assert prior_p.uses_belief and bayes_p.uses_belief
    cp, cb = prior_p.inference_config(), bayes_p.inference_config()
    assert not cp.evidence_enabled("speed") and not cp.evidence_enabled("damage")
    assert cp.evidence_enabled("deterministic") and cb.evidence_enabled("damage")
    assert cp.hash != cb.hash
    assert not make_policy("tactical").uses_belief


# ------------------------------------------------------------------ draw avoidance
def _corviknight_vs_toxapex(catalog, moves, turn=5):
    party = [own(1, "Corviknight, L50", ["bravebird", "roost", "bulkup", "bodypress"],
                 active=True, hp=205, max_hp=205, catalog=catalog,
                 stats={"atk": 107, "def": 172, "spa": 65, "spd": 107, "spe": 87}),
             own(2, "Metagross, L50", ["meteormash", "zenheadbutt", "bulletpunch", "earthquake"],
                 catalog=catalog)]  # fmt: skip
    ctx, _ = situation(catalog, party, opp("Toxapex", moves=moves, catalog=catalog), turn=turn)
    return build_view(ctx.observation, ctx.legal_actions, ctx.kind, catalog)


def _setup_part(policy, view):
    return next(b for b in policy.evaluate(view) if b.action.command() == "/choose move 3").parts


def test_setup_is_discounted_when_the_opponent_can_remove_boosts(catalog):
    t = TacticalPolicy(catalog, None, TacticalConfig.load())
    plain = _setup_part(t, _corviknight_vs_toxapex(catalog, ["recover"]))["setup"]
    haze = _setup_part(t, _corviknight_vs_toxapex(catalog, ["recover", "haze"]))["setup"]
    assert plain > 0 and haze == pytest.approx(plain * (1 - 0.9))
    # the hypothesis' moves count too: a set with Haze discounts before it is revealed
    s = opponent_set(catalog, make_hypothesis(
        "toxapex", "regenerator", "leftovers", "bold", (32, 0, 32, 0, 2, 0),
        ["toxic", "recover", "haze", "banefulbunker"]), catalog.get_species("toxapex"))  # fmt: skip
    t.assumptions = with_set(t.assumptions, s)
    hyp = _setup_part(t, _corviknight_vs_toxapex(catalog, ["recover"]))["setup"]
    assert hyp < plain


def test_setup_loses_value_near_the_turn_limit(catalog):
    t = TacticalPolicy(catalog, None, TacticalConfig.load())
    early = _setup_part(t, _corviknight_vs_toxapex(catalog, ["recover"], turn=5))["setup"]
    late = _setup_part(t, _corviknight_vs_toxapex(catalog, ["recover"], turn=18))["setup"]
    last = _setup_part(t, _corviknight_vs_toxapex(catalog, ["recover"], turn=20))["setup"]
    assert late == pytest.approx(early * 2 / 5) and last == 0.0


# ------------------------------------------------------------------------ weather
def _mon(types, *, ability=None, item=None):
    stats = dict.fromkeys(("atk", "def", "spa", "spd", "spe"), 120.0)
    return Combatant(tuple(types), stats, {}, 180.0, 1.0, None, ability, item)


def _frac(catalog, move_id, attacker, defender, weather):
    mv = catalog.get_move(move_id)
    return estimate_attack(catalog, mv, attacker, defender, DEFAULT_ASSUMPTIONS, weather=weather)


def test_weather_kinds_from_the_observation():
    assert weather_kind({"snow": {}}) == "snow" and weather_kind({"snowscape": {}}) == "snow"
    assert weather_kind({"sunnyday": {}}) == "sun" and weather_kind({"raindance": {}}) == "rain"
    assert weather_kind({"sandstorm": {}}) == "sand" and weather_kind({}) is None
    assert weather_kind({"hail": {}}) == "hail"  # not snow: no Ice-type Def boost


def test_snow_raises_ice_types_defence_only(catalog):
    atk, ice, normal = _mon(["Normal"]), _mon(["Ice"]), _mon(["Normal"])
    phys = {w: _frac(catalog, "earthquake", atk, ice, w).damage_fraction
            for w in (None, "snow", "hail")}  # fmt: skip
    assert phys["snow"] == pytest.approx(phys[None] / 1.5, rel=0.03)
    assert phys["hail"] == phys[None]
    special = _frac(catalog, "thunderbolt", atk, ice, "snow").damage_fraction
    assert special == _frac(catalog, "thunderbolt", atk, ice, None).damage_fraction
    eq = _frac(catalog, "earthquake", atk, normal, "snow").damage_fraction
    assert eq == _frac(catalog, "earthquake", atk, normal, None).damage_fraction


def test_sand_raises_rock_types_special_defence_only(catalog):
    atk, rock = _mon(["Normal"]), _mon(["Rock"])
    sp = _frac(catalog, "thunderbolt", atk, rock, "sand").damage_fraction
    assert sp == pytest.approx(_frac(catalog, "thunderbolt", atk, rock, None).damage_fraction
                               / 1.5, rel=0.03)  # fmt: skip
    ph = _frac(catalog, "bodyslam", atk, rock, "sand").damage_fraction
    assert ph == _frac(catalog, "bodyslam", atk, rock, None).damage_fraction


def test_sun_and_rain_modify_fire_and_water(catalog):
    atk, tgt = _mon(["Normal"]), _mon(["Normal"])
    fire = {w: _frac(catalog, "flamethrower", atk, tgt, w).damage_fraction
            for w in (None, "sun", "rain")}  # fmt: skip
    assert fire["sun"] == pytest.approx(fire[None] * 1.5)
    assert fire["rain"] == pytest.approx(fire[None] * 0.5)
    water = _frac(catalog, "surf", atk, tgt, "sun").damage_fraction
    assert water == pytest.approx(_frac(catalog, "surf", atk, tgt, None).damage_fraction * 0.5)
    # Utility Umbrella (defender) and Cloud Nine (either side) cancel it
    umb = _mon(["Normal"], item="utilityumbrella")
    assert _frac(catalog, "flamethrower", atk, umb, "sun").damage_fraction == fire[None]
    c9 = _mon(["Normal"], ability="cloudnine")
    assert _frac(catalog, "flamethrower", atk, c9, "sun").damage_fraction == fire[None]
    # Mega Sol: the holder's moves act as in sun whatever the weather
    sol = _mon(["Normal"], ability="megasol")
    assert _frac(catalog, "flamethrower", sol, tgt, None).damage_fraction == fire["sun"]


def test_weather_dependent_two_turn_and_solar_moves(catalog):
    atk, tgt = _mon(["Normal"]), _mon(["Normal"])
    power = {w: _frac(catalog, "solarbeam", atk, tgt, w).power for w in (None, "sun", "rain")}
    assert power == {None: 60.0, "sun": 120.0, "rain": 30.0}
    assert _frac(catalog, "solarbeam", atk, tgt, "snow").power == 30.0
    assert _frac(catalog, "electroshot", atk, tgt, "rain").power == 130.0
    assert _frac(catalog, "electroshot", atk, tgt, None).power == 65.0
    umb = _mon(["Normal"], item="utilityumbrella")  # the holder still charges in sun
    assert _frac(catalog, "solarbeam", umb, tgt, "sun").power == 60.0


def test_policies_read_the_weather_from_the_view(catalog):
    _ctx, view = _view(catalog, opp("Garchomp", catalog=catalog))
    assert view_weather(view) is None
    view.field["weather"] = {"snow": {"started_turn": 1, "turns_left": None}}
    assert view_weather(view) == "snow"
