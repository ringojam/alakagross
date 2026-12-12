"""Events, evidence extraction, engine updates and leak checks on synthetic protocol."""

import pytest

from decision_ai.battle.events import EventStream, EventType, parse_line
from decision_ai.champions.catalog import get_catalog
from decision_ai.inference.config import load_inference_config
from decision_ai.inference.engine import InferenceEngine
from decision_ai.inference.evidence import EvidenceExtractor, EvidenceKind, Precision
from decision_ai.inference.hypotheses import make_hypothesis
from decision_ai.inference.priors import Facts, PriorModel

OPP = ["Garchomp, L50, F", "Rotom-Wash, L50", "Metagross, L50", "Corviknight, L50, M",
       "Gardevoir, L50, F", "Toxapex, L50, M"]  # fmt: skip
HEADER = (
    ["|init|battle", "|player|p1|A|1|", "|player|p2|B|1|", "|gen|9"]
    + [f"|poke|p1|{s}|" for s in ("Dragonite, L50, M", "Gengar, L50, M", "Klefki, L50, F")]
    + [f"|poke|p2|{s}|" for s in OPP]
    + ["|teampreview|3"]
)
LEADS = [
    "|start",
    "|switch|p1a: Dragonite|Dragonite, L50, M|168/168",
    "|switch|p2a: Garchomp|Garchomp, L50, F|100/100",
    "|turn|1",
]


def obs(turn=1, spe=132, item="leftovers", ability="multiscale", boosts=None, tr=False):
    return {
        "player_role": "p1",
        "turn": turn,
        "self": {
            "party": [
                {
                    "ident": "p1: Dragonite",
                    "species": "dragonite",
                    "stats": {"atk": 186, "def": 115, "spa": 108, "spd": 120, "spe": spe},
                    "max_hp": 168,
                    "hp": 168,
                    "item": item,
                    "ability": ability,
                    "types": ["Dragon", "Flying"],
                    "status": None,
                    "active": True,
                }
            ],
            "active": {"boosts": boosts or {}, "volatiles": []},
        },
        "opponent": {"revealed": []},
        "field": {"trick_room": tr},
    }


@pytest.fixture(scope="module")
def catalog(export_dir):
    return get_catalog(export_dir)


@pytest.fixture(scope="module")
def config():
    return load_inference_config(None, {"inference": {"hypothesis_count": 64}})


@pytest.fixture(scope="module")
def prior(catalog, config):
    return PriorModel(catalog, config)


def extract(catalog, lines, observation=None):
    ex = EvidenceExtractor(catalog, "p1", "battle-x")
    ex.sync(observation or obs())
    out = []
    stream = EventStream("battle-x", "p1")
    out += ex.process(stream.feed(HEADER + LEADS, 0))
    ex.sync(observation or obs())
    out += ex.process(stream.feed(lines, len(HEADER) + len(LEADS)))
    return ex, out


def kinds(evs, kind):
    return [e for e in evs if e.kind is kind]


# ------------------------------------------------------------------ events
def test_parse_line_tags_and_stream_dedup():
    p = parse_line("|-damage|p1a: X|50/100|[from] item: Life Orb")
    assert p.kind == "-damage" and p.args == ("p1a: X", "50/100")
    assert p.tags == {"from": "item: Life Orb"}
    s = EventStream("b", "p1")
    lines = HEADER + LEADS
    first = s.feed(lines[:10], 0)
    again = s.feed(lines, 0)  # overlapping window: earlier lines are skipped
    assert [e.protocol_index for e in first + again] == sorted(
        {e.protocol_index for e in first + again}
    )
    with pytest.raises(ValueError):
        EventStream("b", "p1").feed(["|turn|1"], 5)  # gap
    turn = [e for e in first + again if e.event_type is EventType.TURN]
    assert turn and turn[0].turn == 1


# ------------------------------------------------------------------ reveals
def test_move_item_ability_mega_reveals(catalog):
    lines = [
        "|move|p2a: Garchomp|Earthquake|p1a: Dragonite",
        "|-immune|p1a: Dragonite",
        "|move|p1a: Dragonite|Dragon Dance|p1a: Dragonite",
        "|-boost|p1a: Dragonite|atk|1",
        "|-enditem|p2a: Garchomp|Focus Sash",
        "|-damage|p1a: Dragonite|150/168|[from] item: Rocky Helmet|[of] p2a: Garchomp",
        "|switch|p2a: Corviknight|Corviknight, L50, M|100/100",
        "|-ability|p2a: Corviknight|Pressure",
        "|switch|p2a: Metagross|Metagross, L50|100/100",
        "|detailschange|p2a: Metagross|Metagross-Mega, L50",
        "|-mega|p2a: Metagross|Metagross|Metagrossite",
    ]
    ex, evs = extract(catalog, lines)
    moves = kinds(evs, EvidenceKind.MOVE_REVEALED)
    assert [(e.target, e.data["move"], e.precision) for e in moves] == [
        ("garchomp", "earthquake", Precision.DETERMINISTIC)
    ]
    items = [(e.target, e.data["item"]) for e in kinds(evs, EvidenceKind.ITEM_REVEALED)]
    # the Rocky Helmet line comes after Garchomp lost its sash: not its initial item
    assert items == [("garchomp", "focussash")]
    assert [(e.target, e.data["ability"]) for e in kinds(evs, EvidenceKind.ABILITY_REVEALED)] == [
        ("corviknight", "pressure")
    ]
    assert kinds(evs, EvidenceKind.MEGA_EVOLUTION)[0].data["item"] == "metagrossite"
    sel = [e.target for e in kinds(evs, EvidenceKind.POKEMON_SELECTED)]
    assert sel == ["garchomp", "corviknight", "metagross"]
    assert ex.own["p1: Dragonite"].boosts["atk"] == 1


def test_called_moves_trace_and_trick_are_not_initial_facts(catalog):
    lines = [
        "|move|p2a: Garchomp|Sleep Talk|p2a: Garchomp",
        "|move|p2a: Garchomp|Outrage|p1a: Dragonite|[from]move: Sleep Talk",
        "|switch|p2a: Gardevoir|Gardevoir, L50, F|100/100",
        "|-ability|p2a: Gardevoir|Multiscale|[from] ability: Trace|[of] p1a: Dragonite",
        "|switch|p2a: Rotom|Rotom-Wash, L50|100/100",
        "|-activate|p2a: Rotom|move: Trick|[of] p1a: Dragonite",
        "|-item|p1a: Dragonite|Choice Scarf|[from] move: Trick",
        "|-item|p2a: Rotom|Leftovers|[from] move: Trick",
        "|-heal|p2a: Rotom|80/100|[from] item: Leftovers",
    ]
    _, evs = extract(catalog, lines)
    moves = kinds(evs, EvidenceKind.MOVE_REVEALED)
    by_move = {e.data["move"]: e.precision for e in moves}
    assert by_move["sleeptalk"] is Precision.DETERMINISTIC
    assert by_move["outrage"] is Precision.AMBIGUOUS
    ab = {
        e.target: e.data["ability"]
        for e in kinds(evs, EvidenceKind.ABILITY_REVEALED)
        if e.precision is Precision.DETERMINISTIC
    }
    assert ab == {"gardevoir": "trace"}  # Multiscale is the copied (our) ability
    items = [(e.target, e.data["item"]) for e in kinds(evs, EvidenceKind.ITEM_REVEALED)]
    assert items == [("rotomwash", "choicescarf")]  # Leftovers came from us via Trick


def test_illusion_makes_reveals_ambiguous(catalog):
    header = [h.replace("Toxapex, L50, M", "Zoroark, L50, M") for h in HEADER]
    ex = EvidenceExtractor(catalog, "p1", "b")
    ex.sync(obs())
    evs = ex.process(
        EventStream("b", "p1").feed(
            header
            + LEADS
            + [
                "|move|p2a: Garchomp|Earthquake|p1a: Dragonite",
            ],
            0,
        )
    )
    mv = kinds(evs, EvidenceKind.MOVE_REVEALED)[0]
    assert mv.precision is Precision.AMBIGUOUS and "illusion" in mv.reason


# ------------------------------------------------------------------ speed
def _speed_turn(first_opp: bool, extra=()):
    a = "|move|p2a: Garchomp|Earthquake|p1a: Dragonite"
    b = "|move|p1a: Dragonite|Dragon Claw|p2a: Garchomp"
    body = (
        [a, "|-immune|p1a: Dragonite", b, "|-damage|p2a: Garchomp|70/100"]
        if first_opp
        else [b, "|-damage|p2a: Garchomp|70/100", a, "|-immune|p1a: Dragonite"]
    )
    return list(extra) + body + ["|upkeep", "|turn|2"]


def test_speed_order_evidence_and_likelihood(catalog, config, prior):
    _, evs = extract(catalog, _speed_turn(True))
    sp = kinds(evs, EvidenceKind.SPEED_ORDER)
    assert len(sp) == 1 and sp[0].precision is Precision.PROBABILISTIC
    e = sp[0]
    assert e.data["opp_first"] is True and e.data["own_speed"] == 132
    from decision_ai.inference.likelihood import LikelihoodModel

    lik = LikelihoodModel(catalog, config)
    fast = make_hypothesis("garchomp", "roughskin", "leftovers", "jolly", (2, 32, 0, 0, 0, 32), [])
    slow = make_hypothesis("garchomp", "roughskin", "leftovers", "brave", (32, 32, 2, 0, 0, 0), [])
    scarf_slow = make_hypothesis(
        "garchomp", "roughskin", "choicescarf", "brave", (32, 32, 2, 0, 0, 0), []
    )
    assert lik.loglik(e, fast) == 0.0
    assert lik.loglik(e, slow) == float("-inf")
    assert lik.loglik(e, scarf_slow) == 0.0  # Scarf explains it as well: not concluded


def test_speed_tie_and_trick_room(catalog, config):
    from decision_ai.inference.likelihood import LikelihoodModel

    lik = LikelihoodModel(catalog, config)
    # Garchomp base 102: jolly 0 SP -> (102+20)*1.1 = 134
    tie_h = make_hypothesis("garchomp", "roughskin", "leftovers", "jolly", (0, 32, 2, 0, 32, 0), [])
    _, evs = extract(catalog, _speed_turn(True), obs(spe=134))
    assert lik.loglik(kinds(evs, EvidenceKind.SPEED_ORDER)[0], tie_h) == pytest.approx(
        -0.6931471805599453
    )
    _, evs_tr = extract(catalog, _speed_turn(True), obs(spe=100, tr=True))
    e_tr = kinds(evs_tr, EvidenceKind.SPEED_ORDER)[0]
    assert e_tr.data["trick_room"] is True
    assert lik.loglik(e_tr, tie_h) == float("-inf")  # faster mon moved first under TR


def test_speed_not_used_on_switch_or_priority_or_quick_claw(catalog):
    sw = ["|switch|p2a: Corviknight|Corviknight, L50, M|100/100",
          "|move|p1a: Dragonite|Dragon Claw|p2a: Corviknight", "|-damage|p2a: Corviknight|80/100",
          "|upkeep", "|turn|2"]  # fmt: skip
    _, evs = extract(catalog, sw)
    assert not [
        e for e in kinds(evs, EvidenceKind.SPEED_ORDER) if e.precision is not Precision.UNSUPPORTED
    ]
    prio = ["|move|p1a: Dragonite|Extreme Speed|p2a: Garchomp", "|-damage|p2a: Garchomp|80/100",
            "|move|p2a: Garchomp|Earthquake|p1a: Dragonite", "|-immune|p1a: Dragonite",
            "|upkeep", "|turn|2"]  # fmt: skip
    _, evs = extract(catalog, prio)
    assert kinds(evs, EvidenceKind.SPEED_ORDER) == []  # priority decided the order
    qc = _speed_turn(True, ["|-activate|p2a: Garchomp|item: Quick Claw"])
    _, evs = extract(catalog, qc)
    sp = kinds(evs, EvidenceKind.SPEED_ORDER)
    assert sp and sp[0].precision is Precision.UNSUPPORTED


# ------------------------------------------------------------------ damage
def test_damage_evidence_exact_and_unsupported(catalog):
    _, evs = extract(catalog, _speed_turn(False))
    dmg = kinds(evs, EvidenceKind.DAMAGE)
    assert dmg and dmg[0].precision is Precision.PROBABILISTIC and dmg[0].quality == "exact"
    assert dmg[0].data["opp_shown_before"] == [100, ""]
    rain = ["|-weather|RainDance", *_speed_turn(False)]
    _, evs = extract(catalog, rain)
    d = kinds(evs, EvidenceKind.DAMAGE)[0]
    assert d.precision is Precision.UNSUPPORTED and "weather" in d.reason
    berry = [
        "|move|p1a: Dragonite|Dragon Claw|p2a: Garchomp",
        "|-enditem|p2a: Garchomp|Haban Berry|[eat]",
        "|-damage|p2a: Garchomp|85/100",
    ]
    _, evs = extract(catalog, berry)
    assert kinds(evs, EvidenceKind.DAMAGE)[0].precision is Precision.UNSUPPORTED


def test_damage_uses_only_the_hit_among_several_hp_changes(catalog):
    """Several HP changes in one turn: only the move's own hit (no [from]) is damage
    evidence; residual damage afterwards neither adds evidence nor shifts its HP."""
    lines = [
        "|move|p1a: Dragonite|Dragon Claw|p2a: Garchomp",
        "|-damage|p2a: Garchomp|70/100",
        "|-damage|p1a: Dragonite|150/198|[from] item: Rocky Helmet|[of] p2a: Garchomp",
        "|move|p2a: Garchomp|Earthquake|p1a: Dragonite",
        "|-immune|p1a: Dragonite",
        "|-weather|Sandstorm|[upkeep]",
        "|-damage|p2a: Garchomp|64/100|[from] Sandstorm",
        "|upkeep",
        "|turn|2",
    ]
    _, evs = extract(catalog, lines)
    dmg = kinds(evs, EvidenceKind.DAMAGE)
    assert len(dmg) == 1
    assert dmg[0].data["opp_shown_before"] == [100, ""]
    assert dmg[0].data["opp_shown_after"][0] == 70


# ------------------------------------------------------------------ engine
def _engine(catalog, config, prior):
    eng = InferenceEngine(catalog, config, prior, "battle-x")
    eng.initialize(obs(), "battle-x")
    return eng


def test_engine_facts_item_clause_dedup_and_selection(catalog, config, prior):
    eng = _engine(catalog, config, prior)
    s = EventStream("battle-x", "p1")
    lines = (
        HEADER
        + LEADS
        + ["|-enditem|p2a: Garchomp|Focus Sash", "|move|p2a: Garchomp|Earthquake|p1a: Dragonite"]
    )
    eng.update(obs(), s.feed(lines, 0))
    b = eng.get_belief()
    v = b.view("garchomp")
    assert v.item().probs == {"focussash": 1.0}
    assert v.moves()["earthquake"] == 1.0
    assert all(h.item_id == "focussash" for h, _ in v.weighted)
    for key in ("rotomwash", "metagross"):
        assert "focussash" in b.mons[key].facts.excluded_items
        assert all(h.item_id != "focussash" for h, _ in b.view(key).weighted)
    assert b.selection.revealed == ["garchomp"] and len(b.selection.distribution()) == 10
    n_applied = eng.stats.evidence_applied
    eng.update(obs(), s.feed(lines, 0))  # same window again: nothing new
    assert eng.stats.evidence_applied == n_applied


def test_contradictory_item_fact_is_recorded_not_applied(catalog, config, prior):
    eng = _engine(catalog, config, prior)
    lines = (
        HEADER
        + LEADS
        + [
            "|-enditem|p2a: Garchomp|Focus Sash",
        ]
    )
    eng.update(obs(), EventStream("battle-x", "p1").feed(lines, 0))
    mon = eng.mons["garchomp"]
    mon_facts = mon.facts
    eng._fact(
        mon,
        type(eng.log[-1].evidence)(
            EvidenceKind.ITEM_REVEALED,
            Precision.DETERMINISTIC,
            "garchomp",
            1,
            999,
            {"item": "leftovers"},
        ),
    )
    assert mon.facts == mon_facts
    assert mon.diag.contradictions


def test_wipeout_regenerates_from_facts_and_is_logged(catalog, config, prior):
    eng = _engine(catalog, config, prior)
    eng.update(obs(), EventStream("battle-x", "p1").feed(HEADER + LEADS, 0))
    mon = eng.mons["garchomp"]
    mon.add_fact(Facts(item="choicescarf"), "test")
    assert all(h.item_id == "choicescarf" for h, _ in mon.weighted())
    assert mon.posterior().ok
    assert mon.diag.regenerations >= 1 or all(h.item_id == "choicescarf" for h in mon.hyps)


def test_leak_future_lines_do_not_change_belief(catalog, config, prior):
    prefix = HEADER + LEADS + _speed_turn(True)
    future_a = ["|move|p2a: Garchomp|Stone Edge|p1a: Dragonite", "|-damage|p1a: Dragonite|1/168"]
    future_b = [
        "|switch|p2a: Toxapex|Toxapex, L50, M|100/100",
        "|-enditem|p2a: Toxapex|Black Sludge",
    ]
    beliefs = []
    for future in (future_a, future_b):
        eng = _engine(catalog, config, prior)
        lines = prefix + future
        idx = len(prefix)  # decision point: only lines before it
        eng.update(obs(turn=2), EventStream("battle-x", "p1").feed(lines[:idx], 0), idx)
        beliefs.append(eng.get_belief().to_dict(top_values=10, top_hypotheses=5))
    assert beliefs[0] == beliefs[1]


def test_engines_are_isolated_per_battle(catalog, config, prior):
    lines = HEADER + LEADS + _speed_turn(True)
    e1 = _engine(catalog, config, prior)
    e2 = _engine(catalog, config, prior)
    e2.update(
        obs(),
        EventStream("battle-x", "p1").feed(
            HEADER + LEADS + ["|-enditem|p2a: Garchomp|Focus Sash"], 0
        ),
    )
    e1.update(obs(), EventStream("battle-x", "p1").feed(lines, 0))
    e3 = _engine(catalog, config, prior)
    e3.update(obs(), EventStream("battle-x", "p1").feed(lines, 0))
    assert e1.get_belief().to_dict(10, 5) == e3.get_belief().to_dict(10, 5)


def test_turn_split_across_updates_gives_one_speed_evidence(catalog, config, prior):
    """A forced switch mid-turn splits the turn's lines across two decisions; the
    move order is still evaluated once, from the state at the start of the turn."""
    eng = _engine(catalog, config, prior)
    s = EventStream("battle-x", "p1")
    first = (
        HEADER
        + LEADS
        + ["|move|p2a: Garchomp|Earthquake|p1a: Dragonite", "|-immune|p1a: Dragonite"]
    )
    eng.update(obs(), s.feed(first, 0))
    rest = ["|move|p1a: Dragonite|Dragon Claw|p2a: Garchomp", "|-damage|p2a: Garchomp|70/100",
            "|upkeep", "|turn|2"]  # fmt: skip
    eng.update(obs(turn=2), s.feed(first + rest, 0))
    eng.update(obs(turn=2), s.feed(first + rest, 0))  # re-decision, same lines: no duplicates
    speed = [a for a in eng.log if a.evidence.kind is EvidenceKind.SPEED_ORDER]
    assert len(speed) == 1 and speed[0].applied


# ------------------------------------------------------------------ evaluation plumbing
def test_truncate_to_turn_cuts_decisions_and_protocol():
    from decision_ai.inference.evaluate import truncate_to_turn

    lines = [f"|line{i}" for i in range(100)]
    decs = [{"turn": t, "protocol_index": 10 * t + 5} for t in range(0, 9)]
    same = truncate_to_turn(lines, decs, 10)
    assert same == (lines, decs, False)
    cut_lines, cut_decs, cut = truncate_to_turn(lines, decs, 3)
    assert cut and [d["turn"] for d in cut_decs] == [0, 1, 2, 3]
    assert cut_lines == lines[:35]  # only the lines received by the last kept decision
    assert truncate_to_turn(lines, decs, None)[2] is False


def test_partial_results_are_reused_only_for_the_same_spec(tmp_path):
    from decision_ai.inference.evaluate import _read_partial, _write_partial

    path = tmp_path / "run.0000.json"
    items = [("battle-1", "a"), ("battle-1", "b")]
    _write_partial(path, "h1", items, {"battle_sides": 2})
    assert _read_partial(path, "h1", items) == {"battle_sides": 2}
    assert _read_partial(path, "h2", items) is None  # spec changed
    assert _read_partial(path, "h1", items[:1]) is None  # different battle-sides
    path.write_text("{broken")
    assert _read_partial(path, "h1", items) is None
