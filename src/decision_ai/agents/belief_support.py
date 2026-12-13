"""Phase 2B helpers shared by the belief-based policies.

- `opponent_set`: one set hypothesis -> the `OpponentSet` the heuristics use.
- `ko_probability`: share of the 16 damage rolls that knock out.
- `OpponentModel`: candidate actions of the opponent's active Pokémon under one
  hypothesis and their probabilities P(b | theta, h).

Everything here reads only the observation (via StateView), the read-only belief
snapshot and the catalog. Opponent action candidates are *estimates*: they come from
the hypothesis and public information, never from the opponent's request, and are
not guaranteed to be legal for the opponent.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from decision_ai.agents.scoring import (
    Assumptions,
    Combatant,
    OpponentSet,
    SetAssumptions,
    estimate_attack,
    own_combatant,
    view_weather,
)
from decision_ai.battle.state_view import OppMon, OwnMon, StateView
from decision_ai.champions.catalog import Catalog, SpeciesInfo
from decision_ai.ids import to_id
from decision_ai.inference.hypotheses import STATS, PokemonSetHypothesis, species_stats
from decision_ai.inference.pokemon.modifiers import SPEED_ITEMS, TYPE_BOOST_ITEMS
from decision_ai.inference.pokemon.speed_evidence import SpeedField, ability_speed_mod

CHOICE_ITEMS = frozenset({"choiceband", "choicespecs", "choicescarf"})
ROLLS = [r / 100 for r in range(85, 101)]  # Showdown damage roll factors


# ---------------------------------------------------------------- sets
def speed_field(view: StateView) -> SpeedField:
    f = view.field or {}
    terrain = next((x for x in f.get("fields") or () if str(x).endswith("terrain")), None)
    return SpeedField(f.get("weather"), terrain, bool(f.get("trick_room")))


def opponent_set(
    catalog: Catalog,
    h: PokemonSetHypothesis,
    forme: SpeciesInfo,
    sfield: SpeedField | None = None,
    status: str | None = None,
) -> OpponentSet | None:
    """Stats of the public forme under hypothesis `h`. Approximations (documented):
    item multipliers are folded into the stats (Choice Band / Specs / Assault Vest
    x1.5, Life Orb x1.3, type boosters x1.2 on the matching stat), as are speed items
    and weather / terrain speed abilities. Partial hypotheses (no spread) -> None."""
    stats = species_stats(forme, h, catalog)
    if stats is None:
        return None
    d = {s: float(v) for s, v in zip(STATS, stats, strict=True)}
    item, ability = h.item_id or None, h.ability_id
    if item == "choiceband":
        d["atk"] *= 1.5
    elif item == "choicespecs":
        d["spa"] *= 1.5
    elif item == "assaultvest":
        d["spd"] *= 1.5
    elif item == "lifeorb":
        d["atk"] *= 1.3
        d["spa"] *= 1.3
    elif item in TYPE_BOOST_ITEMS:
        d["atk"] *= 1.2
        d["spa"] *= 1.2
    if item in SPEED_ITEMS:
        d["spe"] *= SPEED_ITEMS[item] / 4096
    if sfield is not None:
        d["spe"] *= ability_speed_mod(ability, sfield, status) / 4096
    return OpponentSet(
        species_id=forme.id,
        stats={s: d[s] for s in ("atk", "def", "spa", "spd", "spe")},
        max_hp=d["hp"],
        move_ids=tuple(h.move_ids or ()),
        item=item,
        ability=ability,
    )


def with_set(a: Assumptions, s: OpponentSet | None) -> Assumptions:
    if s is None:
        return a
    fields = {k: getattr(a, k) for k in a.__dataclass_fields__ if k != "opponent_set"}
    return SetAssumptions(**fields, opponent_set=s)


def ko_probability(damage_fraction: float, hp_fraction: float) -> float:
    """P(KO) over the 16 rolls, given the *average-roll* damage fraction (heuristic:
    crits, multi-hits and most modifiers ignored)."""
    if damage_fraction <= 0 or hp_fraction <= 0:
        return 0.0 if hp_fraction > 0 else 1.0
    top = damage_fraction / 0.925
    return sum(1 for r in ROLLS if top * r >= hp_fraction - 1e-9) / len(ROLLS)


# ---------------------------------------------------------------- opponent actions
@dataclass(frozen=True)
class OppAction:
    """Estimated opponent action. id: "move:<id>", "move:<id>+mega", "switch:<key>",
    "switch:unrevealed" or "other"."""

    id: str
    kind: str  # move / switch / other
    move_id: str | None = None
    target: str | None = None  # switch target key ("unrevealed" for an unseen one)
    mega: bool = False


OTHER = OppAction("other", "other")


@dataclass
class ActionModelConfig:
    weights: dict[str, float]  # model name -> mixture weight
    temperature: float
    epsilon: float  # uniform exploration share
    other_mass: float  # unmodelled actions
    mega_probability: float
    switch_cost: float

    @classmethod
    def from_raw(cls, raw: dict[str, Any]) -> ActionModelConfig:
        return cls(
            weights={k: float(v) for k, v in raw.get("models", {"uniform": 1.0}).items()},
            temperature=float(raw.get("temperature", 0.15)),
            epsilon=float(raw.get("epsilon", 0.1)),
            other_mass=float(raw.get("other_mass", 0.03)),
            mega_probability=float(raw.get("mega_probability", 0.9)),
            switch_cost=float(raw.get("switch_cost", 0.15)),
        )


MODELS = ("uniform", "attack_first", "max_damage", "tactical")


def softmax(scores: Sequence[float], temperature: float) -> list[float]:
    if not scores:
        return []
    t = max(temperature, 1e-6)
    m = max(scores)
    ex = [math.exp((s - m) / t) for s in scores]
    z = sum(ex)
    return [e / z for e in ex]


class OpponentModel:
    """P(b | theta, h) for the opponent's active Pokémon (theta = its hypothesis).

    Candidates: the hypothesis's moves (restricted by public constraints: Choice lock
    when the hypothesis holds a Choice item, Taunt / Assault Vest forbid status moves,
    Encore repeats), each with a mega variant when the hypothesis holds this species'
    stone and the opponent has not used mega evolution; switches to the revealed,
    non-fainted bench and to one unrevealed slot. Unknown constraints (PP, disable...)
    are not invented. Scores from the configured models are turned into probabilities
    with a softmax, mixed, smoothed with epsilon-uniform and an explicit `other`."""

    def __init__(self, catalog: Catalog, cfg: ActionModelConfig) -> None:
        self.catalog = catalog
        self.cfg = cfg

    # -------------------------------------------------- candidates
    def candidates(
        self,
        view: StateView,
        h: PokemonSetHypothesis,
        *,
        mega_available: bool,
        forced: bool,
        keys: frozenset[str] = frozenset(),
    ) -> list[OppAction]:
        opp = view.opp
        out: list[OppAction] = []
        if not forced and opp is not None and not opp.fainted:
            moves = [m for m in (h.move_ids or ()) if self.catalog.has_move(m)]
            held = opp.item if opp.item is not None else h.item_id  # public current item wins
            last = view.opp_last_move
            vol = set(opp.volatiles)
            if held in CHOICE_ITEMS and last in moves:
                moves = [last]
            if "encore" in vol and last in moves:
                moves = [last]
            if "taunt" in vol or held == "assaultvest":
                moves = [m for m in moves if self.catalog.get_move(m).category != "Status"]
            stone = self.catalog._items.get(h.item_id or "")
            can_mega = (
                mega_available
                and not opp.is_mega
                and stone is not None
                and bool(stone.mega_stone)
                and opp.item is None  # still holding the (unrevealed) initial item
            )
            for m in moves:
                out.append(OppAction(f"move:{m}", "move", m))
                if can_mega:
                    out.append(OppAction(f"move:{m}+mega", "move", m, mega=True))
        if "trapped" not in (opp.volatiles if opp else ()):
            active = belief_key(opp, keys)
            for m in view.opp_seen:
                if m.fainted or m.active or m.species is None:
                    continue
                key = belief_key(m, keys)
                if key is not None and key != active:
                    out.append(OppAction(f"switch:{key}", "switch", target=key))
            if view.opp_unrevealed:
                out.append(OppAction("switch:unrevealed", "switch", target="unrevealed"))
        return out

    # -------------------------------------------------- probabilities
    def probabilities(
        self,
        view: StateView,
        cands: list[OppAction],
        opp_attacker: Combatant | None,
        a: Assumptions,
        my_threat: dict[str, float],
    ) -> dict[OppAction, float]:
        """P(b | theta, h) over `cands` plus OTHER. `opp_attacker`: the hypothesis's
        combatant; `my_threat`: our best damage fraction vs each switch target key and
        vs the active ("active")."""
        cfg = self.cfg
        if not cands:
            return {OTHER: 1.0}
        me = own_combatant(view.me, view.my_boosts) if view.me is not None else None
        wx = view_weather(view)
        dmg: dict[OppAction, float] = {}
        for b in cands:
            if b.kind == "move" and me is not None and opp_attacker is not None:
                mv = self.catalog.get_move(b.move_id or "")
                est = estimate_attack(self.catalog, mv, opp_attacker, me, a, weather=wx)
                dmg[b] = min(est.damage_fraction * est.accuracy, me.hp_fraction)
            else:
                dmg[b] = 0.0
        mix = [0.0] * len(cands)
        total_w = sum(cfg.weights.get(m, 0.0) for m in MODELS)
        for model in MODELS:
            w = cfg.weights.get(model, 0.0)
            if w <= 0:
                continue
            scores = [self._score(model, b, dmg[b], my_threat, me) for b in cands]
            probs = (
                softmax(scores, cfg.temperature)
                if model != "uniform"
                else [1 / len(cands)] * len(cands)
            )
            for i, p in enumerate(probs):
                mix[i] += w / total_w * p
        eps, other = cfg.epsilon, cfg.other_mass
        out = {
            b: (1 - other) * ((1 - eps) * p + eps / len(cands))
            for b, p in zip(cands, mix, strict=True)
        }
        if cfg.mega_probability < 1.0:
            out = self._mega_split(out)
        out[OTHER] = other
        return out

    def _mega_split(self, probs: dict[OppAction, float]) -> dict[OppAction, float]:
        """Mega and non-mega variants of a move share its mass as mega_probability."""
        q = self.cfg.mega_probability
        megas = {b.move_id for b in probs if b.mega}
        out = {}
        for b, p in probs.items():
            if b.kind == "move" and b.move_id in megas:
                pair = p + probs.get(
                    OppAction(f"move:{b.move_id}+mega" if not b.mega else f"move:{b.move_id}",
                              "move", b.move_id, mega=not b.mega), 0.0)  # fmt: skip
                out[b] = pair * (q if b.mega else 1 - q)
            else:
                out[b] = p
        return out

    def _score(
        self,
        model: str,
        b: OppAction,
        dmg: float,
        my_threat: dict[str, float],
        me: Combatant | None,
    ) -> float:
        if model == "attack_first":
            if b.kind == "move":
                return 1.0 if dmg > 0 else 0.3
            return 0.0
        if model == "max_damage":
            return dmg if b.kind == "move" else 0.0
        if model == "tactical":
            if b.kind == "move":
                ko = me is not None and dmg >= me.hp_fraction - 1e-9
                return dmg + (0.6 if ko else 0.0) + (0.05 if dmg == 0 else 0.0)
            # switching is attractive when we threaten the active more than the target
            gain = my_threat.get("active", 0.0) - my_threat.get(
                b.target or "", my_threat.get("active", 0.0)
            )
            return gain - self.cfg.switch_cost
        return 0.0


def marginalize(per_sample: list[dict[OppAction, float]]) -> dict[str, float]:
    """P(b | h) = sum_theta P(theta | h) P(b | theta, h) with equal sample weights,
    aggregated by action id (the same move predicted under different sets is one action)."""
    out: dict[str, float] = {}
    if not per_sample:
        return out
    w = 1.0 / len(per_sample)
    for dist in per_sample:
        for b, p in dist.items():
            out[b.id] = out.get(b.id, 0.0) + w * p
    return out


def own_mon_combatant(mon: OwnMon) -> Combatant:
    return own_combatant(mon)


def belief_key(m: OppMon | None, keys: frozenset[str] | set[str]) -> str | None:
    """Belief key (preview species id) of a public opponent Pokémon: its forme id when
    that is a preview key, else its base species."""
    if m is None or m.species is None:
        return None
    if m.species.id in keys:
        return m.species.id
    base = to_id(m.species.base_species)
    return base if (base in keys or not keys) else None
