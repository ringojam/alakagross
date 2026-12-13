"""Set priors: uniform, role-based and empirical (local team corpus).

None of these are usage statistics. The role-based prior is a hand-written,
generic model (base stats + learnset + move data); the empirical prior only uses
the local team files listed in the corpus registry (the existing fixed teams),
whose hashes are recorded so that evaluation teams can be kept disjoint.

`PriorModel.sample(species, rng, facts)` draws one complete set hypothesis
consistent with the deterministic facts. Facts are imposed by conditioning
where it is cheap (role posterior given the item / revealed moves, item and
ability fixed, revealed moves forced into the set) - an approximation of the
exact conditional prior that is documented in docs/phases/phase_02a.md.
"""

from __future__ import annotations

import math
import random
from bisect import bisect
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import TYPE_CHECKING, Any

from decision_ai.champions.mechanics import HAZARDS, SCREENS
from decision_ai.ids import to_id
from decision_ai.inference.hypotheses import (
    SP_MAX_PER_STAT,
    SP_MAX_TOTAL,
    STATS,
    PokemonSetHypothesis,
    make_hypothesis,
    natures,
)

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog
    from decision_ai.inference.config import InferenceConfig

CHOICE_ITEMS = frozenset({"choiceband", "choicespecs", "choicescarf"})


@dataclass(frozen=True)
class Facts:
    """Deterministic facts about one opponent Pokémon's initial set."""

    item: str | None = None  # "" = known to hold nothing
    excluded_items: frozenset[str] = frozenset()  # Item Clause: held by a teammate
    ability: str | None = None
    moves: frozenset[str] = frozenset()

    def consistent(self, h: PokemonSetHypothesis) -> bool:
        if self.item is not None and h.item_id != self.item:
            return False
        if h.item_id and h.item_id in self.excluded_items:
            return False
        if self.ability is not None and h.ability_id != self.ability:
            return False
        return not (self.moves and (h.move_ids is None or not self.moves <= set(h.move_ids)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "excluded_items": sorted(self.excluded_items),
            "ability": self.ability,
            "moves": sorted(self.moves),
        }


def _choice(rng: random.Random, items: list, weights: list[float]):
    cum = list(accumulate(weights))
    if not cum or cum[-1] <= 0:
        raise ValueError("no positive weight")
    return items[bisect(cum, rng.random() * cum[-1])]


def _sample_without_replacement(
    rng: random.Random, items: list[str], weights: list[float], k: int
) -> list[str]:
    pool = list(zip(items, weights, strict=True))
    out: list[str] = []
    while pool and len(out) < k:
        idx = _choice(rng, list(range(len(pool))), [w for _, w in pool])
        out.append(pool.pop(idx)[0])
    return out


def uniform_sp(rng: random.Random) -> tuple[int, ...]:
    """A random full spread (total 66, each <= 32)."""
    raw = [rng.expovariate(1.0) for _ in STATS]
    s = sum(raw)
    sp = [min(SP_MAX_PER_STAT, int(SP_MAX_TOTAL * r / s)) for r in raw]
    while sum(sp) < SP_MAX_TOTAL:
        i = rng.randrange(6)
        if sp[i] < SP_MAX_PER_STAT:
            sp[i] += 1
    return tuple(sp)


def wide_sp(rng: random.Random, focus: list[float], p_fast: float, p_mid: float) -> tuple[int, ...]:
    """A broad spread correlated with a role (Phase 2B).

    Speed: intermediate 1..31 with probability `p_mid`, else 32 with probability
    `p_fast` / 0 otherwise. The rest (up to 66, each <= 32) goes to the other stats
    in random chunks chosen in proportion to `focus` (hp, atk, def, spa, spd weights),
    so role-typical stats get most points but any split can occur."""
    r = rng.random()
    if r < p_mid:
        spe = rng.randint(1, SP_MAX_PER_STAT - 1)
    else:
        spe = SP_MAX_PER_STAT if rng.random() < p_fast else 0
    out = [0, 0, 0, 0, 0, spe]
    left = SP_MAX_TOTAL - spe
    idx = [0, 1, 2, 3, 4]
    while left > 0:
        open_ = [i for i in idx if out[i] < SP_MAX_PER_STAT]
        if not open_:
            break
        i = _choice(rng, open_, [focus[j] for j in open_])
        add = min(left, SP_MAX_PER_STAT - out[i], rng.randint(1, 12))
        out[i] += add
        left -= add
    return tuple(out)


def speed_nature_factor(nature_plus: str | None, nature_minus: str | None, spe_sp: int) -> float:
    """Nature / speed-investment correlation: +Spe natures go with high speed SP,
    -Spe natures (Trick Room, speed control) with none."""
    f = 1.0
    if nature_plus == "spe" and nature_plus != nature_minus:
        f *= 2.5 if spe_sp >= 24 else (0.3 if spe_sp <= 4 else 1.0)
    if nature_minus == "spe" and nature_plus != nature_minus:
        f *= 3.0 if spe_sp <= 4 else (0.2 if spe_sp >= 24 else 1.0)
    return f


def jitter_sp(rng: random.Random, sp: tuple[int, ...], max_points: int = 8) -> tuple[int, ...]:
    out = list(sp)
    for _ in range(rng.randint(1, max_points)):
        src = rng.choice([i for i, v in enumerate(out) if v > 0])
        dst = rng.choice([i for i, v in enumerate(out) if v < SP_MAX_PER_STAT and i != src])
        out[src] -= 1
        out[dst] += 1
    return tuple(out)


@dataclass
class _Move:
    id: str
    attack: bool
    category: str
    power: float
    stab: bool
    tags: frozenset[str]


@dataclass
class _SpeciesPool:
    species: str
    base: dict[str, int]
    types: tuple[str, ...]
    abilities: list[str]
    ability_weights: list[float]
    items: list[str]  # legal held items (non-stone) + this species' stones
    stones: frozenset[str]
    moves: list[_Move]
    roles: list[str] = field(default_factory=list)
    role_weights: list[float] = field(default_factory=list)
    role_items: dict[str, list[float]] = field(default_factory=dict)
    role_moves: dict[str, list[float]] = field(default_factory=dict)


class PriorModel:
    MODES = ("uniform", "role_based", "empirical")

    def __init__(
        self,
        catalog: Catalog,
        config: InferenceConfig,
        corpus: list[PokemonSetHypothesis] | None = None,
        corpus_meta: dict[str, Any] | None = None,
    ) -> None:
        self.catalog = catalog
        self.cfg = config
        self.mode = config.prior_mode
        if self.mode not in self.MODES:
            raise ValueError(f"unknown prior mode {self.mode!r}")
        self.uniform_mix = float(config.get("priors", "uniform_mix", 0.0))
        self.known_set_weight = float(config.get("priors", "known_set_weight", 0.5))
        self.general = config.priors.get("general", {})
        self.role_defs: dict[str, dict[str, Any]] = config.priors.get("roles", {})
        self.natures = natures(catalog)
        self.nature_ids = list(self.natures)
        self.corpus = corpus or []
        self.corpus_meta = corpus_meta or {}
        self._corpus_by_species: dict[str, list[PokemonSetHypothesis]] = {}
        for h in self.corpus:
            self._corpus_by_species.setdefault(h.species_id, []).append(h)
        self._corpus_items = Counter(h.item_id for h in self.corpus if h.item_id)
        self._corpus_sp = [h.stat_points for h in self.corpus if h.stat_points]
        self._pools: dict[str, _SpeciesPool] = {}
        self._legal_items = sorted(
            i.id for i in catalog._items.values() if i.legal and not i.mega_stone
        )

    # ------------------------------------------------------------ pools
    def _pool(self, species: str) -> _SpeciesPool:
        if species in self._pools:
            return self._pools[species]
        cat = self.catalog
        sp = cat.get_species(species)
        abilities = [a for a in dict.fromkeys(sp.ability_ids) if cat.get_ability(a).legal]
        t = float(self.general.get("ability_rating_temperature", 1.5))
        aw = [math.exp((cat.get_ability(a).rating or 0.0) / t) for a in abilities]
        stones = frozenset(
            i.id
            for i in cat._items.values()
            if i.legal
            and i.mega_stone
            and (sp.name in i.mega_stone or sp.base_species in i.mega_stone)
        )
        moves = []
        for mid in sorted(cat.learnset(species)):
            if not cat.has_move(mid):
                continue
            m = cat.get_move(mid)
            if not m.legal:
                continue
            moves.append(self._move_info(m, sp.types))
        pool = _SpeciesPool(
            species=species,
            base=dict(sp.base_stats),
            types=tuple(sp.types),
            abilities=abilities,
            ability_weights=aw,
            items=self._legal_items + sorted(stones),
            stones=stones,
            moves=moves,
        )
        self._role_tables(pool)
        self._pools[species] = pool
        return pool

    @staticmethod
    def _move_info(m, types: tuple[str, ...]) -> _Move:
        raw = m.raw
        tags = set()
        if m.category == "Status":
            boosts = raw.get("boosts") or {}
            if m.target == "self" and boosts and sum(boosts.values()) > 0:
                tags.add("setup")
            if m.id in HAZARDS:
                tags.add("hazard")
            if m.id in SCREENS:
                tags.add("screen")
            if "heal" in m.flags:
                tags.add("recovery")
            if raw.get("stallingMove"):
                tags.add("protect")
            if raw.get("status") or raw.get("volatileStatus") in ("confusion", "leechseed", "yawn"):
                tags.add("status")
            if raw.get("forceSwitch"):
                tags.add("phaze")
        if raw.get("selfSwitch"):
            tags.add("pivot")
        if m.is_attack and m.priority > 0:
            tags.add("priority")
        power = float(m.base_power or (60 if m.is_attack else 0))
        if m.accuracy is not None:
            power *= m.accuracy
        return _Move(m.id, m.is_attack, m.category, power, m.type in types, frozenset(tags))

    def _role_scores(self, pool: _SpeciesPool) -> dict[str, float]:
        b = pool.base
        tags = set().union(*(m.tags for m in pool.moves)) if pool.moves else set()
        wall = (b["hp"] + b["def"] + b["spd"]) / 3
        scores = {
            "atk": b["atk"],
            "spa": b["spa"],
            "fast": (max(b["atk"], b["spa"]) + b["spe"]) / 2,
            "pwall": (b["hp"] + b["def"]) / 2,
            "swall": (b["hp"] + b["spd"]) / 2,
            "mwall": wall,
            "setup": max(b["atk"], b["spa"]) if "setup" in tags else -math.inf,
            "hazard": wall if "hazard" in tags else -math.inf,
            "support": wall if tags & {"screen", "status"} else -math.inf,
        }
        return scores

    def _role_tables(self, pool: _SpeciesPool) -> None:
        g = self.general
        scores = self._role_scores(pool)
        temp = float(g.get("role_temperature", 15.0))
        roles, logits = [], []
        for name, rd in self.role_defs.items():
            s = scores.get(rd.get("score", ""), -math.inf)
            if s == -math.inf:
                continue
            roles.append(name)
            logits.append(s / temp)
        m = max(logits) if logits else 0.0
        pool.roles = roles
        pool.role_weights = [math.exp(v - m) for v in logits]
        b = pool.base
        best = max(b["atk"], b["spa"], 1)
        corpus_boost = self.mode == "empirical"
        for name in roles:
            rd = self.role_defs[name]
            # items
            iw = []
            aff = rd.get("items", {})
            for it in pool.items:
                w = float(g.get("item_base_weight", 0.15))
                if it in pool.stones:
                    w = float(g.get("mega_stone_weight", 4.0))
                w += float(aff.get(it, 0.0))
                if corpus_boost:
                    w *= 1.0 + self._corpus_items.get(it, 0)
                iw.append(w)
            pool.role_items[name] = iw
            # moves
            cat_pref = rd.get("category", "Any")
            tag_w = rd.get("tags", {})
            mw = []
            for mv in pool.moves:
                if mv.attack:
                    w = (max(mv.power, 10.0) / 80.0) ** 1.5
                    if mv.stab:
                        w *= float(g.get("stab_factor", 1.6))
                    if cat_pref == "Any":
                        stat = b["atk"] if mv.category == "Physical" else b["spa"]
                        w *= (stat / best) ** 3
                    elif mv.category != cat_pref:
                        w *= float(g.get("attack_category_off", 0.15))
                    for tg in mv.tags:
                        w *= 1.0 + float(tag_w.get(tg, 0.0))
                else:
                    w = float(g.get("status_base", 0.08))
                    w += sum(float(tag_w.get(tg, 0.0)) for tg in mv.tags)
                mw.append(w)
            pool.role_moves[name] = mw

    # ------------------------------------------------------------ sampling
    def sample(
        self, species: str, rng: random.Random, facts: Facts | None = None
    ) -> tuple[PokemonSetHypothesis, str]:
        """(hypothesis, component) where component names the prior part used."""
        facts = facts or Facts()
        if self.mode == "uniform" or rng.random() < self.uniform_mix:
            return self._uniform(species, rng, facts), "uniform"
        if self.mode == "empirical" and rng.random() < self.known_set_weight:
            known = [h for h in self._corpus_by_species.get(species, []) if facts.consistent(h)]
            if known:
                return rng.choice(known), "corpus"
        return self._role(species, rng, facts), "role"

    def _pick_item(
        self,
        pool: _SpeciesPool,
        weights: list[float] | None,
        rng: random.Random,
        facts: Facts,
        moves: list[str] | None = None,
    ) -> str:
        """Item given the role and (Phase 2B) the chosen moves: sets with status moves
        rarely hold Assault Vest (it forbids them) and sets with status / setup moves
        rarely hold a Choice item (set-structure correlation, not move-use evidence)."""
        if facts.item is not None:
            return facts.item
        f_av = f_choice = 1.0
        if moves:
            info = {m.id: m for m in pool.moves}
            status = sum(1 for m in moves if m in info and not info[m].attack)
            if status:
                g = self.general
                f_av = float(g.get("assault_vest_with_status", 0.02))
                f_choice = float(g.get("choice_with_status", 0.15)) ** min(status, 2)
        items, ws = [], []
        for i, it in enumerate(pool.items):
            if it in facts.excluded_items:
                continue
            w = weights[i] if weights else 1.0
            if it == "assaultvest":
                w *= f_av
            elif it in CHOICE_ITEMS:
                w *= f_choice
            items.append(it)
            ws.append(w)
        return _choice(rng, items, ws)

    def _pick_moves(
        self, pool: _SpeciesPool, weights: list[float] | None, rng: random.Random, facts: Facts
    ) -> list[str]:
        required = sorted(facts.moves)
        rest = [m.id for m in pool.moves if m.id not in facts.moves]
        ws = (
            [w for m, w in zip(pool.moves, weights, strict=True) if m.id not in facts.moves]
            if weights
            else [1.0] * len(rest)
        )
        need = max(0, 4 - len(required))
        return required + _sample_without_replacement(rng, rest, ws, need)

    def _uniform(self, species: str, rng: random.Random, facts: Facts) -> PokemonSetHypothesis:
        pool = self._pool(species)
        ability = facts.ability if facts.ability is not None else rng.choice(pool.abilities)
        moves = self._pick_moves(pool, None, rng, facts)
        return make_hypothesis(
            species,
            ability,
            self._pick_item(pool, None, rng, facts, moves),
            rng.choice(self.nature_ids),
            uniform_sp(rng),
            moves,
        )

    def _focus(self, rd: dict[str, Any]) -> tuple[list[float], float]:
        """(non-speed stat weights, P(speed 32 | not intermediate)) from a role's templates."""
        temps = [t[:6] for t in rd.get("sp", [])] or [[11, 11, 11, 11, 11, 11]]
        mean = [sum(t[i] for t in temps) / len(temps) for i in range(6)]
        return [m + 4.0 for m in mean[:5]], mean[5] / SP_MAX_PER_STAT

    def _nature_for(self, rng: random.Random, base_w: list[float], spe_sp: int) -> str:
        ws = []
        for nid, w in zip(self.nature_ids, base_w, strict=True):
            n = self.natures[nid]
            ws.append(w * speed_nature_factor(n.plus, n.minus, spe_sp))
        return _choice(rng, self.nature_ids, ws)

    def sample_wide(
        self, species: str, rng: random.Random, facts: Facts | None = None
    ) -> tuple[PokemonSetHypothesis, str]:
        """Residual ("wide") prior component (Phase 2B): any role's moves, any legal item,
        any nature (correlated with speed investment), broad stat-point spreads."""
        facts = facts or Facts()
        pool = self._pool(species)
        g = self.general
        ability = (
            facts.ability
            if facts.ability is not None
            else _choice(rng, pool.abilities, pool.ability_weights)
        )
        role = rng.choice(pool.roles) if pool.roles else None
        moves = self._pick_moves(pool, pool.role_moves[role] if role else None, rng, facts)
        item = self._pick_item(pool, None, rng, facts, moves)
        focus, p_fast = self._focus(self.role_defs[role]) if role else ([1.0] * 5, 0.5)
        sp = wide_sp(rng, focus, p_fast, float(g.get("residual_speed_mid", 0.6)))
        nature = self._nature_for(rng, [1.0] * len(self.nature_ids), sp[5])
        return make_hypothesis(species, ability, item, nature, sp, moves), "wide"

    def _role_posterior(self, pool: _SpeciesPool, facts: Facts) -> list[float]:
        weights = list(pool.role_weights)
        if facts.item is None and not facts.moves:
            return weights
        idx = {m.id: i for i, m in enumerate(pool.moves)}
        for r, role in enumerate(pool.roles):
            if facts.item is not None and facts.item in pool.items:
                iw = pool.role_items[role]
                weights[r] *= iw[pool.items.index(facts.item)] / sum(iw)
            mw = pool.role_moves[role]
            total = sum(mw) or 1.0
            for m in facts.moves:
                if m in idx:
                    weights[r] *= min(1.0, 4.0 * mw[idx[m]] / total)
        if sum(weights) <= 0:
            return list(pool.role_weights)
        return weights

    def _role(self, species: str, rng: random.Random, facts: Facts) -> PokemonSetHypothesis:
        pool = self._pool(species)
        if not pool.roles:
            return self._uniform(species, rng, facts)
        role = _choice(rng, pool.roles, self._role_posterior(pool, facts))
        rd = self.role_defs[role]
        g = self.general
        ability = (
            facts.ability
            if facts.ability is not None
            else _choice(rng, pool.abilities, pool.ability_weights)
        )
        moves = self._pick_moves(pool, pool.role_moves[role], rng, facts)
        item = self._pick_item(pool, pool.role_items[role], rng, facts, moves)
        # nature
        nw_cfg = g.get("nature_weights", {})
        plus, minus = set(rd.get("plus", [])), set(rd.get("minus", []))
        nws = []
        for nid in self.nature_ids:
            n = self.natures[nid]
            if n.plus is None or n.plus == n.minus:
                w = float(nw_cfg.get("neutral", 0.4))
            elif n.plus in plus and n.minus in minus:
                w = float(nw_cfg.get("both", 6.0))
            elif n.plus in plus:
                w = float(nw_cfg.get("plus_only", 2.0))
            else:
                w = float(nw_cfg.get("other", 0.15))
            nws.append(w)
        if rng.random() < float(g.get("wide_sp_share", 0.0)):
            # role-correlated broad spread (intermediate speed, uneven splits); the
            # nature follows the speed investment
            focus, p_fast = self._focus(rd)
            sp = wide_sp(rng, focus, p_fast, float(g.get("wide_speed_mid", 0.4)))
            return make_hypothesis(
                species, ability, item, self._nature_for(rng, nws, sp[5]), sp, moves
            )
        nature = _choice(rng, self.nature_ids, nws)
        # stat points
        templates = [tuple(t[:6]) for t in rd.get("sp", [])]
        tw = [float(t[6]) if len(t) > 6 else 1.0 for t in rd.get("sp", [])]
        if self.mode == "empirical" and self._corpus_sp:
            templates += self._corpus_sp
            tw += [1.0] * len(self._corpus_sp)
        sp = _choice(rng, templates, tw) if templates else uniform_sp(rng)
        if rng.random() < float(g.get("sp_jitter", 0.5)):
            sp = jitter_sp(rng, sp, int(g.get("sp_jitter_points", 8)))
        return make_hypothesis(species, ability, item, nature, sp, moves)


# ---------------------------------------------------------------- corpus
def parse_team_sets(text: str, catalog: Catalog) -> list[PokemonSetHypothesis]:
    """Showdown export text -> complete set hypotheses (species ids, item ids...)."""
    from poke_env.teambuilder import Teambuilder

    out = []
    for mon in Teambuilder.parse_showdown_team(text):
        name = mon.species or mon.nickname
        sp = catalog.get_species(name)
        evs = list(mon.evs) if mon.evs else [0] * 6
        out.append(
            make_hypothesis(
                sp.id,
                to_id(mon.ability) if mon.ability else None,
                to_id(mon.item) if mon.item else "",
                to_id(mon.nature) if mon.nature else "serious",
                evs,
                [to_id(m) for m in mon.moves],
            )
        )
    return out


def load_corpus(
    teams_dir: str | Path, catalog: Catalog
) -> tuple[list[PokemonSetHypothesis], dict[str, Any]]:
    from decision_ai.teams import load_registry

    entries = load_registry(Path(teams_dir))
    sets: list[PokemonSetHypothesis] = []
    meta = {"dir": str(teams_dir), "teams": {}}
    for name, entry in sorted(entries.items()):
        sets.extend(parse_team_sets(entry.team.text, catalog))
        meta["teams"][name] = entry.team.sha256
    return sets, meta
