"""Likelihood P(evidence | hypothesis) for probabilistic and soft evidence.

Returns natural-log likelihoods. A hypothesis whose item / ability has an effect
that is not modelled gets an *approximate* likelihood (neutral value for speed,
a mixture over unknown modifiers for damage) - never an exact 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from decision_ai.inference.evidence import Evidence, EvidenceKind, Precision
from decision_ai.inference.hypotheses import STATS, PokemonSetHypothesis, compute_stats, natures
from decision_ai.inference.pokemon.damage_evidence import (
    DamageInputs,
    damage_rolls,
    likelihood_exact_hp,
    likelihood_shown_hp,
    scaled_rolls,
)
from decision_ai.inference.pokemon.modifiers import (
    PRIORITY_CALLBACK,
    SPEED_ABILITIES,
    SPEED_CALLBACK,
    SPEED_ITEMS,
    HitContext,
    attacker_mods,
    defender_mods,
    unsupported_damage_effect,
)
from decision_ai.inference.pokemon.speed_evidence import SpeedField, effective_speed, p_first

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog
    from decision_ai.inference.config import InferenceConfig

NEG_INF = float("-inf")


@dataclass
class LikStats:
    evaluations: int = 0
    approximate: int = 0  # hypothesis-level approximate evaluations
    zero: int = 0  # exact zeros


class LikelihoodModel:
    def __init__(self, catalog: Catalog, config: InferenceConfig) -> None:
        self.catalog = catalog
        self.cfg = config
        self.natures = natures(catalog)
        self.stats = LikStats()
        self._stat_cache: dict[tuple, tuple[int, ...]] = {}
        self.speed_floor = float(config.lik("speed", "exact_floor", 0.0))
        self.speed_neutral = float(config.lik("speed", "neutral", 0.5))
        self.damage_floor = float(config.lik("damage", "exact_floor", 0.0))
        self.damage_mix = float(config.lik("damage", "approx_mix", 0.05))
        self.factors = [float(x) for x in config.lik("damage", "unsupported_factors", [1.0])]
        self.trap_eps = float(config.lik("trap", "epsilon", 0.0))
        self.illusion_rate = float(config.lik("ambiguous", "illusion_rate", 0.2))
        # Phase 2B: tempering exponent for approximate damage evidence (1 = plain Bayes;
        # < 1 weakens evidence whose model is known to be inexact)
        self.approx_weight = float(config.lik("damage", "approx_weight", 1.0))
        self.item_use_eps = float(config.lik("item_use", "epsilon", 0.01))
        self._trap_abilities = frozenset(
            a.id
            for a in catalog._abilities.values()
            if any(c in ("onFoeMaybeTrapPokemon", "onFoeTrapPokemon") for c in a.callbacks)
        )

    # ------------------------------------------------------------ helpers
    def stats_of(self, forme: str, h: PokemonSetHypothesis) -> tuple[int, ...] | None:
        if h.stat_points is None or h.nature_id is None:
            return None
        k = (forme, h.stat_points, h.nature_id)
        s = self._stat_cache.get(k)
        if s is None:
            sp = self.catalog.get_species(forme)
            s = compute_stats(sp.base_stats, h.stat_points, self.natures[h.nature_id])
            self._stat_cache[k] = s
        return s

    def _has_cb(self, kind: str, name: str | None, pattern) -> bool:
        if not name:
            return False
        table = self.catalog._items if kind == "item" else self.catalog._abilities
        info = table.get(name)
        return bool(info) and any(pattern.search(c) for c in info.callbacks)

    @staticmethod
    def _log(p: float) -> float:
        return math.log(p) if p > 0 else NEG_INF

    # ------------------------------------------------------------ dispatch
    def loglik(self, e: Evidence, h: PokemonSetHypothesis) -> float:
        self.stats.evaluations += 1
        if e.kind is EvidenceKind.SPEED_ORDER:
            return self._speed(e, h)
        if e.kind is EvidenceKind.DAMAGE:
            return self._damage(e, h)
        if e.kind is EvidenceKind.SWITCH_REJECTED:
            p = 1.0 if h.ability_id in self._trap_abilities else self.trap_eps
            return self._log(p)
        if e.kind is EvidenceKind.ITEM_USE:
            return self._log(self._item_use(e, h))
        if e.precision is Precision.AMBIGUOUS:
            return self._log(self._soft(e, h))
        raise ValueError(f"no likelihood for {e.kind}")

    def _item_use(self, e: Evidence, h: PokemonSetHypothesis) -> float:
        """P(observed move choice | set): the forbidding item makes it (nearly)
        impossible; Klutz holders ignore their item. epsilon covers unmodelled causes."""
        if h.ability_id == "klutz":
            return 1.0
        cs = e.data.get("constraints", ())
        if "choice" in cs and h.item_id in ("choiceband", "choicespecs", "choicescarf"):
            return self.item_use_eps
        if "assaultvest" in cs and h.item_id == "assaultvest":
            return self.item_use_eps
        return 1.0

    def _soft(self, e: Evidence, h: PokemonSetHypothesis) -> float:
        consistent = True
        d = e.data
        if e.kind in (EvidenceKind.ITEM_REVEALED, EvidenceKind.MEGA_EVOLUTION):
            consistent = h.item_id == d["item"]
        elif e.kind is EvidenceKind.ABILITY_REVEALED:
            consistent = h.ability_id == d["ability"]
        elif e.kind is EvidenceKind.MOVE_REVEALED:
            consistent = h.move_ids is not None and d["move"] in h.move_ids
        rho = self.illusion_rate
        return (1.0 - rho) * (1.0 if consistent else 0.0) + rho

    # ------------------------------------------------------------ speed
    def _speed(self, e: Evidence, h: PokemonSetHypothesis) -> float:
        d = e.data
        stats = self.stats_of(d["opp_species"], h)
        if stats is None:
            self.stats.approximate += 1
            return self._log(self.speed_neutral)
        item = d["opp_item"] if d.get("opp_item") is not None else h.item_id
        ability = d.get("opp_ability") or h.ability_id
        unmodelled = (
            (self._has_cb("item", item, SPEED_CALLBACK) and item not in SPEED_ITEMS)
            or (self._has_cb("ability", ability, SPEED_CALLBACK) and ability not in SPEED_ABILITIES)
            or self._has_cb("item", item, PRIORITY_CALLBACK)
            or self._has_cb("ability", ability, PRIORITY_CALLBACK)
        )
        if unmodelled:
            self.stats.approximate += 1
            return self._log(self.speed_neutral)
        field = SpeedField(d.get("weather"), d.get("terrain"), bool(d.get("trick_room")))
        spe = effective_speed(
            stats[STATS.index("spe")],
            int(d.get("opp_boost", 0)),
            item=item or None,
            ability=ability,
            status=d.get("opp_status"),
            tailwind=bool(d.get("opp_tailwind")),
            field=field,
        )
        p = p_first(spe, int(d["own_speed"]), field.trick_room)
        lik = p if d["opp_first"] else 1.0 - p
        if lik == 0.0:
            self.stats.zero += 1
            lik = self.speed_floor
        return self._log(lik)

    # ------------------------------------------------------------ damage
    def expected_type_mod(self, e: Evidence) -> int | None:
        d = e.data
        move = self.catalog.get_move(d["move"])
        if d["direction"] == "opp_attacks":
            defender_types = d["own_types"]
        else:
            defender_types = list(self.catalog.get_species(d["opp_species"]).types)
        mult = self.catalog.get_type_effectiveness(move.type, defender_types)
        if mult <= 0:
            return None
        return round(math.log2(mult))

    def _damage(self, e: Evidence, h: PokemonSetHypothesis) -> float:
        d = e.data
        cat = self.catalog
        move = cat.get_move(d["move"])
        stats = self.stats_of(d["opp_species"], h)
        if stats is None:
            self.stats.approximate += 1
            return 0.0  # no stat information: uninformative
        item = d["opp_item"] if d.get("opp_item") is not None else h.item_id
        item = item or None
        ability = d.get("opp_ability") or h.ability_id
        phys = move.category == "Physical"
        type_mod = int(d["type_mod_seen"])
        opp_types = cat.get_species(d["opp_species"]).types
        unsup = unsupported_damage_effect(item, ability, cat)
        has_secondaries = bool(move.secondary or move.secondaries)
        if d["direction"] == "opp_attacks":
            hit = HitContext(
                move.type,
                move.category,
                move.base_power,
                move.flags,
                has_secondaries,
                type_mod,
                d["own_hp_before"] == d["own_max_hp"],
                "brn" if d.get("opp_burned") else None,
            )
            bp, atk_m, fin, stab_m = attacker_mods(item, ability, hit)
            dm = defender_mods(d.get("own_item"), d.get("own_ability"), hit)
            if dm is None:
                return 0.0
            atk_def, def_m, fin_d = dm
            x = DamageInputs(
                base_power=move.base_power,
                attack=stats[STATS.index("atk" if phys else "spa")],
                atk_boost=int(d["opp_atk_boost"]),
                defense=int(d["own_def"]),
                def_boost=int(d["own_def_boost"]),
                crit=bool(d["crit"]),
                stab=move.type in opp_types,
                type_mod=type_mod,
                burned_physical=bool(d.get("opp_burned")) and phys and ability != "guts",
                bp_mods=tuple(bp),
                atk_mods=tuple(atk_m + atk_def),
                def_mods=tuple(def_m),
                final_mods=tuple(fin + fin_d),
                stab_mod=stab_m,
            )

            def score(rolls: list[int]) -> float:
                return likelihood_exact_hp(rolls, int(d["own_hp_before"]), int(d["own_hp_after"]))

            exact_state = True
        else:
            before = (int(d["opp_shown_before"][0]), str(d["opp_shown_before"][1]))
            after = tuple(d["opp_shown_after"])
            full = before == (100, "")
            hit = HitContext(
                move.type,
                move.category,
                move.base_power,
                move.flags,
                has_secondaries,
                type_mod,
                full if full or before[0] < 100 else None,
                "brn" if d.get("own_burned") else None,
            )
            bp, atk_m, fin, stab_m = attacker_mods(d.get("own_item"), d.get("own_ability"), hit)
            dm = defender_mods(item, ability, hit)
            if dm is None:
                self.stats.approximate += 1
                return 0.0
            atk_def, def_m, fin_d = dm
            x = DamageInputs(
                base_power=move.base_power,
                attack=int(d["own_atk"]),
                atk_boost=int(d["own_atk_boost"]),
                defense=stats[STATS.index("def" if phys else "spd")],
                def_boost=int(d["opp_def_boost"]),
                crit=bool(d["crit"]),
                stab=move.type in d["own_types"],
                type_mod=type_mod,
                burned_physical=bool(d.get("own_burned"))
                and phys
                and d.get("own_ability") != "guts",
                bp_mods=tuple(bp),
                atk_mods=tuple(atk_m + atk_def),
                def_mods=tuple(def_m),
                final_mods=tuple(fin + fin_d),
                stab_mod=stab_m,
            )
            max_hp = stats[0]

            def score(rolls: list[int]) -> float:
                return likelihood_shown_hp(rolls, max_hp, before, after)[0]  # type: ignore[arg-type]

            exact_state = full
        rolls = damage_rolls(x)
        if unsup:
            self.stats.approximate += 1
            lik = sum(score(scaled_rolls(rolls, f)) for f in self.factors) / len(self.factors)
            w = 1.0 if exact_state else self.approx_weight  # temper the evidence, not one set
            return w * self._log((1 - self.damage_mix) * lik + self.damage_mix)
        lik = score(rolls)
        if not exact_state:
            return self.approx_weight * self._log((1 - self.damage_mix) * lik + self.damage_mix)
        if lik == 0.0:
            self.stats.zero += 1
            lik = self.damage_floor
        return self._log(lik)
