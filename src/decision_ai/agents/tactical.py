"""TacticalPolicy: explainable one-turn heuristic over the legal actions.

score(action) = attack + knockout + survival + setup + recovery + status + field
              + switch + mega - risk_penalty

All components are in fractions of one Pokémon's max HP, weighted by the
coefficients in `configs/policies/tactical.toml` (see that file for meaning).
Every decision can be explained by its per-action breakdown (`explain=True`
stores it in DecisionRecord.policy_info).

Information used: the observation only (own request values, public opponent
state, field). Unknown opponent stats/items are replaced by the fixed
`Assumptions` from the config, which are recorded in the run metadata. The
opponent's threat comes from its revealed attacking moves or, when none is
revealed, from fixed-power STAB threats of its public types; the opponent's real
set is never used. History inputs
are protocol-visible facts in the observation (our recent switches, last move);
the policy keeps no state between decisions.

Heuristic KO: average-roll damage >= remaining HP fraction (not a damage
calculation; rolls, crits, items and most abilities are ignored).
Turn order: priority, then effective speed (boosts, paralysis), reversed under
Trick Room; the opponent's speed uses the speed assumption.

Not done (Phase 1 scope): payoff matrices, mixed strategies, look-ahead search.
"""

from __future__ import annotations

import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from decision_ai.agents.base import DecisionContext
from decision_ai.agents.registry import config_hash
from decision_ai.agents.rule_based import RuleBasedPolicy
from decision_ai.agents.scoring import (
    Assumptions,
    Combatant,
    effectiveness,
    matchup,
    max_threat,
    opp_combatant,
    opp_known_moves,
    option_estimate,
    own_combatant,
    pick_best,
    view_weather,
)
from decision_ai.battle.actions import Action
from decision_ai.battle.state_view import MoveOption, OwnMon, StateView, SwitchOption
from decision_ai.champions.catalog import Catalog
from decision_ai.champions.mechanics import (
    HAZARD_MAX_LAYERS,
    MoveKind,
    removes_boosts,
    status_immune,
)
from decision_ai.config import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "policies" / "tactical.toml"
COMPONENTS = (
    "attack", "knockout", "survival", "setup", "recovery", "status", "field", "switch", "mega",
    "risk_penalty",
)  # fmt: skip
HAZARD_LAYER_VALUE = {"stealthrock": 1.0, "spikes": 0.8, "toxicspikes": 0.6, "stickyweb": 0.6}
SPIKES_DAMAGE = {0: 0.0, 1: 1 / 8, 2: 1 / 6, 3: 1 / 4}
SCREEN_CATEGORY = {"reflect": {"Physical"}, "lightscreen": {"Special"},
                   "auroraveil": {"Physical", "Special"}}  # fmt: skip
PROTECT_TURNS = 1


@dataclass(frozen=True)
class TacticalConfig:
    raw: dict[str, Any]
    path: str = ""

    @classmethod
    def load(cls, path: Path | None = None) -> TacticalConfig:
        p = Path(path) if path is not None else DEFAULT_CONFIG
        with open(p, "rb") as f:
            raw = tomllib.load(f)
        cfg = cls(raw, str(p))
        cfg.validate()
        return cfg

    def validate(self) -> None:
        for section in ("mega", "assumptions", "weights", "status_value", "penalties", "limits"):
            if section not in self.raw:
                raise ValueError(f"tactical config: missing [{section}]")
        Assumptions(**self.raw["assumptions"])  # unknown keys raise TypeError

    @property
    def w(self) -> dict[str, float]:
        return self.raw["weights"]

    @property
    def pen(self) -> dict[str, float]:
        return self.raw["penalties"]

    @property
    def lim(self) -> dict[str, float]:
        return self.raw["limits"]

    @property
    def assumptions(self) -> Assumptions:
        return Assumptions(**self.raw["assumptions"])

    @property
    def mega_rule(self) -> str:
        return self.raw["mega"]["rule"]

    def hash(self) -> str:
        return config_hash(self.raw)


@dataclass
class Breakdown:
    action: Action
    parts: dict[str, float] = field(default_factory=lambda: dict.fromkeys(COMPONENTS, 0.0))
    notes: list[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        return (
            sum(v for k, v in self.parts.items() if k != "risk_penalty")
            - self.parts["risk_penalty"]
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action.command(),
            "label": self.action.label,
            "total": round(self.total, 4),
            "parts": {k: round(v, 4) for k, v in self.parts.items() if v},
            "notes": self.notes,
        }


class TacticalPolicy(RuleBasedPolicy):
    name = "tactical"

    def __init__(
        self,
        catalog: Catalog,
        selection: Sequence[int] | None = None,
        config: TacticalConfig | None = None,
    ) -> None:
        cfg = config or TacticalConfig.load()
        super().__init__(catalog, selection, cfg.mega_rule, cfg.assumptions)
        self.cfg = cfg

    def config(self) -> dict[str, Any]:
        return {"name": self.name, "config_path": self.cfg.path, "config": self.cfg.raw}

    @staticmethod
    def _recent_switches(view: StateView) -> int:
        """Own switches (protocol-visible, not replacements) in the last 2 turns."""
        return sum(1 for t in view.my_switch_turns if 0 <= view.turn - t <= 2)

    # ---------------------------------------------------------------- context
    def _situation(self, view: StateView) -> dict[str, Any]:
        a = self.assumptions
        me = own_combatant(view.me, view.my_boosts) if view.me else None
        opp = opp_combatant(view.opp, a) if view.opp else None
        threat, threat_id = (0.0, None)
        threat_cats: set[str] = set()
        if view.opp is not None and me is not None:
            threat, threat_id = max_threat(self.catalog, view.opp, me, a, view_weather(view))
            if threat_id:
                try:
                    threat_cats = {self.catalog.get_move(threat_id).category}
                except KeyError:  # synthetic threat: category in its id
                    threat_cats = {"Physical" if threat_id.endswith("physical") else "Special"}
        opp_remaining = sum(1 for o in view.opp_seen if not o.fainted) + (view.opp_unrevealed or 0)
        return {
            "me": me,
            "opp": opp,
            "threat": threat,
            "threat_move": threat_id,
            "threat_categories": threat_cats,
            "trick_room": bool(view.field.get("trick_room")),
            "opp_future_switchins": max(0, opp_remaining - 1),
        }

    def _moves_first(self, priority: int, me: Combatant, opp: Combatant | None, tr: bool) -> bool:
        if priority > 0:
            return True
        if priority < 0 or opp is None:
            return False
        mine, theirs = me.speed(), opp.speed()
        return mine < theirs if tr else mine > theirs

    # ---------------------------------------------------------------- moves
    def _eval_move(self, view: StateView, opt: MoveOption, s: dict[str, Any]) -> Breakdown:
        w, pen, lim = self.cfg.w, self.cfg.pen, self.cfg.lim
        mega = self.use_mega and opt.mega_action is not None
        b = Breakdown(self.move_action(opt))
        p = b.parts
        me: Combatant = s["me"]
        opp: Combatant | None = s["opp"]
        if mega:
            p["mega"] = w["mega"]
        if opt.move is None or opt.profile is None:
            b.notes.append(f"unknown move {opt.move_id}: not evaluated")
            p["survival"] = -w["survival"] * float(s["threat"] >= me.hp_fraction)
            return b
        mv, prof = opt.move, opt.profile
        first = self._moves_first(mv.priority, me, opp, s["trick_room"])
        dies_first = s["threat"] >= me.hp_fraction and not first
        act = 0.0 if dies_first else 1.0
        if dies_first:
            b.notes.append("likely fainted before acting")

        ko = False
        if mv.is_attack:
            est = option_estimate(view, opt, self.assumptions, mega=mega)
            if est is not None:
                ko = opp is not None and est.damage_fraction >= opp.hp_fraction
                p["attack"] = w["attack"] * est.expected_fraction * act
                p["knockout"] = w["knockout"] * float(ko) * est.accuracy * act
                miss = (1 - est.accuracy) * est.damage_fraction
                recoil = 0.0
                if prof.recoil_fraction and opp is not None and me.max_hp:
                    dealt_hp = min(est.damage_fraction, opp.hp_fraction) * opp.max_hp
                    recoil = prof.recoil_fraction * dealt_hp / me.max_hp
                p["risk_penalty"] = w["risk"] * (miss + recoil) * act
                if not est.evaluable:
                    b.notes.append("power not evaluable: fallback power")
                if est.effectiveness == 0:
                    b.notes.append("no effect")
        # survival: do we faint this turn? (not if we KO first)
        faint = s["threat"] >= me.hp_fraction and not (first and ko)
        p["survival"] = -w["survival"] * float(faint)

        kind = prof.kind
        if kind is MoveKind.BOOST:
            p["setup"] = self._setup_value(view, prof.boosts, s, b) * act
        elif kind is MoveKind.HEAL:
            missing = 1.0 - me.hp_fraction
            if missing < lim["recovery_min_missing"]:
                p["recovery"] = -pen["useless"]
                b.notes.append("recovery with little HP missing")
            else:
                p["recovery"] = w["recovery"] * min(prof.heal_fraction, missing) * act
        elif kind is MoveKind.INFLICT_STATUS:
            p["status"] = self._status_value(view, opt, s, b) * act
        elif kind is MoveKind.HAZARD:
            p["field"] = self._hazard_value(view, prof.side_condition or "", s, b) * act
        elif kind is MoveKind.SCREEN:
            p["field"] = self._screen_value(view, prof.side_condition or "", s, b) * act
        elif kind is MoveKind.PROTECT:
            if view.my_last_move and self._is_protect(view.my_last_move):
                p["field"] = -pen["protect_repeat"]
                b.notes.append("protect repeated")
            else:
                p["field"] = w["protect"]
                # protecting avoids this turn's hit
                p["survival"] = 0.0
        elif not mv.is_attack:
            b.notes.append(f"{kind.value}: effect not modelled")
        return b

    def _is_protect(self, move_id: str) -> bool:
        try:
            return bool(self.catalog.get_move(move_id).raw.get("stallingMove"))
        except KeyError:
            return False

    def _setup_value(
        self, view: StateView, boosts: dict[str, int], s: dict[str, Any], b: Breakdown
    ) -> float:
        w, pen, lim = self.cfg.w, self.cfg.pen, self.cfg.lim
        cap = int(lim["setup_max_stage"])
        cats = {m.move.category for m in view.moves if m.move is not None and m.move.is_attack}
        if view.me is not None:
            for mid in view.me.move_ids:
                try:
                    mv = self.catalog.get_move(mid)
                except KeyError:
                    continue
                if mv.is_attack:
                    cats.add(mv.category)
        slower = s["opp"] is not None and not self._moves_first(
            0, s["me"], s["opp"], s["trick_room"]
        )
        useful = {
            "atk": "Physical" in cats,
            "spa": "Special" in cats,
            "spe": slower,
            "def": "Physical" in s["threat_categories"],
            "spd": "Special" in s["threat_categories"],
        }
        stages = 0
        for stat, stage in boosts.items():
            if stage <= 0 or not useful.get(stat):
                continue
            room = max(0, cap - view.my_boosts.get(stat, 0))
            stages += min(stage, room)
        if stages == 0:
            b.notes.append("setup: no useful room left")
            return -pen["useless"]
        if s["threat"] >= lim["setup_safe_threat"]:
            b.notes.append("setup: unsafe (threat too high)")
            return 0.0
        value = w["setup"] * stages
        # Boosts the opponent can take away (Haze-like moves, phazing) are mostly
        # wasted turns: setting up again after each removal stalls the battle.
        discount = float(lim.get("setup_removal_discount", 0.0))
        if discount and view.opp is not None and self._opp_removes_boosts(view):
            b.notes.append("setup: the opponent can remove boosts")
            value *= 1.0 - discount
        # Game rule: an undecided battle is a tie after max_turns, so a boost is
        # worth less when few turns are left to use it.
        max_turns = int(self.cfg.raw.get("rules", {}).get("max_turns", 0) or 0)
        horizon = float(lim.get("setup_horizon_turns", 0) or 0)
        if max_turns and horizon:
            left = max(0, max_turns - view.turn)
            if left < horizon:
                b.notes.append(f"setup: {left} turns left before the turn limit")
                value *= left / horizon
        return value

    def _opp_removes_boosts(self, view: StateView) -> bool:
        assert view.opp is not None
        for mid in opp_known_moves(view.opp, self.assumptions):
            try:
                mv = self.catalog.get_move(mid)
            except KeyError:
                continue
            if removes_boosts(mv):
                return True
        return False

    def _status_value(
        self, view: StateView, opt: MoveOption, s: dict[str, Any], b: Breakdown
    ) -> float:
        w, pen = self.cfg.w, self.cfg.pen
        opp = view.opp
        status = opt.profile.status if opt.profile else None
        if opp is None or status is None or opt.move is None:
            return 0.0
        if opp.status is not None:
            b.notes.append("opponent already has a status")
            return -pen["useless"]
        if (opp.types and status_immune(status, opp.types)) or effectiveness(
            self.catalog, opt.move, opp.types, opp.ability, opp.item
        ) == 0:
            b.notes.append("opponent immune to this status")
            return -pen["useless"]
        acc = 1.0 if opt.move.accuracy is None else opt.move.accuracy
        value = self.cfg.raw["status_value"].get(status, 0.5)
        return w["status"] * value * acc * opp.hp_fraction

    def _hazard_value(self, view: StateView, cond: str, s: dict[str, Any], b: Breakdown) -> float:
        w, pen = self.cfg.w, self.cfg.pen
        layers = int((view.opp_side.get(cond) or {}).get("layers") or 0)
        if layers >= HAZARD_MAX_LAYERS.get(cond, 1):
            b.notes.append(f"{cond}: already at max layers")
            return -pen["useless"]
        future = s["opp_future_switchins"]
        if future == 0:
            b.notes.append(f"{cond}: no opponent switch-in left")
            return -pen["useless"]
        return w["hazard"] * HAZARD_LAYER_VALUE.get(cond, 0.5) * future

    def _screen_value(self, view: StateView, cond: str, s: dict[str, Any], b: Breakdown) -> float:
        w, pen = self.cfg.w, self.cfg.pen
        if cond in view.my_side:
            b.notes.append(f"{cond}: already up")
            return -pen["useless"]
        relevant = SCREEN_CATEGORY.get(cond, set()) & s["threat_categories"]
        if not relevant:
            return 0.0
        return w["screen"] * min(1.0, 2 * s["threat"])

    # ---------------------------------------------------------------- switches
    def _entry_cost(self, view: StateView, mon: OwnMon) -> float:
        cost = 0.0
        side = view.my_side
        if "stealthrock" in side and mon.types:
            cost += self.catalog.get_type_effectiveness("Rock", mon.types) / 8
        grounded = "Flying" not in mon.types and mon.ability != "levitate"
        if grounded and mon.item != "airballoon":
            cost += SPIKES_DAMAGE.get(int((side.get("spikes") or {}).get("layers") or 0), 0.25)
            if "toxicspikes" in side and not status_immune("psn", mon.types) and not mon.status:
                cost += 0.1
            if "stickyweb" in side:
                cost += 0.05
        return cost

    def _eval_switch(
        self, view: StateView, sw: SwitchOption, s: dict[str, Any], forced: bool
    ) -> Breakdown:
        w, pen = self.cfg.w, self.cfg.pen
        b = Breakdown(sw.action)
        p = b.parts
        mon = sw.mon
        if view.opp is None:
            p["switch"] = w["switch"] * mon.hp_fraction * 0.1
            b.notes.append("opponent unknown: HP only")
            return b
        a = self.assumptions
        wx = view_weather(view)
        m_new = matchup(self.catalog, mon, view.opp, a, weather=wx)
        base = 0.0
        if not forced and view.me is not None:
            base = matchup(self.catalog, view.me, view.opp, a, view.my_boosts, wx)["score"]
        entry = self._entry_cost(view, mon)
        value = w["switch"] * (m_new["score"] - base) - entry
        if mon.status:
            value -= pen["bench_status"]
        if not forced:
            value -= pen["switch_cost"]
            value -= pen["recent_switch"] * self._recent_switches(view)
            lost = sum(v for v in view.my_boosts.values() if v > 0)
            value -= pen["lost_boost"] * lost
        p["switch"] = value
        # on a voluntary switch the incoming Pokémon takes this turn's hit
        taken = entry + (0.0 if forced else m_new["threat"])
        p["survival"] = -w["survival"] * float(taken >= mon.hp_fraction)
        b.notes.append(
            f"matchup {m_new['score']:.3f} vs active {base:.3f}, entry hazards {entry:.3f}"
        )
        return b

    # ---------------------------------------------------------------- decide
    def evaluate(self, view: StateView, forced: bool = False) -> list[Breakdown]:
        s = self._situation(view)
        out = []
        if not forced and s["me"] is not None:
            out += [self._eval_move(view, opt, s) for opt in view.moves]
        out += [self._eval_switch(view, sw, s, forced) for sw in view.switches]
        return out

    def _decide(self, view: StateView, ctx: DecisionContext, forced: bool) -> Action:
        evals = self.evaluate(view, forced)
        if not evals:
            return self.rng.choice(ctx.legal_actions)
        choice = pick_best([(e.total, e) for e in evals], self.rng)
        self.explain_with(
            {
                "config_hash": self.cfg.hash(),
                "chosen": choice.action.command(),
                "candidates": [e.to_dict() for e in evals],
            }
        )
        return choice.action

    def choose_move(self, view: StateView, ctx: DecisionContext) -> Action:
        return self._decide(view, ctx, forced=False)

    def choose_forced_switch(self, view: StateView, ctx: DecisionContext) -> Action:
        return self._decide(view, ctx, forced=True)
