"""InferenceEngine: one instance per (battle, observing player).

    engine = InferenceEngine(catalog, config, prior)
    engine.initialize(observation, seed)          # first decision of the battle
    belief = engine.update(observation, events)   # every decision, events since last
    engine.get_belief(); engine.reset()

The engine does no I/O and never advances the battle. Its inputs are the
player's own observation and the BattleEvents of that player's protocol up to
the decision point; it is used unchanged online (ChampionsPlayer) and offline
(replay). Evidence is de-duplicated by (kind, protocol_index, target).
"""

from __future__ import annotations

import random
import time
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from decision_ai.battle.events import BattleEvent
from decision_ai.inference.belief_state import BeliefState
from decision_ai.inference.evidence import (
    Evidence,
    EvidenceExtractor,
    EvidenceKind,
    Precision,
)
from decision_ai.inference.likelihood import LikelihoodModel
from decision_ai.inference.particles import PokemonBelief
from decision_ai.inference.priors import Facts, PriorModel
from decision_ai.inference.selection.estimator import SelectionBelief

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog
    from decision_ai.inference.config import InferenceConfig

_FACT_KINDS = (
    EvidenceKind.ITEM_REVEALED,
    EvidenceKind.ABILITY_REVEALED,
    EvidenceKind.MOVE_REVEALED,
    EvidenceKind.MEGA_EVOLUTION,
)
_PROB_SWITCH = {
    EvidenceKind.SPEED_ORDER: "speed",
    EvidenceKind.DAMAGE: "damage",
    EvidenceKind.SWITCH_REJECTED: "switch_rejected",
    EvidenceKind.ITEM_USE: "item_use",
}


@dataclass
class AppliedEvidence:
    evidence: Evidence
    applied: bool
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = self.evidence.to_dict()
        d["applied"] = self.applied
        if self.note:
            d["note"] = self.note
        return d


@dataclass
class EngineStats:
    updates: int = 0
    evidence_seen: int = 0
    evidence_applied: int = 0
    duplicates_skipped: int = 0
    update_ms: list[float] = field(default_factory=list)
    apply_ms: dict[str, list[float]] = field(default_factory=dict)  # per evidence kind


class InferenceEngine:
    def __init__(
        self,
        catalog: Catalog,
        config: InferenceConfig,
        prior: PriorModel,
        battle_id: str = "",
    ) -> None:
        self.catalog = catalog
        self.cfg = config
        self.prior = prior
        self.battle_id = battle_id
        self.lik = LikelihoodModel(catalog, config)
        self.reset()

    # ------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        self.role: str | None = None
        self.extractor: EvidenceExtractor | None = None
        self.selection: SelectionBelief | None = None
        self.mons: dict[str, PokemonBelief] = {}
        self.version = 0
        self.turn = 0
        self.protocol_index = 0
        self.seen: set[tuple] = set()
        self.log: list[AppliedEvidence] = []  # every evidence item, applied or not
        self.stats = EngineStats()
        self.rng = random.Random(0)
        self._last_belief: BeliefState | None = None

    def initialize(self, observation: dict[str, Any], seed: int | str) -> None:
        self.reset()
        self.role = observation.get("player_role") or "p1"
        self.extractor = EvidenceExtractor(self.catalog, self.role, self.battle_id)
        # Seed from the configured seed and the battle seed only (reproducible).
        mix = f"{self.cfg.seed}:{seed}"
        self.rng = random.Random(zlib.crc32(mix.encode()))

    @property
    def initialized(self) -> bool:
        return self.extractor is not None

    def _ensure_mons(self) -> None:
        assert self.extractor is not None
        ex = self.extractor
        if self.selection is None and len(ex.preview) >= 1:
            self.selection = SelectionBelief(list(ex.preview))
        for key in ex.preview:
            if key not in self.mons:
                self.mons[key] = PokemonBelief(
                    key,
                    self.prior,
                    self.cfg.hypothesis_count,
                    self.rng,
                    self.lik.loglik,
                    float(self.cfg.get("inference", "regenerate_ess_fraction", 0.1)),
                    int(self.cfg.get("inference", "regenerate_multiplier", 4)),
                    residual_count=int(self.cfg.get("inference", "residual_count", 0)),
                    residual_mass=float(self.cfg.get("inference", "residual_mass", 0.0)),
                )
        if self.selection is not None and len(self.selection.preview) != len(ex.preview):
            self.selection.preview = list(ex.preview)

    # ------------------------------------------------------------ update
    def update(
        self,
        observation: dict[str, Any],
        events: list[BattleEvent],
        protocol_index: int | None = None,
    ) -> BeliefState:
        if self.extractor is None:
            raise RuntimeError("InferenceEngine.update before initialize")
        t0 = time.perf_counter()
        ex = self.extractor
        evidence = ex.process(events)
        self._ensure_mons()
        for e in evidence:
            t1 = time.perf_counter()
            self._apply(e)
            self.stats.apply_ms.setdefault(e.kind.value, []).append(
                (time.perf_counter() - t1) * 1000
            )
        ex.sync(observation)
        self.turn = int(observation.get("turn") or ex.turn)
        if protocol_index is not None:
            self.protocol_index = protocol_index
        elif events:
            self.protocol_index = events[-1].protocol_index + 1
        self.version += 1
        self.stats.updates += 1
        self.stats.update_ms.append((time.perf_counter() - t0) * 1000)
        self._last_belief = None
        return self.get_belief()

    def get_belief(self) -> BeliefState:
        if self._last_belief is None:
            ex = self.extractor
            forme = {}
            if ex is not None:
                for k, m in ex.opp.items():
                    if m.species and m.is_mega:
                        forme[k] = m.species
            self._last_belief = BeliefState(
                version=self.version,
                turn=self.turn,
                protocol_index=self.protocol_index,
                selection=self.selection or SelectionBelief([]),
                mons=self.mons,
                catalog=self.catalog,
                prior=self.prior,
                other_mass=self.cfg.other_mass,
                current_forme=forme,
            )
        return self._last_belief

    # ------------------------------------------------------------ evidence
    def _record(self, e: Evidence, applied: bool, note: str = "") -> None:
        self.log.append(AppliedEvidence(e, applied, note))
        if applied:
            self.stats.evidence_applied += 1

    def _apply(self, e: Evidence) -> None:
        self.stats.evidence_seen += 1
        if e.uid in self.seen:
            self.stats.duplicates_skipped += 1
            return
        self.seen.add(e.uid)
        cfg = self.cfg
        if e.precision is Precision.UNSUPPORTED:
            self._record(e, False, "unsupported")
            return
        if e.kind is EvidenceKind.POKEMON_SELECTED:
            if not cfg.evidence_enabled("selection"):
                self._record(e, False, "selection evidence disabled")
                return
            if self.selection is not None:
                self.selection.reveal(e.target)
            self._record(e, True)
            return
        mon = self.mons.get(e.target or "")
        if mon is None:
            self._record(e, False, "unknown target")
            return
        if e.kind in _FACT_KINDS:
            if not cfg.evidence_enabled("deterministic"):
                self._record(e, False, "deterministic evidence disabled")
                return
            if e.precision is Precision.AMBIGUOUS:
                if "illusion" in e.reason and cfg.evidence_enabled("ambiguous_soft"):
                    mon.apply(e)
                    self._record(e, True, "soft (illusion)")
                else:
                    self._record(e, False, "ambiguous")
                return
            self._fact(mon, e)
            return
        switch = _PROB_SWITCH.get(e.kind)
        if switch is not None:
            if not cfg.evidence_enabled(switch):
                self._record(e, False, f"{switch} evidence disabled")
                return
            if e.kind is EvidenceKind.DAMAGE:
                expected = self.lik.expected_type_mod(e)
                if expected is None or expected != int(e.data.get("type_mod_seen", 0)):
                    self._record(e, False, "type effectiveness differs from the public types")
                    return
            mon.apply(e)
            self._record(e, True)
            return
        self._record(e, False, "no handler")

    def _fact(self, mon: PokemonBelief, e: Evidence) -> None:
        f = mon.facts
        d = e.data
        if e.kind in (EvidenceKind.ITEM_REVEALED, EvidenceKind.MEGA_EVOLUTION):
            item = d["item"]
            if f.item is not None and f.item != item:
                mon.diag.contradictions.append(f"item {item} vs fact {f.item}")
                self._record(e, False, "contradicts an earlier item fact")
                return
            new = Facts(item, f.excluded_items, f.ability, f.moves)
            if item:
                self._exclude_for_teammates(mon.key, item)
        elif e.kind is EvidenceKind.ABILITY_REVEALED:
            ab = d["ability"]
            if f.ability is not None and f.ability != ab:
                mon.diag.contradictions.append(f"ability {ab} vs fact {f.ability}")
                self._record(e, False, "contradicts an earlier ability fact")
                return
            new = Facts(f.item, f.excluded_items, ab, f.moves)
        else:
            mv = d["move"]
            if mv in f.moves:
                self._record(e, True, "already known")
                return
            if len(f.moves) >= 4:
                mon.diag.contradictions.append(f"fifth move {mv}")
                self._record(e, False, "more than 4 distinct moves revealed")
                return
            new = Facts(f.item, f.excluded_items, f.ability, f.moves | {mv})
        if new != f:
            mon.add_fact(new, f"{e.kind.value}@{e.protocol_index}")
        self._record(e, True)

    def _exclude_for_teammates(self, key: str, item: str) -> None:
        for other_key, other in self.mons.items():
            if other_key == key or item in other.facts.excluded_items:
                continue
            f = other.facts
            if f.item == item:
                other.diag.contradictions.append(f"item clause: {item} also revealed on {key}")
                continue
            other.add_fact(
                Facts(f.item, f.excluded_items | {item}, f.ability, f.moves),
                f"item clause ({item} on {key})",
            )

    # ------------------------------------------------------------ export
    def meta(self) -> dict[str, Any]:
        return {
            "config_hash": self.cfg.hash,
            "hypothesis_count": self.cfg.hypothesis_count,
            "prior_mode": self.prior.mode,
        }
