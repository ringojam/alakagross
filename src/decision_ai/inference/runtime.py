"""Glue used identically online (ChampionsPlayer) and offline (replay CLI).

`InferenceRuntime.start / step / finish` drive one InferenceEngine per
(battle, player): `step` feeds the protocol lines received since the previous
decision plus the decision's observation, and writes one belief record.
Policies never see the belief (observation-only mode).
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from decision_ai.battle.events import EventStream
from decision_ai.config import REPO_ROOT
from decision_ai.inference.config import InferenceConfig
from decision_ai.inference.engine import InferenceEngine
from decision_ai.inference.priors import PriorModel, load_corpus
from decision_ai.inference.records import InferenceWriter, belief_record

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog


@dataclass
class BattleInference:
    battle_id: str
    player: str  # "a" / "b"
    engine: InferenceEngine
    stream: EventStream
    index: int = 0  # next protocol index to feed
    last_observation: dict[str, Any] | None = None
    records: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False


class InferenceRuntime:
    def __init__(
        self,
        catalog: Catalog,
        config: InferenceConfig,
        *,
        run_id: str = "",
        writer: InferenceWriter | None = None,
        keep_records: bool = False,
    ) -> None:
        self.catalog = catalog
        self.config = config
        self.run_id = run_id
        self.writer = writer
        self.keep_records = keep_records
        corpus_dir = config.get("priors", "corpus")
        corpus, corpus_meta = ([], {})
        if config.prior_mode == "empirical" and corpus_dir:
            p = Path(corpus_dir)
            corpus, corpus_meta = load_corpus(p if p.is_absolute() else REPO_ROOT / p, catalog)
        self.prior = PriorModel(catalog, config, corpus, corpus_meta)
        self.top_values = int(config.get("logging", "save_top_values", 5))
        self.top_hypotheses = int(config.get("logging", "save_top_hypotheses", 3))
        self.full = bool(config.get("logging", "save_full_distribution", False))

    def meta(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "config_source": self.config.source,
            "config_hash": self.config.hash,
            "config": self.config.to_dict(),
            "prior_mode": self.prior.mode,
            "prior_corpus": self.prior.corpus_meta,
            "python": platform.python_version(),
        }

    def start(self, battle_id: str, player: str, observation: dict[str, Any]) -> BattleInference:
        engine = InferenceEngine(self.catalog, self.config, self.prior, battle_id)
        engine.initialize(observation, battle_id)
        role = observation.get("player_role") or "p1"
        return BattleInference(battle_id, player, engine, EventStream(battle_id, role))

    def step(
        self,
        bi: BattleInference,
        observation: dict[str, Any],
        protocol: list[str],
        protocol_index: int,
        decision_seq: int | None,
    ) -> dict[str, Any]:
        events = bi.stream.feed(protocol[bi.index : protocol_index], bi.index)
        bi.index = max(bi.index, protocol_index)
        n0 = len(bi.engine.log)
        bi.engine.update(observation, events, protocol_index)
        bi.last_observation = observation
        rec = belief_record(
            run_id=self.run_id,
            battle_id=bi.battle_id,
            player=bi.player,
            engine=bi.engine,
            decision_seq=decision_seq,
            update_ms=bi.engine.stats.update_ms[-1],
            new_log_from=n0,
            top_values=self.top_values,
            top_hypotheses=self.top_hypotheses,
            full=self.full,
        )
        if self.writer is not None:
            self.writer.write_belief(rec)
        if self.keep_records:
            bi.records.append(rec)
        return rec

    def finish(self, bi: BattleInference, protocol: list[str]) -> None:
        """Battle end: apply the remaining lines, write the final belief and evidence."""
        if bi.finished or bi.last_observation is None:
            return
        bi.finished = True
        if bi.index < len(protocol):
            self.step(bi, bi.last_observation, protocol, len(protocol), None)
        if self.writer is not None:
            self.writer.write_evidence(bi.battle_id, bi.player, bi.engine)
