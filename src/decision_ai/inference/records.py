"""Inference logs: outputs/inference/<inference_id>/

    inference_meta.json   config (+ hash), prior corpus hashes, source run(s)
    beliefs.jsonl         one compact belief per decision (and one at battle end)
    evidence.jsonl        every evidence item per battle and player (applied or not)
    metrics.json          evaluation / timing metrics (inference evaluate / benchmark)
    report.md             human-readable summary

Ground truth is never written here; evaluation keeps it in memory.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

from decision_ai.inference.engine import InferenceEngine


def inference_dir(output_dir: Path, inference_id: str) -> Path:
    return Path(output_dir) / "inference" / inference_id


def belief_record(
    *,
    run_id: str,
    battle_id: str,
    player: str,
    engine: InferenceEngine,
    decision_seq: int | None,
    update_ms: float,
    new_log_from: int,
    top_values: int,
    top_hypotheses: int,
    full: bool = False,
) -> dict[str, Any]:
    belief = engine.get_belief()
    new = engine.log[new_log_from:]
    revealed = set(belief.selection.revealed)
    d = belief.to_dict(top_values=10**6 if full else top_values, top_hypotheses=top_hypotheses)
    if not full:
        # unrevealed Pokémon only carry the prior and item-clause facts: keep them short
        for key, mon in d["pokemon"].items():
            if key not in revealed and mon.get("ok"):
                d["pokemon"][key] = {
                    k: mon[k]
                    for k in ("ok", "count", "ess", "residual_weight", "entropy_bits", "facts")
                }
    fallback = any(m.diag.fallbacks for m in engine.mons.values())
    return {
        "run_id": run_id,
        "battle_id": battle_id,
        "player": player,
        "role": engine.role,
        "turn": belief.turn,
        "decision_seq": decision_seq,
        "protocol_index": belief.protocol_index,
        "belief_version": belief.version,
        "inference_ms": round(update_ms, 3),
        "evidence": [
            {
                "kind": a.evidence.kind.value,
                "precision": a.evidence.precision.value,
                "quality": a.evidence.quality,
                "applied": a.applied,
                "note": a.note,
                "protocol_index": a.evidence.protocol_index,
            }
            for a in new
        ],
        "fallback": fallback,
        "belief": d,
    }


class InferenceWriter:
    def __init__(self, out_dir: Path) -> None:
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._beliefs = open(self.dir / "beliefs.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._evidence = open(self.dir / "evidence.jsonl", "a", encoding="utf-8")  # noqa: SIM115

    def write_meta(self, meta: dict[str, Any]) -> None:
        (self.dir / "inference_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False, default=str)
        )

    def write_belief(self, record: dict[str, Any]) -> None:
        with self._lock:
            self._beliefs.write(json.dumps(record, ensure_ascii=False) + "\n")

    def write_evidence(self, battle_id: str, player: str, engine: InferenceEngine) -> None:
        with self._lock:
            for a in engine.log:
                rec = {"battle_id": battle_id, "player": player, **a.to_dict()}
                self._evidence.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def write_json(self, name: str, obj: Any) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))

    def write_text(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text, encoding="utf-8")

    def close(self) -> None:
        with self._lock:
            self._beliefs.close()
            self._evidence.close()
