"""`inference replay` and the online/offline equivalence check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from decision_ai.inference.records import InferenceWriter, inference_dir
from decision_ai.inference.replay import ReplayUnavailable, decisions_by_battle, load_protocol
from decision_ai.inference.runtime import InferenceRuntime

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog
    from decision_ai.inference.config import InferenceConfig

_VOLATILE_KEYS = ("inference_ms", "run_id")


def replay_run(
    catalog: Catalog,
    config: InferenceConfig,
    run_dir: Path,
    output_dir: Path,
    inference_id: str,
    *,
    battle_id: str | None = None,
    player: str | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    writer = InferenceWriter(inference_dir(output_dir, inference_id))
    run_id = json.loads((run_dir / "run_meta.json").read_text()).get("run_id", run_dir.name)
    rt = InferenceRuntime(catalog, config, run_id=run_id, writer=writer)
    meta = rt.meta()
    meta.update(mode="offline replay", source_run_dir=str(run_dir))
    writer.write_meta(meta)
    done, unavailable = 0, []
    for (bid, side), decs in sorted(decisions_by_battle(run_dir).items()):
        if (battle_id and bid != battle_id) or (player and side != player):
            continue
        try:
            lines = load_protocol(run_dir, bid, side)
        except ReplayUnavailable as exc:
            unavailable.append({"battle_id": bid, "player": side, "reason": str(exc)})
            continue
        bi = rt.start(bid, side, decs[0]["observation"])
        for d in decs:
            rt.step(bi, d["observation"], lines, int(d["protocol_index"]), d["seq"])
        rt.finish(bi, lines)
        done += 1
    writer.close()
    out = {
        "inference_id": inference_id,
        "dir": str(writer.dir),
        "replayed": done,
        "unavailable": len(unavailable),
        "unavailable_examples": unavailable[:5],
    }
    writer.write_json("replay_summary.json", out)
    return out


def _strip(rec: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in rec.items() if k not in _VOLATILE_KEYS}


def compare_belief_logs(a: Path, b: Path) -> dict[str, Any]:
    """Online vs offline: identical belief records (timing fields excluded)?"""

    def load(p: Path) -> dict[tuple, dict[str, Any]]:
        out = {}
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                out[(r["battle_id"], r["player"], r["decision_seq"], r["protocol_index"])] = r
        return out

    ra, rb = load(Path(a)), load(Path(b))
    common = sorted(set(ra) & set(rb), key=str)
    mismatches = [k for k in common if _strip(ra[k]) != _strip(rb[k])]
    return {
        "records_a": len(ra),
        "records_b": len(rb),
        "compared": len(common),
        "only_a": len(set(ra) - set(rb)),
        "only_b": len(set(rb) - set(ra)),
        "mismatches": len(mismatches),
        "mismatch_examples": [list(map(str, k)) for k in mismatches[:5]],
    }
