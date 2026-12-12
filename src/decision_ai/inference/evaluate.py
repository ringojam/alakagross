"""`inference evaluate` / `inference benchmark`: offline accuracy and speed.

Ground truth (opponent team file + actual selection) is loaded here from the
run metadata for scoring only; it is never passed to the engine. Logs are read,
never modified. Each ablation replays the same logs with a different config.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import resource
import time
import tomllib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from decision_ai.config import REPO_ROOT
from decision_ai.evaluation.inference_metrics import (
    Accumulator,
    categorical_scores,
    interval_scores,
    selection_scores,
)
from decision_ai.inference.config import InferenceConfig, load_inference_config
from decision_ai.inference.engine import InferenceEngine
from decision_ai.inference.hypotheses import STATS, PokemonSetHypothesis, compute_stats, natures
from decision_ai.inference.priors import load_corpus, parse_team_sets
from decision_ai.inference.records import InferenceWriter, inference_dir
from decision_ai.inference.replay import (
    ReplayUnavailable,
    decisions_by_battle,
    load_protocol,
    replay,
)
from decision_ai.inference.runtime import InferenceRuntime

if TYPE_CHECKING:
    from decision_ai.champions.catalog import Catalog
    from decision_ai.inference.belief_state import BeliefState

CORPUS_DIR = REPO_ROOT / "teams" / "champions" / "reg_md"
FIXED_SP = (0, 0, 0, 0, 0, 32)  # Phase 1 Tactical assumptions (configs/policies/tactical.toml)


def _resolve(p: str | Path) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_ROOT / q


# ------------------------------------------------------------------ truth
@dataclass
class Truth:
    sets: dict[str, PokemonSetHypothesis]  # species id -> true set
    selected: set[str]
    team_name: str
    team_hash: str
    known_team: bool  # the opponent team is part of the prior corpus


def _team_path(meta_path: str) -> Path:
    p = Path(meta_path)
    if p.exists():
        return p
    rel = str(p).replace("/workspace/", "")
    return REPO_ROOT / rel


def load_truths(
    run_dir: Path, catalog: Catalog, corpus_hashes: set[str]
) -> dict[tuple[str, str], Truth]:
    """(battle_id, observer side) -> truth about the observer's opponent."""
    meta = json.loads((run_dir / "run_meta.json").read_text())
    teams = {}
    for side in ("a", "b"):
        text = _team_path(meta[f"team_{side}"]["path"]).read_text(encoding="utf-8")
        teams[side] = (parse_team_sets(text, catalog), meta[f"team_{side}"]["sha256"])
    out = {}
    with open(run_dir / "battles.jsonl", encoding="utf-8") as f:
        for line in f:
            b = json.loads(line)
            if not b.get("battle_id") or b.get("error"):
                continue
            for observer, opp in (("a", "b"), ("b", "a")):
                sets, sha = teams[opp]
                if "sides" in b:
                    selected = {sets[s - 1].species_id for s in b["sides"][opp]["selection"]}
                else:  # older records: species names of the selection
                    selected = {
                        catalog.get_species(n).id for n in b.get(f"selected_team_{opp}", [])
                    }
                out[(b["battle_id"], observer)] = Truth(
                    {h.species_id: h for h in sets},
                    selected,
                    meta.get(f"team_{opp}_name") or "",
                    sha,
                    sha in corpus_hashes,
                )
    return out


# ------------------------------------------------------------------ scoring
def checkpoint_steps(decisions: list[dict], has_final: bool, wanted: list) -> dict[int, list[str]]:
    """step index -> checkpoint names. Steps are the decisions in order, plus one
    final step (battle end) when `has_final`. A battle that ends before turn
    N + 1 has no `tN` checkpoint."""
    out: dict[int, list[str]] = {}
    seen: set[str] = set()
    for i, d in enumerate(decisions):
        names = []
        if "start" in wanted and "start" not in seen and d["request_kind"] != "team_preview":
            names.append("start")
        for n in wanted:
            if isinstance(n, int) and f"t{n}" not in seen and int(d["turn"]) >= n + 1:
                names.append(f"t{n}")
        seen.update(names)
        if names:
            out[i] = names
    if "end" in wanted:
        last = len(decisions) if has_final else len(decisions) - 1
        out.setdefault(last, []).append("end")
    return out


def replay_scored(engine, bid, lines, decs, wanted, on_checkpoint) -> None:
    """Replay and call on_checkpoint(name, belief, revealed) at checkpoint steps
    (beliefs are live objects: score them immediately)."""
    has_final = int(decs[-1]["protocol_index"]) < len(lines)
    cps = checkpoint_steps(decs, has_final, wanted)
    for i, step in enumerate(replay(engine, bid, lines, decs)):
        names = cps.get(i)
        if not names:
            continue
        public = {
            k: (m.revealed_item, m.revealed_ability, frozenset(m.revealed_moves))
            for k, m in engine.extractor.opp.items()
            if m.ident
        }
        for name in names:
            on_checkpoint(name, step.belief, public)


def score_belief(
    acc: Accumulator,
    group: tuple,
    belief: BeliefState,
    truth: Truth,
    catalog: Catalog,
    *,
    public: dict[str, tuple],
    fixed: bool = False,
) -> None:
    """Score one belief. Grouping (revealed / known / hidden) uses the *public*
    facts of the battle (`public`: key -> (item, ability, moves) revealed), so
    every ablation is scored on the same groups."""
    sel = belief.selection
    dist = sel.distribution()
    revealed = set(public)
    acc.add_many(
        (*group, "selection"), selection_scores(dist, sel.marginals(), truth.selected, revealed)
    )
    nat = natures(catalog)
    for key in sorted(truth.selected):
        if key not in belief.mons:
            acc.add((*group, "missing"), "mon_not_in_preview", 1.0)
            continue
        t = truth.sets[key]
        view = belief.view(key)
        rv = "revealed" if key in revealed else "unrevealed"
        g = (*group, rv)
        acc.add(g, "mons", 1.0)
        b = belief.mons[key]
        if not view.ok:
            acc.add(g, "wipeout", 1.0)
            continue
        acc.add(g, "wipeout", 0.0)
        acc.add(g, "fallback", float(bool(b.diag.fallbacks)))
        acc.add(g, "hypotheses", float(len(b.hyps)))
        acc.add(g, "ess", b.ess())
        acc.add(g, "entropy_bits", view.entropy())
        acc.add(g, "exact_set_included", float(any(h.key() == t.key() for h, _ in view.weighted)))
        # ---- item / ability
        pub_item, pub_ability, pub_moves = public.get(key, (None, None, frozenset()))
        for attr, cat_fn, truth_v, fact, pub in (
            ("item", view.item, t.item_id or "", b.facts.item, pub_item),
            ("ability", view.ability, t.ability_id or "", b.facts.ability, pub_ability),
        ):
            known = pub is not None
            sub = (*g, f"{attr}_{'known' if known else 'hidden'}")
            c = cat_fn()
            if fixed and fact is None:
                # no model for hidden values: uniform over the legal values
                scores = categorical_scores({}, 1.0, max(1, len(c.probs) + c.other_values), truth_v)
            else:
                scores = categorical_scores(c.probs, c.other, c.other_values, truth_v)
            acc.add_many(sub, scores)
            acc.add(
                sub,
                "entropy_bits",
                c.entropy() if not fixed else math.log2(max(1, len(c.probs) + c.other_values)),
            )
            acc.add(sub, "other_mass", c.other)
        # ---- moves
        pm = view.moves()
        true_moves = set(t.move_ids or ())
        known_moves = set(pub_moves)
        hidden_true = true_moves - known_moves
        if fixed:
            fm = set(b.facts.moves)
            unknown = [m for m in pm if m not in fm]
            slots = max(0, 4 - len(fm))
            pm = {m: (1.0 if m in fm else slots / max(1, len(unknown))) for m in pm}
        mg = (*g, "moves")
        pairs = [(p, m in true_moves) for m, p in pm.items() if m not in known_moves]
        if pairs:
            acc.add(mg, "brier_unrevealed", sum((p - y) ** 2 for p, y in pairs) / len(pairs))
            for p, y in pairs:
                acc.calib[mg].add(p, y)
        for m in hidden_true:
            acc.add(mg, "p_true_unrevealed_move", pm.get(m, 0.0))
            acc.add(
                mg,
                "true_move_represented",
                float(any(m in (h.move_ids or ()) for h, _ in view.weighted)),
            )
        if hidden_true:
            ranked = sorted((m for m in pm if m not in known_moves), key=lambda m: (-pm[m], m))[
                : len(hidden_true)
            ]
            acc.add(
                mg, "unrevealed_precision_at_k", len(set(ranked) & hidden_true) / len(hidden_true)
            )
        acc.add(mg, "revealed_moves", float(len(known_moves)))
        # ---- stats (initial forme)
        sp = catalog.get_species(key)
        true_stats = compute_stats(sp.base_stats, t.stat_points, nat[t.nature_id])
        sg = (*g, "stats")
        if fixed:
            fixed_stats = compute_stats(sp.base_stats, FIXED_SP, nat["serious"])
            for i, s in enumerate(STATS):
                err = abs(fixed_stats[i] - true_stats[i])
                acc.add(sg, f"mae_{s}", err)
                acc.add(sg, f"ci90_cov_{s}", float(err == 0))
                acc.add(sg, f"ci90_width_{s}", 0.0)
                acc.add(sg, f"ci95_cov_{s}", float(err == 0))
                acc.add(sg, f"ci95_width_{s}", 0.0)
            acc.add(
                sg,
                "sp_mae",
                sum(abs(a - b2) for a, b2 in zip(FIXED_SP, t.stat_points, strict=True)) / 6,
            )
            continue
        stats = view.stats()
        sps = view.stat_points()
        for i, s in enumerate(STATS):
            st = stats[s]
            acc.add(sg, f"mae_{s}", abs(st.mean - true_stats[i]))
            for name, ci in (("ci90", st.ci90), ("ci95", st.ci95)):
                sc = interval_scores(ci, true_stats[i])
                acc.add(sg, f"{name}_cov_{s}", sc["covered"])
                acc.add(sg, f"{name}_width_{s}", sc["width"])
        acc.add(
            sg, "sp_mae", sum(abs(sps[s].mean - t.stat_points[i]) for i, s in enumerate(STATS)) / 6
        )
        acc.add((*g, "nature"), "p_true", view.nature().p(t.nature_id))


# ------------------------------------------------------------------ worker
_W: dict[str, Any] = {}


def _worker_init(export_root: str) -> None:
    from decision_ai.champions.catalog import get_catalog

    _W["catalog"] = get_catalog(Path(export_root))
    _W["runtimes"] = {}


def _runtime(name: str, cfg: InferenceConfig) -> InferenceRuntime:
    rts = _W["runtimes"]
    if name not in rts:
        rts[name] = InferenceRuntime(_W["catalog"], cfg)
    return rts[name]


def truncate_to_turn(
    lines: list[str], decs: list[dict[str, Any]], max_turns: int | None
) -> tuple[list[str], list[dict[str, Any]], bool]:
    """Cut a battle-side at `max_turns` (an evaluation stand-in for the game's time
    limit, which the pinned Showdown does not enforce): keep the decisions up to that
    turn and only the protocol lines received by the last of them, so "end" is the
    last kept decision. Battles that end earlier are returned unchanged."""
    if not max_turns or not decs or int(decs[-1]["turn"]) <= max_turns:
        return lines, decs, False
    kept = [d for d in decs if int(d["turn"]) <= max_turns]
    if not kept:
        return lines, decs, False
    return lines[: int(kept[-1]["protocol_index"])], kept, True


def _evaluate_task(args: tuple) -> dict[str, Any]:
    run_dir, items, ablations, checkpoints, corpus_hashes, max_turns = args
    catalog = _W["catalog"]
    run_dir = Path(run_dir)
    truths = load_truths(run_dir, catalog, set(corpus_hashes))
    decs_all = decisions_by_battle(run_dir)
    acc = Accumulator()
    usage: Counter = Counter()
    unsupported: Counter = Counter()
    truth_check: Counter = Counter()
    fact_examples: list[dict] = []
    timing: dict[str, list[float]] = {}
    unavailable = 0
    n_sides = 0
    truncated = 0
    for bid, side in items:
        truth = truths.get((bid, side))
        if truth is None:
            continue
        try:
            lines = load_protocol(run_dir, bid, side)
        except ReplayUnavailable:
            unavailable += 1
            continue
        lines, decs, cut = truncate_to_turn(lines, decs_all[(bid, side)], max_turns)
        truncated += cut
        n_sides += 1
        cond = "known_sets" if truth.known_team else "generalization"
        for name, (cfg_dict, fixed) in ablations.items():
            cfg = InferenceConfig(**cfg_dict)
            rt = _runtime(name, cfg)
            engine = InferenceEngine(catalog, cfg, rt.prior)

            def on_cp(cp, belief, public, name=name, fixed=fixed, cond=cond, truth=truth):
                score_belief(
                    acc, (name, cond, cp), belief, truth, catalog, public=public, fixed=fixed
                )
                acc.add((name, cond, cp, "samples"), "battle_sides", 1.0)

            replay_scored(engine, bid, lines, decs, checkpoints, on_cp)
            if name == "F":
                for a in engine.log:
                    e = a.evidence
                    usage[
                        (e.kind.value, e.precision.value, e.quality or "-", a.applied, a.note)
                    ] += 1
                    t = truth.sets.get(e.target or "")
                    if a.applied and e.precision.value == "probabilistic" and t is not None:
                        ll = engine.lik.loglik(e, t)
                        tk = f"{e.kind.value}:{e.quality}"
                        truth_check[tk + ":checked"] += 1
                        if ll == -math.inf:
                            truth_check[tk + ":truth_zero"] += 1
                for k, v in engine.extractor.unsupported_counts.items():
                    unsupported[k] += v
                for key, mon in engine.mons.items():
                    t = truth.sets.get(key)
                    if t is None:
                        continue
                    truth_check["facts:checked"] += 1
                    if not mon.facts.consistent(t):
                        truth_check["facts:contradict_truth"] += 1
                        if len(fact_examples) < 5:
                            fact_examples.append(
                                {
                                    "battle": bid,
                                    "side": side,
                                    "key": key,
                                    "facts": mon.facts.to_dict(),
                                    "truth": t.to_dict(),
                                }
                            )
                timing.setdefault("update_ms", []).extend(engine.stats.update_ms)
                for k, v in engine.stats.apply_ms.items():
                    timing.setdefault(f"apply_ms:{k}", []).extend(v)
    return {
        "sum": {"|".join(map(str, g)): dict(v) for g, v in acc.sum.items()},
        "cnt": {"|".join(map(str, g)): dict(v) for g, v in acc.cnt.items()},
        "calib": {"|".join(map(str, g)): [c.n, c.p, c.y] for g, c in acc.calib.items()},
        "usage": [[list(k), v] for k, v in usage.items()],
        "unsupported": dict(unsupported),
        "truth_check": dict(truth_check),
        "fact_examples": fact_examples,
        "timing": timing,
        "unavailable": unavailable,
        "battle_sides": n_sides,
        "truncated_battle_sides": truncated,
    }


def _merge(results: list[dict[str, Any]]) -> dict[str, Any]:
    sums: dict[str, Counter] = {}
    cnts: dict[str, Counter] = {}
    calib: dict[str, list] = {}
    usage: Counter = Counter()
    unsupported: Counter = Counter()
    truth_check: Counter = Counter()
    fact_examples: list[dict] = []
    timing: dict[str, list[float]] = {}
    unavailable = sides = truncated = 0
    for r in results:
        for g, v in r["sum"].items():
            sums.setdefault(g, Counter()).update(v)
        for g, v in r["cnt"].items():
            cnts.setdefault(g, Counter()).update(v)
        for g, (n, p, y) in r["calib"].items():
            if g not in calib:
                calib[g] = [list(n), list(p), list(y)]
            else:
                for i in range(len(n)):
                    calib[g][0][i] += n[i]
                    calib[g][1][i] += p[i]
                    calib[g][2][i] += y[i]
        for k, v in r["usage"]:
            usage[tuple(k)] += v
        unsupported.update(r["unsupported"])
        truth_check.update(r.get("truth_check", {}))
        fact_examples.extend(r.get("fact_examples", []))
        for k, v in r["timing"].items():
            timing.setdefault(k, []).extend(v)
        unavailable += r["unavailable"]
        sides += r["battle_sides"]
        truncated += r.get("truncated_battle_sides", 0)
    metrics = {
        g: {name: {"mean": sums[g][name] / n, "n": n} for name, n in sorted(cnts[g].items())}
        for g in sorted(cnts)
    }
    for g, (n, p, y) in calib.items():
        total = sum(n)
        ece = sum(abs(p[i] - y[i]) for i in range(len(n)) if n[i]) / total if total else math.nan
        metrics.setdefault(g, {})["calibration_ece"] = {"mean": ece, "n": total}
        metrics[g]["calibration_bins"] = [
            {"bin": i, "n": n[i], "mean_p": p[i] / n[i], "freq": y[i] / n[i]}
            for i in range(len(n))
            if n[i]
        ]
    return {
        "metrics": metrics,
        "evidence_usage": [
            {
                "kind": k[0],
                "precision": k[1],
                "quality": k[2],
                "applied": k[3],
                "note": k[4],
                "count": v,
            }
            for k, v in sorted(usage.items(), key=lambda kv: -kv[1])
        ],
        "unsupported_reasons": dict(unsupported.most_common()),
        "truth_check": dict(sorted(truth_check.items())),
        "fact_contradiction_examples": fact_examples[:10],
        "timing": {k: _dist(v) for k, v in timing.items()},
        "unavailable_battle_sides": unavailable,
        "battle_sides": sides,
        "truncated_battle_sides": truncated,
    }


def _dist(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"n": 0}
    s = sorted(vals)

    def q(x: float) -> float:
        return s[min(len(s) - 1, int(x * len(s)))]

    return {
        "n": len(s),
        "mean": sum(s) / len(s),
        "p50": q(0.5),
        "p95": q(0.95),
        "p99": q(0.99),
        "max": s[-1],
    }


# ------------------------------------------------------------------ entry points
def _ablation_configs(spec: dict[str, Any], base: str) -> dict[str, tuple[dict, bool]]:
    out = {}
    for name, ab in spec.items():
        cfg = load_inference_config(base, ab.get("overrides") or {})
        out[name] = (
            {
                "raw": cfg.raw,
                "priors": cfg.priors,
                "likelihood": cfg.likelihood,
                "source": cfg.source,
            },
            bool(ab.get("fixed", False)),
        )
    return out


def _run_dirs(pattern: str | list[str]) -> list[Path]:
    pats = [pattern] if isinstance(pattern, str) else pattern
    out: list[Path] = []
    for p in pats:
        out.extend(Path(x) for x in sorted(glob.glob(str(_resolve(p)))))
    return [p for p in out if (p / "battles.jsonl").exists()]


def _read_partial(path: Path, spec_hash: str, items: list) -> dict[str, Any] | None:
    """A finished task's saved result, if it was computed with the same spec and items."""
    if not path.exists():
        return None
    try:
        saved = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if saved.get("spec_hash") != spec_hash or saved.get("items") != [list(i) for i in items]:
        return None
    return saved["result"]


def _write_partial(path: Path, spec_hash: str, items: list, result: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    payload = {"spec_hash": spec_hash, "items": [list(i) for i in items], "result": result}
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)  # atomic: a killed run never leaves a half-written task file


def run_evaluation_config(
    catalog: Catalog,
    config_path: Path,
    output_dir: Path,
    limit: int | None = None,
    *,
    merge_partial: bool = False,
) -> dict[str, Any]:
    """Run (or resume) an evaluation. Each finished task is saved under
    `<eval_dir>/partial/` at once, so an interrupted run keeps its finished tasks:
    a rerun reuses them, and `merge_partial=True` aggregates only the finished
    tasks without computing anything (the report then states how many are missing)."""
    spec = tomllib.loads(_resolve(config_path).read_text())
    ev = spec["evaluation"]
    eval_id = ev["id"]
    base = ev.get("base_config", "configs/inference/default.toml")
    ablations = _ablation_configs(spec["ablations"], base)
    checkpoints = ev.get("checkpoints", ["start", 1, 3, 5, 10, "end"])
    workers = int(ev.get("workers", 1))
    limit = limit if limit is not None else int(ev.get("limit", 0)) or None
    max_turns = int(ev.get("max_turns", 0)) or None
    chunk = int(ev.get("chunk", 5))
    runs = _run_dirs(ev["runs"])
    _, corpus_meta = load_corpus(CORPUS_DIR, catalog)
    corpus_hashes = sorted(corpus_meta["teams"].values())
    spec_hash = hashlib.sha256(
        json.dumps([spec, limit, corpus_hashes], sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    partial_dir = inference_dir(output_dir, eval_id) / "partial"
    partial_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[Path, tuple, int]] = []  # (partial file, task args, total turns)
    for rd in runs:
        decs_by = decisions_by_battle(rd)
        items = sorted(decs_by)
        if limit:
            items = items[:limit]
        for i in range(0, len(items), chunk):
            part = items[i : i + chunk]
            args = (str(rd), part, ablations, checkpoints, corpus_hashes, max_turns)
            weight = sum(int(decs_by[k][-1]["turn"]) for k in part)
            tasks.append((partial_dir / f"{rd.name}.{i // chunk:04d}.json", args, weight))
    # longest tasks first, so the pool does not end waiting on a few long battles
    tasks.sort(key=lambda t: -t[2])
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    todo = []
    for path, args, _ in tasks:
        saved = _read_partial(path, spec_hash, args[1])
        if saved is not None:
            results.append(saved)
        else:
            todo.append((path, args))
    reused = len(results)
    if not merge_partial and todo:
        export_root = str(catalog.export.root)
        if workers > 1:
            with ProcessPoolExecutor(
                workers, initializer=_worker_init, initargs=(export_root,)
            ) as ex:
                futures = {ex.submit(_evaluate_task, args): (path, args) for path, args in todo}
                for fut in as_completed(futures):
                    path, args = futures[fut]
                    res = fut.result()
                    _write_partial(path, spec_hash, args[1], res)
                    results.append(res)
        else:
            _worker_init(export_root)
            for path, args in todo:
                res = _evaluate_task(args)
                _write_partial(path, spec_hash, args[1], res)
                results.append(res)
    merged = _merge(results)
    merged["completeness"] = {
        "tasks_total": len(tasks),
        "tasks_done": len(results),
        "tasks_reused": reused,
        "tasks_missing": len(tasks) - len(results),
        "battle_sides_total": sum(len(args[1]) for _, args, _ in tasks),
        "spec_hash": spec_hash,
        "max_turns": max_turns,
    }
    merged["wall_time_s"] = time.perf_counter() - t0
    merged["runs"] = [str(r) for r in runs]
    merged["ablations"] = {
        k: {"fixed": v[1], "config_hash": InferenceConfig(**v[0]).hash}
        for k, v in ablations.items()
    }
    merged["checkpoints"] = checkpoints
    merged["prior_corpus"] = corpus_meta
    merged["leak_check"] = leak_check(catalog, runs, corpus_meta)
    writer = InferenceWriter(inference_dir(output_dir, eval_id))
    writer.write_meta(
        {"mode": "offline evaluation", "spec": spec, "config_source": str(config_path)}
    )
    writer.write_json("metrics.json", merged)
    writer.write_text("report.md", render_report(eval_id, merged))
    writer.close()
    return {
        "inference_id": eval_id,
        "dir": str(writer.dir),
        "battle_sides": merged["battle_sides"],
        "unavailable_battle_sides": merged["unavailable_battle_sides"],
        "truncated_battle_sides": merged["truncated_battle_sides"],
        "completeness": merged["completeness"],
        "wall_time_s": round(merged["wall_time_s"], 1),
    }


def leak_check(catalog: Catalog, runs: list[Path], corpus_meta: dict[str, Any]) -> dict[str, Any]:
    """Exact corpus sets appearing in non-corpus opponent teams (should be 0)."""
    corpus, _ = load_corpus(CORPUS_DIR, catalog)
    corpus_keys = {h.key() for h in corpus}
    corpus_hashes = set(corpus_meta["teams"].values())
    eval_teams: dict[str, str] = {}
    for rd in runs:
        meta = json.loads((rd / "run_meta.json").read_text())
        for side in ("a", "b"):
            t = meta[f"team_{side}"]
            if t["sha256"] not in corpus_hashes:
                eval_teams[t["sha256"]] = t["path"]
    shared = []
    for path in eval_teams.values():
        for h in parse_team_sets(_team_path(path).read_text(encoding="utf-8"), catalog):
            if h.key() in corpus_keys:
                shared.append({"team": path, "species": h.species_id})
    return {
        "eval_team_hashes": eval_teams,
        "exact_sets_shared_with_corpus": shared,
    }


def render_report(eval_id: str, m: dict[str, Any]) -> str:
    lines = [f"# Inference evaluation {eval_id}", ""]
    lines.append(
        f"- battle sides: {m['battle_sides']} (unavailable: {m['unavailable_battle_sides']})"
    )
    lines.append(f"- runs: {len(m['runs'])}; wall time {m['wall_time_s']:.1f}s")
    c = m.get("completeness")
    if c:
        lines.append(
            f"- tasks: {c['tasks_done']}/{c['tasks_total']} done "
            f"(reused {c['tasks_reused']}, missing {c['tasks_missing']}); "
            f"max_turns {c['max_turns']}; truncated battle sides: {m['truncated_battle_sides']}"
        )
        if c["tasks_missing"]:
            lines.append("- **INCOMPLETE**: missing tasks are not in these numbers")
    lines.append(
        f"- leak check: shared exact sets = {len(m['leak_check']['exact_sets_shared_with_corpus'])}"
    )
    lines.append("")
    keys = [
        ("revealed|item_hidden", "top1"),
        ("revealed|item_hidden", "nll"),
        ("revealed|ability_hidden", "top1"),
        ("revealed|moves", "p_true_unrevealed_move"),
        ("revealed|stats", "mae_spe"),
        ("revealed|stats", "ci90_cov_spe"),
        ("revealed|stats", "sp_mae"),
        ("selection", "top1"),
        ("selection", "unrevealed_accuracy"),
    ]
    lines.append(
        "| ablation | condition | checkpoint | " + " | ".join(f"{g}:{k}" for g, k in keys) + " |"
    )
    lines.append("|" + "---|" * (3 + len(keys)))
    groups = sorted({tuple(g.split("|")[:3]) for g in m["metrics"]})
    for ab, cond, cp in groups:
        if cp not in ("start", "t1", "t3", "t5", "t10", "end"):
            continue
        row = [ab, cond, cp]
        for g, k in keys:
            v = m["metrics"].get(f"{ab}|{cond}|{cp}|{g}", {}).get(k)
            row.append(f"{v['mean']:.3f} (n={v['n']})" if v else "-")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ benchmark
def run_benchmark(
    catalog: Catalog,
    config: InferenceConfig,
    runs: list[Path],
    counts: list[int],
    output_dir: Path,
    battles: int,
    benchmark_id: str | None,
) -> dict[str, Any]:
    _, corpus_meta = load_corpus(CORPUS_DIR, catalog)
    corpus_hashes = set(corpus_meta["teams"].values())
    bench_id = benchmark_id or f"bench-{config.hash[:8]}-{int(time.time())}"
    results = []
    for n in counts:
        cfg = config.with_overrides({"inference": {"hypothesis_count": n}})
        rt = InferenceRuntime(catalog, cfg)
        acc = Accumulator()
        update_ms: list[float] = []
        apply_ms: dict[str, list[float]] = {}
        init_ms: list[float] = []
        ess_end: list[float] = []
        turns = 0
        sides = 0
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        t0 = time.perf_counter()
        for rd in runs:
            truths = load_truths(rd, catalog, corpus_hashes)
            for (bid, side), decs in sorted(decisions_by_battle(rd).items())[:battles]:
                truth = truths.get((bid, side))
                try:
                    lines = load_protocol(rd, bid, side)
                except ReplayUnavailable:
                    continue
                engine = InferenceEngine(catalog, cfg, rt.prior)

                def on_cp(cp, belief, public, truth=truth, n=n, acc=acc):
                    if truth is None:
                        return
                    cond = "known_sets" if truth.known_team else "generalization"
                    score_belief(acc, (f"n{n}", cond, cp), belief, truth, catalog, public=public)

                replay_scored(engine, bid, lines, decs, ["end"], on_cp)
                sides += 1
                turns += max(int(d["turn"]) for d in decs)
                update_ms.extend(engine.stats.update_ms)
                init_ms.append(engine.stats.update_ms[0])
                for k, v in engine.stats.apply_ms.items():
                    apply_ms.setdefault(k, []).extend(v)
                for m in engine.mons.values():
                    ess_end.append(m.ess())
        wall = time.perf_counter() - t0
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        results.append(
            {
                "hypothesis_count": n,
                "battle_sides": sides,
                "wall_s": wall,
                "battle_sides_per_s": sides / wall if wall else math.nan,
                "turns_per_s": turns / wall if wall else math.nan,
                "update_ms": _dist(update_ms),
                "first_update_ms (prior generation)": _dist(init_ms),
                "apply_ms": {k: _dist(v) for k, v in apply_ms.items()},
                "ess_end": _dist(ess_end),
                "max_rss_kb_before": rss0,
                "max_rss_kb_after": rss1,
                "accuracy_end": {
                    g: {
                        k: v
                        for k, v in d.items()
                        if k
                        in (
                            "top1",
                            "nll",
                            "mae_spe",
                            "sp_mae",
                            "ci90_cov_spe",
                            "ci90_width_spe",
                            "p_true_unrevealed_move",
                            "exact_set_included",
                            "ess",
                        )
                    }
                    for g, d in acc.summary().items()
                },
            }
        )
    out = {
        "benchmark_id": bench_id,
        "config_hash": config.hash,
        "runs": [str(r) for r in runs],
        "results": results,
    }
    writer = InferenceWriter(inference_dir(output_dir, bench_id))
    writer.write_json("metrics.json", out)
    writer.close()
    return out
