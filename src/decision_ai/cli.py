"""Command line interface: `python -m decision_ai.cli <command>`."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

from decision_ai.agents.registry import POLICY_NAMES
from decision_ai.config import Settings


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def _setup(settings: Settings) -> None:
    from decision_ai.champions.data import install_champions_gen_data

    install_champions_gen_data(settings.export_dir)


# ----------------------------------------------------------------- healthcheck
async def cmd_healthcheck(settings: Settings, args: argparse.Namespace) -> int:
    from decision_ai.champions.data import ShowdownExport
    from decision_ai.showdown.client import handshake

    result: dict[str, Any] = {"ws_url": settings.ws_url, "format_id": settings.format_id}
    try:
        hs = await handshake(settings.ws_url, timeout=args.timeout)
    except Exception as exc:
        result.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        _print(result)
        return 1
    export_commit = ShowdownExport(settings.export_dir).meta["showdown_commit"]
    result.update(
        connected=hs.connected,
        challstr_ms=round(hs.challstr_ms, 2),
        formats_total=len(hs.formats),
        format_listed=settings.format_id in hs.formats,
        format_name=hs.formats.get(settings.format_id),
        showdown_commit_env=settings.showdown_commit,
        showdown_commit_export=export_commit,
        poke_env_version=version("poke-env"),
    )
    result["ok"] = bool(
        hs.connected and result["format_listed"] and export_commit == settings.showdown_commit
    )
    _print(result)
    return 0 if result["ok"] else 1


# --------------------------------------------------------------- validate-teams
async def cmd_validate_teams(settings: Settings, args: argparse.Namespace) -> int:
    from decision_ai.showdown.client import ShowdownClient
    from decision_ai.teams import load_registry

    entries = load_registry(args.teams_dir or settings.teams_dir)
    out = []
    async with ShowdownClient(settings.ws_url) as client:
        await client.login_guest("teamvalidator")
        for entry in entries.values():
            team = entry.team
            ok, msg = await client.validate_team(team.packed, settings.format_id)
            out.append(
                {
                    "team": team.name,
                    "path": str(team.path),
                    "sha256": team.sha256,
                    "species": list(team.species),
                    "style": entry.style,
                    "selection": list(entry.selection),
                    "valid": ok,
                    "message": msg,
                }
            )
    _print({"format_id": settings.format_id, "teams": out})
    return 0 if all(t["valid"] for t in out) else 1


# ------------------------------------------------------------- verify-champions
async def cmd_verify_champions(settings: Settings, args: argparse.Namespace) -> int:
    from decision_ai.champions.data import ShowdownExport
    from decision_ai.champions.verify import data_checks, report, server_checks
    from decision_ai.teams import load_default_teams

    _setup(settings)
    team_a, _ = load_default_teams(settings.teams_dir)
    checks = data_checks(ShowdownExport(settings.export_dir))
    checks += await server_checks(settings.ws_url, settings.format_id, team_a.packed)
    rep = report(checks)
    out_dir = settings.output_dir / "verification"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "champions_verification.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False, default=str)
    )
    _print(rep)
    return 0 if rep["passed"] else 1


# ------------------------------------------------------------- battle/benchmark
def _run_config(settings: Settings, args: argparse.Namespace, concurrency: int, prefix: str):
    from decision_ai.agents.registry import policy_factory
    from decision_ai.runner import RunConfig, new_run_id
    from decision_ai.teams import resolve_selection, resolve_team

    team_a = resolve_team(settings.teams_dir, args.team_a)
    team_b = resolve_team(settings.teams_dir, args.team_b)
    sel_a = resolve_selection(settings.teams_dir, team_a, args.select_a)
    sel_b = resolve_selection(settings.teams_dir, team_b, args.select_b)
    kw = {
        "tactical_config": args.tactical_config,
        "explain": args.explain,
        "bayesian_config": getattr(args, "bayesian_config", None),
        "inference_config": getattr(args, "inference_config", None),
    }
    return RunConfig(
        count=args.count,
        concurrency=concurrency,
        seed=args.seed,
        ws_url=settings.ws_url,
        format_id=settings.format_id,
        team_a=team_a,
        team_b=team_b,
        policy_a=policy_factory(args.policy_a, sel_a, **kw),
        policy_b=policy_factory(args.policy_b, sel_b, **kw),
        run_id=new_run_id(prefix),
        showdown_commit=settings.showdown_commit,
        timeout_s=args.timeout,
        max_turns=args.max_turns or None,
        save_protocol=args.save_protocol,
        save_replays=args.save_replays,
        save_decisions=args.save_decisions,
    )


def _attach_inference(settings: Settings, args: argparse.Namespace, cfg) -> None:
    """`--inference`: observation-only runtime writing outputs/inference/<run_id>/."""
    if not getattr(args, "inference", False):
        return
    from decision_ai.champions.catalog import get_catalog
    from decision_ai.inference.config import load_inference_config
    from decision_ai.inference.records import InferenceWriter, inference_dir
    from decision_ai.inference.runtime import InferenceRuntime

    config = load_inference_config(args.inference_config)
    writer = InferenceWriter(inference_dir(settings.output_dir, cfg.run_id))
    rt = InferenceRuntime(
        get_catalog(settings.export_dir), config, run_id=cfg.run_id, writer=writer
    )
    meta = rt.meta()
    meta["mode"] = "online (observation-only)"
    writer.write_meta(meta)
    cfg.inference = rt


async def _execute(settings: Settings, cfg, *, measure: bool, progress: bool) -> dict[str, Any]:
    from decision_ai.recording.records import RunWriter
    from decision_ai.resources import ResourceSampler
    from decision_ai.runner import run_battles, run_dir_for, run_meta, summarize

    writer = RunWriter(run_dir_for(settings.output_dir, cfg.run_id))
    inf_writer = cfg.inference.writer if cfg.inference is not None else None
    extra = {"inference_config_hash": cfg.inference.config.hash} if cfg.inference else None
    writer.write_meta(run_meta(cfg, extra))
    sampler = ResourceSampler() if measure else None
    done = 0

    def on_record(rec) -> None:
        nonlocal done
        done += 1
        if progress and (done % max(1, cfg.count // 20) == 0 or rec.error):
            status = rec.error or f"winner={rec.winner} turns={rec.turn_count}"
            print(f"[{done}/{cfg.count}] {rec.battle_id}: {status}", file=sys.stderr)

    if sampler:
        sampler.start()
    try:
        result = await run_battles(cfg, writer, on_record=on_record)
    finally:
        if sampler:
            await sampler.stop()
    summary = summarize(result.records, result.wall_time_s)
    summary.update(run_id=cfg.run_id, concurrency=cfg.concurrency, run_dir=str(writer.run_dir))
    if sampler:
        summary["resources"] = sampler.summary()
    if inf_writer is not None:
        summary["inference_dir"] = str(inf_writer.dir)
        inf_writer.close()
    writer.write_summary(summary)
    writer.close()
    return summary


async def cmd_battle(settings: Settings, args: argparse.Namespace) -> int:
    _setup(settings)
    cfg = _run_config(settings, args, args.concurrency, args.run_prefix)
    _attach_inference(settings, args, cfg)
    summary = await _execute(settings, cfg, measure=False, progress=True)
    _print(summary)
    return 0 if summary["battles_failed"] == 0 and summary["invalid_action_total"] == 0 else 1


async def cmd_evaluate(settings: Settings, args: argparse.Namespace) -> int:
    from decision_ai.evaluation import report
    from decision_ai.evaluation.tournament import (
        EvaluationSpec,
        evaluation_meta,
        run_evaluation,
        team_pairs_from_spec,
    )

    _setup(settings)
    spec = EvaluationSpec(
        policies=[p.strip() for p in args.policies.split(",") if p.strip()],
        team_pairs=team_pairs_from_spec(args.team_pairs.split(",")),
        count_per_assignment=args.count_per_assignment,
        concurrency=args.concurrency,
        seed=args.seed,
        self_play=not args.no_self_play,
        swap_sides=not args.no_side_swap,
        tactical_config=args.tactical_config,
        save_decisions=not args.no_decisions,
        save_protocol=args.save_protocol,
        timeout_s=args.timeout,
        max_turns=args.max_turns or None,
    )
    if args.evaluation_id:
        spec.evaluation_id = args.evaluation_id
    if args.report_only:  # rebuild the report files from an existing evaluation
        from decision_ai.recording.records import read_jsonl

        out_dir = settings.output_dir / "evaluations" / spec.evaluation_id
        meta = json.loads((out_dir / "evaluation_meta.json").read_text())
        metrics = report.write(out_dir, meta, read_jsonl(out_dir / "matches.jsonl"))
        _print({"evaluation_id": spec.evaluation_id, "rewritten": str(out_dir)})
        return 0
    for p in spec.policies:
        if p not in POLICY_NAMES:
            raise SystemExit(f"unknown policy {p!r}")
    res = await run_evaluation(settings, spec, progress=lambda m: print(m, file=sys.stderr))
    meta = evaluation_meta(settings, res)
    out_dir = settings.output_dir / "evaluations" / spec.evaluation_id
    metrics = report.write(out_dir, meta, res.matches)
    _print(
        {
            "evaluation_id": spec.evaluation_id,
            "output": str(out_dir),
            "battles": len(res.matches),
            "failed": metrics["failures"]["count"],
            "invalid_choices": metrics["invalid_choices_total"],
            "server_rejections": metrics["server_rejections_total"],
            "ratings": metrics["ratings_bradley_terry"],
            "throughput": metrics["throughput"],
        }
    )
    return 0 if metrics["failures"]["count"] == 0 and metrics["invalid_choices_total"] == 0 else 1


async def cmd_dataset(settings: Settings, args: argparse.Namespace) -> int:
    if args.dataset_command == "build":
        from decision_ai.datasets.builder import build

        manifest = build(args.run_dir, args.output, split=args.split, seed=args.seed)
        _print({"output": str(args.output), **manifest["counts"],
                 "sources": len(manifest["sources"])})  # fmt: skip
        return 0
    from decision_ai.datasets.validation import validate

    rep = validate(args.input)
    _print(rep)
    return 0 if rep["ok"] else 1


async def cmd_benchmark(settings: Settings, args: argparse.Namespace) -> int:
    _setup(settings)
    levels = [int(x) for x in str(args.concurrency).split(",")]
    results = []
    for level in levels:
        cfg = _run_config(settings, args, level, f"bench-c{level}")
        print(f"== benchmark: count={args.count} concurrency={level}", file=sys.stderr)
        summary = await _execute(settings, cfg, measure=True, progress=True)
        results.append(summary)
        print(
            json.dumps(
                {
                    k: summary[k]
                    for k in (
                        "concurrency",
                        "battles_ok",
                        "battles_failed",
                        "battles_per_s",
                        "turns_per_s",
                    )
                }
            ),
            file=sys.stderr,
        )
    out = {"benchmarks": results}
    bench_dir = settings.output_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    name = "benchmark_" + "_".join(r["run_id"] for r in results[:1]) + ".json"
    (bench_dir / name).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    _print(out)
    return 0 if all(r["battles_failed"] == 0 for r in results) else 1


# ------------------------------------------------------------------- inference
async def cmd_inference(settings: Settings, args: argparse.Namespace) -> int:
    from decision_ai.champions.catalog import get_catalog
    from decision_ai.inference.config import load_inference_config

    _setup(settings)
    catalog = get_catalog(settings.export_dir)
    if args.inference_command == "replay":
        from decision_ai.inference.records import inference_dir
        from decision_ai.inference.tasks import compare_belief_logs, replay_run

        config = load_inference_config(args.config)
        run_dir = Path(args.run_dir)
        inf_id = args.inference_id or f"replay-{run_dir.name}-{config.hash[:8]}"
        out = replay_run(
            catalog,
            config,
            run_dir,
            settings.output_dir,
            inf_id,
            battle_id=args.battle_id,
            player=args.player,
        )
        if args.compare_online:
            online = inference_dir(settings.output_dir, run_dir.name) / "beliefs.jsonl"
            if not online.exists():
                out["online_comparison"] = {"error": f"no online log {online}"}
            else:
                out["online_comparison"] = compare_belief_logs(
                    online, Path(out["dir"]) / "beliefs.jsonl"
                )
            (Path(out["dir"]) / "replay_summary.json").write_text(
                json.dumps(out, indent=2, ensure_ascii=False)
            )
        _print(out)
        cmp = out.get("online_comparison", {})
        return 1 if cmp.get("mismatches") or cmp.get("error") else 0
    if args.inference_command == "evaluate":
        from decision_ai.inference.evaluate import run_evaluation_config

        out = run_evaluation_config(
            catalog,
            Path(args.config),
            settings.output_dir,
            args.limit,
            merge_partial=args.merge_partial,
        )
        _print(out)
        return 0
    if args.inference_command == "benchmark":
        from decision_ai.inference.evaluate import run_benchmark

        counts = [int(x) for x in args.hypotheses.split(",") if x.strip()]
        out = run_benchmark(
            catalog,
            load_inference_config(args.config),
            [Path(r) for r in args.run_dir],
            counts,
            settings.output_dir,
            args.battles,
            args.benchmark_id,
        )
        _print(out)
        return 0
    raise SystemExit(f"unknown inference command {args.inference_command}")


# ------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m decision_ai.cli")
    sub = p.add_subparsers(dest="command", required=True)

    hc = sub.add_parser("healthcheck", help="websocket handshake + format + commit check")
    hc.add_argument("--timeout", type=float, default=10.0)
    vt = sub.add_parser("validate-teams", help="validate fixed teams with Showdown's TeamValidator")
    vt.add_argument(
        "--teams-dir", type=Path, default=None,
        help="registry directory (default: teams/champions/reg_md)",
    )  # fmt: skip
    sub.add_parser("verify-champions", help="Phase 0C Champions-vs-SV data verification")

    def battle_args(sp: argparse.ArgumentParser, *, benchmark: bool) -> None:
        sp.add_argument("--count", type=int, default=1)
        sp.add_argument(
            "--concurrency",
            type=str if benchmark else int,
            default="1" if benchmark else 1,
            help="concurrent battles"
            + (" (comma list for a sweep, e.g. 1,2,4,8,16)" if benchmark else ""),
        )
        sp.add_argument("--seed", type=int, default=0, help="Python policy RNG seed")
        sp.add_argument("--timeout", type=float, default=300.0, help="per-battle timeout (s)")
        sp.add_argument(
            "--max-turns",
            type=int,
            default=20,
            help="game rule: tie when turn N+1 starts (0 = no limit)",
        )
        sp.add_argument("--select-a", default=None, help="team-preview slots for A (e.g. 1,2,3)")
        sp.add_argument("--select-b", default=None, help="team-preview slots for B")
        sp.add_argument("--team-a", default="team_a", help="team name (teams dir) or path")
        sp.add_argument("--team-b", default="team_b", help="team name (teams dir) or path")
        sp.add_argument("--policy-a", default="random", choices=POLICY_NAMES)
        sp.add_argument("--policy-b", default="random", choices=POLICY_NAMES)
        sp.add_argument(
            "--tactical-config", type=Path, default=None, help="TacticalPolicy TOML file"
        )
        sp.add_argument(
            "--bayesian-config",
            type=Path,
            default=None,
            help="belief policies TOML (default configs/policies/bayesian.toml)",
        )
        sp.add_argument(
            "--explain", action="store_true", help="record per-decision explanations (policy_info)"
        )
        sp.add_argument("--save-replays", action="store_true", help="also write HTML replays")
        if benchmark:
            sp.add_argument("--save-protocol", action="store_true")
            sp.add_argument("--save-decisions", action="store_true")
        else:
            sp.add_argument("--no-protocol", dest="save_protocol", action="store_false")
            sp.add_argument("--no-decisions", dest="save_decisions", action="store_false")
            sp.add_argument(
                "--inference", action="store_true",
                help="run opponent inference in parallel (observation-only; policies unchanged)",
            )  # fmt: skip
            sp.add_argument("--inference-config", type=Path, default=None)
            sp.add_argument("--run-prefix", default="battle", help="run id prefix")

    battle_args(sub.add_parser("battle", help="run battles (default random vs random)"),
                benchmark=False)  # fmt: skip
    battle_args(sub.add_parser("benchmark", help="throughput / resource benchmark"), benchmark=True)
    ev = sub.add_parser("evaluate", help="round-robin evaluation with team and side swaps")
    ev.add_argument("--policies", default=",".join(POLICY_NAMES))
    ev.add_argument("--team-pairs", default="team_a:team_b", help="comma list of teamX:teamY pairs")
    ev.add_argument("--count-per-assignment", type=int, default=250)
    ev.add_argument("--concurrency", type=int, default=4)
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--timeout", type=float, default=300.0)
    ev.add_argument(
        "--max-turns",
        type=int,
        default=20,
        help="game rule: tie when turn N+1 starts (0 = no limit)",
    )
    ev.add_argument("--no-self-play", action="store_true")
    ev.add_argument("--no-side-swap", action="store_true", help="policy X always challenges")
    ev.add_argument("--no-decisions", action="store_true", help="do not write decisions.jsonl")
    ev.add_argument("--save-protocol", action="store_true")
    ev.add_argument("--tactical-config", type=Path, default=None)
    ev.add_argument("--evaluation-id", default=None)
    ev.add_argument(
        "--report-only", action="store_true",
        help="recompute report files of --evaluation-id from its matches.jsonl (no battles)",
    )  # fmt: skip
    ds = sub.add_parser("dataset", help="build / validate decision datasets")
    dsub = ds.add_subparsers(dest="dataset_command", required=True)
    db = dsub.add_parser("build", help="build a dataset from run directories")
    db.add_argument(
        "--run-dir", type=Path, action="append", required=True,
        help="run dir or a directory of run dirs (repeatable; runs are merged)",
    )  # fmt: skip
    db.add_argument("--output", type=Path, required=True)
    db.add_argument("--split", choices=("battle", "team"), default="battle")
    db.add_argument("--seed", type=int, default=0)
    dv = dsub.add_parser("validate", help="validate a built dataset")
    dv.add_argument("--input", type=Path, required=True)
    inf = sub.add_parser("inference", help="opponent inference: replay / evaluate / benchmark")
    isub = inf.add_subparsers(dest="inference_command", required=True)
    ir = isub.add_parser("replay", help="offline inference from saved protocol + decisions")
    ir.add_argument("--run-dir", type=Path, required=True)
    ir.add_argument("--battle-id", default=None)
    ir.add_argument("--player", choices=("a", "b"), default=None)
    ir.add_argument("--config", type=Path, default=None, help="inference TOML (default config)")
    ir.add_argument("--inference-id", default=None)
    ir.add_argument(
        "--compare-online", action="store_true",
        help="compare with outputs/inference/<run_id>/beliefs.jsonl written by battle --inference",
    )  # fmt: skip
    ie = isub.add_parser("evaluate", help="accuracy evaluation (ablations, checkpoints)")
    ie.add_argument("--config", type=Path, required=True, help="evaluation TOML")
    ie.add_argument("--limit", type=int, default=None, help="max battle-sides per run (smoke)")
    ie.add_argument(
        "--merge-partial",
        action="store_true",
        help="aggregate only the tasks already saved under partial/ (no computation)",
    )
    ib = isub.add_parser("benchmark", help="speed / accuracy vs hypothesis count")
    ib.add_argument("--hypotheses", default="64,256,1024")
    ib.add_argument("--run-dir", type=Path, action="append", required=True)
    ib.add_argument("--battles", type=int, default=50, help="battle-sides per run")
    ib.add_argument("--config", type=Path, default=None)
    ib.add_argument("--benchmark-id", default=None)
    return p


COMMANDS = {
    "healthcheck": cmd_healthcheck,
    "validate-teams": cmd_validate_teams,
    "verify-champions": cmd_verify_champions,
    "battle": cmd_battle,
    "benchmark": cmd_benchmark,
    "evaluate": cmd_evaluate,
    "dataset": cmd_dataset,
    "inference": cmd_inference,
}


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    settings = Settings.from_env()
    return asyncio.run(COMMANDS[args.command](settings, args))


if __name__ == "__main__":
    raise SystemExit(main())
