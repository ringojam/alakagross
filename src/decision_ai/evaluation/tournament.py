"""Round-robin evaluation over policies and team pairs (orchestration only).

For every unordered policy pair (self-pairs included when `self_play`) and every
team pair, each `matchup.Assignment` is played as one runner run of
`count_per_assignment` battles. Results go to
outputs/evaluations/<evaluation_id>/ (see decision_ai.evaluation.report).
"""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from decision_ai.agents.registry import config_hash, make_policy, policy_factory
from decision_ai.config import Settings
from decision_ai.evaluation.matchup import Assignment, assignments, match_record
from decision_ai.recording.records import RunWriter, utc_now
from decision_ai.runner import RunConfig, new_run_id, run_battles, run_dir_for, run_meta, summarize
from decision_ai.teams import load_registry, resolve_selection, resolve_team

log = logging.getLogger(__name__)


@dataclass
class EvaluationSpec:
    policies: list[str]
    team_pairs: list[tuple[str, str]]
    count_per_assignment: int
    concurrency: int = 4
    seed: int = 0
    self_play: bool = True
    swap_sides: bool = True
    tactical_config: Path | None = None
    save_decisions: bool = True
    save_protocol: bool = False
    timeout_s: float = 300.0
    max_turns: int | None = 20
    evaluation_id: str = field(default_factory=lambda: new_run_id("eval"))

    def pairs(self) -> list[tuple[str, str]]:
        it = (
            itertools.combinations_with_replacement(self.policies, 2)
            if self.self_play
            else itertools.combinations(self.policies, 2)
        )
        return list(it)


@dataclass
class EvaluationResult:
    spec: EvaluationSpec
    matches: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    wall_time_s: float = 0.0
    started_at: str = ""
    finished_at: str = ""


async def run_evaluation(
    settings: Settings,
    spec: EvaluationSpec,
    progress: Callable[[str], None] | None = None,
) -> EvaluationResult:
    res = EvaluationResult(spec, started_at=utc_now())
    t0 = time.perf_counter()
    for px, py in spec.pairs():
        for t1, t2 in spec.team_pairs:
            for asg in assignments(t1, t2, swap_sides=spec.swap_sides):
                summary = await _run_assignment(settings, spec, res, (px, py), asg)
                if progress:
                    progress(
                        f"{px} vs {py} [{asg.label}] ok={summary['battles_ok']} "
                        f"a={summary['wins_a']} b={summary['wins_b']} t={summary['ties']} "
                        f"{summary['battles_per_s']}/s"
                    )
    res.wall_time_s = time.perf_counter() - t0
    res.finished_at = utc_now()
    return res


async def _run_assignment(
    settings: Settings,
    spec: EvaluationSpec,
    res: EvaluationResult,
    pair: tuple[str, str],
    asg: Assignment,
) -> dict[str, Any]:
    px, py = pair
    team_x = resolve_team(settings.teams_dir, asg.team_x)
    team_y = resolve_team(settings.teams_dir, asg.team_y)
    sel_x = resolve_selection(settings.teams_dir, team_x, None)
    sel_y = resolve_selection(settings.teams_dir, team_y, None)
    kw = {"tactical_config": spec.tactical_config}
    fx = policy_factory(px, sel_x, **kw)
    fy = policy_factory(py, sel_y, **kw)
    a_is_x = asg.x_side == "a"
    run_id = new_run_id("evalrun")
    cfg = RunConfig(
        count=spec.count_per_assignment,
        concurrency=spec.concurrency,
        seed=spec.seed,
        ws_url=settings.ws_url,
        format_id=settings.format_id,
        team_a=team_x if a_is_x else team_y,
        team_b=team_y if a_is_x else team_x,
        policy_a=fx if a_is_x else fy,
        policy_b=fy if a_is_x else fx,
        run_id=run_id,
        showdown_commit=settings.showdown_commit,
        timeout_s=spec.timeout_s,
        max_turns=spec.max_turns,
        save_protocol=spec.save_protocol,
        save_decisions=spec.save_decisions,
    )
    writer = RunWriter(run_dir_for(settings.output_dir, run_id))
    extra = {
        "evaluation_id": spec.evaluation_id,
        "pair": list(pair),
        "assignment": asg.to_dict(),
    }
    writer.write_meta(run_meta(cfg, extra))
    try:
        run = await run_battles(cfg, writer)
        summary = summarize(run.records, run.wall_time_s)
        writer.write_summary(summary | {"run_id": run_id, "concurrency": cfg.concurrency})
    finally:
        writer.close()
    for rec in run.records:
        res.matches.append(
            match_record(rec, evaluation_id=spec.evaluation_id, pair=pair, assignment=asg)
        )
    res.runs.append(
        {
            "run_id": run_id,
            "pair": list(pair),
            "assignment": asg.to_dict(),
            "battles_ok": summary["battles_ok"],
            "battles_failed": summary["battles_failed"],
            "wall_time_s": summary["wall_time_s"],
            "battles_per_s": summary["battles_per_s"],
        }
    )
    return summary


def evaluation_meta(settings: Settings, res: EvaluationResult) -> dict[str, Any]:
    from importlib.metadata import version

    spec = res.spec
    registry = load_registry(settings.teams_dir)
    teams = sorted({t for pair in spec.team_pairs for t in pair})
    policies = {}
    for name in spec.policies:
        cfg = make_policy(name, None, tactical_config=spec.tactical_config).config()
        policies[name] = {"config": cfg, "config_hash": config_hash(cfg)}
    return {
        "evaluation_id": spec.evaluation_id,
        "started_at": res.started_at,
        "finished_at": res.finished_at,
        "format_id": settings.format_id,
        "showdown_commit": settings.showdown_commit,
        "poke_env_version": version("poke-env"),
        "policies": policies,
        "team_pairs": [list(p) for p in spec.team_pairs],
        "teams": {t: registry[t].to_dict() if t in registry else {"name": t} for t in teams},
        "pairs": [list(p) for p in spec.pairs()],
        "count_per_assignment": spec.count_per_assignment,
        "assignments_per_team_pair": [
            a.to_dict() for a in assignments("T1", "T2", swap_sides=spec.swap_sides)
        ],
        "concurrency": spec.concurrency,
        "seed": spec.seed,
        "max_turns": spec.max_turns,
        "self_play": spec.self_play,
        "swap_sides": spec.swap_sides,
        "save_decisions": spec.save_decisions,
        "wall_time_s": round(res.wall_time_s, 3),
        "battles_total": len(res.matches),
        "runs": res.runs,
        "weighting": "every battle has weight 1; each assignment has the same battle count",
    }


def team_pairs_from_spec(spec: Sequence[str]) -> list[tuple[str, str]]:
    """['team_a:team_b', 'team_c:team_d'] -> [('team_a', 'team_b'), ...]."""
    out = []
    for item in spec:
        t1, _, t2 = item.partition(":")
        if not t2:
            raise ValueError(f"team pair must look like team_a:team_b, got {item!r}")
        out.append((t1, t2))
    return out
