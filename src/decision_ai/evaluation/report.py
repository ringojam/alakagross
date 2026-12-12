"""Write an evaluation's outputs.

outputs/evaluations/<evaluation_id>/
  evaluation_meta.json   settings, policies (+config hashes), teams, run_id mapping
  matches.jsonl          one line per battle (perspective of policy X of the pair)
  matchup_matrix.csv     score of the row policy against the column policy (pooled)
  matchup_details.csv    per pair x team assignment x side: W/L/D, score, 95% CI
  ratings.csv            Bradley-Terry ratings (Elo scale, anchor random = 0)
  metrics.json           per policy / team / selection / pair metrics, failures, speed
  report.md              human-readable summary of the above
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from decision_ai.evaluation.matchup import player_entries
from decision_ai.evaluation.metrics import player_metrics, wld
from decision_ai.evaluation.rating import bradley_terry


def compute(matches: list[dict[str, Any]], policies: list[str], runs: list[dict[str, Any]]):
    entries = [e for m in matches for e in player_entries(m)]

    def split(pred):
        ok = [e for e in entries if pred(e) and e["ok"]]
        bad = [e for e in entries if pred(e) and not e["ok"]]
        return ok, bad

    def non_self(e):
        return e.get("opponent_policy") != e.get("policy")

    by_policy = {p: player_metrics(*split(lambda e, p=p: e["policy"] == p and non_self(e)))
                 for p in policies}  # fmt: skip
    # Self-play: both sides are the same policy, so the policy's own score is 0.5 by
    # construction; what is informative is the split by team and by challenger side.
    self_play: dict[str, Any] = {}
    for p in policies:
        mine = [e for e in entries if e["policy"] == p and not non_self(e)]
        if not mine:
            continue
        by_team = {
            t: wld(e["result"] for e in mine if e["team"] == t and e["ok"])
            for t in sorted({e["team"] for e in mine})
        }
        by_side = {
            ("challenger" if c else "challenged"): wld(
                e["result"] for e in mine if bool(e.get("challenger")) == c and e["ok"]
            )
            for c in (True, False)
        }
        self_play[p] = {"battles": len(mine) // 2, "by_team": by_team, "by_side": by_side,
                        "failed": sum(1 for e in mine if not e["ok"]) // 2}  # fmt: skip
    keys_team = sorted({(e["policy"], e["team"]) for e in entries if non_self(e)})
    by_team = {
        f"{p}|{t}": player_metrics(
            *split(lambda e, p=p, t=t: e["policy"] == p and e["team"] == t and non_self(e))
        )
        for p, t in keys_team
    }
    keys_sel = sorted(
        {(e["policy"], e["team"], tuple(e["selection"])) for e in entries if non_self(e)}
    )
    by_sel = {
        f"{p}|{t}|{','.join(map(str, s))}": player_metrics(
            *split(
                lambda e, p=p, t=t, s=s: (
                    e["policy"] == p
                    and e["team"] == t
                    and tuple(e["selection"]) == s
                    and non_self(e)
                )
            )
        )
        for p, t, s in keys_sel
    }

    # pooled score matrix (row vs column)
    cell: dict[tuple[str, str], list[float]] = defaultdict(list)
    for m in matches:
        if m["result_x"] is None:
            continue
        cell[(m["policy_x"], m["policy_y"])].append(m["result_x"])
        if m["policy_x"] != m["policy_y"]:
            cell[(m["policy_y"], m["policy_x"])].append(1 - m["result_x"])
    matrix = {
        (i, j): wld(cell[(i, j)]) if cell.get((i, j)) else None for i in policies for j in policies
    }

    details: dict[tuple[str, str, str], dict[str, Any]] = {}
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for m in matches:
        groups[(m["policy_x"], m["policy_y"], m["assignment"])].append(m)
    for key, ms in sorted(groups.items()):
        ok = [m["result_x"] for m in ms if m["result_x"] is not None]
        details[key] = wld(ok) | {
            "battles_total": len(ms),
            "failed": len(ms) - len(ok),
            "run_ids": sorted({m["run_id"] for m in ms}),
            "mean_turns": round(sum(m["turns"] for m in ms if m["ok"]) / len(ok), 3)
            if ok
            else None,
        }

    ratings = bradley_terry(
        (m["policy_x"], m["policy_y"], m["result_x"])
        for m in matches
        if m["result_x"] is not None and m["policy_x"] != m["policy_y"]
    )
    failures = [m for m in matches if not m["ok"]]
    total_ok = sum(r["battles_ok"] for r in runs)
    total_wall = sum(r["wall_time_s"] for r in runs)
    metrics = {
        "weighting": "every battle has weight 1 (each assignment has the same battle count); "
        "draws count 0.5; 95% CI = Wilson interval on the score",
        "by_policy_vs_others": by_policy,
        "by_policy_self_play": self_play,
        "by_policy_team": by_team,
        "by_policy_team_selection": by_sel,
        "by_pair": {
            f"{i}__vs__{j}": matrix[(i, j)] for i in policies for j in policies if matrix[(i, j)]
        },
        "failures": {
            "count": len(failures),
            "causes": _count(m.get("error") or "no result" for m in failures),
        },
        "invalid_choices_total": sum(e["invalid_choices"] for e in entries),
        "server_rejections_total": sum(e["server_rejections"] for e in entries),
        "throughput": {
            "battles_ok": total_ok,
            "battle_wall_time_s": round(total_wall, 3),
            "battles_per_s": round(total_ok / total_wall, 3) if total_wall else None,
        },
        "ratings_bradley_terry": {k: round(v, 1) for k, v in ratings.items()},
    }
    return metrics, matrix, details, ratings


def _count(items) -> dict[str, int]:
    out: dict[str, int] = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def write(out_dir: Path, meta: dict[str, Any], matches: list[dict[str, Any]]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    policies = list(meta["policies"])
    metrics, matrix, details, ratings = compute(matches, policies, meta["runs"])

    (out_dir / "evaluation_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    with open(out_dir / "matches.jsonl", "w", encoding="utf-8") as f:
        for m in matches:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    with open(out_dir / "matchup_matrix.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", *policies])
        for i in policies:
            w.writerow([i, *("" if matrix[(i, j)] is None else matrix[(i, j)]["score"]
                             for j in policies)])  # fmt: skip
    with open(out_dir / "matchup_details.csv", "w", newline="", encoding="utf-8") as f:
        cols = ["policy_x", "policy_y", "assignment", "games", "wins", "losses", "draws",
                "win_rate", "score", "ci95_low", "ci95_high", "battles_total", "failed",
                "mean_turns", "run_ids"]  # fmt: skip
        w = csv.writer(f)
        w.writerow(cols)
        for (x, y, asg), d in details.items():
            w.writerow([x, y, asg, *(d[c] for c in cols[3:-1]), " ".join(d["run_ids"])])
    with open(out_dir / "ratings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["policy", "bt_rating", "games_vs_others", "score_vs_others", "ci95_low",
                    "ci95_high"])  # fmt: skip
        for p in sorted(policies, key=lambda p: -ratings.get(p, float("-inf"))):
            m = metrics["by_policy_vs_others"][p]
            r = ratings.get(p)
            w.writerow([p, "" if r is None else round(r, 1), m["games"], m["score"],
                        m["ci95_low"], m["ci95_high"]])  # fmt: skip
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    (out_dir / "report.md").write_text(render_markdown(meta, metrics, matrix, details, policies))
    return metrics


def render_markdown(meta, metrics, matrix, details, policies) -> str:
    L = [f"# Evaluation {meta['evaluation_id']}", ""]
    L += [
        f"- format: `{meta['format_id']}`, Showdown `{meta['showdown_commit'][:12]}`",
        f"- team pairs: {', '.join(':'.join(p) for p in meta['team_pairs'])}",
        f"- battles per assignment: {meta['count_per_assignment']}, "
        f"concurrency {meta['concurrency']}, seed {meta['seed']}",
        f"- battles: {meta['battles_total']} (failed: {metrics['failures']['count']}), "
        f"wall time {meta['wall_time_s']} s",
        f"- invalid choices: {metrics['invalid_choices_total']}, "
        f"server rejections (maybeTrapped etc.): {metrics['server_rejections_total']}",
        f"- {metrics['weighting']}",
        "",
        "## Score matrix (row vs column; self-play cells: score of policy X)",
        "",
        "| | " + " | ".join(policies) + " |",
        "|---|" + "---|" * len(policies),
    ]
    for i in policies:
        row = []
        for j in policies:
            c = matrix[(i, j)]
            row.append("" if c is None else f"{c['score']:.3f} [{c['ci95_low']:.3f}, "
                       f"{c['ci95_high']:.3f}] n={c['games']}")  # fmt: skip
        L.append(f"| **{i}** | " + " | ".join(row) + " |")
    L += ["", "## Policies vs others", "",
          "| policy | BT rating | games | W | L | D | score | 95% CI | mean turns | "
          "decision ms mean / p50 / p95 / p99 | vol. switches / battle | mega rate |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for p in sorted(policies, key=lambda p: -metrics["ratings_bradley_terry"].get(p, -1e9)):
        m = metrics["by_policy_vs_others"][p]
        dt = m["decision_time_ms"]
        L.append(
            f"| {p} | {metrics['ratings_bradley_terry'].get(p, '')} | {m['games']} | "
            f"{m['wins']} | {m['losses']} | {m['draws']} | {m['score']} | "
            f"[{m['ci95_low']}, {m['ci95_high']}] | {m['mean_turns']} | "
            f"{dt['mean']} / {dt['p50']} / {dt['p95']} / {dt['p99']} | "
            f"{m['voluntary_switches_per_battle']} | {m['mega_rate']} |"
        )
    L += ["", "## Self-play (score by team / by challenger side)", "",
          "| policy | battles | " + " | ".join(["team / side", "score", "95% CI"]) + " |",
          "|---|---|---|---|---|"]  # fmt: skip
    for p, sp in metrics["by_policy_self_play"].items():
        for name, m in list(sp["by_team"].items()) + list(sp["by_side"].items()):
            L.append(f"| {p} | {sp['battles']} | {name} | {m['score']} | "
                     f"[{m['ci95_low']}, {m['ci95_high']}] |")  # fmt: skip
    L += ["", "## Per policy and team (vs others)", "",
          "| policy | team | games | score | 95% CI |", "|---|---|---|---|---|"]  # fmt: skip
    for key, m in metrics["by_policy_team"].items():
        p, t = key.split("|")
        L.append(f"| {p} | {t} | {m['games']} | {m['score']} | "
                 f"[{m['ci95_low']}, {m['ci95_high']}] |")  # fmt: skip
    L += ["", "## Assignments", "",
          "| X | Y | assignment | games | W-L-D (X) | score X | 95% CI | failed |",
          "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for (x, y, asg), d in details.items():
        L.append(f"| {x} | {y} | `{asg}` | {d['games']} | {d['wins']}-{d['losses']}-"
                 f"{d['draws']} | {d['score']} | [{d['ci95_low']}, {d['ci95_high']}] | "
                 f"{d['failed']} |")  # fmt: skip
    if metrics["failures"]["count"]:
        L += ["", "## Failures", ""]
        L += [f"- {n} x {cause}" for cause, n in metrics["failures"]["causes"].items()]
    L += [
        "",
        "Ratings are Bradley-Terry estimates on an Elo-like scale within this evaluation only "
        "(anchor `random` = 0); they are not comparable to human ladder ratings.",
        "",
    ]
    return "\n".join(L)
