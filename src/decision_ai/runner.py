"""Battle orchestration: N battles with K concurrent player pairs.

Each worker owns one pair of ChampionsPlayers (A challenges B) and plays its
battles sequentially, so K workers = K concurrent battles. Every battle has a
wall-clock timeout; on timeout or connection failure the unfinished battle is
forfeited, the pair is discarded and a fresh pair (new usernames) is created.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import secrets
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from decision_ai.agents.base import Policy
from decision_ai.agents.registry import config_hash
from decision_ai.battle.player import ChampionsPlayer
from decision_ai.recording.records import BattleRecord, RunWriter, utc_now
from decision_ai.teams import Team

log = logging.getLogger("decision_ai.runner")

PolicyFactory = Callable[[], Policy]


def new_run_id(prefix: str = "run") -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{secrets.token_hex(2)}"


@dataclass
class RunConfig:
    count: int
    concurrency: int
    seed: int
    ws_url: str
    format_id: str
    team_a: Team
    team_b: Team
    policy_a: PolicyFactory
    policy_b: PolicyFactory
    run_id: str
    showdown_commit: str
    timeout_s: float = 300.0
    login_timeout_s: float = 30.0
    save_protocol: bool = True
    save_replays: bool = False
    save_decisions: bool = True
    player_log_level: int = logging.ERROR
    inference: Any = None  # InferenceRuntime: observation-only inference for both players
    # Game rule: a battle still running when turn max_turns+1 starts is a tie
    # (end_reason "turn_limit"). None/0 = no limit.
    max_turns: int | None = 20


@dataclass
class RunResult:
    config: RunConfig
    records: list[BattleRecord] = field(default_factory=list)
    wall_time_s: float = 0.0


class PlayerPair:
    def __init__(self, cfg: RunConfig, writer: RunWriter, worker: int, generation: int) -> None:
        loop = asyncio.get_running_loop()
        tag = cfg.run_id.rsplit("-", 1)[-1]  # 4 hex chars
        common: dict[str, Any] = {
            "ws_url": cfg.ws_url,
            "format_id": cfg.format_id,
            "run_id": cfg.run_id,
            "loop": loop,
            "save_replays": str(writer.replay_dir) if cfg.save_replays else False,
            "log_level": cfg.player_log_level,
            "inference": cfg.inference,
            "max_turns": cfg.max_turns,
        }
        # Showdown usernames: max 18 chars.
        self.a = ChampionsPlayer(
            username=f"A{tag}w{worker}g{generation}",
            side="a",
            policy=cfg.policy_a(),
            packed_team=cfg.team_a.packed,
            **common,
        )
        self.b = ChampionsPlayer(
            username=f"B{tag}w{worker}g{generation}",
            side="b",
            policy=cfg.policy_b(),
            packed_team=cfg.team_b.packed,
            **common,
        )

    async def wait_logged_in(self, timeout: float) -> None:
        await asyncio.wait_for(
            asyncio.gather(self.a.ps_client.logged_in.wait(), self.b.ps_client.logged_in.wait()),
            timeout,
        )

    async def forfeit_unfinished(self) -> None:
        for p in (self.a, self.b):
            for tag, battle in list(p.battles.items()):
                if not battle.finished:
                    with contextlib.suppress(Exception):
                        await p.ps_client.send_message("/forfeit", room=tag)

    async def close(self) -> None:
        for p in (self.a, self.b):
            # poke-env logs the expected cancellation of its listener at CRITICAL.
            p.logger.setLevel(logging.CRITICAL + 1)
            p.ps_client.logger.setLevel(logging.CRITICAL + 1)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(p.ps_client.stop_listening(), 5)
            # poke-env's stop_listening does not cancel in-flight message handlers;
            # left pending they are garbage-collected with "Task was destroyed" errors.
            pending = list(getattr(p.ps_client, "_active_tasks", ()))
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)


def _winner(cfg: RunConfig, pair: PlayerPair, tag: str) -> tuple[str | None, str | None]:
    """Winner from A's view, cross-checked against B's view."""
    ba, bb = pair.a.battles.get(tag), pair.b.battles.get(tag)
    if ba is None or not ba.finished:
        return None, None
    if ba.won:
        winner = "a"
    elif ba.lost:
        winner = "b"
    else:
        winner = "tie"
    if bb is not None and bb.finished:
        b_view = "b" if bb.won else "a" if bb.lost else "tie"
        if b_view != winner:
            return winner, f"inconsistent result: A sees {winner}, B sees {b_view}"
    return winner, None


def side_stats(
    tr: Any, *, policy: Policy, team: Team, role: str, challenger: bool, mega: bool
) -> dict[str, Any]:
    """Per-side counts for evaluation (from this side's own tracker only)."""
    decisions = tr.decisions if tr else []
    action_types: dict[str, int] = {}
    for d in decisions:
        a = d.action
        key = a["type"] if a["type"] != "move" else ("move_mega" if a.get("mega") else "move")
        if a["type"] == "switch" and d.request_kind != "move":
            key = "forced_switch"
        action_types[key] = action_types.get(key, 0) + 1
    return {
        "policy": policy.name,
        "team": team.name,
        "team_hash": team.sha256,
        "role": role,
        "challenger": challenger,
        "selection": list(tr.selected_slots) if tr else [],
        "decisions": len(decisions),
        "action_types": action_types,
        "voluntary_switches": tr.voluntary_switches if tr else 0,
        "forced_switches": tr.forced_switches if tr else 0,
        "mega_evolved": mega,
        "invalid_choices": tr.invalid_choice_count if tr else 0,
        "server_rejections": tr.unavailable_choice_count if tr else 0,
        "policy_error": tr.policy_error if tr else None,
        "decision_times_ms": [round(d.decision_time_ms, 4) for d in decisions],
        "split_batches": tr.split_batches if tr else 0,
        "inference_error": tr.inference_error if tr else None,
        "belief_error": tr.belief_error if tr else None,
        "belief_ms_mean": (
            round(sum(tr.belief_ms) / len(tr.belief_ms), 3) if tr and tr.belief_ms else None
        ),
        "belief_ms_max": round(max(tr.belief_ms), 3) if tr and tr.belief_ms else None,
    }


def _mega_seen(tr: Any, role: str) -> bool:
    """Whether the protocol shows a `|-mega|` event for `role` (p1/p2)."""
    return bool(tr) and any(line.startswith(f"|-mega|{role}a:") for line in tr.protocol)


async def run_one(
    cfg: RunConfig, writer: RunWriter, pair: PlayerPair, index: int
) -> tuple[BattleRecord, bool]:
    """Play one battle. Returns (record, pair_still_usable)."""
    pair.a.policy.reseed(f"{cfg.seed}:{index}:a")
    pair.b.policy.reseed(f"{cfg.seed}:{index}:b")
    known = set(pair.a.battles)
    errors: list[str] = []
    usable = True
    t0 = time.perf_counter()
    try:
        await asyncio.wait_for(pair.a.battle_against(pair.b, n_battles=1), cfg.timeout_s)
    except TimeoutError:
        errors.append(f"timeout after {cfg.timeout_s:.0f}s")
        usable = False
        await pair.forfeit_unfinished()
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        usable = False
        await pair.forfeit_unfinished()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    new_tags = [t for t in pair.a.battles if t not in known]
    tag = new_tags[0] if new_tags else None
    if len(new_tags) > 1:
        errors.append(f"expected 1 new battle, got {new_tags}")
    tr_a = pair.a.trackers.get(tag) if tag else None
    tr_b = pair.b.trackers.get(tag) if tag else None
    battle_a = pair.a.battles.get(tag) if tag else None

    winner, inconsistency = _winner(cfg, pair, tag) if tag else (None, None)
    turn_limited = bool(tr_a and tr_a.turn_limit)
    if turn_limited and battle_a is not None and battle_a.finished:
        # A closed the server battle with /forfeit at the limit: the result is a tie.
        winner, inconsistency = "tie", None
    if inconsistency:
        errors.append(inconsistency)
    if tag is None:
        errors.append("battle did not start")
    elif battle_a is not None and not battle_a.finished and not errors:
        errors.append("battle did not finish")
    for side, tr in (("a", tr_a), ("b", tr_b)):
        if tr is None:
            continue
        if tr.policy_error:
            errors.append(f"policy error ({side}): {tr.policy_error}")
        errors.extend(f"server error ({side}): {e}" for e in tr.other_errors)
        if tr.finished_at is not None:
            elapsed_ms = (tr.finished_at - t0) * 1000

    role_a = battle_a.player_role if battle_a and battle_a.player_role else "p1"
    role_b = "p2" if role_a == "p1" else "p1"
    decisions = (tr_a.decisions if tr_a else []) + (tr_b.decisions if tr_b else [])
    times = [d.decision_time_ms for d in decisions]
    record = BattleRecord(
        run_id=cfg.run_id,
        battle_id=tag,
        format_id=cfg.format_id,
        showdown_commit=cfg.showdown_commit,
        poke_env_version=version("poke-env"),
        player_a=pair.a.policy.name,
        player_b=pair.b.policy.name,
        team_a_hash=cfg.team_a.sha256,
        team_b_hash=cfg.team_b.sha256,
        selected_team_a=list(tr_a.selected_species) if tr_a else [],
        selected_team_b=list(tr_b.selected_species) if tr_b else [],
        winner=winner,
        turn_count=(
            min(battle_a.turn, cfg.max_turns or battle_a.turn)
            if turn_limited and battle_a
            else battle_a.turn
            if battle_a
            else 0
        ),
        duration_ms=round(elapsed_ms, 3),
        action_count=len(decisions),
        invalid_action_count=(tr_a.invalid_choice_count if tr_a else 0)
        + (tr_b.invalid_choice_count if tr_b else 0),
        error="; ".join(errors) if errors else None,
        timestamp=utc_now(),
        seed=cfg.seed,
        battle_index=index,
        action_count_a=len(tr_a.decisions) if tr_a else 0,
        action_count_b=len(tr_b.decisions) if tr_b else 0,
        unavailable_choice_count=(tr_a.unavailable_choice_count if tr_a else 0)
        + (tr_b.unavailable_choice_count if tr_b else 0),
        mega_evolved_a=_mega_seen(tr_a, role_a),
        mega_evolved_b=_mega_seen(tr_a, role_b),
        forced_switch_count=(tr_a.forced_switches if tr_a else 0)
        + (tr_b.forced_switches if tr_b else 0),
        voluntary_switch_count=(tr_a.voluntary_switches if tr_a else 0)
        + (tr_b.voluntary_switches if tr_b else 0),
        selected_idents_a=list(tr_a.selected_idents) if tr_a else [],
        selected_idents_b=list(tr_b.selected_idents) if tr_b else [],
        active_participants_a=list(tr_a.switched_in) if tr_a else [],
        active_participants_b=list(tr_b.switched_in) if tr_b else [],
        decision_time_ms_mean=round(sum(times) / len(times), 4) if times else 0.0,
        username_a=pair.a.username,
        username_b=pair.b.username,
        end_reason="turn_limit" if turn_limited and winner == "tie" else None,
        sides={
            "a": side_stats(
                tr_a,
                policy=pair.a.policy,
                team=cfg.team_a,
                role=role_a,
                challenger=True,
                mega=_mega_seen(tr_a, role_a),
            ),
            "b": side_stats(
                tr_b,
                policy=pair.b.policy,
                team=cfg.team_b,
                role=role_b,
                challenger=False,
                mega=_mega_seen(tr_a, role_b),
            ),
        },
    )

    for p, tr in ((pair.a, tr_a), (pair.b, tr_b)):
        if tr is not None:
            p.finish_inference(tr)
    writer.write_battle(record)
    if cfg.save_decisions and decisions:
        writer.write_decisions(decisions)
    if cfg.save_protocol and tag:
        for side, tr in (("a", tr_a), ("b", tr_b)):
            if tr is not None:
                writer.write_protocol(tag, side, tr.protocol)

    # Free memory held by finished battles (long benchmark runs).
    if tag:
        for p in (pair.a, pair.b):
            p.trackers.pop(tag, None)
            b = p.battles.get(tag)
            if b is not None and b.finished:
                p._battles.pop(tag, None)
    return record, usable


async def run_battles(
    cfg: RunConfig,
    writer: RunWriter,
    on_record: Callable[[BattleRecord], None] | None = None,
) -> RunResult:
    result = RunResult(cfg)
    queue: asyncio.Queue[int] = asyncio.Queue()
    for i in range(cfg.count):
        queue.put_nowait(i)
    t_start = time.perf_counter()

    async def worker(w: int) -> None:
        generation = 0
        pair: PlayerPair | None = None
        try:
            while True:
                try:
                    index = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                if pair is None:
                    pair = PlayerPair(cfg, writer, w, generation)
                    generation += 1
                    try:
                        await pair.wait_logged_in(cfg.login_timeout_s)
                    except TimeoutError:
                        log.error("worker %d: login timeout", w)
                record = await run_one(cfg, writer, pair, index)
                rec, usable = record
                result.records.append(rec)
                if on_record:
                    on_record(rec)
                if not usable:
                    await pair.close()
                    pair = None
        finally:
            if pair is not None:
                await pair.close()

    await asyncio.gather(*(worker(w) for w in range(cfg.concurrency)))
    result.wall_time_s = time.perf_counter() - t_start
    result.records.sort(key=lambda r: r.battle_index)
    return result


def summarize(records: list[BattleRecord], wall_time_s: float) -> dict[str, Any]:
    ok = [r for r in records if r.error is None and r.winner is not None]
    failed = [r for r in records if r not in ok]
    wins_a = sum(r.winner == "a" for r in ok)
    wins_b = sum(r.winner == "b" for r in ok)
    ties = sum(r.winner == "tie" for r in ok)
    turns = sum(r.turn_count for r in ok)
    decisions = sum(r.action_count for r in ok)
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0  # noqa: E731
    return {
        "battles_total": len(records),
        "battles_ok": len(ok),
        "battles_failed": len(failed),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "turn_limit_ties": sum(r.end_reason == "turn_limit" for r in ok),
        "invalid_action_total": sum(r.invalid_action_count for r in records),
        "unavailable_choice_total": sum(r.unavailable_choice_count for r in records),
        "mean_turns": round(mean([r.turn_count for r in ok]), 3),
        "mean_duration_ms": round(mean([r.duration_ms for r in ok]), 3),
        "mean_decision_time_ms": round(
            (sum(r.decision_time_ms_mean * r.action_count for r in ok) / decisions)
            if decisions
            else 0.0,
            4,
        ),
        "battles_with_mega": sum(r.mega_evolved_a or r.mega_evolved_b for r in ok),
        "wall_time_s": round(wall_time_s, 3),
        "battles_per_s": round(len(ok) / wall_time_s, 4) if wall_time_s else 0.0,
        "turns_per_s": round(turns / wall_time_s, 3) if wall_time_s else 0.0,
        "errors": sorted({r.error for r in failed if r.error})[:20],
    }


def run_meta(cfg: RunConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    meta = {
        "run_id": cfg.run_id,
        "created_at": utc_now(),
        "format_id": cfg.format_id,
        "showdown_commit": cfg.showdown_commit,
        "poke_env_version": version("poke-env"),
        "ws_url": cfg.ws_url,
        "count": cfg.count,
        "concurrency": cfg.concurrency,
        "seed": cfg.seed,
        "seed_note": "Seeds only the Python policy RNGs (per battle: '<seed>:<index>:<side>'). "
        "Showdown's battle PRNG is seeded by the server and is not controlled.",
        "timeout_s": cfg.timeout_s,
        "max_turns": cfg.max_turns,
        "team_a": {"path": str(cfg.team_a.path), "sha256": cfg.team_a.sha256},
        "team_b": {"path": str(cfg.team_b.path), "sha256": cfg.team_b.sha256},
        "policy_a": cfg.policy_a().name,
        "policy_b": cfg.policy_b().name,
        "policy_config_a": cfg.policy_a().config(),
        "policy_config_b": cfg.policy_b().config(),
        "policy_config_hash_a": config_hash(cfg.policy_a().config()),
        "policy_config_hash_b": config_hash(cfg.policy_b().config()),
        "selection_a": list(getattr(cfg.policy_a(), "selection", None) or ()),
        "selection_b": list(getattr(cfg.policy_b(), "selection", None) or ()),
        "team_a_name": cfg.team_a.name,
        "team_b_name": cfg.team_b.name,
    }
    if extra:
        meta.update(extra)
    return meta


def run_dir_for(output_dir: Path, run_id: str) -> Path:
    return Path(output_dir) / "runs" / run_id
