"""poke-env Player bridge: networking + bookkeeping, delegating decisions to a Policy.

Differences from poke-env's default Player behaviour (all done by overriding,
poke-env itself is not modified):

* Legal actions are derived from the raw server request (decision_ai.battle.actions)
  and sent with index-based choice syntax.
* Team preview selects exactly `maxChosenTeamSize` Pokémon (3 in BSS) through the
  policy, and marks only those as `_selected_in_teampreview`. (poke-env's
  `random_teampreview` sends all 6 for non-VGC formats and marks all 6 selected.)
* `DEFAULT_CHOICE_CHANCE = 0`: poke-env would otherwise sometimes answer an
  `[Invalid choice]` error with `/choose default`, i.e. rely on the server to
  pick a move. Server `|error|` messages are counted as invalid actions instead.
* A policy that returns a non-legal action makes the player forfeit (and the
  battle is recorded as an error) instead of sending that action.
* `[Unavailable choice]` errors are the server rejecting a choice that looked
  legal from the information available (hidden trapping: `maybeTrapped`). The
  rejected decision is flagged `server_rejected` and the player decides again on
  the updated request; these are counted apart from `[Invalid choice]` errors.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

from poke_env.battle import AbstractBattle
from poke_env.player import Player
from poke_env.player.battle_order import BattleOrder, ForfeitBattleOrder, SingleBattleOrder
from poke_env.ps_client import AccountConfiguration, ServerConfiguration

from decision_ai.agents.base import DecisionContext, Policy, TeamPreviewContext
from decision_ai.battle.actions import (
    Action,
    ActionType,
    RequestKind,
    legal_actions,
    request_kind,
    team_action,
    team_preview_size,
)
from decision_ai.battle.observation import PublicTracker, build_observation, slotless
from decision_ai.champions.catalog import Catalog, get_catalog
from decision_ai.champions.data import champions_installed, installed_export_root
from decision_ai.config import check_ws_url
from decision_ai.recording.records import DecisionRecord

# Authentication is never used (guest login with an empty assertion). This URL is
# deliberately unroutable so that a misconfiguration cannot reach the public
# login server.
DISABLED_AUTH_URL = "http://127.0.0.1:1/disabled-auth"


def local_server_configuration(ws_url: str) -> ServerConfiguration:
    return ServerConfiguration(check_ws_url(ws_url), DISABLED_AUTH_URL)


_slotless = slotless  # Phase 0 name


class IllegalActionError(RuntimeError):
    pass


def _is_decision_trigger(msg: list[str]) -> bool:
    """Lines on which poke-env may call `_handle_battle_request` (choose a move)."""
    if len(msg) < 2:
        return False
    if msg[1] == "request":
        return len(msg) > 2 and bool(msg[2])
    return msg[1] == "error"


@dataclass
class BattleTracker:
    battle_tag: str
    protocol: list[str] = field(default_factory=list)
    last_request: dict[str, Any] | None = None
    decisions: list[DecisionRecord] = field(default_factory=list)
    invalid_choice_count: int = 0
    unavailable_choice_count: int = 0
    other_errors: list[str] = field(default_factory=list)
    selected_slots: list[int] = field(default_factory=list)
    selected_species: list[str] = field(default_factory=list)
    switched_in: list[str] = field(default_factory=list)  # own idents seen via |switch|
    selected_idents: list[str] = field(default_factory=list)
    # Public facts from the protocol (formes, megas, type changes, last moves).
    public: PublicTracker = field(default_factory=PublicTracker)
    server_rejections: list[str] = field(default_factory=list)
    picked_team_size: int = 3  # from the team-preview request (maxChosenTeamSize)
    forced_switches: int = 0
    voluntary_switches: int = 0
    mega_sent: int = 0
    policy_error: str | None = None
    finished_at: float | None = None
    # websocket batches in which a decision trigger was followed by more lines
    split_batches: int = 0
    # observation-only inference (Phase 2A); never read by the policy
    inference: Any = None
    inference_error: str | None = None
    # Phase 2B: inference run before each decision for a belief-using policy
    belief: Any = None
    belief_error: str | None = None
    belief_ms: list[float] = field(default_factory=list)
    # Turn limit (the game's time rule): the battle is adjudicated a tie
    turn_limit: bool = False


class _NoOrder(BattleOrder):
    """Sends nothing (poke-env skips an empty message)."""

    @property
    def message(self) -> str:
        return ""


class ChampionsPlayer(Player):
    DEFAULT_CHOICE_CHANCE = 0.0

    def __init__(
        self,
        *,
        username: str,
        side: str,
        policy: Policy,
        packed_team: str,
        ws_url: str,
        format_id: str,
        run_id: str = "",
        loop: asyncio.AbstractEventLoop | None = None,
        save_replays: bool | str = False,
        log_level: int | None = None,
        inference: Any = None,
        max_turns: int | None = None,
    ) -> None:
        if "champions" not in format_id:
            raise ValueError(f"{format_id!r} is not a Champions format")
        if not champions_installed():
            raise RuntimeError("Champions GenData is not installed (install_champions_gen_data)")
        self.side = side
        self.policy = policy
        self.run_id = run_id
        self.trackers: dict[str, BattleTracker] = {}
        self.inference = inference  # InferenceRuntime | None (observation-only)
        # Turn limit: when turn max_turns+1 starts, the battle is a tie (decided by the
        # runner, not by Showdown, which has no such rule). Side "a" closes the server
        # battle with /forfeit; side "b" sends nothing, so no choice reaches an ended battle.
        self.max_turns = max_turns or None
        self.catalog: Catalog = get_catalog(installed_export_root())
        # Phase 2B: a belief-using policy gets its own runtime (its inference config);
        # an observation-only runtime with the same config is reused instead, so the
        # engine is stepped once per decision and its records are still written.
        self.belief_runtime: Any = None
        if policy.uses_belief:
            from decision_ai.inference.runtime import InferenceRuntime

            pcfg = policy.inference_config()
            if inference is not None and inference.config.hash == pcfg.hash:
                self.belief_runtime = inference
            else:
                self.belief_runtime = InferenceRuntime(self.catalog, pcfg, run_id=run_id)
        kwargs: dict[str, Any] = {}
        if loop is not None:
            kwargs["loop"] = loop
        super().__init__(
            account_configuration=AccountConfiguration(username, None),
            battle_format=format_id,
            team=packed_team,
            server_configuration=local_server_configuration(ws_url),
            max_concurrent_battles=1,
            infer_abilities=False,
            save_replays=save_replays,
            log_level=log_level,
            start_timer_on_battle_start=False,
            **kwargs,
        )

    # ------------------------------------------------------------------ messages
    def tracker(self, battle_tag: str) -> BattleTracker:
        if battle_tag not in self.trackers:
            self.trackers[battle_tag] = BattleTracker(battle_tag)
        return self.trackers[battle_tag]

    async def _handle_battle_message(self, split_messages: list[list[str]]) -> None:
        """Track each line, then hand the batch to poke-env split at decision triggers.

        poke-env decides *inside* its line loop (on `|request|` and `|error|`). Feeding
        it one sub-batch per trigger guarantees that the tracker (protocol log,
        PublicTracker, inference input) holds exactly the lines up to the trigger when
        the policy is asked, never a later line of the same websocket message.
        """
        room = split_messages[0][0]
        if not room.startswith(">battle"):
            await super()._handle_battle_message(split_messages)
            return
        tr = self.tracker(room[1:])
        header = split_messages[0]
        chunk: list[list[str]] = [header]
        body = split_messages[1:]
        for pos, msg in enumerate(body):
            chunk.append(msg)
            if not msg or (len(msg) == 1 and not msg[0]):
                continue
            self._track_line(tr, msg)
            if _is_decision_trigger(msg):
                if any(m and m != [""] for m in body[pos + 1 :]):
                    tr.split_batches += 1
                await super()._handle_battle_message(chunk)
                chunk = [header]
        if len(chunk) > 1:
            await super()._handle_battle_message(chunk)

    def _track_line(self, tr: BattleTracker, msg: list[str]) -> None:
        line = "|".join(msg)
        tr.protocol.append(line)
        if len(msg) < 2:
            return
        kind = msg[1]
        if kind == "request" and len(msg) > 2 and msg[2]:
            tr.last_request = json.loads("|".join(msg[2:]))
        elif kind == "error":
            text = "|".join(msg[2:])
            if text.startswith("[Invalid choice]"):
                tr.invalid_choice_count += 1
            elif text.startswith("[Unavailable choice]"):
                tr.unavailable_choice_count += 1
                tr.server_rejections.append(text)
                if tr.decisions:
                    tr.decisions[-1].server_rejected = True
                    tr.decisions[-1].rejection = text
            else:
                tr.other_errors.append(text)
        tr.public.on_message(msg)
        if (
            kind in ("switch", "drag")
            and len(msg) > 3
            and msg[2].startswith(f"{self._role_of(tr)}a:")
        ):
            # ident name (stable across mega evolution / forme changes)
            name = msg[2].split(": ", 1)[1]
            if name not in tr.switched_in:
                tr.switched_in.append(name)
        elif kind in ("win", "tie"):
            tr.finished_at = time.perf_counter()

    def _role_of(self, tr: BattleTracker) -> str:
        battle = self.battles.get(tr.battle_tag)
        if battle is not None and battle.player_role:
            return battle.player_role
        if tr.last_request:
            return tr.last_request.get("side", {}).get("id", "?")
        return "?"

    # ----------------------------------------------------------------- decisions
    def _record(
        self,
        battle: AbstractBattle,
        tr: BattleTracker,
        kind: RequestKind,
        observation: dict[str, Any],
        legal: list[Action],
        action: Action,
        elapsed_ms: float,
        policy_info: dict[str, Any] | None = None,
    ) -> None:
        req = tr.last_request or {}
        tr.decisions.append(
            DecisionRecord(
                run_id=self.run_id,
                battle_id=battle.battle_tag,
                player=self.side,
                username=self.username,
                seq=len(tr.decisions),
                turn=battle.turn,
                request_kind=kind.value,
                rqid=req.get("rqid"),
                observation=observation,
                legal_actions=[a.to_dict() for a in legal],
                action=action.to_dict(),
                decision_time_ms=elapsed_ms,
                protocol_index=len(tr.protocol),
                policy_info=policy_info,
            )
        )

    def teampreview(self, battle: AbstractBattle) -> str:
        t0 = time.perf_counter()
        tr = self.tracker(battle.battle_tag)
        req = tr.last_request
        if not req or request_kind(req) is not RequestKind.TEAM_PREVIEW:
            raise RuntimeError(f"{battle.battle_tag}: team preview without a team-preview request")
        party = req["side"]["pokemon"]
        pick = team_preview_size(req)
        tr.picked_team_size = pick
        observation = build_observation(battle, req, tr.public, self.catalog, tr.picked_team_size)
        ctx = TeamPreviewContext(battle.battle_tag, len(party), pick, observation)
        self._belief(tr, observation)  # initialise the belief (no policy input at preview)
        slots = self.policy.select_team(ctx)
        action = team_action(slots, req)  # raises on an invalid selection
        elapsed = (time.perf_counter() - t0) * 1000

        selected_idents = {party[s - 1]["ident"] for s in action.slots}
        for ident, mon in battle.team.items():
            mon._selected_in_teampreview = ident in selected_idents
        tr.selected_slots = list(action.slots)
        tr.selected_species = [party[s - 1]["details"].split(",")[0] for s in action.slots]
        tr.selected_idents = [party[s - 1]["ident"].split(": ", 1)[1] for s in action.slots]
        self._record(battle, tr, RequestKind.TEAM_PREVIEW, observation, [], action, elapsed)
        self._infer(tr, observation)
        return action.command()

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        t0 = time.perf_counter()
        tr = self.tracker(battle.battle_tag)
        req = tr.last_request
        if req is None:
            raise RuntimeError(f"{battle.battle_tag}: no request to answer")
        if self.max_turns is not None and battle.turn > self.max_turns:
            tr.turn_limit = True
            return ForfeitBattleOrder() if self.side == "a" else _NoOrder()
        kind = request_kind(req)
        legal = legal_actions(req)
        observation = build_observation(battle, req, tr.public, self.catalog, tr.picked_team_size)
        belief, belief_ms = self._belief(tr, observation)
        ctx = DecisionContext(
            battle.battle_tag, battle.turn, kind, observation, tuple(legal), belief, belief_ms
        )
        self.policy.last_info = None
        try:
            action = self.policy.choose(ctx)
            if action not in legal:
                raise IllegalActionError(f"policy returned non-legal action {action}")
        except Exception as exc:  # policy bug: never send it, forfeit and record
            tr.policy_error = f"{type(exc).__name__}: {exc}"
            self.logger.error("%s: %s", battle.battle_tag, tr.policy_error)
            return ForfeitBattleOrder()
        elapsed = (time.perf_counter() - t0) * 1000
        if action.type is ActionType.SWITCH:
            if kind is RequestKind.MOVE:
                tr.voluntary_switches += 1
            else:
                tr.forced_switches += 1
        if action.mega:
            tr.mega_sent += 1
        self._record(battle, tr, kind, observation, legal, action, elapsed, self.policy.last_info)
        self._infer(tr, observation)
        return SingleBattleOrder(action.command())

    def _belief(self, tr: BattleTracker, observation: dict[str, Any]) -> tuple[Any, float | None]:
        """Phase 2B: update the belief with this decision's protocol prefix *before* the
        policy decides and return a read-only snapshot of it (with the time taken).
        A failure disables the belief for the battle; the policy then gets None and
        must fall back (it never stops the battle)."""
        rt = self.belief_runtime
        if rt is None or tr.belief_error is not None:
            return None, None
        t0 = time.perf_counter()
        try:
            from decision_ai.inference.snapshot import BeliefSnapshot

            if tr.belief is None:
                tr.belief = rt.start(tr.battle_tag, self.side, observation)
            rt.step(tr.belief, observation, tr.protocol, len(tr.protocol), len(tr.decisions))
            snap = BeliefSnapshot.from_belief(
                tr.battle_tag, tr.belief.engine.get_belief(), rt.config.hash
            )
        except Exception as exc:  # pragma: no cover - defensive
            tr.belief_error = f"{type(exc).__name__}: {exc}"
            self.logger.error("%s: belief error %s", tr.battle_tag, tr.belief_error)
            return None, None
        ms = (time.perf_counter() - t0) * 1000
        tr.belief_ms.append(ms)
        return snap, ms

    def _infer(self, tr: BattleTracker, observation: dict[str, Any]) -> None:
        """Observation-only inference after the decision was made (not timed with it).

        Inputs: this player's protocol up to the decision and its observation. An
        inference failure is recorded and disables inference for that battle; it
        never affects the battle.
        """
        rt = self.inference
        if rt is None or tr.inference_error is not None or rt is self.belief_runtime:
            return  # (a shared runtime was already stepped before the decision)
        try:
            if tr.inference is None:
                tr.inference = rt.start(tr.battle_tag, self.side, observation)
            rt.step(tr.inference, observation, tr.protocol, len(tr.protocol), len(tr.decisions) - 1)
        except Exception as exc:  # pragma: no cover - defensive
            tr.inference_error = f"{type(exc).__name__}: {exc}"
            self.logger.error("%s: inference error %s", tr.battle_tag, tr.inference_error)

    def finish_inference(self, tr: BattleTracker) -> None:
        brt = self.belief_runtime
        if brt is not None and tr.belief is not None and tr.belief_error is None:
            try:
                brt.finish(tr.belief, tr.protocol)
            except Exception as exc:  # pragma: no cover - defensive
                tr.belief_error = f"{type(exc).__name__}: {exc}"
        rt = self.inference
        if rt is None or tr.inference is None or tr.inference_error is not None:
            return
        try:
            rt.finish(tr.inference, tr.protocol)
        except Exception as exc:  # pragma: no cover - defensive
            tr.inference_error = f"{type(exc).__name__}: {exc}"
