from __future__ import annotations

from pathlib import Path

import pytest

from decision_ai.agents.base import DecisionContext, FixedSelectionMixin, Policy
from decision_ai.agents.random_agent import RandomPolicy
from decision_ai.battle.actions import Action, ActionType, RequestKind
from decision_ai.config import Settings
from decision_ai.recording.records import RunWriter, read_jsonl
from decision_ai.runner import RunConfig, new_run_id, run_battles
from decision_ai.teams import load_default_teams

pytestmark = pytest.mark.integration


# ------------------------------------------------------------ test policies
class MovesOnlyPolicy(FixedSelectionMixin, Policy):
    """Random non-mega move when one is legal; switches only when forced."""

    name = "moves_only"

    def choose(self, ctx: DecisionContext) -> Action:
        moves = [a for a in ctx.legal_actions if a.type is ActionType.MOVE and not a.mega]
        return self.rng.choice(moves or list(ctx.legal_actions))


class MegaFirstPolicy(FixedSelectionMixin, Policy):
    """Mega evolve as soon as the request allows it (explicitly, not by chance)."""

    name = "mega_first"

    def choose(self, ctx: DecisionContext) -> Action:
        megas = [a for a in ctx.legal_actions if a.mega]
        if megas:
            return megas[0]
        moves = [a for a in ctx.legal_actions if a.type is ActionType.MOVE]
        return (moves or list(ctx.legal_actions))[0]


class SwitchFirstTurnPolicy(FixedSelectionMixin, Policy):
    """Voluntary switch on the first normal turn, then moves only."""

    name = "switch_first"

    def __init__(self) -> None:
        super().__init__()
        self.switched: set[str] = set()

    def choose(self, ctx: DecisionContext) -> Action:
        if ctx.kind is RequestKind.MOVE and ctx.battle_id not in self.switched:
            switches = [a for a in ctx.legal_actions if a.type is ActionType.SWITCH]
            if switches:
                self.switched.add(ctx.battle_id)
                return switches[0]
        moves = [a for a in ctx.legal_actions if a.type is ActionType.MOVE and not a.mega]
        return (moves or list(ctx.legal_actions))[0]


# ----------------------------------------------------------------- fixtures
@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings.from_env()


@pytest.fixture(scope="session", autouse=True)
def _champions(champions_data):
    return champions_data


@pytest.fixture
def make_cfg(settings, tmp_path):
    team_a, team_b = load_default_teams(settings.teams_dir)

    def _make(policy_a=RandomPolicy, policy_b=RandomPolicy, *, count=1, concurrency=1,
              timeout_s=120.0, seed=0, save_replays=False) -> RunConfig:  # fmt: skip
        return RunConfig(
            count=count, concurrency=concurrency, seed=seed, ws_url=settings.ws_url,
            format_id=settings.format_id, team_a=team_a, team_b=team_b, policy_a=policy_a,
            policy_b=policy_b, run_id=new_run_id("test"), showdown_commit=settings.showdown_commit,
            timeout_s=timeout_s, save_protocol=True, save_replays=save_replays,
        )  # fmt: skip

    return _make


@pytest.fixture
def run(tmp_path):
    async def _run(cfg: RunConfig):
        writer = RunWriter(tmp_path / cfg.run_id)
        try:
            result = await run_battles(cfg, writer)
        finally:
            writer.close()
        return result, writer.run_dir

    return _run


def protocol(run_dir: Path, battle_id: str, side: str = "a") -> list[str]:
    return (run_dir / "protocol" / f"{battle_id}.{side}.log").read_text().splitlines()


def decisions(run_dir: Path) -> list[dict]:
    return read_jsonl(run_dir / "decisions.jsonl")
