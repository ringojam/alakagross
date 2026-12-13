"""Policy registry: name -> factory. The only place that wires policies to data.

The Catalog is loaded once per process (at construction time) and handed to
the policies; policies themselves never read files or talk to the server.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from decision_ai.agents.base import Policy
from decision_ai.agents.random_agent import RandomPolicy
from decision_ai.champions.catalog import Catalog, get_catalog
from decision_ai.champions.data import installed_export_root

POLICY_NAMES = (
    "random", "attack_random", "max_power", "type_aware", "tactical",
    "belief_prior", "bayesian", "bayesian_predictive",
)  # fmt: skip
BELIEF_POLICIES = ("belief_prior", "bayesian", "bayesian_predictive")


def _catalog() -> Catalog:
    return get_catalog(installed_export_root())


def make_policy(
    name: str,
    selection: Sequence[int] | None = None,
    *,
    tactical_config: Path | None = None,
    explain: bool = False,
    bayesian_config: Path | None = None,
    inference_config: Path | None = None,
) -> Policy:
    if name == "random":
        policy: Policy = RandomPolicy(selection=selection)
    elif name == "attack_random":
        from decision_ai.agents.attack_random import AttackRandomPolicy

        policy = AttackRandomPolicy(_catalog(), selection)
    elif name == "max_power":
        from decision_ai.agents.max_power import MaxPowerPolicy

        policy = MaxPowerPolicy(_catalog(), selection)
    elif name == "type_aware":
        from decision_ai.agents.type_aware import TypeAwarePolicy

        policy = TypeAwarePolicy(_catalog(), selection)
    elif name == "tactical":
        from decision_ai.agents.tactical import TacticalConfig, TacticalPolicy

        cfg = TacticalConfig.load(tactical_config)
        policy = TacticalPolicy(_catalog(), selection, cfg)
    elif name in BELIEF_POLICIES:
        from decision_ai.agents.bayesian import (
            BayesianConfig,
            BayesianPolicy,
            BayesianPredictivePolicy,
            BeliefPriorPolicy,
        )
        from decision_ai.agents.tactical import TacticalConfig

        cls = {
            "belief_prior": BeliefPriorPolicy,
            "bayesian": BayesianPolicy,
            "bayesian_predictive": BayesianPredictivePolicy,
        }[name]
        policy = cls(
            _catalog(),
            selection,
            TacticalConfig.load(tactical_config),
            BayesianConfig.load(bayesian_config),
            inference_config,
        )
    else:
        raise ValueError(f"unknown policy {name!r} (known: {', '.join(POLICY_NAMES)})")
    policy.explain = explain
    return policy


def policy_factory(
    name: str, selection: Sequence[int] | None = None, **kw: Any
) -> Callable[[], Policy]:
    make_policy(name, selection, **kw)  # validate eagerly
    return lambda: make_policy(name, selection, **kw)


def config_hash(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
