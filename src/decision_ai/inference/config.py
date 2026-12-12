"""Inference configuration (configs/inference/*.toml) and its hash."""

from __future__ import annotations

import hashlib
import json
import tomllib
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from decision_ai.config import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "inference" / "default.toml"


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


@dataclass(frozen=True)
class InferenceConfig:
    raw: dict[str, Any]  # main config (after overrides)
    priors: dict[str, Any] = field(default_factory=dict)
    likelihood: dict[str, Any] = field(default_factory=dict)
    source: str = ""

    # ---- accessors
    def get(self, section: str, key: str, default: Any = None) -> Any:
        return self.raw.get(section, {}).get(key, default)

    @property
    def hypothesis_count(self) -> int:
        return int(self.get("inference", "hypothesis_count", 256))

    @property
    def seed(self) -> int:
        return int(self.get("inference", "seed", 0))

    @property
    def other_mass(self) -> float:
        return float(self.get("inference", "other_mass", 0.0))

    @property
    def prior_mode(self) -> str:
        return str(self.get("priors", "mode", "role_based"))

    def evidence_enabled(self, name: str) -> bool:
        return bool(self.get("evidence", name, True))

    def lik(self, section: str, key: str, default: Any = None) -> Any:
        return self.likelihood.get(section, {}).get(key, default)

    def with_overrides(self, overrides: dict[str, Any]) -> InferenceConfig:
        return InferenceConfig(
            _merge(self.raw, overrides), self.priors, self.likelihood, self.source
        )

    def to_dict(self) -> dict[str, Any]:
        return {"main": self.raw, "priors": self.priors, "likelihood": self.likelihood}

    @property
    def hash(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_inference_config(
    path: str | Path | None = None, overrides: dict[str, Any] | None = None
) -> InferenceConfig:
    p = _resolve(path) if path else DEFAULT_CONFIG
    raw = tomllib.loads(p.read_text())
    if overrides:
        raw = _merge(raw, overrides)
    priors_file = raw.get("priors", {}).get("file")
    lik_file = raw.get("likelihood", {}).get("file")
    priors = tomllib.loads(_resolve(priors_file).read_text()) if priors_file else {}
    lik = tomllib.loads(_resolve(lik_file).read_text()) if lik_file else {}
    return InferenceConfig(raw, priors, lik, str(p))
