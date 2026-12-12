from __future__ import annotations

import os
from pathlib import Path

import pytest

from decision_ai.config import REPO_ROOT

FIXTURES = Path(__file__).parent / "fixtures"
EXPORT_DIR = Path(os.environ.get("SHOWDOWN_EXPORT_DIR", "/opt/showdown-export"))
TEAMS_DIR = REPO_ROOT / "teams" / "champions" / "reg_md"


@pytest.fixture(scope="session")
def export_dir() -> Path:
    if not (EXPORT_DIR / "meta.json").exists():
        pytest.fail(f"Showdown export not found at {EXPORT_DIR} (run tests in the agent container)")
    return EXPORT_DIR


@pytest.fixture(scope="session")
def champions_data(export_dir: Path):
    from decision_ai.champions.data import install_champions_gen_data

    return install_champions_gen_data(export_dir)


@pytest.fixture(scope="session")
def teams_dir() -> Path:
    return TEAMS_DIR
