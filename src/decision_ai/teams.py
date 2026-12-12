"""Fixed team loading (Showdown export format)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from poke_env.teambuilder import ConstantTeambuilder

TEAM_SIZE = 6


@dataclass(frozen=True)
class Team:
    name: str
    path: Path
    text: str
    packed: str
    species: tuple[str, ...]
    sha256: str

    @property
    def short_hash(self) -> str:
        return self.sha256[:12]


def _normalize(text: str) -> str:
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return "\n".join(lines) + "\n"


def load_team(path: Path) -> Team:
    path = Path(path)
    text = _normalize(path.read_text(encoding="utf-8"))
    builder = ConstantTeambuilder(text)
    species = tuple(mon.species or mon.nickname for mon in builder.team)
    if len(species) != TEAM_SIZE:
        raise ValueError(f"{path}: expected {TEAM_SIZE} Pokémon, found {len(species)}")
    return Team(
        name=path.stem,
        path=path,
        text=text,
        packed=builder.yield_team(),
        species=species,
        sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def load_default_teams(teams_dir: Path) -> tuple[Team, Team]:
    return load_team(teams_dir / "team_a.txt"), load_team(teams_dir / "team_b.txt")
