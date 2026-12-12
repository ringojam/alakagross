"""Fixed team loading (Showdown export format)."""

from __future__ import annotations

import hashlib
import tomllib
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


def resolve_team(teams_dir: Path, name_or_path: str | Path) -> Team:
    """A team by name (`teams_dir/<name>.txt`) or by explicit file path."""
    candidate = Path(teams_dir) / f"{name_or_path}.txt"
    if candidate.is_file():
        return load_team(candidate)
    path = Path(name_or_path)
    if path.is_file():
        return load_team(path)
    raise FileNotFoundError(f"team {name_or_path!r} not found (looked in {teams_dir})")


REGISTRY_FILE = "teams.toml"


@dataclass(frozen=True)
class TeamEntry:
    """A registered team: file + metadata (style, purpose, fixed selection, hash)."""

    team: Team
    style: str
    purpose: str
    selection: tuple[int, ...]

    @property
    def name(self) -> str:
        return self.team.name

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "file": self.team.path.name,
            "style": self.style,
            "purpose": self.purpose,
            "selection": list(self.selection),
            "sha256": self.team.sha256,
            "species": list(self.team.species),
        }


def load_registry(teams_dir: Path) -> dict[str, TeamEntry]:
    """All teams listed in `teams_dir/teams.toml`, with their hashes checked."""
    with open(Path(teams_dir) / REGISTRY_FILE, "rb") as f:
        raw = tomllib.load(f)
    out: dict[str, TeamEntry] = {}
    for name, meta in raw.items():
        team = load_team(Path(teams_dir) / meta["file"])
        if team.name != name:
            raise ValueError(f"{REGISTRY_FILE}: [{name}] points at {meta['file']}")
        if meta.get("sha256") != team.sha256:
            raise ValueError(
                f"{REGISTRY_FILE}: sha256 of {meta['file']} is {team.sha256}, "
                f"registry says {meta.get('sha256')}"
            )
        selection = tuple(int(x) for x in meta["selection"])
        if (
            len(selection) != 3
            or len(set(selection)) != 3
            or not all(1 <= s <= TEAM_SIZE for s in selection)
        ):
            raise ValueError(f"{REGISTRY_FILE}: bad selection for {name}: {selection}")
        out[name] = TeamEntry(team, meta["style"], meta["purpose"], selection)
    return out


def resolve_selection(teams_dir: Path, team: Team, spec: str | None) -> tuple[int, ...]:
    """Explicit `1,2,3` selection, else the registry's fixed selection, else (1, 2, 3)."""
    if spec:
        return tuple(int(x) for x in spec.split(","))
    registry = Path(teams_dir) / REGISTRY_FILE
    if registry.is_file() and team.path.parent.resolve() == Path(teams_dir).resolve():
        entry = load_registry(teams_dir).get(team.name)
        if entry is not None:
            return entry.selection
    return (1, 2, 3)
