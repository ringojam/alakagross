"""Champions compatibility layer for poke-env.

poke-env 0.17.0 ships only per-generation static data (gen1..gen9, i.e. S/V for
gen 9) and maps every `gen9*` format to it via `GenData.from_format` (it reads
the 4th character of the format id). For `gen9championsbssregmd` it would
therefore track battles with S/V move/species data (e.g. Tackle 35 PP instead of
Champions' 20, Rock Slide 90% instead of 95% accuracy).

This module replaces poke-env's gen-9 `GenData` *in this process* with data
exported from the pinned Showdown commit's `champions` mod (see
docker/showdown/export_data.js). poke-env itself is not modified: we subclass
`GenData` and only change where its static files are read from, so poke-env's
own post-processing of pokedex/typechart is reused unchanged.

Natures are read from poke-env's own file (its format differs from Showdown's
and the 25 natures are identical in Champions).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any

import poke_env.data.gen_data as _gen_data_module
from poke_env.data import GenData

CHAMPIONS_GEN = 9
_POKE_ENV_STATIC = os.path.join(
    os.path.dirname(os.path.realpath(_gen_data_module.__file__)), "static"
)


class ChampionsGenData(GenData):
    """GenData whose moves/pokedex/typechart/learnsets come from the Champions mod."""

    __slots__ = ("export_root",)

    def __init__(self, export_root: Path) -> None:
        self.export_root = Path(export_root)
        if not (self.export_root / "champions" / "poke_env").is_dir():
            raise FileNotFoundError(f"No Champions export under {self.export_root}")
        super().__init__(CHAMPIONS_GEN)

    @property
    def _static_files_root(self) -> str:  # type: ignore[override]
        return str(self.export_root / "champions" / "poke_env")

    def load_natures(self) -> dict[str, dict[str, int | float]]:
        with open(os.path.join(_POKE_ENV_STATIC, "natures.json")) as f:
            return json.load(f)


def install_champions_gen_data(export_root: Path) -> ChampionsGenData:
    """Make `GenData.from_gen(9)` / `from_format('gen9champions...')` return Champions data.

    Process-wide. Must be called before any poke-env Battle/Pokemon is created.
    Idempotent for the same export root.
    """
    current = GenData._gen_data_per_gen.get(CHAMPIONS_GEN)
    if isinstance(current, ChampionsGenData) and current.export_root == Path(export_root):
        return current
    GenData._gen_data_per_gen.pop(CHAMPIONS_GEN, None)
    data = ChampionsGenData(export_root)
    GenData._gen_data_per_gen[CHAMPIONS_GEN] = data
    return data


def champions_installed() -> bool:
    return isinstance(GenData._gen_data_per_gen.get(CHAMPIONS_GEN), ChampionsGenData)


def installed_export_root() -> Path:
    """Export root of the installed Champions GenData (raises if not installed)."""
    current = GenData._gen_data_per_gen.get(CHAMPIONS_GEN)
    if not isinstance(current, ChampionsGenData):
        raise RuntimeError("Champions GenData is not installed (install_champions_gen_data)")
    return current.export_root


def poke_env_sv_static(table: str) -> dict[str, Any]:
    """poke-env's bundled S/V (gen 9) table, read directly from its static files."""
    paths = {
        "moves": os.path.join(_POKE_ENV_STATIC, "moves", "gen9moves.json"),
        "pokedex": os.path.join(_POKE_ENV_STATIC, "pokedex", "gen9pokedex.json"),
    }
    with open(paths[table]) as f:
        return json.load(f)


@dataclass
class ShowdownExport:
    """Raw tables exported from Showdown for the `champions` and `gen9` mods."""

    root: Path

    @cached_property
    def meta(self) -> dict[str, Any]:
        return json.loads((self.root / "meta.json").read_text())

    def table(self, mod: str, name: str) -> dict[str, Any]:
        return json.loads((self.root / mod / f"{name}.json").read_text())

    def legal_species(self) -> list[str]:
        """Species ids not flagged isNonstandard in the Champions mod."""
        dex = self.table("champions", "pokedex")
        fdata = self.table("champions", "formatsdata")
        return sorted(
            sid
            for sid, entry in dex.items()
            if not entry.get("isNonstandard") and not fdata.get(sid, {}).get("isNonstandard")
        )
