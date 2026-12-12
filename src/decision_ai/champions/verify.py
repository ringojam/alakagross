"""Phase 0C: verify that Showdown and poke-env use Champions (not S/V) data.

Every check compares concrete values from (1) the Showdown `champions` mod,
(2) the Showdown `gen9` (S/V) mod, (3) poke-env's bundled S/V files and
(4) poke-env's *active* GenData after `install_champions_gen_data`, and,
for server checks, the live server.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from poke_env.battle import Move
from poke_env.data import GenData

from decision_ai.champions.data import ShowdownExport, champions_installed, poke_env_sv_static
from decision_ai.showdown.client import ShowdownClient


@dataclass
class Check:
    name: str
    passed: bool
    detail: dict[str, Any]


def champions_pp(base_pp: int) -> int:
    """Champions max PP (Showdown data/mods/champions/scripts.ts calculatePP)."""
    return (base_pp // 5 + 1) * 4


def data_checks(export: ShowdownExport) -> list[Check]:
    meta = export.meta
    fmt = meta["format"]
    ch_moves = export.table("champions", "moves")
    sv_moves = export.table("gen9", "moves")
    ch_dex = export.table("champions", "pokedex")
    ch_fd = export.table("champions", "formatsdata")
    sv_fd = export.table("gen9", "formatsdata")
    ch_items = export.table("champions", "items")
    sv_items = export.table("gen9", "items")
    ch_abil = export.table("champions", "abilities")
    ch_learn = export.table("champions", "learnsets")
    sv_learn = export.table("gen9", "learnsets")
    pe_sv_moves = poke_env_sv_static("moves")
    pe_sv_dex = poke_env_sv_static("pokedex")
    active = GenData.from_gen(9)
    checks: list[Check] = []

    checks.append(
        Check(
            "format_definition",
            fmt["id"] == "gen9championsbssregmd" and fmt["exists"] and fmt["mod"] == "champions",
            {k: fmt[k] for k in ("id", "name", "mod", "gameType", "exists", "bestOfDefault")},
        )
    )
    checks.append(
        Check(
            "format_rules_bss",
            fmt["gameType"] == "singles"
            and fmt["pickedTeamSize"] == 3
            and fmt["minTeamSize"] == 6
            and fmt["adjustLevel"] == 50,
            {k: fmt[k] for k in ("pickedTeamSize", "minTeamSize", "maxTeamSize", "adjustLevel")},
        )
    )
    checks.append(
        Check(
            "stat_points_limit",
            fmt["evLimit"] == 66,
            {
                "evLimit(total stat points)": fmt["evLimit"],
                "per_stat_max": 32,
                "note": "per-stat max checked by validator test",
            },
        )
    )

    # Champions-only legal species / mega evolutions.
    legal = export.legal_species()
    sv_nonstd = [s for s in legal if sv_fd.get(s, {}).get("isNonstandard")]
    megas = [s for s in legal if ch_dex[s].get("forme", "").startswith("Mega")]
    checks.append(
        Check(
            "species_champions_specific",
            "dragonitemega" in legal and "dragonitemega" in sv_nonstd and len(legal) < len(ch_dex),
            {
                "legal_species": len(legal),
                "pokedex_entries": len(ch_dex),
                "legal_in_champions_but_nonstandard_in_sv": len(sv_nonstd),
                "examples": sv_nonstd[:10],
                "sv_isNonstandard[dragonitemega]": sv_fd.get("dragonitemega", {}).get(
                    "isNonstandard"
                ),
                "champions_isNonstandard[dragonitemega]": ch_fd.get("dragonitemega", {}).get(
                    "isNonstandard"
                ),
            },
        )
    )
    checks.append(
        Check(
            "mega_evolution_data",
            ch_dex["dragonitemega"].get("requiredItem") == "Dragoninite"
            and ch_items["dragoninite"].get("megaStone") is not None
            and len(megas) > 0,
            {
                "legal_mega_formes": len(megas),
                "dragonitemega.requiredItem": ch_dex["dragonitemega"].get("requiredItem"),
                "dragoninite.megaStone": ch_items["dragoninite"].get("megaStone"),
                "metagrossite.megaStone": ch_items["metagrossite"].get("megaStone"),
            },
        )
    )

    # Moves: Champions changes (PP cap 20, accuracy/base power changes).
    diff = {
        m: {
            f: (sv_moves[m].get(f), ch_moves[m].get(f))
            for f in ("pp", "basePower", "accuracy", "type")
            if sv_moves[m].get(f) != ch_moves[m].get(f)
        }
        for m in ch_moves
        if m in sv_moves
    }
    diff = {k: v for k, v in diff.items() if v}
    checks.append(
        Check(
            "moves_champions_vs_sv",
            ch_moves["tackle"]["pp"] == 20
            and sv_moves["tackle"]["pp"] == 35
            and ch_moves["rockslide"]["accuracy"] == 95
            and sv_moves["rockslide"]["accuracy"] == 90,
            {
                "moves_with_differences": len(diff),
                "tackle.pp (sv, champions)": (sv_moves["tackle"]["pp"], ch_moves["tackle"]["pp"]),
                "rockslide.accuracy (sv, champions)": (
                    sv_moves["rockslide"]["accuracy"],
                    ch_moves["rockslide"]["accuracy"],
                ),
                "examples": dict(list(diff.items())[:8]),
            },
        )
    )

    ch_legal_items = sorted(k for k, v in ch_items.items() if not v.get("isNonstandard"))
    sv_legal_items = sorted(k for k, v in sv_items.items() if not v.get("isNonstandard"))
    checks.append(
        Check(
            "items_champions_vs_sv",
            "dragoninite" in ch_legal_items
            and "dragoninite" not in sv_legal_items
            and "choiceband" in ch_legal_items
            and "lifeorb" in ch_legal_items,
            {
                "legal_items_champions": len(ch_legal_items),
                "legal_items_sv": len(sv_legal_items),
                "only_in_champions": [i for i in ch_legal_items if i not in sv_legal_items][:10],
            },
        )
    )
    checks.append(
        Check(
            "abilities_loaded",
            all(a in ch_abil for a in ("multiscale", "regenerator", "prankster", "pixilate")),
            {"abilities": len(ch_abil)},
        )
    )
    checks.append(
        Check(
            "learnsets_champions_vs_sv",
            "scald" not in ch_learn["toxapex"]["learnset"]
            and "scald" in sv_learn["toxapex"]["learnset"],
            {
                "toxapex_can_learn_scald (sv, champions)": (
                    "scald" in sv_learn["toxapex"]["learnset"],
                    "scald" in ch_learn["toxapex"]["learnset"],
                )
            },
        )
    )

    # poke-env: bundled data is S/V; active data must be Champions.
    pe_active_tackle = Move("tackle", gen=9).entry["pp"]
    pe_active_rs = Move("rockslide", gen=9).entry["accuracy"]
    checks.append(
        Check(
            "poke_env_uses_champions_moves",
            champions_installed()
            and pe_sv_moves["tackle"]["pp"] == 35
            and pe_active_tackle == 20
            and pe_active_rs == 95,
            {
                "champions_gen_data_installed": champions_installed(),
                "poke_env_bundled_sv.tackle.pp": pe_sv_moves["tackle"]["pp"],
                "poke_env_active.tackle.pp": pe_active_tackle,
                "poke_env_active.rockslide.accuracy": pe_active_rs,
            },
        )
    )
    # Heatran-Mega's ability differs between poke-env's bundled pokedex and Champions.
    heat_ch = ch_dex["heatranmega"]["abilities"]
    heat_pe_sv = pe_sv_dex.get("heatranmega", {}).get("abilities")
    heat_active = active.pokedex["heatranmega"]["abilities"]
    checks.append(
        Check(
            "poke_env_uses_champions_pokedex",
            heat_active == heat_ch and heat_pe_sv != heat_ch,
            {
                "heatranmega.abilities champions": heat_ch,
                "heatranmega.abilities poke_env_bundled": heat_pe_sv,
                "heatranmega.abilities poke_env_active": heat_active,
            },
        )
    )
    # Known remaining gap: poke-env's max_pp uses the S/V PP-Up formula.
    dd_entry = active.moves["dragondance"]["pp"]
    checks.append(
        Check(
            "known_gap_poke_env_max_pp_formula",
            True,
            {
                "dragondance.base_pp": dd_entry,
                "showdown_champions_max_pp": champions_pp(dd_entry),
                "poke_env_Move.max_pp": Move("dragondance", gen=9).max_pp,
                "impact": "Observation uses request pp/maxpp from the server instead.",
            },
        )
    )
    return checks


async def server_checks(ws_url: str, format_id: str, team_packed: str) -> list[Check]:
    checks: list[Check] = []
    async with ShowdownClient(ws_url) as client:
        formats = await client.wait_formats()
        checks.append(
            Check(
                "server_format_listed",
                format_id in formats,
                {
                    "format_id": format_id,
                    "name": formats.get(format_id),
                    "formats_total": len(formats),
                },
            )
        )
        await client.login_guest(f"verify{abs(hash(ws_url)) % 10000}")
        ok, msg = await client.validate_team(team_packed, format_id)
        checks.append(Check("server_validates_champions_team", ok, {"message": msg}))
        sv_ok, sv_msg = await client.validate_team(team_packed, "gen9ou")
        checks.append(
            Check(
                "server_rejects_team_under_sv",
                not sv_ok and "does not exist in Gen 9" in sv_msg,
                {"message": sv_msg},
            )
        )
    return checks


def report(checks: list[Check]) -> dict[str, Any]:
    return {
        "passed": all(c.passed for c in checks),
        "checks": [asdict(c) for c in checks],
    }
