from poke_env.battle import Move
from poke_env.data import GenData

from decision_ai.champions.data import ChampionsGenData, ShowdownExport, install_champions_gen_data
from decision_ai.teams import load_default_teams, load_team


def test_both_teams_have_six(teams_dir):
    a, b = load_default_teams(teams_dir)
    assert len(a.species) == 6 and len(b.species) == 6
    assert a.sha256 != b.sha256
    assert a.packed.count("]") == 5  # 6 packed sets


def test_team_hash_is_stable(teams_dir):
    assert load_team(teams_dir / "team_a.txt").sha256 == load_team(teams_dir / "team_a.txt").sha256


def test_stat_points_survive_packing(teams_dir):
    a, _ = load_default_teams(teams_dir)
    first = a.packed.split("]")[0].split("|")
    # name|species|item|ability|moves|nature|evs|...
    assert first[2] == "dragoninite"
    assert first[6] == "2,32,,,,32"  # Champions stat points in the EV field (total 66)


def test_teams_contain_megas_and_roles(teams_dir, export_dir):
    items = ShowdownExport(export_dir).table("champions", "items")
    for team in load_default_teams(teams_dir):
        held = [s.split("|")[2] for s in team.packed.split("]")]
        stones = [i for i in held if items.get(i, {}).get("megaStone")]
        assert stones, f"{team.name} has no mega stone"


def test_champions_gen_data_installed(champions_data):
    gd = GenData.from_gen(9)
    assert isinstance(gd, ChampionsGenData)
    assert GenData.from_format("gen9championsbssregmd") is gd
    assert gd.moves["tackle"]["pp"] == 20
    assert gd.moves["rockslide"]["accuracy"] == 95
    assert gd.pokedex["heatranmega"]["abilities"] == {"0": "Water Compaction"}
    assert Move("rockslide", gen=9).accuracy == 0.95


def test_install_is_idempotent(champions_data, export_dir):
    assert install_champions_gen_data(export_dir) is champions_data


def test_legal_species_contains_team_species(export_dir, teams_dir):
    legal = set(ShowdownExport(export_dir).legal_species())
    for team in load_default_teams(teams_dir):
        for sp in team.species:
            assert sp.lower().replace("-", "") in legal
