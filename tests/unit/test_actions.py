import pytest

from decision_ai.battle.actions import (
    Action,
    ActionType,
    RequestKind,
    legal_actions,
    request_kind,
    team_action,
    team_preview_size,
)


def mon(name, *, active=False, condition="100/100", reviving=False):
    m = {"ident": f"p1: {name}", "details": f"{name}, L50", "condition": condition}
    m["active"] = active
    if reviving:
        m["reviving"] = True
    return m


def move(mid, *, pp=10, disabled=False):
    return {"move": mid, "id": mid, "pp": pp, "maxpp": 16, "target": "normal", "disabled": disabled}


PARTY = [mon("Dragonite", active=True), mon("Gengar"), mon("Toxapex")]


def move_request(**active_extra):
    active = {"moves": [move("dragondance"), move("extremespeed"), move("earthquake")]}
    active.update(active_extra)
    return {"active": [active], "side": {"id": "p1", "pokemon": PARTY}, "rqid": 3}


def test_team_preview_request():
    req = {
        "teamPreview": True,
        "maxChosenTeamSize": 3,
        "side": {"pokemon": [mon(f"M{i}") for i in range(6)]},
    }
    assert request_kind(req) is RequestKind.TEAM_PREVIEW
    assert team_preview_size(req) == 3
    a = team_action([2, 5, 1], req)
    assert a.command() == "/team 2,5,1"
    assert a.type is ActionType.TEAM
    for bad in ([1, 2, 3, 4, 5, 6], [1, 2], [1, 1, 2], [0, 1, 2], [1, 2, 7]):
        with pytest.raises(ValueError):
            team_action(bad, req)


def test_move_request_moves_and_switches():
    req = move_request()
    assert request_kind(req) is RequestKind.MOVE
    cmds = [a.command() for a in legal_actions(req)]
    assert cmds == [
        "/choose move 1",
        "/choose move 2",
        "/choose move 3",
        "/choose switch 2",
        "/choose switch 3",
    ]


def test_disabled_and_zero_pp_moves_excluded():
    req = move_request()
    req["active"][0]["moves"][0]["disabled"] = True
    req["active"][0]["moves"][1]["pp"] = 0
    cmds = [a.command() for a in legal_actions(req) if a.type is ActionType.MOVE]
    assert cmds == ["/choose move 3"]


def test_mega_variants_added_only_when_allowed():
    no_mega = [a for a in legal_actions(move_request()) if a.mega]
    assert no_mega == []
    acts = legal_actions(move_request(canMegaEvo=True))
    megas = [a.command() for a in acts if a.mega]
    assert megas == ["/choose move 1 mega", "/choose move 2 mega", "/choose move 3 mega"]
    # switches never carry a mega flag
    assert all(not a.mega for a in acts if a.type is ActionType.SWITCH)


def test_mega_x_y_keywords():
    acts = legal_actions(move_request(canMegaEvoX=True, canMegaEvoY=True))
    assert {a.mega for a in acts if a.mega} == {"megax", "megay"}


def test_trapped_has_no_switches():
    acts = legal_actions(move_request(trapped=True))
    assert all(a.type is ActionType.MOVE for a in acts)


def test_locked_single_move():
    req = move_request()
    req["active"][0]["moves"] = [{"move": "Recharge", "id": "recharge"}]
    moves = [a for a in legal_actions(req) if a.type is ActionType.MOVE]
    assert [a.command() for a in moves] == ["/choose move 1"]


def test_force_switch_only_healthy_bench():
    party = [
        mon("Dragonite", active=True, condition="0 fnt"),
        mon("Gengar", condition="0 fnt"),
        mon("Toxapex"),
    ]
    req = {"forceSwitch": [True], "side": {"pokemon": party}}
    assert request_kind(req) is RequestKind.FORCE_SWITCH
    acts = legal_actions(req)
    assert [a.command() for a in acts] == ["/choose switch 3"]
    assert all(a.type is ActionType.SWITCH for a in acts)


def test_revival_blessing_targets_fainted():
    party = [
        mon("Pawmot", active=True, reviving=True),
        mon("Gengar", condition="0 fnt"),
        mon("Toxapex"),
    ]
    req = {"forceSwitch": [True], "side": {"pokemon": party}}
    assert request_kind(req) is RequestKind.REVIVAL
    assert [a.command() for a in legal_actions(req)] == ["/choose switch 2"]


def test_wait_request():
    req = {"wait": True, "side": {"pokemon": PARTY}}
    assert request_kind(req) is RequestKind.WAIT
    assert legal_actions(req) == []


def test_action_equality_and_dict():
    a = Action(ActionType.MOVE, (2,), mega="mega", label="extremespeed")
    assert a == Action(ActionType.MOVE, (2,), mega="mega", label="extremespeed")
    d = a.to_dict()
    assert d["command"] == "/choose move 2 mega" and d["type"] == "move"
