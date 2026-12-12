import pytest

from decision_ai.battle.player import DISABLED_AUTH_URL, local_server_configuration
from decision_ai.config import DEFAULT_WS_URL, Settings, UnsafeServerError, check_ws_url


def test_default_url_is_compose_service():
    assert check_ws_url(DEFAULT_WS_URL, in_container=True) == DEFAULT_WS_URL


@pytest.mark.parametrize(
    "url",
    [
        "wss://sim3.psim.us/showdown/websocket",
        "ws://sim3.psim.us/showdown/websocket",
        "ws://play.pokemonshowdown.com/showdown/websocket",
        "ws://smogon.com/showdown/websocket",
    ],
)
def test_public_servers_rejected(url):
    with pytest.raises(UnsafeServerError):
        check_ws_url(url, in_container=False)


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_loopback_rejected_inside_container(host):
    url = f"ws://{host}:8000/showdown/websocket"
    with pytest.raises(UnsafeServerError, match="agent container itself"):
        check_ws_url(url, in_container=True)
    assert check_ws_url(url, in_container=False) == url


def test_bad_path_rejected():
    with pytest.raises(UnsafeServerError):
        check_ws_url("ws://showdown:8000/", in_container=True)


def test_poke_env_server_config_never_uses_public_auth():
    cfg = local_server_configuration(DEFAULT_WS_URL)
    assert cfg.websocket_url == DEFAULT_WS_URL
    assert cfg.authentication_url == DISABLED_AUTH_URL
    assert "pokemonshowdown" not in cfg.authentication_url


def test_settings_reject_non_champions_format(monkeypatch):
    monkeypatch.setenv("ALAKAGROSS_FORMAT_ID", "gen9ou")
    with pytest.raises(ValueError, match="not a Champions format"):
        Settings.from_env()


def test_settings_reject_public_server(monkeypatch):
    monkeypatch.setenv("SHOWDOWN_WS_URL", "wss://sim3.psim.us/showdown/websocket")
    with pytest.raises(UnsafeServerError):
        Settings.from_env()
