"""Runtime configuration (environment variables) and connection safety checks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_FORMAT_ID = "gen9championsbssregmd"
DEFAULT_WS_URL = "ws://showdown:8000/showdown/websocket"
DEFAULT_EXPORT_DIR = "/opt/showdown-export"
REPO_ROOT = Path(__file__).resolve().parents[2]

# Hosts that belong to the public Pokémon Showdown network. Connecting to them is
# never allowed from this project.
_PUBLIC_HOST_SUFFIXES = ("pokemonshowdown.com", "psim.us", "smogon.com")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}


class UnsafeServerError(ValueError):
    """Raised when the configured server URL is not a local training server."""


def running_in_container() -> bool:
    return Path("/.dockerenv").exists() or os.environ.get("ALAKAGROSS_IN_CONTAINER") == "1"


def check_ws_url(url: str, *, in_container: bool | None = None) -> str:
    """Validate that `url` points at a local Showdown server.

    - Only ws:// is accepted (the local server has no TLS).
    - Public Showdown hosts are rejected.
    - Loopback is rejected inside a container: from the agent container,
      `localhost` is the agent itself, not the showdown service.
    """
    parsed = urlparse(url)
    if parsed.scheme != "ws":
        raise UnsafeServerError(f"Only ws:// local servers are allowed, got {url!r}")
    host = (parsed.hostname or "").lower()
    if not host:
        raise UnsafeServerError(f"No host in {url!r}")
    if any(host == s or host.endswith("." + s) for s in _PUBLIC_HOST_SUFFIXES):
        raise UnsafeServerError(f"Refusing to connect to public Showdown host {host!r}")
    if in_container is None:
        in_container = running_in_container()
    if in_container and host in _LOOPBACK_HOSTS:
        raise UnsafeServerError(
            f"{url!r} points at the agent container itself; "
            f"use the compose service name, e.g. {DEFAULT_WS_URL}"
        )
    if not parsed.path.endswith("/showdown/websocket"):
        raise UnsafeServerError(f"Unexpected websocket path in {url!r}")
    return url


@dataclass(frozen=True)
class Settings:
    ws_url: str
    format_id: str
    output_dir: Path
    export_dir: Path
    showdown_commit: str
    teams_dir: Path

    @classmethod
    def from_env(cls) -> Settings:
        ws_url = check_ws_url(os.environ.get("SHOWDOWN_WS_URL", DEFAULT_WS_URL))
        format_id = os.environ.get("ALAKAGROSS_FORMAT_ID", DEFAULT_FORMAT_ID)
        if "champions" not in format_id:
            # No silent SV fallback: this project only targets Champions formats.
            raise ValueError(f"Format {format_id!r} is not a Champions format")
        export_dir = Path(os.environ.get("SHOWDOWN_EXPORT_DIR", DEFAULT_EXPORT_DIR))
        return cls(
            ws_url=ws_url,
            format_id=format_id,
            output_dir=Path(os.environ.get("ALAKAGROSS_OUTPUT_DIR", REPO_ROOT / "outputs")),
            export_dir=export_dir,
            showdown_commit=os.environ.get("SHOWDOWN_COMMIT", "unknown"),
            teams_dir=REPO_ROOT / "teams" / "champions" / "reg_md",
        )
