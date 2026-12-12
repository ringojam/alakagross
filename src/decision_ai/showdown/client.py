"""Minimal raw Showdown websocket client.

Used for infrastructure checks that poke-env does not expose directly:
handshake/health, the server's format list, and server-side team validation
(`/utm` + `/vtm`). Login is guest-only (`/trn name,0,`); no request is ever
made to an authentication server.
"""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass

import websockets

from decision_ai.config import check_ws_url


def to_id(text: str) -> str:
    """Showdown's toID: lowercase alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse_formats(formats_line: str) -> dict[str, str]:
    """Parse a `|formats|...` message into {format_id: format_name}.

    Layout: `|formats|,<col>|<section>|<name>,<flags>|<name>,<flags>|,<col>|<section>|...`.
    Section headers follow a `,<col>` token.
    """
    parts = formats_line.split("|")
    try:
        start = parts.index("formats") + 1
    except ValueError:
        return {}
    result: dict[str, str] = {}
    expect_section = False
    for token in parts[start:]:
        if token.startswith(","):
            expect_section = True
            continue
        if expect_section:
            expect_section = False
            continue
        name = token.rsplit(",", 1)[0] if "," in token else token
        if name:
            result[to_id(name)] = name
    return result


@dataclass
class HandshakeResult:
    connected: bool
    challstr_ms: float
    formats: dict[str, str]


class ShowdownClient:
    def __init__(self, url: str, *, timeout: float = 10.0) -> None:
        self.url = check_ws_url(url)
        self.timeout = timeout
        self._ws: websockets.ClientConnection | None = None
        self.formats: dict[str, str] = {}
        self._challstr_seen = asyncio.Event()
        self._t0 = 0.0
        self.challstr_ms = float("nan")

    async def __aenter__(self) -> ShowdownClient:
        self._t0 = time.perf_counter()
        self._ws = await asyncio.wait_for(websockets.connect(self.url, max_size=None), self.timeout)
        await self._read_until(lambda line: line.startswith("|challstr|"))
        self.challstr_ms = (time.perf_counter() - self._t0) * 1000
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._ws is not None:
            await self._ws.close()

    async def _recv_lines(self) -> list[str]:
        assert self._ws is not None
        raw = await asyncio.wait_for(self._ws.recv(), self.timeout)
        text = raw if isinstance(raw, str) else raw.decode()
        lines = text.split("\n")
        for line in lines:
            if line.startswith("|formats|"):
                self.formats = parse_formats(line)
        return lines

    async def _read_until(self, predicate) -> str:
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            for line in await self._recv_lines():
                if predicate(line):
                    return line
        raise TimeoutError("Showdown did not send the expected message")

    async def send(self, message: str, room: str = "") -> None:
        assert self._ws is not None
        await self._ws.send(f"{room}|{message}")

    async def login_guest(self, username: str) -> None:
        await self.send(f"/trn {username},0,")
        await self._read_until(
            lambda line: (
                line.startswith("|updateuser|") and to_id(line.split("|")[2]) == to_id(username)
            )
        )

    async def wait_formats(self) -> dict[str, str]:
        if not self.formats:
            await self._read_until(lambda line: line.startswith("|formats|"))
        return self.formats

    async def validate_team(self, packed_team: str, format_id: str) -> tuple[bool, str]:
        """Validate with the server's TeamValidator. Returns (valid, message)."""
        await self.send(f"/utm {packed_team}")
        await self.send(f"/vtm {format_id}")
        line = await self._read_until(lambda line: line.startswith("|popup|"))
        message = line.split("|", 2)[2].replace("||", "\n")
        return ("Your team is valid" in message), message


async def handshake(url: str, *, timeout: float = 10.0) -> HandshakeResult:
    async with ShowdownClient(url, timeout=timeout) as client:
        formats = await client.wait_formats()
        return HandshakeResult(True, client.challstr_ms, formats)
