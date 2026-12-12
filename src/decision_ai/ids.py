"""Showdown-compatible ID normalization (`toID` in sim/dex-data.ts)."""

from __future__ import annotations

import re

_NON_ID = re.compile(r"[^a-z0-9]+")


def to_id(text: object) -> str:
    """Lowercase and drop every non [a-z0-9] character, like Showdown's toID.

    'Rotom-Wash' -> 'rotomwash', 'U-turn' -> 'uturn', "King's Rock" -> 'kingsrock',
    'Flabébé' -> 'flabb' (accented letters are dropped, as in Showdown).
    """
    if text is None:
        return ""
    return _NON_ID.sub("", str(text).lower())
