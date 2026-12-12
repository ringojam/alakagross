"""Decision dataset schema (one row per player decision, JSONL).

Row layout (DATASET_VERSION 1):

    {
      # identification / conditions (never model inputs)
      "dataset_version", "observation_version", "run_id", "battle_id", "player",
      "seq", "turn", "request_kind", "format_id", "showdown_commit", "policy_id",
      "policy_config_hash", "team_hash", "protocol_index",
      # model input: what the player could see when deciding
      "input": {"observation": {...}, "legal_actions": [{type, slots, mega, label}, ...]},
      # labels (never inside "input")
      "label": {"selected_action": {...}, "selected_action_index": int,
                "outcome": "win" | "loss" | "tie", "terminal_value": 1.0 | 0.5 | 0.0}
    }

Label meaning
- selected_action / selected_action_index: the action the logged policy chose. With
  random or heuristic policies this is *behaviour data*, not an optimal action.
- terminal_value: the observed result of that single battle from this player's
  perspective (win 1.0, tie 0.5, loss 0.0). It is not a win probability.

Excluded from rows: decision debug data, policy explanations, timings, the
opponent's request/team, and every other post-decision field.
"""

from __future__ import annotations

from typing import Any

DATASET_VERSION = 1

META_FIELDS = (
    "dataset_version", "observation_version", "run_id", "battle_id", "player", "seq", "turn",
    "request_kind", "format_id", "showdown_commit", "policy_id", "policy_config_hash",
    "team_hash", "protocol_index",
)  # fmt: skip
INPUT_FIELDS = ("observation", "legal_actions")
LABEL_FIELDS = ("selected_action", "selected_action_index", "outcome", "terminal_value")
ACTION_FIELDS = ("type", "slots", "mega", "label")

OUTCOME_VALUE = {"win": 1.0, "tie": 0.5, "loss": 0.0}

# Keys that must never appear anywhere inside a row's `input`.
FORBIDDEN_INPUT_KEYS = frozenset(
    {
        "debug", "policy_info", "request", "rqid", "winner", "outcome", "terminal_value",
        "result", "selected_action", "selected_action_index", "team_text", "packed_team",
        "evs", "ivs", "nature", "stat_points", "decision_time_ms", "server_rejected",
        "rejection", "error",
    }
)  # fmt: skip

# Opponent per-Pokémon keys allowed in each observation version (public information).
OPPONENT_KEYS = {
    1: frozenset({
        "ident", "species", "details", "level", "hp_fraction", "status", "fainted", "active",
        "boosts", "revealed_moves", "revealed_item", "revealed_ability", "is_mega",
    }),
    2: frozenset({
        "ident", "species", "details", "level", "hp_fraction", "status", "fainted", "active",
        "boosts", "volatiles", "revealed_moves", "revealed_item", "revealed_ability",
        "derived_ability", "derived_types", "is_mega", "last_move",
    }),
}  # fmt: skip
OPPONENT_SECTION_KEYS = {
    1: frozenset({"preview_species", "revealed", "side_conditions", "used_mega"}),
    2: frozenset({"preview_species", "revealed", "unrevealed_slots", "fainted_count",
                  "side_conditions", "used_mega"}),
}  # fmt: skip

QUARANTINE_REASONS = (
    "no_battle_record",  # decision without a battle in battles.jsonl
    "battle_failed",  # battle has an error (timeout, policy error, server error...)
    "no_result",  # battle without a winner/tie
    "battle_has_invalid_choice",  # the server answered [Invalid choice] in this battle
    "action_not_in_legal",  # recorded action is not one of the recorded legal actions
    "server_rejected",  # choice rejected by the server ([Unavailable choice]); not executed
    "unsupported_observation_version",
    "duplicate",  # same (run_id, battle_id, player, seq) seen before
)


def action_key(action: dict[str, Any]) -> tuple:
    return (action.get("type"), tuple(action.get("slots") or ()), action.get("mega") or "")


def clean_action(action: dict[str, Any]) -> dict[str, Any]:
    return {k: action.get(k) for k in ACTION_FIELDS}


def outcome_for(winner: str | None, player: str) -> str | None:
    """Battle winner ('a', 'b', 'tie') -> outcome from `player`'s perspective."""
    if winner is None:
        return None
    if winner == "tie":
        return "tie"
    return "win" if winner == player else "loss"
