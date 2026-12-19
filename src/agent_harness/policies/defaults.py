"""Configurable policy thresholds owned inside src/ so RSI patches evolve them cleanly."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PolicyConfig:
    # Context & Compaction (MiniMax Code Prefix-Freeze + tiered compaction)
    compaction_trigger_chars: int = 160_000
    keep_recent_messages: int = 12
    ledger_max_chars: int = 2_000
    enable_llm_compaction: bool = True
    urgent_steps_threshold: int = 4

    # Observation truncation & recovery guidance
    max_output_lines: int = 140
    max_output_chars: int = 8_000
    head_lines: int = 45
    tail_lines: int = 75

    # Stall & repetition guard
    identical_action_repeat_threshold: int = 2
    consecutive_error_threshold: int = 3

    # Deterministic Stop Gate (Claude Code anti-premature-finish)
    enable_stop_gate: bool = True
    require_non_empty_diff: bool = True
    require_post_edit_verification: bool = True
    max_stop_rejections: int = 2

    # Optional isolated read-only exploration sidechain
    enable_explorer_sidechain: bool = False
    explorer_max_steps: int = 8
