"""PreToolUse deterministic safety guardrail policy."""

from __future__ import annotations

import re

from agent_harness.core.pipeline import HookContext, HookDirective, HookEvent, HookRegistry
from agent_harness.policies.defaults import PolicyConfig

DANGEROUS_COMMAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("destructive root deletion", re.compile(r"\brm\s+-[^\n]*r[^\n]*f[^\n]*/(\s|$)")),
    ("git push forbidden in sandbox", re.compile(r"\bgit\s+push\b")),
    ("hard git reset forbidden", re.compile(r"\bgit\s+reset\s+--hard\b")),
    ("git clean all forbidden", re.compile(r"\bgit\s+clean\s+-[^\n]*f[^\n]*d")),
    ("fork bomb pattern", re.compile(r":\(\)\s*\{")),
    ("shutdown/reboot forbidden", re.compile(r"\b(shutdown|reboot|mkfs)\b")),
    # Anti-leakage / offline-sandbox enforcement (prevents fetching future PRs/commits)
    ("git network/remote access forbidden", re.compile(r"\bgit\s+(fetch|pull|clone|ls-remote|remote\s+add)\b")),
    ("external HTTP client forbidden in sandbox", re.compile(r"\b(curl|wget|gh\s+pr|gh\s+issue|gh\s+api)\b")),
    ("external URL / GitHub lookup forbidden", re.compile(r"https?://|github\.com|api\.github\.com")),
)


class SafetyGuardPolicy:
    """Blocks destructive commands before execution via tool/pre_exec."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    def register(self, registry: HookRegistry) -> None:
        registry.register(
            HookEvent.TOOL_PRE_EXEC,
            self.on_pre_exec,
            name="safety_guard.pre_exec",
            priority=10,
        )

    def on_pre_exec(self, ctx: HookContext) -> HookDirective | None:
        tc = ctx.tool_call
        if tc is None or tc.name != "run":
            return None
        cmd = str(tc.arguments.get("command") or "")
        for desc, pat in DANGEROUS_COMMAND_PATTERNS:
            if pat.search(cmd):
                return HookDirective(
                    block=True,
                    reason=f"Blocked by SafetyGuard ({desc}): {cmd[:160]}",
                )
        return None
