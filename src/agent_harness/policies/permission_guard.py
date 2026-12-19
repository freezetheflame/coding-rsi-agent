"""Interactive permission approval policy (`plan` / `ask` / `auto` modes).

Hooks into `tool/pre_exec` (priority=15, immediately after SafetyGuard at priority=10)
so destructive commands remain blocked even in `auto` mode.
"""

from __future__ import annotations

import inspect
from typing import Awaitable, Callable, Literal

from agent_harness.core.pipeline import HookContext, HookDirective, HookEvent, HookRegistry
from agent_harness.types import ToolCall

PermissionMode = Literal["plan", "ask", "auto"]
ApprovalDecision = Literal["allow", "deny", "always"]
ConfirmCallback = Callable[[ToolCall], ApprovalDecision | Awaitable[ApprovalDecision]]

READ_ONLY_TOOLS = frozenset(
    {"search", "glob", "outline", "find_symbol", "read", "read_log", "plan", "delegate_explore"}
)
MUTATING_TOOLS = frozenset({"edit", "run"})


class PermissionPolicy:
    """Enforces interactive permission modes without modifying microkernel logic."""

    def __init__(
        self,
        *,
        mode: PermissionMode = "ask",
        confirm_fn: ConfirmCallback | None = None,
    ) -> None:
        self.mode: PermissionMode = mode
        self._confirm_fn = confirm_fn
        self._session_allowed: set[str] = set()

    def set_mode(self, mode: PermissionMode) -> None:
        self.mode = mode
        if mode != "ask":
            self._session_allowed.clear()

    def register(self, registry: HookRegistry) -> None:
        registry.register(
            HookEvent.TOOL_PRE_EXEC,
            self.on_pre_exec,
            name="permission.pre_exec",
            priority=15,
        )

    async def on_pre_exec(self, ctx: HookContext) -> HookDirective | None:
        tc = ctx.tool_call
        if tc is None or tc.name in READ_ONLY_TOOLS:
            return None

        if self.mode == "auto":
            return None

        if self.mode == "plan":
            return HookDirective(
                block=True,
                reason=(
                    f"Blocked by PermissionPolicy (mode=plan): `{tc.name}` is disabled in read-only plan mode. "
                    "Explore with read-only tools, refine your design via `plan`, and wait for the user "
                    "to switch to `ask` or `auto` mode."
                ),
            )

        # mode == "ask"
        if tc.name not in MUTATING_TOOLS:
            return None
        if tc.name in self._session_allowed:
            return None
        if self._confirm_fn is None:
            return None

        res = self._confirm_fn(tc)
        decision: ApprovalDecision = await res if inspect.isawaitable(res) else res
        if decision == "always":
            self._session_allowed.add(tc.name)
            return None
        if decision == "allow":
            return None
        return HookDirective(
            block=True,
            reason=f"User denied execution of `{tc.name}`.",
        )
