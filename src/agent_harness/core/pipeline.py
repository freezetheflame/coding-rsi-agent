"""Dynamic Hook Registry and Event Pipeline (DeepSeek Harness + Pi style).

All behavioral policies (context construction, compaction, observation truncation,
stall detection, safety guardrails, stop gate) register onto lifecycle events
rather than being hardcoded inside the microkernel loop. This makes RSI
patches cleanly localized and easy to test.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable

from agent_harness.types import (
    ConstraintLedger,
    LLMMessage,
    LLMResponse,
    TaskSpec,
    TokenUsage,
    ToolCall,
    ToolResult,
)


class HookEvent(str, Enum):
    TASK_START = "task/start"
    STEP_PRE_ASSEMBLE = "step/pre_assemble"
    CONTEXT_BUILD = "context/build"
    LLM_PRE_REQUEST = "llm/pre_request"
    LLM_POST_RESPONSE = "llm/post_response"
    TOOL_PRE_EXEC = "tool/pre_exec"
    TOOL_POST_EXEC = "tool/post_exec"
    STOP_CHECK = "stop/check"
    STEP_END = "step/end"
    TASK_END = "task/end"


@dataclass
class HookDirective:
    """Optional control signal returned by a hook handler."""

    block: bool = False
    reason: str = ""
    notices: list[str] = field(default_factory=list)
    override_result: ToolResult | None = None
    override_messages: list[LLMMessage] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class HookContext:
    """Mutable carrier passed through hooks for a single lifecycle event."""

    event: HookEvent
    run_id: str
    task: TaskSpec
    version: str
    step: int
    limit: int
    ledger: ConstraintLedger
    history: list[LLMMessage]
    tools_schema: list[dict[str, Any]]
    state: dict[str, Any]  # Persistent per-run policy state bag
    fs: Any = None
    # Event-specific fields
    messages: list[LLMMessage] | None = None
    llm_response: LLMResponse | None = None
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    usage: TokenUsage | None = None
    notices: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


HookFn = Callable[[HookContext], HookDirective | None | Awaitable[HookDirective | None]]


@dataclass
class _RegisteredHook:
    name: str
    event: HookEvent
    priority: int
    handler: HookFn


class HookRegistry:
    """Dynamic priority-ordered hook registry."""

    def __init__(self) -> None:
        self._hooks: dict[HookEvent, list[_RegisteredHook]] = {e: [] for e in HookEvent}

    def register(
        self,
        event: HookEvent,
        handler: HookFn,
        *,
        name: str = "",
        priority: int = 100,
    ) -> None:
        hook_name = name or getattr(handler, "__qualname__", repr(handler))
        bucket = self._hooks[event]
        # Replace if same name registered again (idempotent override for RSI policies)
        bucket[:] = [h for h in bucket if h.name != hook_name]
        bucket.append(_RegisteredHook(name=hook_name, event=event, priority=priority, handler=handler))
        bucket.sort(key=lambda h: (h.priority, h.name))

    def unregister(self, event: HookEvent, name: str) -> bool:
        bucket = self._hooks[event]
        before = len(bucket)
        bucket[:] = [h for h in bucket if h.name != name]
        return len(bucket) < before

    def list_hooks(self, event: HookEvent | None = None) -> list[tuple[str, str, int]]:
        events = [event] if event else list(HookEvent)
        out: list[tuple[str, str, int]] = []
        for e in events:
            for h in self._hooks[e]:
                out.append((e.value, h.name, h.priority))
        return out

    async def emit(self, ctx: HookContext) -> HookDirective:
        """Invoke all handlers registered on ctx.event in priority order."""
        aggregate = HookDirective()
        for hook in list(self._hooks[ctx.event]):
            res = hook.handler(ctx)
            if inspect.isawaitable(res):
                res = await res
            if res is None:
                continue
            if res.notices:
                aggregate.notices.extend(res.notices)
                ctx.notices.extend(res.notices)
            if res.override_messages is not None:
                ctx.messages = res.override_messages
                aggregate.override_messages = res.override_messages
            if res.override_result is not None:
                ctx.tool_result = res.override_result
                aggregate.override_result = res.override_result
            if res.metadata:
                aggregate.metadata.update(res.metadata)
            if res.block:
                aggregate.block = True
                aggregate.reason = res.reason or f"Blocked by hook '{hook.name}'"
                return aggregate
        return aggregate
