"""Observation truncation & recovery-guidance policy (MiniMax Code Section 6.3)."""

from __future__ import annotations

from agent_harness.core.pipeline import HookContext, HookDirective, HookEvent, HookRegistry
from agent_harness.policies.defaults import PolicyConfig
from agent_harness.types import ToolResult


def format_bounded_output(
    text: str,
    *,
    max_lines: int,
    max_chars: int,
    head_lines: int,
    tail_lines: int,
    event_id: int | None = None,
) -> str:
    """Keep high-signal head + tail lines and inject explicit read_log recovery guidance."""
    if not text:
        return text
    lines = text.splitlines()
    if len(lines) <= max_lines and len(text) <= max_chars:
        return text

    total = len(lines)
    keep_head = min(head_lines, total)
    keep_tail = min(tail_lines, max(0, total - keep_head))
    omitted = max(0, total - keep_head - keep_tail)

    head_block = "\n".join(lines[:keep_head])
    tail_block = "\n".join(lines[total - keep_tail :]) if keep_tail > 0 else ""

    if event_id is not None:
        guide = (
            f"\n... [{omitted} lines omitted out of {total} total lines. "
            f"Full output stored in event #{event_id}. "
            f"Use read_log(event_id={event_id}, start={keep_head + 1}, end={min(total, keep_head + 120)}) "
            "to inspect omitted lines without re-running.] ...\n"
        )
    else:
        guide = f"\n... [{omitted} lines omitted out of {total} total lines] ...\n"

    combined = head_block + guide + tail_block
    if len(combined) > max_chars:
        half = max(500, (max_chars - len(guide) - 64) // 2)
        combined = combined[:half] + guide + combined[-half:]
    return combined


class ObservationPolicy:
    """Bounds verbose tool outputs entering model context while preserving full logs in SQLite."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    def register(self, registry: HookRegistry) -> None:
        registry.register(
            HookEvent.TOOL_POST_EXEC,
            self.on_post_exec,
            name="observation.truncate",
            priority=20,
        )

    def on_post_exec(self, ctx: HookContext) -> HookDirective | None:
        res = ctx.tool_result
        if res is None or not res.output:
            return None
        # Never re-truncate read_log outputs (ReadLogTool already paginates cleanly up to 200 lines)
        if ctx.tool_call is not None and ctx.tool_call.name == "read_log":
            return None
        event_id = ctx.extra.get("event_id")
        bounded = format_bounded_output(
            res.output,
            max_lines=self.config.max_output_lines,
            max_chars=self.config.max_output_chars,
            head_lines=self.config.head_lines,
            tail_lines=self.config.tail_lines,
            event_id=int(event_id) if event_id is not None else None,
        )
        if bounded == res.output:
            return None
        new_res = ToolResult(
            status=res.status,
            output=bounded,
            target=res.target,
            content_hash=res.content_hash,
            raw_output=res.raw_output or res.output,
            error=res.error,
            metadata=dict(res.metadata),
        )
        return HookDirective(override_result=new_res)
