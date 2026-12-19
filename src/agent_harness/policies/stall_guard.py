"""Stall & unproductive repetition detection policy."""

from __future__ import annotations

from agent_harness.core.pipeline import HookContext, HookDirective, HookEvent, HookRegistry
from agent_harness.policies.defaults import PolicyConfig


class StallGuardPolicy:
    """Detects repeated actions yielding no new information and injects steering notices."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    def register(self, registry: HookRegistry) -> None:
        registry.register(
            HookEvent.TOOL_POST_EXEC,
            self.on_post_exec,
            name="stall_guard.post_exec",
            priority=80,
        )

    def on_post_exec(self, ctx: HookContext) -> HookDirective | None:
        tc = ctx.tool_call
        res = ctx.tool_result
        if tc is None or res is None:
            return None

        notices: list[str] = []
        sig = (tc.name, res.target, res.status, res.content_hash or (res.error or ""))
        recent: list[tuple[str, str, str, str]] = ctx.state.setdefault("recent_action_sigs", [])
        recent.append(sig)
        if len(recent) > 20:
            del recent[:-20]

        # Count identical occurrences in recent window
        same_count = sum(1 for item in recent if item == sig)
        if same_count >= self.config.identical_action_repeat_threshold:
            notices.append(
                f"[StallGuard: you repeated `{tc.name}` on `{res.target}` ({same_count}x) "
                "without gaining new information. Switch approach—use `outline`, inspect another "
                "file, or test a concrete hypothesis instead.]"
            )

        # Track consecutive errors
        consec_err = int(ctx.state.get("consecutive_errors", 0))
        if res.status != "ok":
            consec_err += 1
        else:
            consec_err = 0
        ctx.state["consecutive_errors"] = consec_err

        if consec_err >= self.config.consecutive_error_threshold:
            notices.append(
                f"[StallGuard: {consec_err} consecutive tool errors encountered. "
                "Pause, re-read the exact error diagnosis, check file paths/line ranges, "
                "and adjust your strategy before retrying.]"
            )

        if notices:
            tail_bag: list[str] = ctx.state.setdefault("pending_tail_notices", [])
            tail_bag.extend(notices)
            return HookDirective(notices=notices)
        return None
