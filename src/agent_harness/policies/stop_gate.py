"""Deterministic Stop Gate policy (Claude Code-style anti-premature-finish hook)."""

from __future__ import annotations

from agent_harness.core.pipeline import HookContext, HookDirective, HookEvent, HookRegistry
from agent_harness.policies.defaults import PolicyConfig


class StopGatePolicy:
    """Verifies objective completion invariants before allowing `finish` to terminate the run."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    def register(self, registry: HookRegistry) -> None:
        registry.register(
            HookEvent.STOP_CHECK,
            self.on_stop_check,
            name="stop_gate.check",
            priority=50,
        )

    def on_stop_check(self, ctx: HookContext) -> HookDirective | None:
        if not self.config.enable_stop_gate:
            return None

        rejections = int(ctx.state.get("stop_gate_rejections", 0))
        if rejections >= self.config.max_stop_rejections:
            return None

        # Check 1: Non-empty git diff
        if self.config.require_non_empty_diff and ctx.fs is not None:
            diff = ctx.fs.git_diff()
            if not diff.strip():
                ctx.state["stop_gate_rejections"] = rejections + 1
                return HookDirective(
                    block=True,
                    reason=(
                        "StopGate rejected `finish`: repository git diff is empty. "
                        "Apply your code fix via `edit` and verify it before finishing."
                    ),
                )

        # Check 2: At least one verification run after the most recent edit
        if self.config.require_post_edit_verification:
            if ctx.ledger.last_edit_step > 0 and ctx.ledger.last_verify_step < ctx.ledger.last_edit_step:
                ctx.state["stop_gate_rejections"] = rejections + 1
                return HookDirective(
                    block=True,
                    reason=(
                        f"StopGate rejected `finish`: code was edited at step {ctx.ledger.last_edit_step} "
                        "but no verification command (`run`) has executed since that edit. "
                        "Run a reproduction script or test suite to verify your changes first."
                    ),
                )

        return None
