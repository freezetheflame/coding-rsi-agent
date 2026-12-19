"""Dynamic policy layer (registered onto HookRegistry; primary evolution surface for RSI)."""

from __future__ import annotations

from agent_harness.core.pipeline import HookRegistry
from agent_harness.policies.context_builder import ContextBuilderPolicy
from agent_harness.policies.defaults import PolicyConfig
from agent_harness.policies.observation import ObservationPolicy
from agent_harness.policies.safety_guard import SafetyGuardPolicy
from agent_harness.policies.stall_guard import StallGuardPolicy
from agent_harness.policies.stop_gate import StopGatePolicy


def register_default_policies(
    registry: HookRegistry,
    config: PolicyConfig | None = None,
) -> PolicyConfig:
    """Register the default V0 coding-agent policies onto the event pipeline."""
    cfg = config or PolicyConfig()
    ContextBuilderPolicy(cfg).register(registry)
    ObservationPolicy(cfg).register(registry)
    SafetyGuardPolicy(cfg).register(registry)
    StallGuardPolicy(cfg).register(registry)
    StopGatePolicy(cfg).register(registry)
    return cfg


__all__ = [
    "PolicyConfig",
    "ContextBuilderPolicy",
    "ObservationPolicy",
    "SafetyGuardPolicy",
    "StallGuardPolicy",
    "StopGatePolicy",
    "register_default_policies",
]
