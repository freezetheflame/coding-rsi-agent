"""Role-based Model Router (MiniMax Code 90/10 asymmetry + course single-model lock)."""

from __future__ import annotations

import inspect
from typing import Any, Callable

from agent_harness.core.seams import LLMProvider
from agent_harness.types import LLMMessage, LLMResponse, ModelRole


class RoleRouter:
    """Routes logical agent roles to models while respecting strict single-model mode."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        default_model: str,
        default_params: dict[str, Any],
        strict_single_model: bool = True,
        role_models: dict[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.default_model = default_model
        self.default_params = dict(default_params)
        self.strict_single_model = strict_single_model
        self.role_models = dict(role_models or {})

    def model_for(self, role: ModelRole) -> str:
        if self.strict_single_model:
            return self.default_model
        return self.role_models.get(role, self.default_model)

    async def complete(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        role: ModelRole = "solver",
        params_override: dict[str, Any] | None = None,
        on_delta: Callable[[str, str], None] | None = None,
    ) -> LLMResponse:
        model = self.model_for(role)
        params = dict(self.default_params)
        if params_override:
            params.update(params_override)
        kwargs: dict[str, Any] = {
            "messages": messages,
            "tools": tools,
            "model": model,
            "params": params,
            "role": role,
        }
        # Only forward on_delta if provider accepts it (keeps lightweight test fakes clean)
        if on_delta is not None:
            sig = inspect.signature(self.provider.complete)
            if "on_delta" in sig.parameters:
                kwargs["on_delta"] = on_delta
        return await self.provider.complete(**kwargs)
