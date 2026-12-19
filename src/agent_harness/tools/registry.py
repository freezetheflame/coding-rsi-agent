"""Tool Registry producing deterministic, prefix-cache-friendly JSON Schemas."""

from __future__ import annotations

from typing import Any

from agent_harness.core.seams import Tool


class ToolRegistry:
    """Ordered registry of tools exposed to the model."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def schemas(self, *, only: set[str] | None = None) -> list[dict[str, Any]]:
        """Return deterministically ordered OpenAI tool schemas (prefix-cache safe)."""
        out: list[dict[str, Any]] = []
        for name in sorted(self._tools.keys()):
            if only is not None and name not in only:
                continue
            out.append(self._tools[name].schema())
        return out
