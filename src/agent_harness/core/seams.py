"""Capability Seams (DeepSeek Harness-style swappable service interfaces).

All environment, model, filesystem, shell, and AST capabilities sit behind
explicit Protocols so platforms (Windows/Linux/Docker), models, and test fakes
can be swapped without modifying agent logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Protocol, runtime_checkable

from agent_harness.types import (
    ConstraintLedger,
    LLMMessage,
    LLMResponse,
    ModelRole,
    ToolResult,
)


@dataclass(frozen=True)
class SearchMatch:
    path: str  # Always POSIX relative path
    line: int
    text: str


@dataclass(frozen=True)
class SymbolInfo:
    name: str
    kind: str  # class | function | method | async_function
    start_line: int
    end_line: int
    signature: str
    parent: str = ""


@dataclass(frozen=True)
class CommandOutput:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    timeout_kind: str = ""  # "" | "idle" | "hard"
    truncated: bool = False
    duration_ms: int = 0

    @property
    def combined(self) -> str:
        parts: list[str] = []
        if self.stdout:
            parts.append(self.stdout)
        if self.stderr:
            if parts:
                parts.append("\n[stderr]\n" + self.stderr)
            else:
                parts.append(self.stderr)
        return "".join(parts)


@runtime_checkable
class LLMProvider(Protocol):
    """Unified async LLM provider seam."""

    async def complete(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        model: str,
        params: dict[str, Any],
        role: ModelRole = "solver",
        on_delta: Callable[[str, str], None] | None = None,
    ) -> LLMResponse: ...


@runtime_checkable
class WorkspaceFS(Protocol):
    """Sandboxed repository filesystem seam (POSIX relative paths only)."""

    @property
    def root(self) -> Path: ...

    def normalize_rel_path(self, rel_path: str) -> str: ...

    def exists(self, rel_path: str) -> bool: ...

    def read_text(self, rel_path: str) -> str: ...

    def read_lines(self, rel_path: str, start: int, end: int) -> tuple[list[str], int, str]:
        """Return (lines_1_indexed_slice, total_lines, content_sha256_prefix8)."""
        ...

    def write_text(self, rel_path: str, content: str) -> None: ...

    def list_files(self, subdir: str = "", limit: int = 500) -> list[str]: ...

    def glob_files(self, pattern: str, *, path: str = "", limit: int = 200) -> list[str]: ...

    def search(
        self,
        query: str,
        *,
        path: str = "",
        is_regex: bool = False,
        file_glob: str = "",
        max_results: int = 80,
    ) -> list[SearchMatch]: ...

    def git_diff(self) -> str: ...


@runtime_checkable
class ShellExecutor(Protocol):
    """Isolated command execution seam (Local subprocess group or Docker container)."""

    @property
    def cwd(self) -> str: ...

    async def run(
        self,
        command: str,
        *,
        idle_timeout_sec: int = 45,
        hard_timeout_sec: int = 120,
        max_output_bytes: int = 2_000_000,
        on_output: Callable[[str, str], None] | None = None,
    ) -> CommandOutput: ...

    async def close(self) -> None: ...


@runtime_checkable
class SymbolExtractor(Protocol):
    """AST / structural code navigation seam (Python stdlib ast default; extensible)."""

    def supports(self, rel_path: str) -> bool: ...

    def extract_symbols(self, rel_path: str, source: str) -> list[SymbolInfo]: ...


@dataclass
class ToolContext:
    """Execution context injected into every tool invocation."""

    run_id: str
    task_id: str
    version: str
    step: int
    fs: WorkspaceFS
    shell: ShellExecutor
    symbols: SymbolExtractor
    ledger: ConstraintLedger
    read_event_log: Callable[[int, int, int], tuple[str, int]]
    state: dict[str, Any] = field(default_factory=dict)
    spawn_explorer: Callable[[str], Awaitable[str]] | None = None
    checkpoint: Any = None
    on_shell_output: Callable[[str, str], None] | None = None


@runtime_checkable
class Tool(Protocol):
    """Executable tool interface exposed to the model."""

    name: str
    description: str
    parameters: dict[str, Any]

    def schema(self) -> dict[str, Any]: ...

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult: ...
