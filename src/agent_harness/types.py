"""Core strongly-typed data contracts for the Agent Harness.

All data structures passing between the microkernel, storage layer, LLM gateway,
tools, and policies are defined here to keep seams explicit and RSI-safe.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

VersionTag = Literal["V0", "V1", "V2"]
StepStatus = Literal["ok", "error", "timeout"]
StopReason = Literal["finish", "limit", "error", "timeout"]
ModelRole = Literal["solver", "explorer", "compressor", "reviewer"]


@dataclass(frozen=True)
class TaskSpec:
    """Specification for a single SWE-bench coding task."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    split: str = "dev"
    env_key: str = ""
    hints_text: str = ""  # Never exposed to model unless explicitly configured (off by default)
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_env_key(self) -> str:
        return self.env_key or self.repo


@dataclass
class TokenUsage:
    """Granular token accounting supporting Prefix Cache and Reasoning models."""

    prompt_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens)

    @property
    def cache_hit_rate(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return self.cached_tokens / self.prompt_tokens

    def weighted_tokens(
        self,
        *,
        cached_weight: float = 0.1,
        output_weight: float = 4.0,
    ) -> float:
        """Weighted token cost per MiniMax Code Eq. (3)."""
        return (
            self.uncached_prompt_tokens
            + cached_weight * self.cached_tokens
            + output_weight * self.completion_tokens
        )

    def add(self, other: "TokenUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.cached_tokens += other.cached_tokens
        self.cache_write_tokens += other.cache_write_tokens
        self.completion_tokens += other.completion_tokens
        self.reasoning_tokens += other.reasoning_tokens
        self.total_tokens += other.total_tokens or (other.prompt_tokens + other.completion_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True)
class ToolCall:
    """A single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass
class ToolResult:
    """Result returned by executing a tool call."""

    status: StepStatus
    output: str
    target: str = ""
    content_hash: str | None = None
    raw_output: str | None = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_run_log_result(self, action: str) -> dict[str, Any]:
        """Project to the strict course runs.jsonl result schema."""
        payload: dict[str, Any] = {"status": self.status}
        if action == "read" and self.status == "ok":
            if not self.content_hash:
                raise ValueError("Invariant violation: successful read must carry content_hash")
            payload["hash"] = self.content_hash
        if self.status != "ok" and self.error:
            payload["error"] = self.error[:300]
        return payload


@dataclass
class LLMMessage:
    """Protocol-agnostic conversation message."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    event_id: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    """Normalized response from any LLM protocol adapter."""

    content: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    finish_reason: str = ""
    model: str = ""
    latency_ms: int = 0
    raw_items: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ConstraintLedger:
    """Compaction-persistent working memory (<= ~500 tokens)."""

    plan: str = ""
    target_files: list[str] = field(default_factory=list)
    modified_files: list[str] = field(default_factory=list)
    verified_commands: list[str] = field(default_factory=list)
    last_edit_step: int = 0
    last_verify_step: int = 0
    last_verify_passed: bool | None = None
    open_issues: list[str] = field(default_factory=list)

    def record_edit(self, path: str, step: int) -> None:
        if path and path not in self.modified_files:
            self.modified_files.append(path)
        self.last_edit_step = step

    def record_verify(self, command: str, step: int, passed: bool) -> None:
        short_cmd = command.strip()[:160]
        if short_cmd and short_cmd not in self.verified_commands:
            self.verified_commands.append(short_cmd)
        self.last_verify_step = step
        self.last_verify_passed = passed

    def render(self, max_chars: int = 2000) -> str:
        """Render a compact text representation of active constraints & plan."""
        lines: list[str] = []
        if self.plan:
            lines.append(f"Current Plan:\n{self.plan.strip()}")
        if self.target_files:
            lines.append("Target Files: " + ", ".join(self.target_files[:12]))
        if self.modified_files:
            lines.append("Modified Files: " + ", ".join(self.modified_files[:12]))
        if self.verified_commands:
            status = (
                "passed"
                if self.last_verify_passed is True
                else "failed"
                if self.last_verify_passed is False
                else "unknown"
            )
            lines.append(
                f"Verified Commands (last step={self.last_verify_step}, {status}): "
                + "; ".join(self.verified_commands[-4:])
            )
        if self.open_issues:
            lines.append("Open Issues: " + "; ".join(self.open_issues[-4:]))
        text = "\n".join(lines)
        if len(text) > max_chars:
            text = text[: max_chars - 20] + "\n...[ledger trimmed]"
        return text


@dataclass
class RunResult:
    """Final outcome of running a single task under a specific harness version."""

    run_id: str
    task_id: str
    version: VersionTag
    steps: int
    stop: StopReason
    metric_name: str
    metric_value: int | float | None
    patch: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    llm_calls: int = 0
    error_message: str = ""

    def to_result_jsonl_dict(self) -> dict[str, Any]:
        """Project to the strict course results.jsonl row schema."""
        return {
            "task_id": self.task_id,
            "version": self.version,
            "steps": self.steps,
            "stop": self.stop,
            "metric": self.metric_value,
            "patch": self.patch,
        }
