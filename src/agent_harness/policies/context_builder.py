"""Prefix-Cache-Friendly Context Builder & Tiered Compaction Policy.

Implements:
- Window-frozen byte-identical static prefix (System Prompt + Problem Statement)
- Persistent Constraint Ledger (survives compaction)
- Trailing incremental notices (never mutates earlier prefix bytes)
- Tiered compaction when estimated context crosses threshold
"""

from __future__ import annotations

from agent_harness.core.pipeline import HookContext, HookDirective, HookEvent, HookRegistry
from agent_harness.policies.defaults import PolicyConfig
from agent_harness.types import LLMMessage

SYSTEM_PROMPT = """\
You are an expert software engineering agent solving real-world repository issues.

Core Workflow:
1. Explore efficiently: use `glob`, `search`, `outline`, and `find_symbol` first to map relevant files, classes, definitions, and call sites, then use `read` on targeted line ranges. Avoid re-reading unchanged ranges you already inspected.
2. Plan before editing: once you understand the root cause, call `plan` to record your concrete design (files/functions to add or modify, input/output behavior, edge cases, and verification method).
3. Edit precisely: use `edit` with unique surrounding context (or multiple atomic hunks). Python edits are automatically syntax-checked.
4. Verify thoroughly: use `run` to execute a minimal reproduction script and relevant existing tests (default values, custom values, and edge cases). If a test fails or an assumption breaks, inspect the failure carefully and iterate.
5. Finish cleanly: only call `finish` after verifying your changes produce a clean, minimal fix.

Efficiency Rules:
- You may issue multiple independent read-only tool calls in parallel in a single turn.
- When a long tool output is truncated, use `read_log(event_id, start, end)` to inspect specific lines instead of re-running the same command.
- Keep your changes focused on the issue; do not leave temporary debug scripts untracked in the repository.
- You are running in an offline single-commit sandbox: never attempt network access (`curl`, `wget`, `git fetch`) or search for external PRs/solutions; solve solely from the local codebase and tests.
"""


def _estimate_chars(messages: list[LLMMessage]) -> int:
    total = 0
    for m in messages:
        total += len(m.content or "")
        total += len(m.reasoning_content or "") // 2
        for tc in m.tool_calls:
            total += len(tc.name) + len(tc.raw_arguments or str(tc.arguments))
    return total


def _build_deterministic_handoff(dropped: list[LLMMessage], ledger_text: str) -> str:
    """Zero-LLM structured handoff summary referencing SQLite event_ids for on-demand retrieval."""
    lines = ["[COMPACTED EARLIER TRAJECTORY — use read_log(event_id) to inspect raw details]"]
    if ledger_text:
        lines.append("\n--- Persistent Constraint Ledger ---\n" + ledger_text)
    lines.append("\n--- Chronological Action Digest ---")
    for msg in dropped:
        if msg.role == "assistant" and msg.tool_calls:
            calls_desc = ", ".join(f"{tc.name}({str(tc.arguments)[:80]})" for tc in msg.tool_calls)
            lines.append(f"- Assistant called: {calls_desc}")
        elif msg.role == "tool":
            first_line = (msg.content or "").splitlines()[0][:140] if msg.content else ""
            ev_ref = f" [event #{msg.event_id}]" if msg.event_id else ""
            lines.append(f"  -> {msg.name or 'tool'}{ev_ref}: {first_line}")
    return "\n".join(lines)[:10_000]


def build_context(
    *,
    task_problem: str,
    repo: str,
    history: list[LLMMessage],
    ledger_text: str,
    config: PolicyConfig,
    window_start_idx: int = 0,
    compaction_summary: str = "",
    system_prompt: str = SYSTEM_PROMPT,
    project_instructions: str = "",
    include_initial_task_prompt: bool = True,
) -> tuple[list[LLMMessage], int, str]:
    """Assemble prefix-cache-friendly model messages.

    Returns (messages, new_window_start_idx, new_compaction_summary).
    Within an active compaction window, prefix bytes stay strictly immutable.
    """
    full_system = (
        f"{system_prompt.rstrip()}\n\n{project_instructions.strip()}"
        if project_instructions.strip()
        else system_prompt
    )
    static_system = LLMMessage(role="system", content=full_system)
    assembled: list[LLMMessage] = [static_system]
    if include_initial_task_prompt and task_problem.strip():
        assembled.append(
            LLMMessage(
                role="user",
                content=(
                    f"Repository: {repo}\n\n"
                    f"Problem Statement:\n{task_problem.strip()}\n\n"
                    "Inspect the codebase, propose your plan via `plan`, implement the fix, "
                    "and verify it before calling `finish`."
                ),
            )
        )

    active_history = history[window_start_idx:]
    if compaction_summary:
        assembled.append(LLMMessage(role="user", content=compaction_summary))
    assembled.extend(active_history)

    # Check whether we need to rotate to a new compaction window
    if (
        len(active_history) > config.keep_recent_messages + 2
        and _estimate_chars(assembled) > config.compaction_trigger_chars
    ):
        cut = max(window_start_idx, len(history) - config.keep_recent_messages)
        # Ensure we do not split an assistant tool_call from its tool result messages
        while cut < len(history) and history[cut].role == "tool":
            cut += 1
        if cut > window_start_idx and cut < len(history):
            dropped = history[window_start_idx:cut]
            new_summary = _build_deterministic_handoff(dropped, ledger_text)
            new_assembled = list(assembled[: (2 if (include_initial_task_prompt and task_problem.strip()) else 1)])
            new_assembled.append(LLMMessage(role="user", content=new_summary))
            new_assembled.extend(history[cut:])
            return (new_assembled, cut, new_summary)

    return (assembled, window_start_idx, compaction_summary)


class ContextBuilderPolicy:
    """Hooks into context/build and step/pre_assemble for Prefix-Freeze context assembly."""

    def __init__(self, config: PolicyConfig) -> None:
        self.config = config

    def register(self, registry: HookRegistry) -> None:
        registry.register(
            HookEvent.STEP_PRE_ASSEMBLE,
            self.on_pre_assemble,
            name="context_builder.pre_assemble",
            priority=50,
        )
        registry.register(
            HookEvent.CONTEXT_BUILD,
            self.on_context_build,
            name="context_builder.build",
            priority=50,
        )

    def on_pre_assemble(self, ctx: HookContext) -> HookDirective | None:
        notices: list[str] = []
        remaining = ctx.limit - ctx.step
        if 0 < remaining <= self.config.urgent_steps_threshold:
            notices.append(
                f"[Budget notice: only {remaining} action step(s) remaining before limit={ctx.limit}. "
                "Converge, verify your patch, and call `finish`.]"
            )
        return HookDirective(notices=notices) if notices else None

    def on_context_build(self, ctx: HookContext) -> HookDirective:
        win_start = int(ctx.state.get("compaction_window_start", 0))
        comp_summary = str(ctx.state.get("compaction_summary", ""))
        custom_sys = str(ctx.state.get("system_prompt") or SYSTEM_PROMPT)
        proj_instr = str(ctx.state.get("project_instructions") or "")
        include_initial = bool(ctx.state.get("include_initial_task_prompt", True))
        messages, new_start, new_summary = build_context(
            task_problem=ctx.task.problem_statement,
            repo=ctx.task.repo,
            history=ctx.history,
            ledger_text=ctx.ledger.render(max_chars=self.config.ledger_max_chars),
            config=self.config,
            window_start_idx=win_start,
            compaction_summary=comp_summary,
            system_prompt=custom_sys,
            project_instructions=proj_instr,
            include_initial_task_prompt=include_initial,
        )
        if new_start != win_start:
            ctx.state["compaction_window_start"] = new_start
            ctx.state["compaction_summary"] = new_summary
            ctx.state["compaction_count"] = int(ctx.state.get("compaction_count", 0)) + 1

        # Append transient notices ONLY at the very tail to preserve prefix cache
        pending_notices = list(ctx.notices) + list(ctx.state.pop("pending_tail_notices", []))
        if pending_notices:
            notice_block = "\n".join(pending_notices)
            if messages and messages[-1].role in ("tool", "user"):
                last = messages[-1]
                messages[-1] = LLMMessage(
                    role=last.role,
                    content=(last.content or "") + "\n\n" + notice_block,
                    tool_call_id=last.tool_call_id,
                    name=last.name,
                    event_id=last.event_id,
                    metadata=dict(last.metadata),
                )
            else:
                messages.append(LLMMessage(role="user", content=notice_block))
        return HookDirective(override_messages=messages)
