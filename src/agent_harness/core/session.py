"""Interactive multi-turn coding session sharing 100% of the Harness microkernel.

Provides Claude Code / Codex / Pi-grade interactive primitives:
- Multi-turn streaming conversation with live reasoning, content, and shell output
- Permission modes (`ask` / `auto` / `plan`) via HookRegistry
- SQLite-backed session persistence: `/sessions`, `/resume`, `/fork`, `/rollback`
- Manual `/compact` with Prefix-Freeze window rotation
- File-level CheckpointManager for deterministic `/undo`
- Hierarchical AGENTS.md / CLAUDE.md static-prefix loading
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent_harness.core.pipeline import HookContext, HookEvent, HookRegistry
from agent_harness.core.seams import ToolContext
from agent_harness.llm.profiles import resolve_profile
from agent_harness.llm.router import RoleRouter
from agent_harness.policies import PolicyConfig, register_default_policies
from agent_harness.policies.context_builder import _build_deterministic_handoff, _estimate_chars
from agent_harness.policies.instructions import (
    LoadedInstruction,
    discover_instructions,
    render_instructions_block,
)
from agent_harness.policies.permission_guard import (
    ConfirmCallback,
    PermissionMode,
    PermissionPolicy,
)
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.tools.ast_nav import CompositeSymbolExtractor
from agent_harness.tools.builtin import build_default_tool_registry
from agent_harness.tools.checkpoint import CheckpointManager, UndoResult
from agent_harness.tools.fs_provider import LocalWorkspaceFS
from agent_harness.tools.shell_provider import LocalSubprocessExecutor
from agent_harness.types import (
    ConstraintLedger,
    LLMMessage,
    TaskSpec,
    TokenUsage,
    ToolCall,
    ToolResult,
)

INTERACTIVE_SYSTEM_PROMPT = """\
You are an industrial-grade interactive software engineering agent operating directly in the user's repository.

Core Workflow:
1. Explore fast & accurately: prefer `glob`, `search`, `outline`, and `find_symbol` to locate files, definitions, and call sites before calling `read` on targeted line ranges.
2. Plan non-trivial changes: call `plan` to record your concrete design (files/functions, edge cases, verification plan) in the persistent Constraint Ledger before editing.
3. Edit safely: use `edit` with unique context hunks; Python edits are automatically syntax-checked via AST before writing, and every edit is checkpointed for `/undo`.
4. Verify: use `run` to execute tests or reproduction commands after making changes.
5. Communicate clearly: reply concisely with exact file paths, line numbers, and verified facts. When you finish answering or completing the user's request, respond directly in Markdown without unnecessary extra tool calls.

Efficiency Rules:
- Issue independent read-only tool calls (`glob`, `search`, `outline`, `find_symbol`, `read`) in parallel in a single turn.
- If a tool output is truncated, use `read_log(event_id, start, end)` instead of re-running the command.
- Keep edits minimal, clean, and faithful to the repository's existing conventions.
"""


@dataclass
class SessionCallbacks:
    on_llm_start: Callable[[int, str], None] | None = None
    on_llm_delta: Callable[[str, str], None] | None = None
    on_llm_end: Callable[[TokenUsage, int], None] | None = None
    on_tool_start: Callable[[int, ToolCall], None] | None = None
    on_tool_end: Callable[[int, ToolCall, ToolResult, int], None] | None = None
    on_shell_output: Callable[[str, str], None] | None = None
    on_notice: Callable[[str], None] | None = None


@dataclass
class TurnOutcome:
    assistant_text: str
    reasoning_text: str
    tool_steps: int
    llm_calls: int
    interrupted: bool = False
    error: str = ""
    turn_usage: TokenUsage = field(default_factory=TokenUsage)


class InteractiveSession:
    """Stateful multi-turn coding session backed by SQLiteEventStore & HookRegistry."""

    def __init__(
        self,
        *,
        workspace_root: str | Path,
        router: RoleRouter,
        store: SQLiteEventStore,
        policy_config: PolicyConfig | None = None,
        permission_mode: PermissionMode = "ask",
        confirm_fn: ConfirmCallback | None = None,
        callbacks: SessionCallbacks | None = None,
    ) -> None:
        self.workspace_root = Path(workspace_root).resolve()
        self.router = router
        self.store = store
        self.policy_config = policy_config or PolicyConfig(
            enable_stop_gate=False,  # Interactive chat ends turns naturally via assistant message
            enable_explorer_sidechain=False,
        )
        self.callbacks = callbacks or SessionCallbacks()

        self.fs = LocalWorkspaceFS(self.workspace_root)
        self.shell = LocalSubprocessExecutor(self.workspace_root)
        self.symbols = CompositeSymbolExtractor()
        self.checkpoint = CheckpointManager(self.workspace_root)
        self.tools = build_default_tool_registry(
            enable_explorer=self.policy_config.enable_explorer_sidechain,
            include_finish=False,
        )
        self.hooks = HookRegistry()
        register_default_policies(self.hooks, self.policy_config)
        self.permission = PermissionPolicy(mode=permission_mode, confirm_fn=confirm_fn)
        self.permission.register(self.hooks)

        self.loaded_instructions: list[LoadedInstruction] = discover_instructions(self.workspace_root)
        self._instructions_block = render_instructions_block(self.loaded_instructions)

        self.run_id: str = ""
        self.task: TaskSpec = TaskSpec(
            instance_id=f"chat__{self.workspace_root.name}",
            repo=self.workspace_root.name,
            base_commit="WORKTREE",
            problem_statement="",
            split="interactive",
        )
        self.ledger = ConstraintLedger()
        self.history: list[LLMMessage] = []
        self.policy_state: dict[str, Any] = {}
        self.usage_total = TokenUsage()
        self.llm_calls: int = 0
        self.step: int = 0
        self._last_event_id: int | None = None
        self.start_new_session()

    def _reset_policy_state(self) -> None:
        self.policy_state = {
            "system_prompt": INTERACTIVE_SYSTEM_PROMPT,
            "project_instructions": self._instructions_block,
            "include_initial_task_prompt": False,
        }

    def start_new_session(self, *, parent_run_id: str = "") -> str:
        """Initialize a brand-new persisted interactive session in SQLite."""
        short_id = uuid.uuid4().hex[:8]
        self.run_id = f"chat_{short_id}"
        self.store.create_run(
            task=self.task,
            version="V0",
            model=self.router.default_model,
            metric_name="repeat_reads",
            run_id=self.run_id,
        )
        self.ledger = ConstraintLedger()
        self.history = []
        self.usage_total = TokenUsage()
        self.llm_calls = 0
        self.step = 0
        self._last_event_id = None
        self._reset_policy_state()
        if parent_run_id:
            self._last_event_id = self.store.append_event(
                run_id=self.run_id,
                event_type="session_fork",
                payload={"parent_run_id": parent_run_id},
            )
        return self.run_id

    def fork_session(self) -> str:
        """Fork current conversation history into a new SQLite session branch."""
        old_id = self.run_id
        snapshot_history = list(self.history)
        snapshot_ledger = ConstraintLedger(
            plan=self.ledger.plan,
            target_files=list(self.ledger.target_files),
            modified_files=list(self.ledger.modified_files),
            verified_commands=list(self.ledger.verified_commands),
            last_edit_step=self.ledger.last_edit_step,
            last_verify_step=self.ledger.last_verify_step,
            last_verify_passed=self.ledger.last_verify_passed,
            open_issues=list(self.ledger.open_issues),
        )
        snapshot_state = dict(self.policy_state)

        new_id = self.start_new_session(parent_run_id=old_id)
        self.history = snapshot_history
        self.ledger = snapshot_ledger
        self.policy_state = snapshot_state
        # Replay messages into new run_id so resumed fork is self-contained
        for msg in self.history:
            self._persist_history_msg(msg)
        return new_id

    def _persist_history_msg(self, msg: LLMMessage) -> int:
        payload: dict[str, Any] = {"role": msg.role, "content": msg.content}
        if msg.reasoning_content:
            payload["reasoning_content"] = msg.reasoning_content
        if msg.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    "raw_arguments": tc.raw_arguments,
                }
                for tc in msg.tool_calls
            ]
        if msg.tool_call_id:
            payload["tool_call_id"] = msg.tool_call_id
        if msg.name:
            payload["name"] = msg.name
        ev_id = self.store.append_event(
            run_id=self.run_id,
            parent_event_id=self._last_event_id,
            event_type="chat_message",
            role=msg.role,
            payload=payload,
        )
        self._last_event_id = ev_id
        return ev_id

    def list_sessions(self, limit: int = 15) -> list[dict[str, Any]]:
        return self.store.list_recent_runs(split="interactive", limit=limit)

    def resume_session(self, run_id_prefix: str) -> tuple[bool, str]:
        """Reconstruct conversation history & metrics from an earlier SQLite session."""
        row = self.store.find_run_by_prefix(run_id_prefix.strip())
        if row is None:
            return (False, f"No session found matching prefix '{run_id_prefix}'.")
        events = self.store.get_run_events(row["run_id"])
        restored_history: list[LLMMessage] = []
        restored_ledger = ConstraintLedger()
        restored_step = 0
        last_ev_id: int | None = None

        for ev in events:
            last_ev_id = int(ev["event_id"])
            etype = ev["event_type"]
            payload = json.loads(ev.get("payload_json") or "{}")
            if etype == "chat_message":
                tcs = [
                    ToolCall(
                        id=str(tc.get("id") or ""),
                        name=str(tc.get("name") or ""),
                        arguments=dict(tc.get("arguments") or {}),
                        raw_arguments=str(tc.get("raw_arguments") or ""),
                    )
                    for tc in payload.get("tool_calls") or []
                ]
                restored_history.append(
                    LLMMessage(
                        role=payload["role"],
                        content=payload.get("content"),
                        reasoning_content=payload.get("reasoning_content"),
                        tool_calls=tcs,
                        tool_call_id=payload.get("tool_call_id"),
                        name=payload.get("name"),
                        event_id=payload.get("step_event_id") or last_ev_id,
                    )
                )
            elif etype == "step_action" and ev.get("step"):
                restored_step = max(restored_step, int(ev["step"]))
                if ev.get("action") == "plan" and ev.get("status") == "ok":
                    args = payload.get("arguments") or {}
                    if args.get("plan"):
                        restored_ledger.plan = str(args["plan"])
            elif etype == "rollback":
                n_keep = int(payload.get("history_len_after", len(restored_history)))
                restored_history = restored_history[:n_keep]

        self.run_id = row["run_id"]
        self.history = restored_history
        self.ledger = restored_ledger
        self.step = restored_step
        self._last_event_id = last_ev_id
        self.usage_total = TokenUsage(
            prompt_tokens=int(row.get("total_prompt_tokens") or 0),
            cached_tokens=int(row.get("total_cached_tokens") or 0),
            cache_write_tokens=int(row.get("total_cache_write_tokens") or 0),
            completion_tokens=int(row.get("total_completion_tokens") or 0),
            reasoning_tokens=int(row.get("total_reasoning_tokens") or 0),
        )
        self.llm_calls = int(row.get("llm_calls") or 0)
        self._reset_policy_state()
        return (
            True,
            f"Resumed session `{self.run_id}` ({len(self.history)} messages, {self.step} tool steps).",
        )

    def rollback(self, turns: int = 1) -> tuple[bool, str]:
        """Drop the most recent N user turns (and all assistant/tool messages after them)."""
        if turns <= 0:
            return (False, "turns must be >= 1")
        user_indices = [i for i, m in enumerate(self.history) if m.role == "user"]
        if not user_indices:
            return (False, "Nothing to rollback (conversation is empty).")
        drop_count = min(turns, len(user_indices))
        cut_idx = user_indices[-drop_count]
        removed = len(self.history) - cut_idx
        self.history = self.history[:cut_idx]
        # Reset compaction pointer if we rolled back before the active window
        if int(self.policy_state.get("compaction_window_start", 0)) > len(self.history):
            self.policy_state["compaction_window_start"] = 0
            self.policy_state["compaction_summary"] = ""
        self._last_event_id = self.store.append_event(
            run_id=self.run_id,
            parent_event_id=self._last_event_id,
            event_type="rollback",
            payload={"dropped_turns": drop_count, "removed_messages": removed, "history_len_after": len(self.history)},
        )
        return (True, f"Rolled back {drop_count} turn(s) ({removed} message(s) removed). Use /undo to revert file edits if needed.")

    def manual_compact(self) -> tuple[bool, str]:
        """Force a compaction window rotation immediately, preserving Constraint Ledger & recent turns."""
        win_start = int(self.policy_state.get("compaction_window_start", 0))
        keep = min(6, max(2, len(self.history) // 3))
        if len(self.history) - win_start <= keep:
            return (False, "Conversation is already compact (too few active messages to compact).")
        cut = len(self.history) - keep
        while cut < len(self.history) and self.history[cut].role == "tool":
            cut += 1
        if cut <= win_start or cut >= len(self.history):
            return (False, "Cannot find safe compaction boundary.")
        before_chars = _estimate_chars(self.history[win_start:])
        dropped = self.history[win_start:cut]
        summary = _build_deterministic_handoff(
            dropped, self.ledger.render(max_chars=self.policy_config.ledger_max_chars)
        )
        self.policy_state["compaction_window_start"] = cut
        self.policy_state["compaction_summary"] = summary
        self.policy_state["compaction_count"] = int(self.policy_state.get("compaction_count", 0)) + 1
        after_chars = len(summary) + _estimate_chars(self.history[cut:])
        self._last_event_id = self.store.append_event(
            run_id=self.run_id,
            parent_event_id=self._last_event_id,
            event_type="compaction",
            payload={"dropped_messages": len(dropped), "before_chars": before_chars, "after_chars": after_chars},
        )
        saved_pct = 100.0 * max(0, before_chars - after_chars) / max(1, before_chars)
        return (
            True,
            f"Compacted {len(dropped)} messages ({before_chars:,} -> {after_chars:,} chars, saved {saved_pct:.0f}%). "
            "Raw logs remain searchable via `read_log`.",
        )

    def undo_edit(self) -> UndoResult:
        return self.checkpoint.undo()

    def set_model(self, model_id: str) -> None:
        self.router.default_model = model_id.strip()

    def set_protocol(self, protocol: str) -> None:
        p = protocol.strip().lower()
        if p in ("chat", "chat_completions"):
            self.router.default_params["protocol"] = "chat_completions"
        elif p in ("resp", "responses"):
            self.router.default_params["protocol"] = "responses"
        else:
            raise ValueError("Protocol must be 'chat_completions' or 'responses'")

    def set_mode(self, mode: PermissionMode) -> None:
        self.permission.set_mode(mode)

    def get_stats(self) -> dict[str, Any]:
        profile = resolve_profile(self.router.default_model)
        win_start = int(self.policy_state.get("compaction_window_start", 0))
        active_chars = _estimate_chars(self.history[win_start:]) + len(INTERACTIVE_SYSTEM_PROMPT) + len(self._instructions_block)
        est_ctx_tokens = active_chars // 4
        return {
            "session_id": self.run_id,
            "model": self.router.default_model,
            "protocol": self.router.default_params.get("protocol", profile.default_protocol),
            "mode": self.permission.mode,
            "llm_calls": self.llm_calls,
            "tool_steps": self.step,
            "messages": len(self.history),
            "compactions": int(self.policy_state.get("compaction_count", 0)),
            "checkpoints": self.checkpoint.count(),
            "est_context_tokens": est_ctx_tokens,
            "context_window": profile.context_window,
            "context_pct": min(100.0, 100.0 * est_ctx_tokens / max(1, profile.context_window)),
            "prompt_tokens": self.usage_total.prompt_tokens,
            "cached_tokens": self.usage_total.cached_tokens,
            "uncached_prompt_tokens": self.usage_total.uncached_prompt_tokens,
            "cache_hit_rate": self.usage_total.cache_hit_rate,
            "completion_tokens": self.usage_total.completion_tokens,
            "reasoning_tokens": self.usage_total.reasoning_tokens,
            "weighted_tokens": round(self.usage_total.weighted_tokens(), 1),
            "instructions_loaded": [str(x.path) for x in self.loaded_instructions],
        }

    async def send_turn(self, user_text: str, *, max_tool_rounds: int = 30) -> TurnOutcome:
        """Process one user prompt through zero or more tool-use iterations until final reply."""
        user_msg = LLMMessage(role="user", content=user_text)
        self.history.append(user_msg)
        self._persist_history_msg(user_msg)

        tools_schema = self.tools.schemas()
        turn_usage = TokenUsage()
        turn_llm_calls = 0
        turn_tool_steps = 0
        final_content = ""
        final_reasoning = ""

        try:
            for round_idx in range(1, max_tool_rounds + 1):
                # 1. Context build via HookRegistry (Prefix-Freeze + Compaction)
                build_ctx = HookContext(
                    event=HookEvent.CONTEXT_BUILD,
                    run_id=self.run_id,
                    task=self.task,
                    version="V0",
                    step=self.step,
                    limit=self.step + max_tool_rounds,
                    ledger=self.ledger,
                    history=self.history,
                    tools_schema=tools_schema,
                    state=self.policy_state,
                    fs=self.fs,
                )
                await self.hooks.emit(build_ctx)
                messages = build_ctx.messages
                if not messages:
                    raise RuntimeError("ContextBuilderPolicy did not produce messages")

                if self.callbacks.on_llm_start:
                    self.callbacks.on_llm_start(round_idx, self.router.default_model)

                # 2. Stream LLM response
                resp = await self.router.complete(
                    messages=messages,
                    tools=tools_schema,
                    role="solver",
                    on_delta=self.callbacks.on_llm_delta,
                )
                self.llm_calls += 1
                turn_llm_calls += 1
                self.usage_total.add(resp.usage)
                turn_usage.add(resp.usage)

                if self.callbacks.on_llm_end:
                    self.callbacks.on_llm_end(resp.usage, resp.latency_ms)

                assistant_msg = LLMMessage(
                    role="assistant",
                    content=resp.content,
                    reasoning_content=resp.reasoning_content,
                    tool_calls=resp.tool_calls,
                )
                self.history.append(assistant_msg)
                self._persist_history_msg(assistant_msg)

                if resp.content:
                    final_content = resp.content
                if resp.reasoning_content:
                    final_reasoning = resp.reasoning_content

                # No tool calls -> natural end of interactive turn!
                if not resp.tool_calls:
                    self._sync_run_summary()
                    return TurnOutcome(
                        assistant_text=final_content,
                        reasoning_text=final_reasoning,
                        tool_steps=turn_tool_steps,
                        llm_calls=turn_llm_calls,
                        turn_usage=turn_usage,
                    )

                # 3. Execute parallel tool calls sequentially with live UI callbacks
                for tc in resp.tool_calls:
                    self.step += 1
                    turn_tool_steps += 1
                    t_start = time.monotonic()
                    if self.callbacks.on_tool_start:
                        self.callbacks.on_tool_start(self.step, tc)

                    result, step_ev_id = await self._execute_tool_call(tc, tools_schema)
                    dur_ms = int((time.monotonic() - t_start) * 1000)

                    if self.callbacks.on_tool_end:
                        self.callbacks.on_tool_end(self.step, tc, result, dur_ms)

                    tool_msg = LLMMessage(
                        role="tool",
                        tool_call_id=tc.id,
                        name=tc.name,
                        content=result.output,
                        event_id=step_ev_id,
                    )
                    self.history.append(tool_msg)
                    self._persist_history_msg(tool_msg)

            self._sync_run_summary()
            return TurnOutcome(
                assistant_text=final_content or "(Reached per-turn tool round cap; send a follow-up to continue.)",
                reasoning_text=final_reasoning,
                tool_steps=turn_tool_steps,
                llm_calls=turn_llm_calls,
                turn_usage=turn_usage,
            )

        except asyncio.CancelledError:
            self._sync_run_summary()
            return TurnOutcome(
                assistant_text=final_content,
                reasoning_text=final_reasoning,
                tool_steps=turn_tool_steps,
                llm_calls=turn_llm_calls,
                interrupted=True,
                turn_usage=turn_usage,
            )
        except Exception as exc:
            self._sync_run_summary()
            return TurnOutcome(
                assistant_text=final_content,
                reasoning_text=final_reasoning,
                tool_steps=turn_tool_steps,
                llm_calls=turn_llm_calls,
                error=f"{type(exc).__name__}: {exc}",
                turn_usage=turn_usage,
            )

    async def _execute_tool_call(
        self,
        tc: ToolCall,
        tools_schema: list[dict[str, Any]],
    ) -> tuple[ToolResult, int]:
        if "_parse_error" in tc.arguments:
            err = str(tc.arguments["_parse_error"])
            res = ToolResult(status="error", output=err, target="", error=err)
            ev_id = self.store.append_event(
                run_id=self.run_id,
                parent_event_id=self._last_event_id,
                step=self.step,
                event_type="step_action",
                role="tool",
                action=tc.name,
                target="",
                status="error",
                payload={"error": err},
            )
            self._last_event_id = ev_id
            return (res, ev_id)

        # 1. Pre-exec hooks (SafetyGuard + PermissionPolicy)
        pre_ctx = HookContext(
            event=HookEvent.TOOL_PRE_EXEC,
            run_id=self.run_id,
            task=self.task,
            version="V0",
            step=self.step,
            limit=self.step + 10,
            ledger=self.ledger,
            history=self.history,
            tools_schema=tools_schema,
            state=self.policy_state,
            fs=self.fs,
            tool_call=tc,
        )
        pre_dir = await self.hooks.emit(pre_ctx)
        if pre_dir.block:
            res = ToolResult(
                status="error",
                output=pre_dir.reason,
                target=str(tc.arguments.get("command") or tc.arguments.get("path") or "")[:200],
                error=pre_dir.reason,
            )
            ev_id = self.store.append_event(
                run_id=self.run_id,
                parent_event_id=self._last_event_id,
                step=self.step,
                event_type="step_action",
                role="tool",
                action=tc.name,
                target=res.target,
                status="error",
                payload={"blocked": True, "error": pre_dir.reason},
            )
            self._last_event_id = ev_id
            return (res, ev_id)

        # 2. Execute tool
        tool = self.tools.get(tc.name)
        if tool is None:
            err = f"Unknown tool: {tc.name}. Available: {', '.join(self.tools.names())}"
            res = ToolResult(status="error", output=err, target="", error=err)
        else:
            tctx = ToolContext(
                run_id=self.run_id,
                task_id=self.task.instance_id,
                version="V0",
                step=self.step,
                fs=self.fs,
                shell=self.shell,
                symbols=self.symbols,
                ledger=self.ledger,
                read_event_log=self.store.read_event_output,
                state=self.policy_state,
                checkpoint=self.checkpoint,
                on_shell_output=self.callbacks.on_shell_output,
            )
            try:
                res = await tool.execute(tc.arguments, tctx)
            except Exception as exc:
                err = f"Tool '{tc.name}' raised {type(exc).__name__}: {exc}"
                res = ToolResult(status="error", output=err, target="", error=err)

        # 3. Persist un-truncated raw output to SQLite
        ev_id = self.store.append_event(
            run_id=self.run_id,
            parent_event_id=self._last_event_id,
            step=self.step,
            event_type="step_action",
            role="tool",
            action=tc.name,
            target=res.target,
            status=res.status,
            content_hash=res.content_hash,
            payload={
                "arguments": tc.arguments,
                "hash": res.content_hash,
                "error": res.error[:300] if res.error else None,
            },
            raw_output=res.raw_output if res.raw_output is not None else res.output,
        )
        self._last_event_id = ev_id

        # 4. Post-exec hooks (Observation truncation + StallGuard)
        post_ctx = HookContext(
            event=HookEvent.TOOL_POST_EXEC,
            run_id=self.run_id,
            task=self.task,
            version="V0",
            step=self.step,
            limit=self.step + 10,
            ledger=self.ledger,
            history=self.history,
            tools_schema=tools_schema,
            state=self.policy_state,
            fs=self.fs,
            tool_call=tc,
            tool_result=res,
            extra={"event_id": ev_id},
        )
        post_dir = await self.hooks.emit(post_ctx)
        final_res = post_dir.override_result or post_ctx.tool_result or res
        return (final_res, ev_id)

    def _sync_run_summary(self) -> None:
        self.store.finish_run(
            run_id=self.run_id,
            stop_reason="finish",
            steps=self.step,
            metric_value=None,
            patch="",
            usage=self.usage_total,
            llm_calls=self.llm_calls,
            mark_official=False,
        )

    async def close(self) -> None:
        await self.shell.close()
