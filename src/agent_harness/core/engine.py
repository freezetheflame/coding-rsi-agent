"""AgentEngine: Deterministic Microkernel Loop with Event Logging & Sidechain Support.

Guarantees:
1. Model-visible means logged (every request, response, tool call, notice written to SQLite).
2. Strict course invariant alignment:
   - Continuous 1-based action steps in `step_action` events.
   - Parallel Tool Calls execute within a single LLM turn while consuming 1 action step each
     and truncating cleanly at `limit`, ensuring `stop == 'limit' => steps == limit`.
   - Every successful `read` asserts `<posix_path>:<start>-<end>` and `content_hash`.
   - Pre-step-1 errors/timeouts cleanly record steps=0 and metric=None.
3. Supports isolated read-only Explorer Sidechain (`branch_id='explore_<step>'`).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from agent_harness.config import CourseConfig
from agent_harness.core.pipeline import HookContext, HookEvent, HookRegistry
from agent_harness.core.seams import ShellExecutor, SymbolExtractor, ToolContext, WorkspaceFS
from agent_harness.llm.router import RoleRouter
from agent_harness.policies.defaults import PolicyConfig
from agent_harness.storage.projector import compute_metric, project_step_events
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.tools.registry import ToolRegistry
from agent_harness.types import (
    ConstraintLedger,
    LLMMessage,
    RunResult,
    StopReason,
    TaskSpec,
    TokenUsage,
    ToolCall,
    ToolResult,
    VersionTag,
)

EXPLORER_SYSTEM_PROMPT = """\
You are a focused read-only codebase exploration worker.
Answer the coordinator's question concisely with exact relative file paths, symbol names,
and 1-indexed line ranges. Use `search`, `outline`, and `read` in parallel when helpful.
Do NOT attempt to edit files. Return a structured, factual report as soon as you have the answer.
"""


class AgentEngine:
    """Microkernel orchestrating LLM calls, tool execution, hook pipeline, and persistence."""

    def __init__(
        self,
        *,
        course_config: CourseConfig,
        policy_config: PolicyConfig,
        router: RoleRouter,
        fs: WorkspaceFS,
        shell: ShellExecutor,
        symbols: SymbolExtractor,
        tools: ToolRegistry,
        hooks: HookRegistry,
        store: SQLiteEventStore,
    ) -> None:
        self.course_config = course_config
        self.policy_config = policy_config
        self.router = router
        self.fs = fs
        self.shell = shell
        self.symbols = symbols
        self.tools = tools
        self.hooks = hooks
        self.store = store

    async def run_task(
        self,
        task: TaskSpec,
        version: VersionTag,
        *,
        task_timeout_sec: int | None = None,
        mark_official: bool = True,
    ) -> RunResult:
        run_id = self.store.create_run(
            task=task,
            version=version,
            model=self.course_config.model,
            metric_name=self.course_config.metric,
        )
        ledger = ConstraintLedger()
        history: list[LLMMessage] = []
        policy_state: dict[str, Any] = {}
        usage_total = TokenUsage()
        llm_calls = 0
        step = 0
        stop_reason: StopReason = "limit"
        error_message = ""
        last_event_id: int | None = None
        tools_schema = self.tools.schemas()

        async def _execute_loop() -> None:
            nonlocal llm_calls, step, stop_reason, last_event_id

            # Emit task/start
            start_ctx = HookContext(
                event=HookEvent.TASK_START,
                run_id=run_id,
                task=task,
                version=version,
                step=0,
                limit=self.course_config.limit,
                ledger=ledger,
                history=history,
                tools_schema=tools_schema,
                state=policy_state,
                fs=self.fs,
            )
            await self.hooks.emit(start_ctx)

            while step < self.course_config.limit:
                # 1. step/pre_assemble
                pre_ctx = HookContext(
                    event=HookEvent.STEP_PRE_ASSEMBLE,
                    run_id=run_id,
                    task=task,
                    version=version,
                    step=step,
                    limit=self.course_config.limit,
                    ledger=ledger,
                    history=history,
                    tools_schema=tools_schema,
                    state=policy_state,
                    fs=self.fs,
                )
                await self.hooks.emit(pre_ctx)

                # 2. context/build
                build_ctx = HookContext(
                    event=HookEvent.CONTEXT_BUILD,
                    run_id=run_id,
                    task=task,
                    version=version,
                    step=step,
                    limit=self.course_config.limit,
                    ledger=ledger,
                    history=history,
                    tools_schema=tools_schema,
                    state=policy_state,
                    fs=self.fs,
                    notices=list(pre_ctx.notices),
                )
                await self.hooks.emit(build_ctx)
                messages = build_ctx.messages
                if not messages:
                    raise RuntimeError("No context/build hook produced model messages")

                # 3. llm/pre_request
                req_ctx = HookContext(
                    event=HookEvent.LLM_PRE_REQUEST,
                    run_id=run_id,
                    task=task,
                    version=version,
                    step=step,
                    limit=self.course_config.limit,
                    ledger=ledger,
                    history=history,
                    tools_schema=tools_schema,
                    state=policy_state,
                    fs=self.fs,
                    messages=messages,
                )
                await self.hooks.emit(req_ctx)
                final_messages = req_ctx.messages or messages

                # Log request metadata (Model-visible means logged)
                last_event_id = self.store.append_event(
                    run_id=run_id,
                    parent_event_id=last_event_id,
                    event_type="llm_request",
                    role="solver",
                    payload={
                        "message_count": len(final_messages),
                        "approx_chars": sum(len(m.content or "") for m in final_messages),
                        "tool_count": len(tools_schema),
                        "next_step": step + 1,
                    },
                )

                # 4. Call LLM
                resp = await self.router.complete(
                    messages=final_messages,
                    tools=tools_schema,
                    role="solver",
                )
                llm_calls += 1
                usage_total.add(resp.usage)

                last_event_id = self.store.append_event(
                    run_id=run_id,
                    parent_event_id=last_event_id,
                    event_type="llm_response",
                    role="assistant",
                    payload={
                        "content": resp.content,
                        "reasoning_content": resp.reasoning_content,
                        "tool_calls": [
                            {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                            for tc in resp.tool_calls
                        ],
                        "usage": resp.usage.to_dict(),
                        "finish_reason": resp.finish_reason,
                        "latency_ms": resp.latency_ms,
                    },
                )

                # 5. llm/post_response
                post_resp_ctx = HookContext(
                    event=HookEvent.LLM_POST_RESPONSE,
                    run_id=run_id,
                    task=task,
                    version=version,
                    step=step,
                    limit=self.course_config.limit,
                    ledger=ledger,
                    history=history,
                    tools_schema=tools_schema,
                    state=policy_state,
                    fs=self.fs,
                    llm_response=resp,
                    usage=resp.usage,
                )
                await self.hooks.emit(post_resp_ctx)

                # Case A: Model emitted text without calling any tool -> log as 'think' step and steer
                if not resp.tool_calls:
                    step += 1
                    history.append(
                        LLMMessage(
                            role="assistant",
                            content=resp.content or "",
                            reasoning_content=resp.reasoning_content,
                            event_id=last_event_id,
                        )
                    )
                    last_event_id = self.store.append_event(
                        run_id=run_id,
                        parent_event_id=last_event_id,
                        step=step,
                        event_type="step_action",
                        role="assistant",
                        action="think",
                        target="",
                        status="ok",
                        payload={"content_preview": (resp.content or "")[:300]},
                    )
                    if step >= self.course_config.limit:
                        stop_reason = "limit"
                        return
                    history.append(
                        LLMMessage(
                            role="user",
                            content=(
                                "Continue using tools (`search`, `outline`, `read`, `plan`, `edit`, `run`, or `finish`) "
                                "to complete and verify the fix."
                            ),
                        )
                    )
                    continue

                # Case B: Execute parallel tool calls while strictly respecting remaining step budget
                remaining_budget = self.course_config.limit - step
                scheduled_calls = resp.tool_calls[:remaining_budget]

                # Append assistant message containing ONLY the tool calls we will execute/answer
                # so OpenAI/Responses tool_call_id pairing invariant is always 100% valid
                history.append(
                    LLMMessage(
                        role="assistant",
                        content=resp.content,
                        reasoning_content=resp.reasoning_content,
                        tool_calls=scheduled_calls,
                        event_id=last_event_id,
                    )
                )

                finished_cleanly = False
                for tc in scheduled_calls:
                    step += 1
                    result, finished_cleanly = await self._execute_single_tool(
                        tc=tc,
                        step=step,
                        run_id=run_id,
                        task=task,
                        version=version,
                        ledger=ledger,
                        history=history,
                        tools_schema=tools_schema,
                        policy_state=policy_state,
                        parent_event_id=last_event_id,
                    )
                    last_event_id = result.metadata.get("step_event_id", last_event_id)
                    history.append(
                        LLMMessage(
                            role="tool",
                            tool_call_id=tc.id,
                            name=tc.name,
                            content=result.output,
                            event_id=result.metadata.get("step_event_id"),
                        )
                    )

                    # step/end hook
                    end_step_ctx = HookContext(
                        event=HookEvent.STEP_END,
                        run_id=run_id,
                        task=task,
                        version=version,
                        step=step,
                        limit=self.course_config.limit,
                        ledger=ledger,
                        history=history,
                        tools_schema=tools_schema,
                        state=policy_state,
                        fs=self.fs,
                        tool_call=tc,
                        tool_result=result,
                    )
                    await self.hooks.emit(end_step_ctx)

                    if finished_cleanly:
                        stop_reason = "finish"
                        return
                    if step >= self.course_config.limit:
                        stop_reason = "limit"
                        return

            stop_reason = "limit"

        try:
            if task_timeout_sec is not None:
                await asyncio.wait_for(_execute_loop(), timeout=task_timeout_sec)
            else:
                await _execute_loop()
        except asyncio.TimeoutError:
            stop_reason = "timeout"
            error_message = f"Task timed out after {task_timeout_sec}s"
        except Exception as exc:
            stop_reason = "error"
            error_message = f"{type(exc).__name__}: {exc}"

        # Always collect patch & compute deterministic metric from SQLite step events
        try:
            patch = self.fs.git_diff()
        except Exception:
            patch = ""

        step_events = self.store.get_step_events(run_id)
        projected = project_step_events(
            task_id=task.instance_id,
            version=version,
            step_events=step_events,
        )
        metric_val = compute_metric(self.course_config.metric, projected)

        self.store.finish_run(
            run_id=run_id,
            stop_reason=stop_reason,
            steps=len(projected),
            metric_value=metric_val,
            patch=patch,
            usage=usage_total,
            llm_calls=llm_calls,
            error_message=error_message,
            mark_official=mark_official,
        )

        # Emit task/end
        end_ctx = HookContext(
            event=HookEvent.TASK_END,
            run_id=run_id,
            task=task,
            version=version,
            step=len(projected),
            limit=self.course_config.limit,
            ledger=ledger,
            history=history,
            tools_schema=tools_schema,
            state=policy_state,
            fs=self.fs,
            usage=usage_total,
            extra={"stop_reason": stop_reason, "metric": metric_val},
        )
        await self.hooks.emit(end_ctx)

        return RunResult(
            run_id=run_id,
            task_id=task.instance_id,
            version=version,
            steps=len(projected),
            stop=stop_reason,
            metric_name=self.course_config.metric,
            metric_value=metric_val,
            patch=patch,
            usage=usage_total,
            llm_calls=llm_calls,
            error_message=error_message,
        )

    async def _execute_single_tool(
        self,
        *,
        tc: ToolCall,
        step: int,
        run_id: str,
        task: TaskSpec,
        version: VersionTag,
        ledger: ConstraintLedger,
        history: list[LLMMessage],
        tools_schema: list[dict[str, Any]],
        policy_state: dict[str, Any],
        parent_event_id: int | None,
    ) -> tuple[ToolResult, bool]:
        """Execute one tool call through pre_exec -> tool -> stop_check -> SQLite -> post_exec."""
        # Handle malformed JSON arguments gracefully
        if "_parse_error" in tc.arguments:
            err = str(tc.arguments["_parse_error"])
            res = ToolResult(status="error", output=err, target="", error=err)
            ev_id = self.store.append_event(
                run_id=run_id,
                parent_event_id=parent_event_id,
                step=step,
                event_type="step_action",
                role="tool",
                action=tc.name,
                target="",
                status="error",
                payload={"error": err, "arguments": tc.raw_arguments[:300]},
            )
            res.metadata["step_event_id"] = ev_id
            return (res, False)

        # 1. tool/pre_exec hook (e.g. SafetyGuard)
        pre_ctx = HookContext(
            event=HookEvent.TOOL_PRE_EXEC,
            run_id=run_id,
            task=task,
            version=version,
            step=step,
            limit=self.course_config.limit,
            ledger=ledger,
            history=history,
            tools_schema=tools_schema,
            state=policy_state,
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
                run_id=run_id,
                parent_event_id=parent_event_id,
                step=step,
                event_type="step_action",
                role="tool",
                action=tc.name,
                target=res.target,
                status="error",
                payload={"blocked": True, "error": pre_dir.reason},
            )
            res.metadata["step_event_id"] = ev_id
            return (res, False)

        # 2. Special handling for `finish` with deterministic Stop Gate
        if tc.name == "finish":
            stop_ctx = HookContext(
                event=HookEvent.STOP_CHECK,
                run_id=run_id,
                task=task,
                version=version,
                step=step,
                limit=self.course_config.limit,
                ledger=ledger,
                history=history,
                tools_schema=tools_schema,
                state=policy_state,
                fs=self.fs,
                tool_call=tc,
            )
            stop_dir = await self.hooks.emit(stop_ctx)
            if stop_dir.block:
                res = ToolResult(
                    status="error",
                    output=stop_dir.reason,
                    target="",
                    error=stop_dir.reason,
                )
                ev_id = self.store.append_event(
                    run_id=run_id,
                    parent_event_id=parent_event_id,
                    step=step,
                    event_type="step_action",
                    role="tool",
                    action="finish",
                    target="",
                    status="error",
                    payload={"stop_gate_rejected": True, "error": stop_dir.reason},
                )
                res.metadata["step_event_id"] = ev_id
                return (res, False)

            summary = str(tc.arguments.get("summary") or "Completed.")
            res = ToolResult(status="ok", output=summary, target="")
            ev_id = self.store.append_event(
                run_id=run_id,
                parent_event_id=parent_event_id,
                step=step,
                event_type="step_action",
                role="tool",
                action="finish",
                target="",
                status="ok",
                payload={"summary": summary[:1000]},
            )
            res.metadata["step_event_id"] = ev_id
            return (res, True)

        # 3. Normal tool execution
        tool = self.tools.get(tc.name)
        if tool is None:
            err = f"Unknown tool: {tc.name}. Available tools: {', '.join(self.tools.names())}"
            res = ToolResult(status="error", output=err, target="", error=err)
        else:
            spawn_fn = (
                (lambda q: self._run_explorer_sidechain(q, run_id=run_id, parent_step=step, parent_event_id=parent_event_id))
                if self.policy_config.enable_explorer_sidechain
                else None
            )
            tctx = ToolContext(
                run_id=run_id,
                task_id=task.instance_id,
                version=version,
                step=step,
                fs=self.fs,
                shell=self.shell,
                symbols=self.symbols,
                ledger=ledger,
                read_event_log=self.store.read_event_output,
                state=policy_state,
                spawn_explorer=spawn_fn,
            )
            try:
                res = await tool.execute(tc.arguments, tctx)
            except Exception as exc:
                err = f"Tool '{tc.name}' raised {type(exc).__name__}: {exc}"
                res = ToolResult(status="error", output=err, target="", error=err)

        # 4. Persist raw un-truncated output to SQLite BEFORE observation truncation so read_log works!
        payload: dict[str, Any] = {
            "arguments": tc.arguments,
            "metadata": res.metadata,
        }
        if res.content_hash:
            payload["hash"] = res.content_hash
        if res.error:
            payload["error"] = res.error[:400]

        ev_id = self.store.append_event(
            run_id=run_id,
            parent_event_id=parent_event_id,
            step=step,
            event_type="step_action",
            role="tool",
            action=tc.name,
            target=res.target,
            status=res.status,
            content_hash=res.content_hash,
            payload=payload,
            raw_output=res.raw_output if res.raw_output is not None else res.output,
        )
        res.metadata["step_event_id"] = ev_id

        # 5. tool/post_exec hook (truncation + recovery guidance + stall guard)
        post_ctx = HookContext(
            event=HookEvent.TOOL_POST_EXEC,
            run_id=run_id,
            task=task,
            version=version,
            step=step,
            limit=self.course_config.limit,
            ledger=ledger,
            history=history,
            tools_schema=tools_schema,
            state=policy_state,
            fs=self.fs,
            tool_call=tc,
            tool_result=res,
            extra={"event_id": ev_id},
        )
        post_dir = await self.hooks.emit(post_ctx)
        final_res = post_dir.override_result or post_ctx.tool_result or res
        final_res.metadata["step_event_id"] = ev_id
        return (final_res, False)

    async def _run_explorer_sidechain(
        self,
        question: str,
        *,
        run_id: str,
        parent_step: int,
        parent_event_id: int | None,
    ) -> str:
        """Isolated read-only Explorer sidechain (MiniMax Code / Claude Code sidechain)."""
        branch = f"explore_{parent_step}"
        ro_names = {"search", "outline", "read", "read_log"}
        ro_schemas = self.tools.schemas(only=ro_names)
        side_messages = [
            LLMMessage(role="system", content=EXPLORER_SYSTEM_PROMPT),
            LLMMessage(role="user", content=question),
        ]
        side_parent = parent_event_id
        ledger_dummy = ConstraintLedger()

        for turn in range(self.policy_config.explorer_max_steps):
            resp = await self.router.complete(
                messages=side_messages,
                tools=ro_schemas,
                role="explorer",
            )
            side_parent = self.store.append_event(
                run_id=run_id,
                parent_event_id=side_parent,
                branch_id=branch,
                event_type="sidechain_llm",
                role="explorer",
                payload={
                    "turn": turn + 1,
                    "content": resp.content,
                    "tool_calls": [tc.name for tc in resp.tool_calls],
                    "usage": resp.usage.to_dict(),
                },
            )
            if not resp.tool_calls:
                return resp.content or "(Explorer returned empty report)"
            side_messages.append(
                LLMMessage(
                    role="assistant",
                    content=resp.content,
                    reasoning_content=resp.reasoning_content,
                    tool_calls=resp.tool_calls,
                )
            )
            for tc in resp.tool_calls:
                tool = self.tools.get(tc.name) if tc.name in ro_names else None
                if tool is None:
                    out = f"Tool '{tc.name}' is not permitted in read-only explorer."
                else:
                    tctx = ToolContext(
                        run_id=run_id,
                        task_id="",
                        version="",
                        step=parent_step,
                        fs=self.fs,
                        shell=self.shell,
                        symbols=self.symbols,
                        ledger=ledger_dummy,
                        read_event_log=self.store.read_event_output,
                        state={},
                    )
                    res = await tool.execute(tc.arguments, tctx)
                    out = res.output[:6000]
                side_messages.append(
                    LLMMessage(role="tool", tool_call_id=tc.id, name=tc.name, content=out)
                )

        # Final synthesis turn without tools
        side_messages.append(
            LLMMessage(role="user", content="Summarize your findings concisely with file paths and line numbers.")
        )
        final_resp = await self.router.complete(messages=side_messages, tools=[], role="explorer")
        return final_resp.content or "(Explorer reached step cap without summary)"
