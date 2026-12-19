"""Locality-aware asynchronous batch orchestrator with SQLite watermark crash recovery."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Callable

from agent_harness.config import CourseConfig, RuntimeEnv
from agent_harness.core.engine import AgentEngine
from agent_harness.core.pipeline import HookRegistry
from agent_harness.core.seams import ShellExecutor, WorkspaceFS
from agent_harness.llm.gateway import UnifiedLLMGateway
from agent_harness.llm.router import RoleRouter
from agent_harness.orchestration.docker_sandbox import DockerSandboxManager
from agent_harness.orchestration.workspace_pool import WorkspacePool
from agent_harness.policies import PolicyConfig, register_default_policies
from agent_harness.storage.projector import export_all_official
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.tools.ast_nav import CompositeSymbolExtractor
from agent_harness.tools.builtin import build_default_tool_registry
from agent_harness.tools.fs_provider import LocalWorkspaceFS
from agent_harness.tools.shell_provider import DockerShellExecutor, LocalSubprocessExecutor
from agent_harness.types import RunResult, TaskSpec, VersionTag


async def run_single_task_in_workspace(
    *,
    task: TaskSpec,
    version: VersionTag,
    workspace_path: Path | None,
    course_config: CourseConfig,
    runtime_env: RuntimeEnv,
    store: SQLiteEventStore,
    gateway: UnifiedLLMGateway,
    policy_config: PolicyConfig | None = None,
    docker_container: str | None = None,
    fs_override: WorkspaceFS | None = None,
    shell_override: ShellExecutor | None = None,
    mark_official: bool = True,
) -> RunResult:
    """Wire all seams & policies and execute a single task against a local or Docker workspace."""
    p_cfg = policy_config or PolicyConfig()
    hooks = HookRegistry()
    register_default_policies(hooks, p_cfg)

    if fs_override is not None:
        fs: WorkspaceFS = fs_override
    else:
        if workspace_path is None:
            raise ValueError("Provide either workspace_path or fs_override")
        fs = LocalWorkspaceFS(workspace_path)

    if shell_override is not None:
        shell: ShellExecutor = shell_override
    elif docker_container:
        shell = DockerShellExecutor(container_name=docker_container)
    else:
        if workspace_path is None:
            raise ValueError("Provide either workspace_path or shell_override")
        shell = LocalSubprocessExecutor(workspace_path)

    symbols = CompositeSymbolExtractor()
    tools = build_default_tool_registry(enable_explorer=p_cfg.enable_explorer_sidechain)
    router = RoleRouter(
        provider=gateway,
        default_model=course_config.model,
        default_params=course_config.params,
        strict_single_model=runtime_env.strict_single_model,
        role_models=runtime_env.role_models,
    )
    engine = AgentEngine(
        course_config=course_config,
        policy_config=p_cfg,
        router=router,
        fs=fs,
        shell=shell,
        symbols=symbols,
        tools=tools,
        hooks=hooks,
        store=store,
    )
    try:
        return await engine.run_task(
            task,
            version,
            task_timeout_sec=runtime_env.task_timeout_sec,
            mark_official=mark_official,
        )
    finally:
        await shell.close()


class BatchOrchestrator:
    """Concurrent crash-recoverable runner for SWE-bench tasks (Local or Docker Sandbox)."""

    def __init__(
        self,
        *,
        course_config: CourseConfig,
        runtime_env: RuntimeEnv,
        store: SQLiteEventStore,
        workspace_pool: WorkspacePool,
        concurrency: int | None = None,
        docker_sandbox: DockerSandboxManager | None = None,
        on_task_complete: Callable[[RunResult], None] | None = None,
    ) -> None:
        self.course_config = course_config
        self.runtime_env = runtime_env
        self.store = store
        self.workspace_pool = workspace_pool
        self.concurrency = max(1, concurrency or runtime_env.max_concurrency)
        self.docker_sandbox = docker_sandbox
        self.on_task_complete = on_task_complete

    async def run_batch(
        self,
        *,
        tasks: list[TaskSpec],
        version: VersionTag,
        export_dir: Path | None = None,
    ) -> dict[str, int]:
        self.store.enqueue_tasks(tasks, version)
        recovered = self.store.recover_stale_tasks(version, stale_after_sec=180)
        if recovered:
            print(f"[BatchOrchestrator] Recovered {recovered} interrupted task(s) back to PENDING.")

        gateway = UnifiedLLMGateway(
            api_key=self.runtime_env.api_key,
            base_url=self.runtime_env.base_url,
            rpm_override=self.runtime_env.rpm_limit,
            concurrency_override=self.concurrency,
        )
        t0 = time.monotonic()
        completed_in_session = 0
        non_empty_patches = 0

        async def _worker(worker_idx: int) -> None:
            nonlocal completed_in_session, non_empty_patches
            worker_id = f"pid{os.getpid()}_w{worker_idx}"
            while True:
                task = self.store.claim_next_task(version, worker_id)
                if task is None:
                    return

                hb_stop = asyncio.Event()

                async def _heartbeat_loop() -> None:
                    while not hb_stop.is_set():
                        self.store.heartbeat(task.instance_id, version)
                        try:
                            await asyncio.wait_for(hb_stop.wait(), timeout=30.0)
                        except asyncio.TimeoutError:
                            continue

                hb_task = asyncio.create_task(_heartbeat_loop())
                try:
                    tag = f"{version}_{task.instance_id}_w{worker_idx}"
                    if self.docker_sandbox is not None:
                        async with self.docker_sandbox.session(task, tag) as (dfs, dshell):
                            result = await run_single_task_in_workspace(
                                task=task,
                                version=version,
                                workspace_path=None,
                                course_config=self.course_config,
                                runtime_env=self.runtime_env,
                                store=self.store,
                                gateway=gateway,
                                fs_override=dfs,
                                shell_override=dshell,
                                mark_official=True,
                            )
                    else:
                        async with self.workspace_pool.checkout(task, tag) as wt_path:
                            result = await run_single_task_in_workspace(
                                task=task,
                                version=version,
                                workspace_path=wt_path,
                                course_config=self.course_config,
                                runtime_env=self.runtime_env,
                                store=self.store,
                                gateway=gateway,
                                mark_official=True,
                            )
                except Exception as exc:
                    # Pre-step-1 infrastructure failure (e.g. git clone failure) -> log cleanly with steps=0
                    run_id = self.store.create_run(
                        task=task,
                        version=version,
                        model=self.course_config.model,
                        metric_name=self.course_config.metric,
                    )
                    from agent_harness.types import TokenUsage

                    self.store.finish_run(
                        run_id=run_id,
                        stop_reason="error",
                        steps=0,
                        metric_value=None,
                        patch="",
                        usage=TokenUsage(),
                        llm_calls=0,
                        error_message=f"Workspace/infra error: {exc}",
                        mark_official=True,
                    )
                    result = RunResult(
                        run_id=run_id,
                        task_id=task.instance_id,
                        version=version,
                        steps=0,
                        stop="error",
                        metric_name=self.course_config.metric,
                        metric_value=None,
                        patch="",
                        error_message=str(exc),
                    )
                finally:
                    hb_stop.set()
                    hb_task.cancel()

                self.store.mark_queue_done(task.instance_id, version, result)
                completed_in_session += 1
                if result.patch.strip():
                    non_empty_patches += 1
                if self.on_task_complete:
                    self.on_task_complete(result)
                else:
                    elapsed = max(1.0, time.monotonic() - t0)
                    rate = completed_in_session / (elapsed / 60.0)
                    print(
                        f"[{version}] {task.instance_id} | stop={result.stop} steps={result.steps} "
                        f"metric={result.metric_value} patch={'Y' if result.patch.strip() else 'N'} "
                        f"cache={result.usage.cache_hit_rate:.0%} | done={completed_in_session} ({rate:.1f}/min)"
                    )

        try:
            await asyncio.gather(*(_worker(i) for i in range(self.concurrency)))
        finally:
            await gateway.close()

        if export_dir is not None:
            export_all_official(
                self.store,
                export_dir / "runs.jsonl",
                export_dir / "results.jsonl",
            )
        return self.store.queue_stats(version)
