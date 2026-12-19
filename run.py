#!/usr/bin/env python3
"""Course & Production CLI Entrypoint (`run.py`).

Supports:
  1. Single-task execution (default course entrypoint):
     python run.py --task-id <id> --version V0|V1|V2 --config config.json --output-dir <dir>
  2. Batch execution with locality-aware scheduling & crash recovery:
     python run.py batch --manifest <path> --split dev_round_1 --version V0 --output-dir <dir>
  3. Recursive Self-Improvement (RSI):
     python run.py improve --round 1 --db <path> --source-version V0 --patch-out changes/1.patch
  4. Deterministic SQLite -> runs.jsonl / results.jsonl export:
     python run.py export --db <path> --runs-out runs.jsonl --results-out results.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent


def _bootstrap_version_path(version: str) -> Path:
    """Materialize requested harness version (V0/V1/V2) and prepend to sys.path."""
    # First import versioning helper from V0 src/
    v0_src = PROJECT_ROOT / "src"
    if str(v0_src) not in sys.path:
        sys.path.insert(0, str(v0_src))

    if version == "V0":
        return v0_src

    from agent_harness.core.versioning import materialize_version

    target_src = materialize_version(PROJECT_ROOT, version)  # type: ignore[arg-type]
    # Remove any pre-imported agent_harness modules so the patched version loads cleanly
    for mod_name in list(sys.modules):
        if mod_name == "agent_harness" or mod_name.startswith("agent_harness."):
            del sys.modules[mod_name]
    if str(target_src) not in sys.path:
        sys.path.insert(0, str(target_src))
    return target_src


async def _cmd_single(args: argparse.Namespace) -> int:
    _bootstrap_version_path(args.version)

    from agent_harness.config import CourseConfig, RuntimeEnv
    from agent_harness.llm.gateway import UnifiedLLMGateway
    from agent_harness.orchestration.batch_runner import run_single_task_in_workspace
    from agent_harness.orchestration.docker_sandbox import DockerSandboxManager
    from agent_harness.orchestration.manifest import find_task_by_id, load_manifest_file
    from agent_harness.orchestration.workspace_pool import WorkspacePool
    from agent_harness.storage.projector import export_run_to_dir
    from agent_harness.storage.sqlite_store import SQLiteEventStore
    from agent_harness.types import TaskSpec

    course_cfg = CourseConfig.from_file(args.config)
    runtime_env = RuntimeEnv.from_env(require_api_key=True)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db).resolve() if args.db else (out_dir / "harness.db")
    store = SQLiteEventStore(db_path)

    # Resolve TaskSpec
    if args.task_file:
        raw = json.loads(Path(args.task_file).read_text(encoding="utf-8"))
        if isinstance(raw, list):
            tasks = load_manifest_file(args.task_file)
            matches = [t for t in tasks if t.instance_id == args.task_id]
            if not matches:
                raise KeyError(f"Task {args.task_id} not found in {args.task_file}")
            task = matches[0]
        else:
            task = TaskSpec(
                instance_id=str(raw.get("instance_id") or args.task_id),
                repo=str(raw.get("repo") or ""),
                base_commit=str(raw.get("base_commit") or "HEAD"),
                problem_statement=str(raw["problem_statement"]),
                split=str(raw.get("split") or "dev"),
            )
    else:
        task = find_task_by_id(
            args.task_id,
            manifest_path=args.manifest,
            cache_dir=runtime_env.data_dir,
        )

    gateway = UnifiedLLMGateway(
        api_key=runtime_env.api_key,
        base_url=runtime_env.base_url,
        rpm_override=runtime_env.rpm_limit,
        concurrency_override=1,
    )

    try:
        if args.docker:
            sandbox = DockerSandboxManager(auto_prune_image=bool(args.docker_prune))
            async with sandbox.session(task, f"{args.version}_{task.instance_id}") as (dfs, dshell):
                result = await run_single_task_in_workspace(
                    task=task,
                    version=args.version,
                    workspace_path=None,
                    course_config=course_cfg,
                    runtime_env=runtime_env,
                    store=store,
                    gateway=gateway,
                    fs_override=dfs,
                    shell_override=dshell,
                    mark_official=True,
                )
        elif args.repo_path:
            result = await run_single_task_in_workspace(
                task=task,
                version=args.version,
                workspace_path=Path(args.repo_path).resolve(),
                course_config=course_cfg,
                runtime_env=runtime_env,
                store=store,
                gateway=gateway,
                docker_container=args.docker_container,
                mark_official=True,
            )
        else:
            pool = WorkspacePool(runtime_env.data_dir)
            async with pool.checkout(task, f"{args.version}_{task.instance_id}") as wt_path:
                result = await run_single_task_in_workspace(
                    task=task,
                    version=args.version,
                    workspace_path=wt_path,
                    course_config=course_cfg,
                    runtime_env=runtime_env,
                    store=store,
                    gateway=gateway,
                    docker_container=args.docker_container,
                    mark_official=True,
                )
    finally:
        await gateway.close()

    runs_path, results_path = export_run_to_dir(store, result.run_id, out_dir)
    store.close()

    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "task_id": result.task_id,
                "version": result.version,
                "steps": result.steps,
                "stop": result.stop,
                "metric": result.metric_value,
                "has_patch": bool(result.patch.strip()),
                "llm_calls": result.llm_calls,
                "cache_hit_rate": round(result.usage.cache_hit_rate, 4),
                "runs_jsonl": str(runs_path),
                "results_jsonl": str(results_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


async def _cmd_batch(args: argparse.Namespace) -> int:
    _bootstrap_version_path(args.version)

    from agent_harness.config import CourseConfig, RuntimeEnv
    from agent_harness.orchestration.batch_runner import BatchOrchestrator
    from agent_harness.orchestration.docker_sandbox import DockerSandboxManager
    from agent_harness.orchestration.manifest import load_manifest_file, load_swe_bench_hf
    from agent_harness.orchestration.workspace_pool import WorkspacePool
    from agent_harness.storage.sqlite_store import SQLiteEventStore

    course_cfg = CourseConfig.from_file(args.config)
    runtime_env = RuntimeEnv.from_env(require_api_key=True)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = Path(args.db).resolve() if args.db else (out_dir / "harness.db")

    if args.manifest:
        tasks = load_manifest_file(args.manifest, split=args.split)
    else:
        hf_split = "test" if args.split == "test" else "dev"
        all_tasks = load_swe_bench_hf(
            split=hf_split,
            cache_jsonl=runtime_env.data_dir / f"swebench_{hf_split}.jsonl",
        )
        tasks = [t for t in all_tasks if not args.split or t.split == args.split]

    if args.max_tasks:
        tasks = tasks[: args.max_tasks]

    store = SQLiteEventStore(db_path)
    pool = WorkspacePool(runtime_env.data_dir)
    docker_mgr = (
        DockerSandboxManager(auto_prune_image=bool(args.docker_prune)) if args.docker else None
    )
    orchestrator = BatchOrchestrator(
        course_config=course_cfg,
        runtime_env=runtime_env,
        store=store,
        workspace_pool=pool,
        concurrency=args.concurrency,
        docker_sandbox=docker_mgr,
    )
    stats = await orchestrator.run_batch(tasks=tasks, version=args.version, export_dir=out_dir)
    store.close()
    print(f"[Batch Complete] {args.version} queue stats: {json.dumps(stats)}")
    return 0


async def _cmd_improve(args: argparse.Namespace) -> int:
    _bootstrap_version_path(args.source_version)

    from agent_harness.config import CourseConfig, RuntimeEnv
    from agent_harness.rsi.improver import improve

    course_cfg = CourseConfig.from_file(args.config)
    runtime_env = RuntimeEnv.from_env(require_api_key=True)
    outcome = await improve(
        project_root=PROJECT_ROOT,
        db_path=args.db,
        round_id=args.round,
        source_version=args.source_version,
        course_config=course_cfg,
        runtime_env=runtime_env,
        patch_out=args.patch_out,
        rsi_step_limit=args.rsi_limit,
    )
    print(f"=== RSI Round {outcome.round_id} ({outcome.source_version}) ===")
    print(f"Patch saved to: {outcome.patch_path} ({len(outcome.patch_diff)} bytes)")
    print(f"Gate 1 ({outcome.gate1.gate_name}): passed={outcome.gate1.passed} — {outcome.gate1.summary}")
    print("Draft changes.jsonl entry:")
    print(json.dumps(outcome.change_record_draft, ensure_ascii=False))
    return 0 if outcome.gate1.passed else 1


def _cmd_export(args: argparse.Namespace) -> int:
    _bootstrap_version_path("V0")
    from agent_harness.storage.projector import export_all_official
    from agent_harness.storage.sqlite_store import SQLiteEventStore

    store = SQLiteEventStore(args.db)
    step_lines, res_lines = export_all_official(store, args.runs_out, args.results_out)
    store.close()
    print(f"Exported {step_lines} step lines -> {args.runs_out}; {res_lines} result lines -> {args.results_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    # Support both default single-task flags (`python run.py --task-id ...`) and subcommands
    parser = argparse.ArgumentParser(description="Coding-Specialized RSI Agent Harness CLI")
    sub = parser.add_subparsers(dest="subcommand")

    # Single-task default arguments on root parser
    parser.add_argument("--task-id", help="SWE-bench instance_id to run")
    parser.add_argument("--version", choices=["V0", "V1", "V2"], default="V0")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.json"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "outputs" / "single"))
    parser.add_argument("--db", default=None, help="Optional SQLite DB path")
    parser.add_argument("--manifest", default=None, help="Optional task manifest JSON/JSONL/CSV")
    parser.add_argument("--task-file", default=None, help="Optional single task JSON file")
    parser.add_argument("--repo-path", default=None, help="Optional already-checked-out repo path")
    parser.add_argument("--docker-container", default=None, help="Optional running Docker container name")
    parser.add_argument("--docker", action="store_true", help="Run inside official offline SWE-bench Docker image")
    parser.add_argument("--docker-prune", action="store_true", help="Remove SWE-bench image after run to save SSD")

    # Subcommand: batch
    p_batch = sub.add_parser("batch", help="Run a batch of SWE-bench tasks concurrently")
    p_batch.add_argument("--version", choices=["V0", "V1", "V2"], required=True)
    p_batch.add_argument("--split", default=None, help="dev_round_1 | dev_round_2 | test")
    p_batch.add_argument("--manifest", default=None)
    p_batch.add_argument("--config", default=str(PROJECT_ROOT / "config.json"))
    p_batch.add_argument("--output-dir", required=True)
    p_batch.add_argument("--db", default=None)
    p_batch.add_argument("--concurrency", type=int, default=None)
    p_batch.add_argument("--max-tasks", type=int, default=None)
    p_batch.add_argument("--docker", action="store_true", help="Run each task in official offline SWE-bench Docker")
    p_batch.add_argument("--docker-prune", action="store_true", help="Prune Docker images after task finishes")

    # Subcommand: improve
    p_imp = sub.add_parser("improve", help="Run Self-Hosting RSI round")
    p_imp.add_argument("--round", type=int, choices=[1, 2], required=True)
    p_imp.add_argument("--source-version", choices=["V0", "V1"], required=True)
    p_imp.add_argument("--db", required=True)
    p_imp.add_argument("--config", default=str(PROJECT_ROOT / "config.json"))
    p_imp.add_argument("--patch-out", required=True)
    p_imp.add_argument("--rsi-limit", type=int, default=25)

    # Subcommand: export
    p_exp = sub.add_parser("export", help="Export official runs from SQLite to JSONL")
    p_exp.add_argument("--db", required=True)
    p_exp.add_argument("--runs-out", default=str(PROJECT_ROOT / "runs.jsonl"))
    p_exp.add_argument("--results-out", default=str(PROJECT_ROOT / "results.jsonl"))

    # Subcommand: chat (interactive streaming CLI)
    p_chat = sub.add_parser("chat", help="Launch interactive streaming Coding Agent CLI")
    p_chat.add_argument("-w", "--workspace", default=".")
    p_chat.add_argument("--config", default=str(PROJECT_ROOT / "config.json"))
    p_chat.add_argument("--model", default=None)
    p_chat.add_argument("--protocol", choices=["chat_completions", "responses"], default=None)
    p_chat.add_argument("--mode", choices=["ask", "auto", "plan"], default="ask")
    p_chat.add_argument("--resume", default=None)
    p_chat.add_argument("--db", default=None)
    p_chat.add_argument("--no-thinking", action="store_true")
    p_chat.add_argument("-p", "--prompt", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "chat":
        _bootstrap_version_path("V0")
        from agent_harness.cli.app import run_cli_async

        return asyncio.run(run_cli_async(args))
    if args.subcommand == "batch":
        return asyncio.run(_cmd_batch(args))
    if args.subcommand == "improve":
        return asyncio.run(_cmd_improve(args))
    if args.subcommand == "export":
        return _cmd_export(args)
    if args.task_id:
        return asyncio.run(_cmd_single(args))

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
