"""End-to-end invariant tests for AgentEngine, SQLite EventStore, Projector, RSI Miner, and Versioning."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from agent_harness.config import CourseConfig
from agent_harness.core.engine import AgentEngine
from agent_harness.core.pipeline import HookRegistry
from agent_harness.core.versioning import materialize_version
from agent_harness.llm.router import RoleRouter
from agent_harness.policies import PolicyConfig, register_default_policies
from agent_harness.rsi.miner import TrajectoryMiner
from agent_harness.storage.projector import (
    READ_TARGET_RE,
    compute_repeat_reads,
    export_run_to_dir,
)
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.tools.ast_nav import CompositeSymbolExtractor
from agent_harness.tools.builtin import build_default_tool_registry
from agent_harness.tools.fs_provider import LocalWorkspaceFS
from agent_harness.tools.shell_provider import LocalSubprocessExecutor
from agent_harness.types import LLMMessage, LLMResponse, ModelRole, TaskSpec, TokenUsage, ToolCall


class ScriptedLLMProvider:
    """Deterministic fake LLMProvider for testing invariants offline."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.received_messages: list[list[LLMMessage]] = []

    async def complete(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        model: str,
        params: dict[str, Any],
        role: ModelRole = "solver",
    ) -> LLMResponse:
        self.received_messages.append(list(messages))
        if not self.responses:
            return LLMResponse(
                tool_calls=[ToolCall(id="tc_end", name="finish", arguments={"summary": "done"})],
                usage=TokenUsage(prompt_tokens=100, cached_tokens=80, completion_tokens=10, total_tokens=110),
            )
        return self.responses.pop(0)


def _setup_mini_repo(root: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(root), check=True, capture_output=True)
    (root / "solver.py").write_text(
        "def solve(x, maxiter=100):\n    return x + maxiter\n",
        encoding="utf-8",
        newline="\n",
    )
    subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=str(root), check=True, capture_output=True)


@pytest.mark.asyncio
async def test_full_loop_stop_gate_repeat_reads_prefix_freeze_and_projection(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _setup_mini_repo(repo)
    db_path = tmp_path / "events.db"
    out_dir = tmp_path / "out"

    scripted = ScriptedLLMProvider(
        [
            # Turn 1: Parallel read + read same range twice (should record 1 repeat_read)
            LLMResponse(
                reasoning_content="Let me inspect solver.py",
                tool_calls=[
                    ToolCall(id="c1", name="read", arguments={"path": "solver.py", "start": 1, "end": 2}),
                    ToolCall(id="c2", name="read", arguments={"path": "solver.py", "start": 1, "end": 2}),
                ],
                usage=TokenUsage(prompt_tokens=200, cached_tokens=0, completion_tokens=30, total_tokens=230),
            ),
            # Turn 2: Premature finish before any edit -> StopGate MUST reject!
            LLMResponse(
                tool_calls=[ToolCall(id="c3", name="finish", arguments={"summary": "early"})],
                usage=TokenUsage(prompt_tokens=300, cached_tokens=200, completion_tokens=15, total_tokens=315),
            ),
            # Turn 3: Plan + Edit + Verify in sequence
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c4", name="plan", arguments={"plan": "Update default maxiter", "target_files": ["solver.py"]}),
                    ToolCall(
                        id="c5",
                        name="edit",
                        arguments={
                            "path": "solver.py",
                            "old_str": "def solve(x, maxiter=100):",
                            "new_str": "def solve(x, maxiter=50):",
                        },
                    ),
                    ToolCall(
                        id="c6",
                        name="run",
                        arguments={"command": "python -c \"import solver; assert solver.solve(1) == 51\""},
                    ),
                ],
                usage=TokenUsage(prompt_tokens=400, cached_tokens=300, completion_tokens=40, total_tokens=440),
            ),
            # Turn 4: Re-read solver.py AFTER edit (hash changed -> must NOT count as repeat read!) + finish
            LLMResponse(
                tool_calls=[
                    ToolCall(id="c7", name="read", arguments={"path": "solver.py", "start": 1, "end": 2}),
                    ToolCall(id="c8", name="finish", arguments={"summary": "Fixed and verified."}),
                ],
                usage=TokenUsage(prompt_tokens=500, cached_tokens=400, completion_tokens=20, total_tokens=520),
            ),
        ]
    )

    cfg = CourseConfig(model="fake-model", params={}, limit=15, metric="repeat_reads")
    p_cfg = PolicyConfig(enable_stop_gate=True)
    hooks = HookRegistry()
    register_default_policies(hooks, p_cfg)
    store = SQLiteEventStore(db_path)

    engine = AgentEngine(
        course_config=cfg,
        policy_config=p_cfg,
        router=RoleRouter(provider=scripted, default_model=cfg.model, default_params={}),
        fs=LocalWorkspaceFS(repo),
        shell=LocalSubprocessExecutor(repo),
        symbols=CompositeSymbolExtractor(),
        tools=build_default_tool_registry(),
        hooks=hooks,
        store=store,
    )
    task = TaskSpec(
        instance_id="demo__repo-1",
        repo="demo/repo",
        base_commit="HEAD",
        problem_statement="Change default maxiter from 100 to 50.",
    )
    res = await engine.run_task(task, "V0")

    assert res.stop == "finish"
    assert res.steps == 8
    assert res.metric_value == 1  # Steps 1 & 2 identical; step 7 had NEW hash after edit!
    assert "maxiter=50" in res.patch

    # Verify Prefix-Freeze invariant: messages[0] and messages[1] byte-identical across all 4 LLM turns
    for turn_msgs in scripted.received_messages[1:]:
        assert turn_msgs[0].content == scripted.received_messages[0][0].content
        assert turn_msgs[1].content == scripted.received_messages[0][1].content

    # Verify deterministic JSONL export
    runs_p, results_p = export_run_to_dir(store, res.run_id, out_dir)
    run_rows = [json.loads(ln) for ln in runs_p.read_text(encoding="utf-8").splitlines()]
    res_rows = [json.loads(ln) for ln in results_p.read_text(encoding="utf-8").splitlines()]

    assert len(run_rows) == 8
    assert [r["step"] for r in run_rows] == list(range(1, 9))
    # Step 3 was rejected finish
    assert run_rows[2]["action"] == "finish" and run_rows[2]["result"]["status"] == "error"
    # All successful reads match strict target + hash schema
    for r in run_rows:
        if r["action"] == "read" and r["result"]["status"] == "ok":
            assert READ_TARGET_RE.match(r["target"])
            assert r["result"].get("hash")
    assert len(res_rows) == 1
    assert res_rows[0]["steps"] == 8
    assert res_rows[0]["metric"] == compute_repeat_reads(run_rows) == 1

    # Verify SQL TrajectoryMiner detects the repeat read hotspot
    report = TrajectoryMiner(store).analyze("V0")
    assert report.total_runs == 1
    assert report.total_repeat_reads == 1
    assert len(report.repeat_read_hotspots) == 1
    assert report.repeat_read_hotspots[0]["steps"] == [1, 2]
    store.close()


@pytest.mark.asyncio
async def test_parallel_calls_strictly_respect_limit_invariant(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _setup_mini_repo(repo)
    store = SQLiteEventStore(tmp_path / "limit.db")

    # Model emits 4 parallel reads, but limit is 2 -> MUST truncate cleanly at step 2 with stop="limit"
    scripted = ScriptedLLMProvider(
        [
            LLMResponse(
                tool_calls=[
                    ToolCall(id=f"c{i}", name="read", arguments={"path": "solver.py", "start": 1, "end": 2})
                    for i in range(4)
                ]
            )
        ]
    )
    cfg = CourseConfig(model="fake-model", params={}, limit=2, metric="repeat_reads")
    hooks = HookRegistry()
    register_default_policies(hooks, PolicyConfig())
    engine = AgentEngine(
        course_config=cfg,
        policy_config=PolicyConfig(),
        router=RoleRouter(provider=scripted, default_model=cfg.model, default_params={}),
        fs=LocalWorkspaceFS(repo),
        shell=LocalSubprocessExecutor(repo),
        symbols=CompositeSymbolExtractor(),
        tools=build_default_tool_registry(),
        hooks=hooks,
        store=store,
    )
    task = TaskSpec(instance_id="demo__limit-1", repo="demo/repo", base_commit="HEAD", problem_statement="test")
    res = await engine.run_task(task, "V0")
    assert res.stop == "limit"
    assert res.steps == cfg.limit == 2
    assert res.metric_value == 1
    store.close()


@pytest.mark.asyncio
async def test_observation_truncation_and_on_demand_read_log(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _setup_mini_repo(repo)
    # Create a 250-line file
    big_text = "\n".join(f"line_{i} = {i}" for i in range(1, 251)) + "\n"
    (repo / "big.py").write_text(big_text, encoding="utf-8", newline="\n")

    store = SQLiteEventStore(tmp_path / "trunc.db")
    p_cfg = PolicyConfig(max_output_lines=30, head_lines=10, tail_lines=10, enable_stop_gate=False)
    hooks = HookRegistry()
    register_default_policies(hooks, p_cfg)

    # First read triggers truncation; then inspect the captured event_id via read_log
    scripted = ScriptedLLMProvider(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="c1", name="read", arguments={"path": "big.py", "start": 1, "end": 250})]
            ),
            LLMResponse(
                tool_calls=[ToolCall(id="c2", name="finish", arguments={"summary": "ok"})]
            ),
        ]
    )
    cfg = CourseConfig(model="fake-model", params={}, limit=5, metric="repeat_reads")
    engine = AgentEngine(
        course_config=cfg,
        policy_config=p_cfg,
        router=RoleRouter(provider=scripted, default_model=cfg.model, default_params={}),
        fs=LocalWorkspaceFS(repo),
        shell=LocalSubprocessExecutor(repo),
        symbols=CompositeSymbolExtractor(),
        tools=build_default_tool_registry(),
        hooks=hooks,
        store=store,
    )
    task = TaskSpec(instance_id="demo__trunc-1", repo="demo/repo", base_commit="HEAD", problem_statement="test")
    res = await engine.run_task(task, "V0")
    assert res.stop == "finish"
    # Model saw truncation guidance pointing to event_id
    second_turn_tool_msg = [m for m in scripted.received_messages[1] if m.role == "tool"][0]
    assert "read_log(event_id=" in (second_turn_tool_msg.content or "")
    # Full raw output is retrievable from SQLite by event_id
    ev_id = second_turn_tool_msg.event_id
    assert ev_id is not None
    recovered, total = store.read_event_output(ev_id, 120, 125)
    assert total >= 250
    assert "line_120 = 120" in recovered
    store.close()


def test_version_materialization_applies_patch_cleanly(tmp_path: Path):
    proj = tmp_path / "proj"
    src = proj / "src"
    changes = proj / "changes"
    src.mkdir(parents=True)
    changes.mkdir(parents=True)
    # Initialize an enclosing git repo with .version_cache gitignored (regression test!)
    subprocess.run(["git", "init"], cwd=str(proj), check=True, capture_output=True)
    (proj / ".gitignore").write_text(".version_cache/\n", encoding="utf-8")
    (src / "hello.py").write_text("VALUE = 1\n", encoding="utf-8", newline="\n")
    (changes / "1.patch").write_text(
        "diff --git a/hello.py b/hello.py\n"
        "--- a/hello.py\n"
        "+++ b/hello.py\n"
        "@@ -1 +1 @@\n"
        "-VALUE = 1\n"
        "+VALUE = 2\n",
        encoding="utf-8",
        newline="\n",
    )

    v1_dir = materialize_version(proj, "V1")
    assert (v1_dir / "hello.py").read_text(encoding="utf-8").strip() == "VALUE = 2"
    # V0 original src/ must remain untouched!
    assert (src / "hello.py").read_text(encoding="utf-8").strip() == "VALUE = 1"


def test_sqlite_queue_locality_and_crash_recovery(tmp_path: Path):
    store = SQLiteEventStore(tmp_path / "queue.db")
    tasks = [
        TaskSpec(instance_id="b__2", repo="org/b", base_commit="c1", problem_statement="p", split="dev"),
        TaskSpec(instance_id="a__1", repo="org/a", base_commit="c2", problem_statement="p", split="dev"),
        TaskSpec(instance_id="a__2", repo="org/a", base_commit="c3", problem_statement="p", split="dev"),
    ]
    assert store.enqueue_tasks(tasks, "V0") == 3
    t1 = store.claim_next_task("V0", "w1")
    assert t1 is not None and t1.repo == "org/a"  # Locality groups org/a first
    # Simulate worker crash (stale_after_sec=0 recovers immediately)
    recovered = store.recover_stale_tasks("V0", stale_after_sec=-1)
    assert recovered == 1
    t_again = store.claim_next_task("V0", "w2")
    assert t_again is not None and t_again.instance_id == t1.instance_id
    store.close()


def test_compute_wasted_steps_metric():
    from agent_harness.storage.projector import compute_metric, compute_overlap_reads, compute_wasted_steps

    assert compute_wasted_steps([]) is None
    rows = [
        {"action": "read", "target": "a.py:1-100", "result": {"status": "ok", "hash": "11111111"}},
        {"action": "read", "target": "a.py:80-150", "result": {"status": "ok", "hash": "22222222"}},  # overlap +1
        {"action": "read_log", "target": "event:1:1-50", "result": {"status": "ok"}},  # read_log +1
        {"action": "run", "target": "pytest", "result": {"status": "error"}},  # error +1
        {"action": "edit", "target": "a.py", "result": {"status": "ok"}},  # resets overlap tracker for a.py
        {"action": "read", "target": "a.py:80-150", "result": {"status": "ok", "hash": "33333333"}},  # post-edit -> NOT overlap!
    ]
    assert compute_overlap_reads(rows) == 1
    assert compute_wasted_steps(rows) == 3
    assert compute_metric("wasted_steps", rows) == 3

