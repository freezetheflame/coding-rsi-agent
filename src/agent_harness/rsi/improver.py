"""Self-Hosting Recursive Self-Improvement (`improve`) function.

Feeds SQLite diagnostic reports and a clean git copy of the current framework `src/`
back into the Agent Harness itself, allowing the agent to diagnose systemic flaws,
patch its own policies/harness code, verify via Gate 1 (pytest), and emit a clean
git diff patch (`changes/1.patch` or `changes/2.patch`) + `changes.jsonl` draft.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_harness.config import CourseConfig, RuntimeEnv
from agent_harness.core.engine import AgentEngine
from agent_harness.core.pipeline import HookRegistry
from agent_harness.core.versioning import materialize_version
from agent_harness.llm.gateway import UnifiedLLMGateway
from agent_harness.llm.router import RoleRouter
from agent_harness.policies import PolicyConfig, register_default_policies
from agent_harness.rsi.miner import DiagnosticReport, TrajectoryMiner
from agent_harness.rsi.verifier import GateResult, TwoSpeedVerifier
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.tools.ast_nav import CompositeSymbolExtractor
from agent_harness.tools.builtin import build_default_tool_registry
from agent_harness.tools.fs_provider import LocalWorkspaceFS
from agent_harness.tools.shell_provider import LocalSubprocessExecutor
from agent_harness.types import TaskSpec, VersionTag


@dataclass
class ImproveOutcome:
    round_id: int
    source_version: VersionTag
    patch_path: Path
    patch_diff: str
    gate1: GateResult
    diagnostic_markdown: str
    change_record_draft: dict[str, Any]


def _init_temp_git_repo(src_dir: Path, work_dir: Path) -> None:
    shutil.copytree(
        src_dir,
        work_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"),
    )
    (work_dir / ".gitignore").write_text("__pycache__/\n*.py[cod]\n.pytest_cache/\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "init"], cwd=str(work_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "rsi-agent@local"],
        cwd=str(work_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "RSI Agent"],
        cwd=str(work_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=str(work_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "base harness snapshot"],
        cwd=str(work_dir),
        check=True,
        capture_output=True,
    )


def _build_rsi_prompt(
    *,
    round_id: int,
    source_version: VersionTag,
    report: DiagnosticReport,
    course_config: CourseConfig,
    rsi_step_limit: int,
) -> str:
    return f"""\
You are performing Recursive Self-Improvement (RSI) Round {round_id} on your own Agent Harness codebase (currently version {source_version}).

Your workspace root IS the `src/` directory of the harness itself (`agent_harness/...`).
All edits you make will be exported as `changes/{round_id}.patch` (applied relative to `src/`).

## Codebase Map (Read ONLY what you need to save steps!)
- `agent_harness/policies/defaults.py` — `PolicyConfig` thresholds
- `agent_harness/policies/context_builder.py` — `SYSTEM_PROMPT`, `build_context`, budget notices, compaction
- `agent_harness/policies/observation.py` — tool output truncation & `read_log` guidance
- `agent_harness/policies/stall_guard.py` — repetition / overlap / error steering via `pending_tail_notices`
- `agent_harness/policies/stop_gate.py` — `finish` completion gate
- `agent_harness/policies/safety_guard.py` — command safety rules
- `agent_harness/tools/builtin.py` — tool implementations (`read`, `edit`, `run`, `read_log`, etc.)
- `agent_harness/tools/fs_provider.py` — `LocalWorkspaceFS` file read/write/search/git_diff

## Pacing Requirement (CRITICAL)
- You have **{rsi_step_limit} total action steps** for this self-improvement task.
- Spend **at most 8-10 steps** reading ONLY the relevant files above in parallel.
- Call `plan` by step 12, apply ALL planned `edit`(s) by step 25, verify with `python -m py_compile ...` via `run`, and call `finish` cleanly so your patch is 100% complete!

## Hard Invariants (NEVER Break These!)
1. Preserve 100% compatibility with `config.json` (`model`, `params`, `limit`, `metric`).
2. Preserve strict `runs.jsonl` projection invariants:
   - Continuous 1-based `step` numbering.
   - Every successful `read` MUST keep `target = "<posix_rel_path>:<start>-<end>"` and `result.hash = <sha256[:8]>`.
   - `stop == "limit"` MUST correspond to `steps == limit`.
3. Keep modifications focused, clean, modular, and localized primarily inside `agent_harness/policies/` (or tightly scoped helper modules in `agent_harness/tools/`) so the patch is readable, explainable, and passes the full `pytest` unit test suite.
4. Keep Prefix-Cache friendliness intact: never mutate earlier system prompt bytes mid-window; inject dynamic context as trailing notices or at compaction boundaries.
5. After editing, verify syntax cleanly. Do NOT leave untracked temporary files in the workspace.

## Shared Config Context
```json
{json.dumps(course_config.to_dict(), indent=2)}
```

## Empirical Diagnostic Report from {source_version} Runs
{report.to_markdown()}

## Your Task
1. Review the diagnostic report above and quickly inspect the relevant files under `agent_harness/policies/` (and `agent_harness/tools/` if relevant).
2. Choose **1-2 closely connected highest-leverage root causes** directly evidenced by the logs above that will substantially reduce `{course_config.metric}` while improving clean `finish` completion rate and patch quality (without breaking any existing unit tests!).
3. Call `plan` citing concrete `[task_id, step]` evidence and exact files/functions to modify.
4. Implement the improvement cleanly using `edit`.
5. Run quick syntax verification via `run`, then call `finish` with a concise 1-2 sentence summary of the exact rule/function changed.
"""


async def improve(
    *,
    project_root: str | Path,
    db_path: str | Path,
    round_id: int,
    source_version: VersionTag,
    course_config: CourseConfig,
    runtime_env: RuntimeEnv,
    patch_out: str | Path,
    rsi_step_limit: int = 25,
) -> ImproveOutcome:
    """Execute one full Self-Hosting RSI round on an isolated copy of the current framework."""
    root = Path(project_root).resolve()
    store = SQLiteEventStore(db_path)
    miner = TrajectoryMiner(store)
    report = miner.analyze(source_version)

    # Materialize source_version (`src/` for V0, `src/ + 1.patch` for V1)
    base_src = materialize_version(root, source_version)

    with tempfile.TemporaryDirectory(prefix=f"rsi_round_{round_id}_") as tmp:
        work_src = Path(tmp) / "src"
        _init_temp_git_repo(base_src, work_src)

        rsi_task = TaskSpec(
            instance_id=f"rsi_round_{round_id}_{source_version}",
            repo="self/agent_harness",
            base_commit="HEAD",
            problem_statement=_build_rsi_prompt(
                round_id=round_id,
                source_version=source_version,
                report=report,
                course_config=course_config,
                rsi_step_limit=rsi_step_limit,
            ),
            split="rsi",
        )

        # Configure self-hosting agent pointed at work_src
        rsi_course_cfg = CourseConfig(
            model=course_config.model,
            params=course_config.params,
            limit=rsi_step_limit,
            metric=course_config.metric,
        )
        rsi_policy_cfg = PolicyConfig(
            require_non_empty_diff=True,
            require_post_edit_verification=False,  # Gate 1 runs full pytest immediately after
        )
        hooks = HookRegistry()
        register_default_policies(hooks, rsi_policy_cfg)
        fs = LocalWorkspaceFS(work_src)
        shell = LocalSubprocessExecutor(work_src)
        symbols = CompositeSymbolExtractor()
        tools = build_default_tool_registry(enable_explorer=False)
        gateway = UnifiedLLMGateway(
            api_key=runtime_env.api_key,
            base_url=runtime_env.base_url,
            rpm_override=runtime_env.rpm_limit,
            concurrency_override=1,
        )
        router = RoleRouter(
            provider=gateway,
            default_model=course_config.model,
            default_params=course_config.params,
            strict_single_model=True,
        )
        out_path = Path(patch_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rsi_db = Path(db_path).resolve().parent / f"rsi_round_{round_id}.db"
        if rsi_db.exists():
            rsi_db.unlink()
        rsi_store = SQLiteEventStore(rsi_db)
        engine = AgentEngine(
            course_config=rsi_course_cfg,
            policy_config=rsi_policy_cfg,
            router=router,
            fs=fs,
            shell=shell,
            symbols=symbols,
            tools=tools,
            hooks=hooks,
            store=rsi_store,
        )

        try:
            run_res = await engine.run_task(
                rsi_task,
                source_version,
                task_timeout_sec=600,
                mark_official=False,
            )
            patch_diff = fs.git_diff()
            # Extract finish summary if agent finished cleanly
            finish_summary = ""
            for ev in rsi_store.get_step_events(run_res.run_id):
                if ev["action"] == "finish" and ev["status"] == "ok":
                    finish_summary = str(json.loads(ev.get("payload_json") or "{}").get("summary") or "")
        finally:
            await shell.close()
            await gateway.close()
            rsi_store.close()

        # Run Gate 1 (clean finish + non-empty patch + full pytest invariant suite)
        if not patch_diff.strip():
            gate1 = GateResult(
                passed=False,
                gate_name="gate1_unit_invariants",
                summary="Rejected: RSI agent produced an empty patch (0 bytes).",
            )
        elif run_res.stop != "finish":
            gate1 = GateResult(
                passed=False,
                gate_name="gate1_unit_invariants",
                summary=f"Rejected: RSI agent did not finish cleanly (stop={run_res.stop}, steps={run_res.steps}); patch may be partial.",
            )
        else:
            verifier = TwoSpeedVerifier(root)
            gate1 = verifier.run_gate1_unit_invariants(work_src)

    # Save patch even for human inspection, flagging gate status clearly
    out_path.write_text(patch_diff, encoding="utf-8", newline="\n")

    # Build draft changes.jsonl entry with exact evidence pointer from report
    before_ref = ["", 1]
    if report.overlap_read_hotspots:
        h0 = report.overlap_read_hotspots[0]
        before_ref = [h0["task_id"], h0["steps"][0]]
    elif report.repeat_read_hotspots:
        h0 = report.repeat_read_hotspots[0]
        before_ref = [h0["task_id"], h0["steps"][1] if len(h0["steps"]) > 1 else h0["steps"][0]]
    elif report.representative_traces:
        t0 = report.representative_traces[0]
        before_ref = [t0["task_id"], t0["steps_excerpt"][0]["step"] if t0["steps_excerpt"] else 1]

    draft = {
        "round": round_id,
        "problem": f"[Review/refine from diagnostic report for {source_version}]",
        "change": (finish_summary or run_res.error_message or "See generated patch diff in changes/")[:400],
        "before": before_ref,
        "after": ["<fill_after_running_next_version>", 1],
    }
    store.close()
    return ImproveOutcome(
        round_id=round_id,
        source_version=source_version,
        patch_path=out_path,
        patch_diff=patch_diff,
        gate1=gate1,
        diagnostic_markdown=report.to_markdown(),
        change_record_draft=draft,
    )
