"""Unit tests for glob, find_symbol, CheckpointManager, AGENTS.md loader, PermissionPolicy, and InteractiveSession."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console

from agent_harness.cli.commands import expand_at_mentions, handle_slash_command
from agent_harness.core.pipeline import HookContext, HookEvent, HookRegistry
from agent_harness.core.session import InteractiveSession, SessionCallbacks
from agent_harness.llm.router import RoleRouter
from agent_harness.policies import PolicyConfig, SafetyGuardPolicy
from agent_harness.policies.instructions import discover_instructions, render_instructions_block
from agent_harness.policies.permission_guard import PermissionPolicy
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.tools.ast_nav import CompositeSymbolExtractor, find_symbol_cross_file
from agent_harness.tools.checkpoint import CheckpointManager
from agent_harness.tools.fs_provider import LocalWorkspaceFS
from agent_harness.types import ConstraintLedger, LLMMessage, LLMResponse, ModelRole, TaskSpec, TokenUsage, ToolCall


def _init_demo_repo(root: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(root), check=True, capture_output=True)
    (root / "src_pkg").mkdir()
    (root / "tests").mkdir()
    (root / "src_pkg" / "core.py").write_text(
        "def compute_score(x, scale=1):\n    return x * scale\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "src_pkg" / "caller.py").write_text(
        "from src_pkg.core import compute_score\n\ndef run():\n    return compute_score(5, scale=2)\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "tests" / "test_core.py").write_text(
        "from src_pkg.core import compute_score\n\ndef test_it():\n    assert compute_score(3) == 3\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "AGENTS.md").write_text("# Repo Guide\nRun pytest before committing.\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, capture_output=True)


def test_glob_and_cross_file_find_symbol(tmp_path: Path):
    _init_demo_repo(tmp_path)
    fs = LocalWorkspaceFS(tmp_path)
    ext = CompositeSymbolExtractor()

    test_files = fs.glob_files("**/test_*.py")
    assert test_files == ["tests/test_core.py"]

    all_py = fs.glob_files("*.py")
    assert sorted(all_py) == ["src_pkg/caller.py", "src_pkg/core.py", "tests/test_core.py"]

    report = find_symbol_cross_file(fs=fs, extractor=ext, symbol_name="compute_score")
    assert "Definitions (1):" in report
    assert "src_pkg/core.py:L1-2" in report
    assert "src_pkg/caller.py:4:" in report
    assert "tests/test_core.py:4:" in report


def test_checkpoint_manager_undo_edit_and_new_file(tmp_path: Path):
    _init_demo_repo(tmp_path)
    cp = CheckpointManager(tmp_path)
    fs = LocalWorkspaceFS(tmp_path)

    # 1. Edit existing file
    cp.record_before_edit(step=1, rel_path="src_pkg/core.py")
    fs.write_text("src_pkg/core.py", "def compute_score(x):\n    return 999\n")

    # 2. Create brand new file
    cp.record_before_edit(step=2, rel_path="src_pkg/extra.py")
    fs.write_text("src_pkg/extra.py", "EXTRA = True\n")
    assert cp.count() == 2

    # First undo removes newly created file
    u1 = cp.undo()
    assert u1.ok and not (tmp_path / "src_pkg" / "extra.py").exists()

    # Second undo restores original content
    u2 = cp.undo()
    assert u2.ok and "scale=1" in (tmp_path / "src_pkg" / "core.py").read_text(encoding="utf-8")

    # Third undo reports empty stack
    assert not cp.undo().ok


def test_hierarchical_instructions_discovery_and_budget(tmp_path: Path):
    fake_home = tmp_path / "home"
    (fake_home / ".agent-harness").mkdir(parents=True)
    (fake_home / ".agent-harness" / "AGENTS.md").write_text("Global user rule.", encoding="utf-8")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "AGENTS.md").write_text("Project rule.\n" + ("x" * 2000), encoding="utf-8")

    items = discover_instructions(repo, user_home=fake_home, max_total_chars=600)
    assert [i.scope for i in items] == ["user", "project"]
    assert items[1].truncated
    rendered = render_instructions_block(items)
    assert "Global user rule." in rendered
    assert "Project rule." in rendered


@pytest.mark.asyncio
async def test_permission_policy_modes_and_safety_precedence():
    reg = HookRegistry()
    SafetyGuardPolicy(PolicyConfig()).register(reg)

    ask_calls: list[str] = []
    decisions = ["deny", "always"]

    def confirm(tc: ToolCall):
        ask_calls.append(tc.name)
        return decisions.pop(0)  # type: ignore[return-value]

    perm = PermissionPolicy(mode="plan", confirm_fn=confirm)
    perm.register(reg)
    task = TaskSpec(instance_id="t", repo="r", base_commit="HEAD", problem_statement="")

    def _ctx(name: str, args: dict[str, Any]) -> HookContext:
        return HookContext(
            event=HookEvent.TOOL_PRE_EXEC,
            run_id="r1",
            task=task,
            version="V0",
            step=1,
            limit=10,
            ledger=ConstraintLedger(),
            history=[],
            tools_schema=[],
            state={},
            tool_call=ToolCall(id="c1", name=name, arguments=args),
        )

    # plan mode blocks edit, allows glob
    assert (await reg.emit(_ctx("edit", {"path": "a.py"}))).block
    assert not (await reg.emit(_ctx("glob", {"pattern": "*.py"}))).block

    # ask mode: 1st call denied, 2nd call "always", 3rd call auto-allowed without prompting
    perm.set_mode("ask")
    assert (await reg.emit(_ctx("edit", {"path": "a.py"}))).block
    assert not (await reg.emit(_ctx("edit", {"path": "a.py"}))).block
    assert not (await reg.emit(_ctx("edit", {"path": "b.py"}))).block
    assert len(ask_calls) == 2

    # auto mode allows normal run, but SafetyGuard (priority 10) STILL blocks destructive commands
    perm.set_mode("auto")
    assert not (await reg.emit(_ctx("run", {"command": "pytest"}))).block
    assert (await reg.emit(_ctx("run", {"command": "rm -rf /"}))).block


class _StreamingFakeProvider:
    def __init__(self, script: list[LLMResponse]) -> None:
        self.script = list(script)

    async def complete(
        self,
        *,
        messages: list[LLMMessage],
        tools: list[dict[str, Any]],
        model: str,
        params: dict[str, Any],
        role: ModelRole = "solver",
        on_delta=None,
    ) -> LLMResponse:
        resp = self.script.pop(0)
        if on_delta:
            if resp.reasoning_content:
                on_delta("reasoning", resp.reasoning_content)
            if resp.content:
                on_delta("content", resp.content)
        return resp


@pytest.mark.asyncio
async def test_interactive_session_lifecycle_resume_fork_rollback_compact_and_commands(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _init_demo_repo(repo)
    store = SQLiteEventStore(tmp_path / "chat.db")

    provider = _StreamingFakeProvider(
        [
            # Turn 1: call edit tool, then reply
            LLMResponse(
                reasoning_content="Need to edit core.py",
                tool_calls=[
                    ToolCall(
                        id="tc1",
                        name="edit",
                        arguments={
                            "path": "src_pkg/core.py",
                            "old_str": "return x * scale",
                            "new_str": "return (x * scale) + 1",
                        },
                    )
                ],
                usage=TokenUsage(prompt_tokens=300, cached_tokens=0, completion_tokens=40, total_tokens=340),
            ),
            LLMResponse(
                content="Updated `src_pkg/core.py`.",
                usage=TokenUsage(prompt_tokens=400, cached_tokens=300, completion_tokens=20, total_tokens=420),
            ),
            # Turn 2: simple text reply
            LLMResponse(
                content="Second turn reply.",
                usage=TokenUsage(prompt_tokens=450, cached_tokens=380, completion_tokens=15, total_tokens=465),
            ),
        ]
    )

    deltas: list[tuple[str, str]] = []
    router = RoleRouter(provider=provider, default_model="qoder-cn/dmodel", default_params={"protocol": "chat_completions"})
    session = InteractiveSession(
        workspace_root=repo,
        router=router,
        store=store,
        permission_mode="auto",
        callbacks=SessionCallbacks(on_llm_delta=lambda k, c: deltas.append((k, c))),
    )

    # Project AGENTS.md auto-loaded
    assert any(i.path.name == "AGENTS.md" for i in session.loaded_instructions)

    # @mention expansion works
    expanded, attached = expand_at_mentions("Check @src_pkg/core.py please", session)
    assert attached == ["src_pkg/core.py"]
    assert "<attached_file path=\"src_pkg/core.py\"" in expanded

    # Turn 1 edits file and creates undo checkpoint
    out1 = await session.send_turn(expanded)
    assert not out1.error and out1.tool_steps == 1
    assert any(k == "reasoning" for k, _ in deltas)
    assert session.checkpoint.count() == 1
    assert "+ 1" in (repo / "src_pkg" / "core.py").read_text(encoding="utf-8")

    # Turn 2
    out2 = await session.send_turn("Follow-up question")
    assert out2.assistant_text == "Second turn reply."
    orig_id = session.run_id
    orig_msg_count = len(session.history)

    # Fork creates independent branch with full history
    fork_id = session.fork_session()
    assert fork_id != orig_id
    assert len(session.history) == orig_msg_count

    # Rollback drops last turn on fork
    ok_rb, _ = session.rollback(1)
    assert ok_rb and len(session.history) < orig_msg_count

    # Resume restores original untouched session from SQLite
    ok_res, _ = session.resume_session(orig_id)
    assert ok_res and len(session.history) == orig_msg_count

    # Manual compact works when history has enough turns
    ok_cmp, _ = session.manual_compact()
    assert ok_cmp

    # Slash commands exercise without crashing
    console = Console(record=True)
    ui_state: dict[str, Any] = {"show_thinking": True}
    for cmd in ("/help", "/stats", "/tools", "/sessions", "/diff", "/plan", "/mode plan", "/protocol responses", "/thinking off", "/undo"):
        res = handle_slash_command(cmd, session=session, console=console, ui_state=ui_state)
        assert res.handled and not res.should_exit

    # /undo restored original file content!
    assert "+ 1" not in (repo / "src_pkg" / "core.py").read_text(encoding="utf-8")
    assert session.permission.mode == "plan"
    assert session.router.default_params["protocol"] == "responses"
    assert ui_state["show_thinking"] is False

    await session.close()
    store.close()
