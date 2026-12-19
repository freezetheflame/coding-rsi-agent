"""Unit tests for WorkspaceFS sandbox, AST outline, git_diff with new files, and ShellExecutor."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agent_harness.tools.ast_nav import CompositeSymbolExtractor, format_outline
from agent_harness.tools.fs_provider import LocalWorkspaceFS
from agent_harness.tools.shell_provider import LocalSubprocessExecutor


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(root), check=True, capture_output=True)
    (root / "pkg").mkdir()
    (root / "pkg" / "math_ops.py").write_text(
        "class Adder:\n    def add(self, a, b):\n        return a + b\n\ndef mul(x, y):\n    return x * y\n",
        encoding="utf-8",
        newline="\n",
    )
    subprocess.run(["git", "add", "."], cwd=str(root), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(root), check=True, capture_output=True)


def test_fs_sandbox_posix_read_and_git_diff_with_new_file(tmp_path: Path):
    _init_git_repo(tmp_path)
    fs = LocalWorkspaceFS(tmp_path)

    # Escape attempt must raise PermissionError
    with pytest.raises(PermissionError):
        fs.read_text("../outside.txt")

    # Windows-style separator normalized to POSIX
    assert fs.normalize_rel_path(r"pkg\math_ops.py") == "pkg/math_ops.py"

    lines, total, digest = fs.read_lines("pkg/math_ops.py", 1, 3)
    assert total == 6
    assert len(lines) == 3
    assert len(digest) == 8

    # Search works (rg or python fallback)
    hits = fs.search("return a + b")
    assert any(h.path == "pkg/math_ops.py" and h.line == 3 for h in hits)

    # Modify existing + create new untracked file; git_diff must include BOTH without staging
    fs.write_text("pkg/math_ops.py", "def mul(x, y):\n    return x * y + 1\n")
    fs.write_text("pkg/new_helper.py", "def helper():\n    return True\n")
    diff = fs.git_diff()
    assert "pkg/math_ops.py" in diff
    assert "pkg/new_helper.py" in diff

    # Real git index must remain clean (untracked file still untracked)
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(tmp_path), capture_output=True, text=True)
    assert "?? pkg/new_helper.py" in st.stdout


def test_ast_symbol_outline(tmp_path: Path):
    ext = CompositeSymbolExtractor()
    src = "class Calc:\n    def run(self, x):\n        return x\n\nasync def fetch(url):\n    return url\n"
    syms = ext.extract_symbols("demo.py", src)
    names = [(s.kind, s.name, s.start_line, s.end_line) for s in syms]
    assert ("class", "Calc", 1, 3) in names
    assert ("method", "run", 2, 3) in names
    assert ("async_function", "fetch", 5, 6) in names
    rendered = format_outline("demo.py", syms, 6)
    assert "[L1-3] class Calc" in rendered


@pytest.mark.asyncio
async def test_shell_executor_basic_and_timeout(tmp_path: Path):
    shell = LocalSubprocessExecutor(tmp_path)
    out = await shell.run("python -c \"print('hello_harness')\"", hard_timeout_sec=15)
    assert out.exit_code == 0 and not out.timed_out
    assert "hello_harness" in out.stdout

    # Timeout kill test
    out_to = await shell.run("python -c \"import time; time.sleep(10)\"", idle_timeout_sec=1, hard_timeout_sec=2)
    assert out_to.timed_out
    assert out_to.exit_code == -1


@pytest.mark.asyncio
async def test_safety_guard_blocks_anti_leakage_commands():
    from agent_harness.core.pipeline import HookContext, HookEvent, HookRegistry
    from agent_harness.policies import PolicyConfig, SafetyGuardPolicy
    from agent_harness.types import ConstraintLedger, TaskSpec, ToolCall

    reg = HookRegistry()
    SafetyGuardPolicy(PolicyConfig()).register(reg)
    task = TaskSpec(instance_id="t", repo="r", base_commit="HEAD", problem_statement="p")

    for bad_cmd in (
        "git fetch origin pull/1764/head:pr1764",
        "curl -s https://api.github.com/repos/pvlib/pvlib-python/pulls/1764",
        "wget https://github.com/org/repo/pull/1.patch",
        "rm -rf /",
    ):
        ctx = HookContext(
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
            tool_call=ToolCall(id="c1", name="run", arguments={"command": bad_cmd}),
        )
        res = await reg.emit(ctx)
        assert res.block, f"Expected SafetyGuard to block: {bad_cmd}"

