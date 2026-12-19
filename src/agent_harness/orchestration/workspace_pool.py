"""Bare-repo cache + git worktree pool for millisecond isolated SWE-bench checkouts."""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import subprocess
from pathlib import Path
from typing import AsyncIterator

from agent_harness.types import TaskSpec


def _run_git(args: list[str], cwd: Path | None = None, timeout: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


class WorkspacePool:
    """Manages bare git clones and ephemeral per-run git worktrees."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir).resolve()
        self.repos_dir = self.data_dir / "repos"
        self.worktrees_dir = self.data_dir / "worktrees"
        self.repos_dir.mkdir(parents=True, exist_ok=True)
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)
        self._repo_locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, repo: str) -> asyncio.Lock:
        if repo not in self._repo_locks:
            self._repo_locks[repo] = asyncio.Lock()
        return self._repo_locks[repo]

    def bare_repo_path(self, repo: str) -> Path:
        safe = repo.replace("/", "__")
        return self.repos_dir / f"{safe}.git"

    async def ensure_repo_and_commit(self, repo: str, base_commit: str) -> Path:
        """Ensure bare repo exists locally and contains `base_commit`."""
        bare = self.bare_repo_path(repo)
        async with self._lock_for(repo):
            if not bare.exists():
                url = f"https://github.com/{repo}.git"
                proc = await asyncio.to_thread(
                    _run_git,
                    ["clone", "--bare", url, str(bare)],
                    None,
                    600,
                )
                if proc.returncode != 0:
                    if bare.exists():
                        shutil.rmtree(bare, ignore_errors=True)
                    raise RuntimeError(f"git clone --bare {url} failed:\n{proc.stderr or proc.stdout}")

            # Verify commit exists; fetch if needed
            chk = await asyncio.to_thread(
                _run_git,
                ["cat-file", "-e", f"{base_commit}^{{commit}}"],
                bare,
                30,
            )
            if chk.returncode != 0:
                fetch = await asyncio.to_thread(
                    _run_git,
                    ["fetch", "origin", base_commit, "--depth=1"],
                    bare,
                    300,
                )
                if fetch.returncode != 0:
                    # Fallback to full fetch if server disallows direct commit fetch
                    fetch2 = await asyncio.to_thread(
                        _run_git,
                        ["fetch", "--all", "--tags"],
                        bare,
                        600,
                    )
                    if fetch2.returncode != 0:
                        raise RuntimeError(
                            f"Could not fetch commit {base_commit} for {repo}:\n{fetch2.stderr}"
                        )
        return bare

    @contextlib.asynccontextmanager
    async def checkout(self, task: TaskSpec, tag: str) -> AsyncIterator[Path]:
        """Export a leak-free single-commit snapshot at task.base_commit (zero future history/remotes)."""
        import io
        import tarfile

        bare = await self.ensure_repo_and_commit(task.repo, task.base_commit)
        safe_tag = "".join(c if c.isalnum() or c in "-_." else "_" for c in tag)[:80]
        snap_path = self.worktrees_dir / safe_tag

        def _materialize_snapshot() -> None:
            if snap_path.exists():
                shutil.rmtree(snap_path, ignore_errors=True)
            snap_path.mkdir(parents=True, exist_ok=True)
            # Stream exact tree at base_commit via git archive (fast, zero git history leakage)
            proc = subprocess.run(
                ["git", "archive", "--format=tar", task.base_commit],
                cwd=str(bare),
                capture_output=True,
                timeout=120,
            )
            if proc.returncode != 0:
                err = proc.stderr.decode("utf-8", errors="replace")
                raise RuntimeError(f"git archive failed for {task.instance_id} ({task.base_commit}): {err}")
            with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:") as tf:
                tf.extractall(path=snap_path)
            # Initialize an isolated single-commit git repo with NO remotes, NO branches, NO future commits
            _run_git(["init", "-q"], snap_path, 30)
            _run_git(["config", "core.autocrlf", "false"], snap_path, 15)
            _run_git(["config", "user.email", "sandbox@local"], snap_path, 15)
            _run_git(["config", "user.name", "Sandbox"], snap_path, 15)
            _run_git(["add", "-A"], snap_path, 60)
            _run_git(["commit", "-q", "-m", f"base snapshot {task.base_commit[:12]}"], snap_path, 60)

        async with self._lock_for(task.repo):
            await asyncio.to_thread(_materialize_snapshot)

        try:
            yield snap_path
        finally:
            await asyncio.to_thread(shutil.rmtree, snap_path, True)
