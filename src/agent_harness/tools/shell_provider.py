"""Cross-platform isolated ShellExecutor providers (Local process-group & Docker)."""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

from agent_harness.core.seams import CommandOutput

_PWD_MARKER = "__HARNESS_CWD_MARKER_9F3A__"


def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    if proc.pid is None or proc.returncode is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            capture_output=True,
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass


class LocalSubprocessExecutor:
    """Isolated process-group command runner with dual timeout (idle + hard) & CWD tracking."""

    def __init__(self, workspace_root: str | Path, extra_env: dict[str, str] | None = None) -> None:
        self._root = Path(workspace_root).resolve()
        self._cwd = self._root
        self._env = dict(os.environ)
        # Prevent interactive pagers or prompts from hanging tests/git
        self._env["GIT_PAGER"] = "cat"
        self._env["PAGER"] = "cat"
        self._env["PYTHONUNBUFFERED"] = "1"
        if extra_env:
            self._env.update(extra_env)

    @property
    def cwd(self) -> str:
        try:
            rel = self._cwd.relative_to(self._root).as_posix()
            return "." if rel == "." else rel
        except ValueError:
            return "."

    async def run(
        self,
        command: str,
        *,
        idle_timeout_sec: int = 45,
        hard_timeout_sec: int = 120,
        max_output_bytes: int = 2_000_000,
        on_output: Callable[[str, str], None] | None = None,
    ) -> CommandOutput:
        t0 = time.monotonic()
        is_win = sys.platform == "win32"

        if is_win:
            # Handle simple leading `cd <dir>` cleanly on Windows without shell marker quirks
            wrapped_cmd = command
            proc = await asyncio.create_subprocess_shell(
                wrapped_cmd,
                cwd=str(self._cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._env,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
            )
        else:
            wrapped_cmd = f"{command}\n__ec=$?\nprintf '\\n{_PWD_MARKER}%s\\n' \"$PWD\"\nexit $__ec"
            proc = await asyncio.create_subprocess_exec(
                "bash",
                "-c",
                wrapped_cmd,
                cwd=str(self._cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=self._env,
                start_new_session=True,
            )

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        truncated = False
        last_activity = time.monotonic()
        timed_out = False
        timeout_kind = ""

        async def _drain(stream: asyncio.StreamReader | None, target: bytearray, stream_name: str) -> None:
            nonlocal last_activity, truncated
            if stream is None:
                return
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                last_activity = time.monotonic()
                if on_output is not None:
                    text_chunk = chunk.decode("utf-8", errors="replace")
                    if _PWD_MARKER not in text_chunk:
                        try:
                            on_output(stream_name, text_chunk)
                        except Exception:
                            pass
                remaining = max_output_bytes - (len(stdout_buf) + len(stderr_buf))
                if remaining > 0:
                    target.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        truncated = True
                else:
                    truncated = True

        drain_tasks = [
            asyncio.create_task(_drain(proc.stdout, stdout_buf, "stdout")),
            asyncio.create_task(_drain(proc.stderr, stderr_buf, "stderr")),
        ]
        wait_task = asyncio.create_task(proc.wait())

        try:
            while not wait_task.done():
                now = time.monotonic()
                if now - t0 >= hard_timeout_sec:
                    timed_out = True
                    timeout_kind = "hard"
                    _kill_process_tree(proc)
                    break
                if now - last_activity >= idle_timeout_sec:
                    timed_out = True
                    timeout_kind = "idle"
                    _kill_process_tree(proc)
                    break
                await asyncio.sleep(0.1)
            await asyncio.wait_for(asyncio.gather(wait_task, *drain_tasks, return_exceptions=True), timeout=5.0)
        except asyncio.TimeoutError:
            _kill_process_tree(proc)
            for dt in drain_tasks:
                dt.cancel()

        stdout_text = stdout_buf.decode("utf-8", errors="replace")
        stderr_text = stderr_buf.decode("utf-8", errors="replace")

        # Update persistent CWD if emitted inside workspace
        if not is_win and _PWD_MARKER in stdout_text:
            before, after = stdout_text.rsplit(_PWD_MARKER, 1)
            new_pwd = after.strip().splitlines()[0] if after.strip() else ""
            stdout_text = before.rstrip("\n")
            if new_pwd:
                cand = Path(new_pwd).resolve()
                if cand.is_dir() and cand.is_relative_to(self._root):
                    self._cwd = cand

        return CommandOutput(
            exit_code=-1 if timed_out else int(proc.returncode if proc.returncode is not None else -1),
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
            timeout_kind=timeout_kind,
            truncated=truncated,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )

    async def close(self) -> None:
        return None


class DockerShellExecutor:
    """Docker container-backed ShellExecutor sharing the identical ShellExecutor seam."""

    def __init__(
        self,
        *,
        container_name: str,
        container_workdir: str = "/testbed",
    ) -> None:
        self.container_name = container_name
        self._root_workdir = container_workdir.rstrip("/") or "/testbed"
        self._cwd = self._root_workdir

    @property
    def cwd(self) -> str:
        if self._cwd == self._root_workdir:
            return "."
        if self._cwd.startswith(self._root_workdir + "/"):
            return self._cwd[len(self._root_workdir) + 1 :]
        return self._cwd

    async def run(
        self,
        command: str,
        *,
        idle_timeout_sec: int = 45,
        hard_timeout_sec: int = 120,
        max_output_bytes: int = 2_000_000,
        on_output: Callable[[str, str], None] | None = None,
    ) -> CommandOutput:
        t0 = time.monotonic()
        wrapped = (
            f"cd {shlex.quote(self._cwd)} && {command}\n"
            f"__ec=$?\n"
            f"printf '\\n{_PWD_MARKER}%s\\n' \"$PWD\"\n"
            f"exit $__ec"
        )
        proc = await asyncio.create_subprocess_exec(
            "docker",
            "exec",
            self.container_name,
            "bash",
            "-lc",
            wrapped,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        stdout_buf = bytearray()
        stderr_buf = bytearray()
        truncated = False
        last_activity = time.monotonic()
        timed_out = False
        timeout_kind = ""

        async def _drain(stream: asyncio.StreamReader | None, target: bytearray, stream_name: str) -> None:
            nonlocal last_activity, truncated
            if stream is None:
                return
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    break
                last_activity = time.monotonic()
                if on_output is not None:
                    text_chunk = chunk.decode("utf-8", errors="replace")
                    if _PWD_MARKER not in text_chunk:
                        try:
                            on_output(stream_name, text_chunk)
                        except Exception:
                            pass
                remaining = max_output_bytes - (len(stdout_buf) + len(stderr_buf))
                if remaining > 0:
                    target.extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        truncated = True
                else:
                    truncated = True

        drain_tasks = [
            asyncio.create_task(_drain(proc.stdout, stdout_buf, "stdout")),
            asyncio.create_task(_drain(proc.stderr, stderr_buf, "stderr")),
        ]
        wait_task = asyncio.create_task(proc.wait())

        try:
            while not wait_task.done():
                now = time.monotonic()
                if now - t0 >= hard_timeout_sec:
                    timed_out = True
                    timeout_kind = "hard"
                    proc.kill()
                    break
                if now - last_activity >= idle_timeout_sec:
                    timed_out = True
                    timeout_kind = "idle"
                    proc.kill()
                    break
                await asyncio.sleep(0.1)
            await asyncio.wait_for(asyncio.gather(wait_task, *drain_tasks, return_exceptions=True), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            for dt in drain_tasks:
                dt.cancel()

        stdout_text = stdout_buf.decode("utf-8", errors="replace")
        stderr_text = stderr_buf.decode("utf-8", errors="replace")
        if _PWD_MARKER in stdout_text:
            before, after = stdout_text.rsplit(_PWD_MARKER, 1)
            new_pwd = after.strip().splitlines()[0] if after.strip() else ""
            stdout_text = before.rstrip("\n")
            if new_pwd and new_pwd.startswith(self._root_workdir):
                self._cwd = new_pwd

        return CommandOutput(
            exit_code=-1 if timed_out else int(proc.returncode if proc.returncode is not None else -1),
            stdout=stdout_text,
            stderr=stderr_text,
            timed_out=timed_out,
            timeout_kind=timeout_kind,
            truncated=truncated,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )

    async def close(self) -> None:
        return None
