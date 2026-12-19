"""Official SWE-bench Docker Sandbox Manager (`--network none` + zero-leakage git purge).

Implements both `DockerWorkspaceFS` (WorkspaceFS seam) and container lifecycle management
so all file I/O, AST reads, edits, and `pytest` runs happen natively inside the Linux
SWE-bench container without overwriting pre-built C extensions or suffering Windows/WSL2
cross-filesystem I/O penalties.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import shlex
import subprocess
from pathlib import Path
from typing import AsyncIterator

from agent_harness.core.seams import SearchMatch
from agent_harness.tools.shell_provider import DockerShellExecutor
from agent_harness.types import TaskSpec


def official_swebench_image(
    instance_id: str,
    *,
    template: str = "docker.io/swebench/sweb.eval.x86_64.{key}:latest",
) -> str:
    """Resolve official SWE-bench prebuilt evaluation image tag for an instance_id."""
    key = instance_id.lower().replace("__", "_1776_")
    return template.format(key=key, instance_id=instance_id.lower())


def _docker_exec_sync(
    container: str,
    cmd: list[str],
    *,
    input_bytes: bytes | None = None,
    timeout: int = 60,
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["docker", "exec", "-i", container, *cmd],
        input=input_bytes,
        capture_output=True,
        timeout=timeout,
    )


class DockerWorkspaceFS:
    """WorkspaceFS seam operating directly inside a running Linux Docker container."""

    def __init__(self, container_name: str, workdir: str = "/testbed") -> None:
        self.container_name = container_name
        self._workdir = workdir.rstrip("/") or "/testbed"

    @property
    def root(self) -> Path:
        return Path(self._workdir)

    def normalize_rel_path(self, rel_path: str) -> str:
        cleaned = rel_path.strip().replace("\\", "/")
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        if cleaned.startswith("/") or ".." in Path(cleaned).parts:
            raise PermissionError(f"Path escapes container workspace root: {rel_path}")
        return cleaned

    def _run_py(self, script: str, payload: dict, *, timeout: int = 45) -> dict:
        proc = _docker_exec_sync(
            self.container_name,
            ["python3", "-c", script],
            input_bytes=json.dumps(payload).encode("utf-8"),
            timeout=timeout,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Docker FS op failed: {err or proc.stdout.decode('utf-8', errors='replace')[:300]}")
        return json.loads(proc.stdout.decode("utf-8", errors="replace"))

    def exists(self, rel_path: str) -> bool:
        try:
            norm = self.normalize_rel_path(rel_path)
        except PermissionError:
            return False
        res = self._run_py(
            "import json, sys; from pathlib import Path; "
            "d = json.loads(sys.stdin.read()); "
            "p = (Path(d['root']) / d['rel']).resolve(); "
            "print(json.dumps({'ok': p.is_relative_to(Path(d['root']).resolve()) and p.exists()}))",
            {"root": self._workdir, "rel": norm},
        )
        return bool(res.get("ok"))

    def read_text(self, rel_path: str) -> str:
        norm = self.normalize_rel_path(rel_path)
        res = self._run_py(
            "import json, sys; from pathlib import Path; "
            "d = json.loads(sys.stdin.read()); "
            "root = Path(d['root']).resolve(); p = (root / d['rel']).resolve(); "
            "assert p.is_relative_to(root) and p.is_file(), 'File not found'; "
            "print(json.dumps({'text': p.read_text(encoding='utf-8', errors='replace')}))",
            {"root": self._workdir, "rel": norm},
        )
        return str(res["text"])

    def read_lines(self, rel_path: str, start: int, end: int) -> tuple[list[str], int, str]:
        text = self.read_text(rel_path)
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            return ([], 0, hashlib.sha256(b"").hexdigest()[:8])
        s = max(1, int(start))
        e = min(total, max(s, int(end)))
        sliced = lines[s - 1 : e]
        digest = hashlib.sha256("\n".join(sliced).encode("utf-8")).hexdigest()[:8]
        return (sliced, total, digest)

    def write_text(self, rel_path: str, content: str) -> None:
        norm = self.normalize_rel_path(rel_path)
        self._run_py(
            "import json, sys; from pathlib import Path; "
            "d = json.loads(sys.stdin.read()); "
            "root = Path(d['root']).resolve(); p = (root / d['rel']).resolve(); "
            "assert p.is_relative_to(root), 'Path escape'; "
            "p.parent.mkdir(parents=True, exist_ok=True); "
            "p.write_text(d['content'].replace('\\r\\n', '\\n'), encoding='utf-8', newline='\\n'); "
            "print(json.dumps({'ok': True}))",
            {"root": self._workdir, "rel": norm, "content": content},
        )

    def list_files(self, subdir: str = "", limit: int = 500) -> list[str]:
        norm = self.normalize_rel_path(subdir) if subdir else ""
        res = self._run_py(
            "import json, os, sys; from pathlib import Path; "
            "d = json.loads(sys.stdin.read()); "
            "ign = {'.git','__pycache__','.pytest_cache','node_modules','.venv','build','dist'}; "
            "root = Path(d['root']).resolve(); base = (root / d['rel']).resolve() if d['rel'] else root; "
            "out = []; "
            "for dp, dns, fns in os.walk(base): "
            "  dns[:] = sorted(x for x in dns if x not in ign); "
            "  for fn in sorted(fns): "
            "    out.append((Path(dp)/fn).relative_to(root).as_posix()); "
            "    if len(out) >= d['limit']: break\n"
            "  if len(out) >= d['limit']: break\n"
            "print(json.dumps({'files': out}))",
            {"root": self._workdir, "rel": norm, "limit": limit},
        )
        return list(res["files"])

    def glob_files(self, pattern: str, *, path: str = "", limit: int = 200) -> list[str]:
        norm = self.normalize_rel_path(path) if path else ""
        res = self._run_py(
            "import fnmatch, json, os, sys; from pathlib import Path, PurePosixPath; "
            "d = json.loads(sys.stdin.read()); "
            "ign = {'.git','__pycache__','.pytest_cache','node_modules','.venv','build','dist'}; "
            "root = Path(d['root']).resolve(); base = (root / d['rel']).resolve() if d['rel'] else root; "
            "pat = d['pat'].strip().replace('\\\\', '/'); has_slash = '/' in pat; out = []; "
            "for dp, dns, fns in os.walk(base): "
            "  dns[:] = sorted(x for x in dns if x not in ign); "
            "  for fn in sorted(fns): "
            "    full = Path(dp)/fn; rb = full.relative_to(base).as_posix(); "
            "    ok = (PurePosixPath(rb).match(pat) or fnmatch.fnmatch(rb, pat) or (pat.startswith('**/') and fnmatch.fnmatch(rb, pat[3:]))) if has_slash else fnmatch.fnmatch(fn, pat); "
            "    if ok: out.append(full.relative_to(root).as_posix()); "
            "    if len(out) >= d['limit']: break\n"
            "  if len(out) >= d['limit']: break\n"
            "print(json.dumps({'files': out}))",
            {"root": self._workdir, "rel": norm, "pat": pattern, "limit": limit},
        )
        return list(res["files"])

    def search(
        self,
        query: str,
        *,
        path: str = "",
        is_regex: bool = False,
        file_glob: str = "",
        max_results: int = 80,
    ) -> list[SearchMatch]:
        norm = self.normalize_rel_path(path) if path else ""
        res = self._run_py(
            "import fnmatch, json, os, re, sys; from pathlib import Path; "
            "d = json.loads(sys.stdin.read()); "
            "ign = {'.git','__pycache__','.pytest_cache','node_modules','.venv','build','dist'}; "
            "root = Path(d['root']).resolve(); base = (root / d['rel']).resolve() if d['rel'] else root; "
            "pat = re.compile(d['q']) if d['rx'] else None; "
            "files = [base] if base.is_file() else []; "
            "if not files: "
            "  for dp, dns, fns in os.walk(base): "
            "    dns[:] = sorted(x for x in dns if x not in ign); "
            "    for fn in sorted(fns): "
            "      if d['glob'] and not fnmatch.fnmatch(fn, d['glob']): continue\n"
            "      files.append(Path(dp)/fn)\n"
            "hits = []; "
            "for fp in files: "
            "  try: "
            "    if fp.stat().st_size > 2000000: continue\n"
            "    txt = fp.read_text(encoding='utf-8', errors='ignore')\n"
            "  except OSError: continue\n"
            "  rel = fp.relative_to(root).as_posix(); "
            "  for idx, ln in enumerate(txt.splitlines(), 1): "
            "    if (pat.search(ln) if pat else (d['q'] in ln)): "
            "      hits.append({'path': rel, 'line': idx, 'text': ln.strip()[:240]}); "
            "      if len(hits) >= d['max']: break\n"
            "  if len(hits) >= d['max']: break\n"
            "print(json.dumps({'hits': hits}))",
            {
                "root": self._workdir,
                "rel": norm,
                "q": query,
                "rx": is_regex,
                "glob": file_glob,
                "max": max_results,
            },
            timeout=60,
        )
        return [SearchMatch(path=h["path"], line=int(h["line"]), text=str(h["text"])) for h in res["hits"]]

    def git_diff(self) -> str:
        script = (
            f"cd {shlex.quote(self._workdir)} && "
            "TMP_IDX=$(mktemp) && cp .git/index \"$TMP_IDX\" && "
            "GIT_INDEX_FILE=\"$TMP_IDX\" git ls-files --others --exclude-standard -z | "
            "xargs -0 -r env GIT_INDEX_FILE=\"$TMP_IDX\" git add -N -- ; "
            "GIT_INDEX_FILE=\"$TMP_IDX\" git diff --no-color; "
            "rm -f \"$TMP_IDX\""
        )
        proc = _docker_exec_sync(self.container_name, ["bash", "-lc", script], timeout=45)
        return proc.stdout.decode("utf-8", errors="replace")


class DockerSandboxManager:
    """Pulls and runs network-disabled (`--network none`), history-purged SWE-bench containers."""

    def __init__(
        self,
        *,
        image_template: str = "docker.io/swebench/sweb.eval.x86_64.{key}:latest",
        auto_prune_image: bool = False,
        workdir: str = "/testbed",
    ) -> None:
        self.image_template = image_template
        self.auto_prune_image = auto_prune_image
        self.workdir = workdir

    async def ensure_image(self, image: str) -> None:
        inspect = await asyncio.to_thread(
            subprocess.run, ["docker", "image", "inspect", image], capture_output=True
        )
        if inspect.returncode == 0:
            return
        pull = await asyncio.to_thread(
            subprocess.run,
            ["docker", "pull", image],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
        )
        if pull.returncode != 0:
            raise RuntimeError(f"docker pull {image} failed:\n{pull.stderr or pull.stdout}")

    @contextlib.asynccontextmanager
    async def session(
        self,
        task: TaskSpec,
        tag: str,
    ) -> AsyncIterator[tuple[DockerWorkspaceFS, DockerShellExecutor]]:
        image = official_swebench_image(task.instance_id, template=self.image_template)
        await self.ensure_image(image)

        safe_name = "harness_" + "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)[:60]
        await asyncio.to_thread(subprocess.run, ["docker", "rm", "-f", safe_name], capture_output=True)

        # Start strictly offline container (`--network none`)
        start = await asyncio.to_thread(
            subprocess.run,
            [
                "docker",
                "run",
                "-d",
                "--rm",
                "--network",
                "none",
                "--name",
                safe_name,
                image,
                "sleep",
                "infinity",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if start.returncode != 0:
            raise RuntimeError(f"docker run failed for {image}: {start.stderr or start.stdout}")

        try:
            # Physically purge all future git commits, branches, tags, and remotes inside container
            # while preserving prebuilt C extensions & conda env in /testbed!
            purge_script = (
                f"set -e; cd {shlex.quote(self.workdir)}; "
                f"git reset --hard {shlex.quote(task.base_commit)} >/dev/null 2>&1 || true; "
                "git remote | xargs -r -n1 git remote remove || true; "
                "git checkout --orphan _sandbox_base >/dev/null 2>&1; "
                "git config user.email sandbox@local; git config user.name Sandbox; "
                "git add -A >/dev/null 2>&1; "
                "git commit -q -m 'base snapshot'; "
                "git branch | grep -v '_sandbox_base' | xargs -r git branch -D >/dev/null 2>&1 || true; "
                "git tag | xargs -r git tag -d >/dev/null 2>&1 || true; "
                "rm -rf .git/refs/remotes .git/logs; "
                "git gc --prune=now -q >/dev/null 2>&1 || true"
            )
            await asyncio.to_thread(_docker_exec_sync, safe_name, ["bash", "-lc", purge_script], timeout=120)

            fs = DockerWorkspaceFS(safe_name, workdir=self.workdir)
            shell = DockerShellExecutor(container_name=safe_name, container_workdir=self.workdir)
            yield (fs, shell)
        finally:
            await asyncio.to_thread(subprocess.run, ["docker", "rm", "-f", safe_name], capture_output=True)
            if self.auto_prune_image:
                await asyncio.to_thread(subprocess.run, ["docker", "rmi", "-f", image], capture_output=True)
