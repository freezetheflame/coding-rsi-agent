"""Sandboxed WorkspaceFS implementation with POSIX paths, rg search, and clean git diff."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from agent_harness.core.seams import SearchMatch

IGNORED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        ".venv",
        "venv",
        ".tox",
        "build",
        "dist",
    }
)


class LocalWorkspaceFS:
    """Repository filesystem seam strictly sandboxed to `root`."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()
        if not self._root.is_dir():
            raise FileNotFoundError(f"Workspace root does not exist: {self._root}")
        self._rg_bin = shutil.which("rg")

    @property
    def root(self) -> Path:
        return self._root

    def _resolve_safe(self, rel_path: str) -> Path:
        cleaned = rel_path.strip().replace("\\", "/")
        if cleaned.startswith("./"):
            cleaned = cleaned[2:]
        candidate = (self._root / cleaned).resolve()
        if not candidate.is_relative_to(self._root):
            raise PermissionError(f"Path escapes workspace root: {rel_path}")
        return candidate

    def normalize_rel_path(self, rel_path: str) -> str:
        resolved = self._resolve_safe(rel_path)
        return resolved.relative_to(self._root).as_posix()

    def exists(self, rel_path: str) -> bool:
        try:
            return self._resolve_safe(rel_path).exists()
        except PermissionError:
            return False

    def read_text(self, rel_path: str) -> str:
        target = self._resolve_safe(rel_path)
        if not target.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        return target.read_text(encoding="utf-8", errors="replace")

    def read_lines(self, rel_path: str, start: int, end: int) -> tuple[list[str], int, str]:
        """Read 1-indexed inclusive [start, end] lines and compute sha256[:8] content hash."""
        text = self.read_text(rel_path)
        lines = text.splitlines()
        total = len(lines)
        if total == 0:
            empty_hash = hashlib.sha256(b"").hexdigest()[:8]
            return ([], 0, empty_hash)
        s = max(1, int(start))
        e = min(total, max(s, int(end)))
        sliced = lines[s - 1 : e]
        joined = "\n".join(sliced)
        digest = hashlib.sha256(joined.encode("utf-8")).hexdigest()[:8]
        return (sliced, total, digest)

    def write_text(self, rel_path: str, content: str) -> None:
        target = self._resolve_safe(rel_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Enforce LF line endings for clean cross-platform SWE-bench diffs
        normalized = content.replace("\r\n", "\n")
        target.write_text(normalized, encoding="utf-8", newline="\n")

    def list_files(self, subdir: str = "", limit: int = 500) -> list[str]:
        base = self._resolve_safe(subdir) if subdir else self._root
        if not base.is_dir():
            raise FileNotFoundError(f"Directory not found: {subdir}")
        out: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                out.append(full.relative_to(self._root).as_posix())
                if len(out) >= limit:
                    return out
        return out

    def glob_files(self, pattern: str, *, path: str = "", limit: int = 200) -> list[str]:
        """Match repository files against a glob pattern (e.g. '**/test_*.py', '*.toml')."""
        import fnmatch
        from pathlib import PurePosixPath

        pat = pattern.strip().replace("\\", "/")
        if not pat:
            return self.list_files(path, limit=limit)
        base = self._resolve_safe(path) if path else self._root
        if not base.is_dir():
            raise FileNotFoundError(f"Directory not found: {path}")

        has_slash = "/" in pat
        out: list[str] = []
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                rel_from_base = full.relative_to(base).as_posix()
                rel_from_root = full.relative_to(self._root).as_posix()
                matched = False
                if has_slash:
                    # Support both PurePosixPath.match and fnmatch for '**/' patterns
                    p_obj = PurePosixPath(rel_from_base)
                    if p_obj.match(pat) or fnmatch.fnmatch(rel_from_base, pat):
                        matched = True
                    elif pat.startswith("**/") and fnmatch.fnmatch(rel_from_base, pat[3:]):
                        matched = True
                else:
                    matched = fnmatch.fnmatch(fname, pat)
                if matched:
                    out.append(rel_from_root)
                    if len(out) >= limit:
                        return out
        return out

    def search(
        self,
        query: str,
        *,
        path: str = "",
        is_regex: bool = False,
        file_glob: str = "",
        max_results: int = 80,
    ) -> list[SearchMatch]:
        if not query:
            return []
        search_root = self._resolve_safe(path) if path else self._root
        if not search_root.exists():
            raise FileNotFoundError(f"Search path not found: {path}")

        if self._rg_bin:
            return self._search_rg(
                query=query,
                search_root=search_root,
                is_regex=is_regex,
                file_glob=file_glob,
                max_results=max_results,
            )
        return self._search_python(
            query=query,
            search_root=search_root,
            is_regex=is_regex,
            file_glob=file_glob,
            max_results=max_results,
        )

    def _search_rg(
        self,
        *,
        query: str,
        search_root: Path,
        is_regex: bool,
        file_glob: str,
        max_results: int,
    ) -> list[SearchMatch]:
        cmd = [
            self._rg_bin or "rg",
            "--json",
            "--max-count",
            "20",
            "--max-filesize",
            "2M",
        ]
        if not is_regex:
            cmd.append("--fixed-strings")
        if file_glob:
            cmd.extend(["--glob", file_glob])
        rel_target = search_root.relative_to(self._root).as_posix() or "."
        cmd.extend(["--", query, rel_target])

        proc = subprocess.run(
            cmd,
            cwd=str(self._root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
        # rg exits 1 when no matches found
        if proc.returncode not in (0, 1):
            return self._search_python(
                query=query,
                search_root=search_root,
                is_regex=is_regex,
                file_glob=file_glob,
                max_results=max_results,
            )

        import json

        matches: list[SearchMatch] = []
        for raw_line in proc.stdout.splitlines():
            if not raw_line.strip():
                continue
            try:
                ev = json.loads(raw_line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") != "match":
                continue
            data = ev.get("data") or {}
            path_text = (data.get("path") or {}).get("text")
            lineno = data.get("line_number")
            line_text = (data.get("lines") or {}).get("text") or ""
            if not path_text or not isinstance(lineno, int):
                continue
            matched_path = (self._root / path_text).resolve()
            if not matched_path.is_relative_to(self._root):
                continue
            rel = matched_path.relative_to(self._root).as_posix()
            matches.append(SearchMatch(path=rel, line=lineno, text=line_text.strip()[:240]))
            if len(matches) >= max_results:
                break
        return matches

    def _search_python(
        self,
        *,
        query: str,
        search_root: Path,
        is_regex: bool,
        file_glob: str,
        max_results: int,
    ) -> list[SearchMatch]:
        import fnmatch

        pattern = re.compile(query) if is_regex else None
        files: list[Path] = []
        if search_root.is_file():
            files = [search_root]
        else:
            for dirpath, dirnames, filenames in os.walk(search_root):
                dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
                for fn in sorted(filenames):
                    if file_glob and not fnmatch.fnmatch(fn, file_glob):
                        continue
                    files.append(Path(dirpath) / fn)

        matches: list[SearchMatch] = []
        for fpath in files:
            try:
                if fpath.stat().st_size > 2_000_000:
                    continue
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = fpath.relative_to(self._root).as_posix()
            for idx, line in enumerate(content.splitlines(), start=1):
                hit = bool(pattern.search(line)) if pattern else (query in line)
                if hit:
                    matches.append(SearchMatch(path=rel, line=idx, text=line.strip()[:240]))
                    if len(matches) >= max_results:
                        return matches
        return matches

    def git_diff(self) -> str:
        """Produce complete git diff including untracked files without mutating real git index."""
        git_dir_proc = subprocess.run(
            ["git", "rev-parse", "--git-dir"],
            cwd=str(self._root),
            capture_output=True,
            text=True,
        )
        if git_dir_proc.returncode != 0:
            return ""
        git_dir = Path(git_dir_proc.stdout.strip())
        if not git_dir.is_absolute():
            git_dir = (self._root / git_dir).resolve()
        real_index = git_dir / "index"

        with tempfile.TemporaryDirectory(prefix="harness_git_idx_") as tmp:
            tmp_index = Path(tmp) / "index"
            if real_index.exists():
                shutil.copy2(real_index, tmp_index)
            env = dict(os.environ)
            env["GIT_INDEX_FILE"] = str(tmp_index)

            # Register untracked non-ignored files with intent-to-add in the temp index only
            untracked = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=str(self._root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            new_files = [f for f in untracked.stdout.splitlines() if f.strip()]
            if new_files:
                subprocess.run(
                    ["git", "add", "-N", "--", *new_files],
                    cwd=str(self._root),
                    capture_output=True,
                    env=env,
                )
            diff_proc = subprocess.run(
                ["git", "diff", "--no-color"],
                cwd=str(self._root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            return diff_proc.stdout
