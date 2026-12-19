"""Lightweight file-level Checkpoint Manager enabling deterministic `/undo` in CLI."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FileCheckpoint:
    step: int
    rel_path: str
    existed: bool
    previous_content: str | None


@dataclass(frozen=True)
class UndoResult:
    ok: bool
    message: str
    rel_path: str = ""
    step: int = 0


class CheckpointManager:
    """In-memory stack of pre-edit file states scoped to a workspace root."""

    def __init__(self, workspace_root: str | Path) -> None:
        self._root = Path(workspace_root).resolve()
        self._lock = threading.RLock()
        self._stack: list[FileCheckpoint] = []

    def record_before_edit(self, *, step: int, rel_path: str) -> FileCheckpoint:
        norm = rel_path.replace("\\", "/")
        target = (self._root / norm).resolve()
        if not target.is_relative_to(self._root):
            raise PermissionError(f"Checkpoint path escapes workspace root: {rel_path}")
        existed = target.is_file()
        prev = target.read_text(encoding="utf-8", errors="replace") if existed else None
        cp = FileCheckpoint(step=step, rel_path=norm, existed=existed, previous_content=prev)
        with self._lock:
            self._stack.append(cp)
        return cp

    def undo(self) -> UndoResult:
        with self._lock:
            if not self._stack:
                return UndoResult(ok=False, message="No edit checkpoints available to undo.")
            cp = self._stack.pop()

        target = (self._root / cp.rel_path).resolve()
        if not target.is_relative_to(self._root):
            return UndoResult(ok=False, message=f"Unsafe checkpoint path: {cp.rel_path}")

        if cp.existed and cp.previous_content is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(cp.previous_content, encoding="utf-8", newline="\n")
            return UndoResult(
                ok=True,
                message=f"Restored {cp.rel_path} to state before step {cp.step}.",
                rel_path=cp.rel_path,
                step=cp.step,
            )

        # File did not exist before edit -> remove newly created file
        if target.exists():
            target.unlink()
        return UndoResult(
            ok=True,
            message=f"Removed newly created file {cp.rel_path} (from step {cp.step}).",
            rel_path=cp.rel_path,
            step=cp.step,
        )

    def count(self) -> int:
        with self._lock:
            return len(self._stack)

    def list_recent(self, limit: int = 10) -> list[FileCheckpoint]:
        with self._lock:
            return list(reversed(self._stack[-limit:]))

    def clear(self) -> None:
        with self._lock:
            self._stack.clear()
