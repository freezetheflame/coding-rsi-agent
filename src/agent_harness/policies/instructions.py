"""Hierarchical instruction file discovery (AGENTS.md / CLAUDE.md — Codex & Claude Code style).

Loads project instructions from broad to specific with a strict character budget
so directory-page docs never bloat the per-request context holding tax.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class LoadedInstruction:
    scope: str  # "user" | "project" | "local"
    path: Path
    content: str
    truncated: bool = False


def discover_instructions(
    workspace_root: str | Path,
    *,
    user_home: Path | None = None,
    max_total_chars: int = 6_000,
) -> list[LoadedInstruction]:
    """Load AGENTS.md / CLAUDE.md from user home and repository root with a hard char cap."""
    root = Path(workspace_root).resolve()
    home = (user_home or Path.home()).resolve()

    candidates: list[tuple[str, list[Path]]] = [
        ("user", [home / ".agent-harness" / "AGENTS.md", home / ".agent-harness" / "CLAUDE.md"]),
        ("project", [root / "AGENTS.md", root / "CLAUDE.md"]),
        ("local", [root / "AGENTS.local.md", root / "CLAUDE.local.md"]),
    ]

    loaded: list[LoadedInstruction] = []
    remaining = max(500, max_total_chars)
    for scope, paths in candidates:
        if remaining <= 0:
            break
        for p in paths:
            if not p.is_file():
                continue
            try:
                raw = p.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not raw:
                continue
            truncated = False
            if len(raw) > remaining:
                raw = raw[: max(100, remaining - 40)] + "\n...[instruction file truncated to cap]"
                truncated = True
            loaded.append(LoadedInstruction(scope=scope, path=p, content=raw, truncated=truncated))
            remaining -= len(raw)
            break  # Only take first matching file per scope
    return loaded


def render_instructions_block(items: list[LoadedInstruction]) -> str:
    if not items:
        return ""
    blocks = ["## Project & Workspace Instructions (Loaded from Repository)"]
    for item in items:
        blocks.append(f"### [{item.scope}] {item.path.name}\n{item.content}")
    return "\n\n".join(blocks)
