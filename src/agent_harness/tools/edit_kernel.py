"""Industrial 4-tier File-Edit Kernel with Pre-Write AST Syntax Gate.

Aligned with MiniMax Code Section 6.3: file-edit reliability is one of the
highest-leverage harness investments.
Matching ladder:
  L1: Exact literal unique substring match
  L2: Trailing-whitespace tolerant line match
  L3: Common-indentation normalized line match (re-indents replacement automatically)
  L4: Actionable difflib closest-block diagnostic on failure (never guesses silently)
"""

from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EditHunk:
    old_str: str
    new_str: str


@dataclass(frozen=True)
class EditOutcome:
    ok: bool
    message: str
    diff_preview: str = ""
    match_tier: str = ""  # "exact" | "rstrip" | "indent" | "create" | ""


def _find_line_number(content: str, char_idx: int) -> int:
    return content.count("\n", 0, char_idx) + 1


def _strip_common_indent(lines: list[str]) -> tuple[list[str], int]:
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return (lines, 0)
    min_indent = min(len(ln) - len(ln.lstrip(" \t")) for ln in non_empty)
    return ([ln[min_indent:] if len(ln) >= min_indent else ln.lstrip(" \t") for ln in lines], min_indent)


def _apply_single_hunk(content: str, hunk: EditHunk) -> tuple[bool, str, str]:
    """Return (ok, updated_content_or_diagnostic, match_tier)."""
    old = hunk.old_str.replace("\r\n", "\n")
    new = hunk.new_str.replace("\r\n", "\n")
    if not old:
        return (False, "old_str must be non-empty for replace mode (use create mode for new files).", "")

    # Tier 1: Exact literal match
    count = content.count(old)
    if count == 1:
        return (True, content.replace(old, new, 1), "exact")
    if count > 1:
        line_nums: list[int] = []
        pos = 0
        while True:
            idx = content.find(old, pos)
            if idx == -1:
                break
            line_nums.append(_find_line_number(content, idx))
            pos = idx + 1
        return (
            False,
            f"Ambiguous edit: old_str matched {count} locations (lines {line_nums[:8]}). "
            "Include 2-3 surrounding context lines to make the target unique.",
            "",
        )

    src_lines = content.splitlines(keepends=True)
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    if not old_lines:
        return (False, "old_str contains no lines.", "")
    n_old = len(old_lines)

    # Tier 2: Trailing-whitespace tolerant line match
    old_rstripped = [ln.rstrip() for ln in old_lines]
    src_rstripped = [ln.rstrip("\r\n").rstrip() for ln in src_lines]
    t2_hits: list[int] = []
    for i in range(0, len(src_lines) - n_old + 1):
        if src_rstripped[i : i + n_old] == old_rstripped:
            t2_hits.append(i)
    if len(t2_hits) == 1:
        i = t2_hits[0]
        trailing_nl = "\n" if (src_lines[i + n_old - 1].endswith("\n") or old.endswith("\n")) else ""
        replacement = "\n".join(new_lines) + trailing_nl if new_lines else ""
        updated = "".join(src_lines[:i]) + replacement + "".join(src_lines[i + n_old :])
        return (True, updated, "rstrip")
    if len(t2_hits) > 1:
        return (
            False,
            f"Ambiguous edit (whitespace-normalized): matched {len(t2_hits)} locations "
            f"(lines {[h + 1 for h in t2_hits[:8]]}). Add more surrounding context.",
            "",
        )

    # Tier 3: Common-indentation tolerant match
    old_dedented, old_min = _strip_common_indent([ln.rstrip() for ln in old_lines])
    t3_hits: list[tuple[int, str]] = []
    for i in range(0, len(src_lines) - n_old + 1):
        window_raw = [ln.rstrip("\r\n").rstrip() for ln in src_lines[i : i + n_old]]
        win_dedented, win_min = _strip_common_indent(window_raw)
        if win_dedented == old_dedented:
            # Capture actual indentation prefix from first non-empty line
            prefix = ""
            for raw_ln in src_lines[i : i + n_old]:
                if raw_ln.strip():
                    prefix = raw_ln[:win_min]
                    break
            t3_hits.append((i, prefix))
    if len(t3_hits) == 1:
        i, target_prefix = t3_hits[0]
        new_dedented, _ = _strip_common_indent(new_lines)
        reindented = [
            (target_prefix + ln if ln.strip() else "") for ln in new_dedented
        ]
        trailing_nl = "\n" if (src_lines[i + n_old - 1].endswith("\n") or old.endswith("\n")) else ""
        replacement = "\n".join(reindented) + trailing_nl if reindented else ""
        updated = "".join(src_lines[:i]) + replacement + "".join(src_lines[i + n_old :])
        return (True, updated, "indent")
    if len(t3_hits) > 1:
        return (
            False,
            f"Ambiguous edit (indentation-normalized): matched {len(t3_hits)} locations "
            f"(lines {[h[0] + 1 for h in t3_hits[:8]]}). Add more surrounding context.",
            "",
        )

    # Tier 4: Closest-block diagnostic
    best_ratio = 0.0
    best_start = 0
    for i in range(0, max(1, len(src_lines) - n_old + 1)):
        candidate = "".join(src_lines[i : i + n_old])
        ratio = difflib.SequenceMatcher(None, old, candidate).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_start = i

    if best_ratio >= 0.45 and src_lines:
        end_idx = min(len(src_lines), best_start + n_old + 2)
        start_idx = max(0, best_start - 1)
        snippet = "\n".join(
            f"{ln_no}| {src_lines[ln_no - 1].rstrip()}"
            for ln_no in range(start_idx + 1, end_idx + 1)
        )
        return (
            False,
            f"old_str not found. Closest match (similarity {best_ratio:.0%}) around "
            f"lines {start_idx + 1}-{end_idx}:\n{snippet}",
            "",
        )
    return (
        False,
        "old_str not found in file (no close match). Re-read the target line range before editing.",
        "",
    )


def validate_python_syntax(rel_path: str, content: str) -> str | None:
    """Return error description if Python file fails ast.parse, else None."""
    if Path(rel_path).suffix.lower() != ".py":
        return None
    try:
        ast.parse(content, filename=rel_path)
        return None
    except SyntaxError as exc:
        line_info = f"line {exc.lineno}" if exc.lineno else "unknown line"
        lines = content.splitlines()
        ctx = ""
        if exc.lineno and 1 <= exc.lineno <= len(lines):
            s = max(1, exc.lineno - 2)
            e = min(len(lines), exc.lineno + 2)
            ctx = "\n" + "\n".join(
                f"{'>' if i == exc.lineno else ' '} {i}| {lines[i - 1]}"
                for i in range(s, e + 1)
            )
        return f"Python SyntaxError at {rel_path}:{line_info}: {exc.msg}{ctx}"


def apply_edits_atomic(
    *,
    rel_path: str,
    original_content: str | None,
    hunks: list[EditHunk] | None = None,
    create_content: str | None = None,
    check_syntax: bool = True,
) -> tuple[EditOutcome, str | None]:
    """Validate and apply edits in memory; returns (EditOutcome, final_content_or_None)."""
    if create_content is not None:
        candidate = create_content.replace("\r\n", "\n")
        if check_syntax:
            syn_err = validate_python_syntax(rel_path, candidate)
            if syn_err:
                return (EditOutcome(ok=False, message=f"Edit rejected (syntax check): {syn_err}"), None)
        old_lines = (original_content or "").splitlines(keepends=True)
        new_lines = candidate.splitlines(keepends=True)
        diff = "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
                n=2,
            )
        )
        return (
            EditOutcome(
                ok=True,
                message=f"Wrote {rel_path} ({len(candidate.splitlines())} lines).",
                diff_preview=diff[:3000],
                match_tier="create",
            ),
            candidate,
        )

    if original_content is None:
        return (
            EditOutcome(
                ok=False,
                message=f"File does not exist: {rel_path}. Use mode='create' to create a new file.",
            ),
            None,
        )
    if not hunks:
        return (EditOutcome(ok=False, message="No edits provided."), None)

    working = original_content.replace("\r\n", "\n")
    tiers: list[str] = []
    for idx, hunk in enumerate(hunks, start=1):
        ok, res, tier = _apply_single_hunk(working, hunk)
        if not ok:
            return (EditOutcome(ok=False, message=f"Hunk #{idx} failed: {res}"), None)
        working = res
        tiers.append(tier)

    if working == original_content.replace("\r\n", "\n"):
        return (EditOutcome(ok=False, message="No-op edit: resulting file content is unchanged."), None)

    if check_syntax:
        syn_err = validate_python_syntax(rel_path, working)
        if syn_err:
            return (EditOutcome(ok=False, message=f"Edit rejected (syntax check): {syn_err}"), None)

    diff = "".join(
        difflib.unified_diff(
            original_content.replace("\r\n", "\n").splitlines(keepends=True),
            working.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )
    return (
        EditOutcome(
            ok=True,
            message=f"Applied {len(hunks)} hunk(s) to {rel_path} (match={','.join(tiers)}).",
            diff_preview=diff[:3000],
            match_tier=",".join(tiers),
        ),
        working,
    )
