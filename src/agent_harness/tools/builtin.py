"""Builtin coding-specialized tools with low context holding cost.

Tools:
  1. search       - Ripgrep / Python hybrid repository search
  2. outline      - AST symbol map (file symbols or directory listing)
  3. read         - Exact 1-indexed line slice with mandatory target + sha256[:8] hash
  4. edit         - 4-tier Anchored Search-Replace / Create + AST syntax gate
  5. run          - Isolated shell command runner
  6. read_log     - On-demand retrieval of truncated/folded full outputs from SQLite
  7. plan         - Record/update structured implementation plan in ConstraintLedger
  8. finish       - Finalize task (gated by deterministic Stop Gate hook)
  9. delegate_explore (optional) - Isolated read-only exploration sidechain
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from agent_harness.core.seams import ToolContext
from agent_harness.tools.ast_nav import find_symbol_cross_file, format_outline
from agent_harness.tools.edit_kernel import EditHunk, apply_edits_atomic
from agent_harness.tools.registry import ToolRegistry
from agent_harness.types import ToolResult


@dataclass
class BaseTool:
    name: str
    description: str
    parameters: dict[str, Any]

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class SearchTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="search",
            description=(
                "Search for a keyword or regex pattern in the repository. "
                "Returns matching relative file paths, line numbers, and snippets."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Text or regex pattern to search for."},
                    "path": {
                        "type": "string",
                        "description": "Optional relative directory or file to scope the search.",
                    },
                    "is_regex": {
                        "type": "boolean",
                        "description": "Treat query as a regular expression (default false).",
                    },
                    "file_glob": {
                        "type": "string",
                        "description": "Optional filename glob filter, e.g. '*.py'.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum matches to return (default 50, max 150).",
                    },
                },
                "required": ["query"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        query = str(args.get("query") or "").strip()
        if not query:
            return ToolResult(status="error", output="Missing required argument: query", error="missing query")
        path = str(args.get("path") or "").strip()
        is_regex = bool(args.get("is_regex", False))
        file_glob = str(args.get("file_glob") or "").strip()
        max_results = min(150, max(1, int(args.get("max_results") or 50)))
        try:
            matches = ctx.fs.search(
                query,
                path=path,
                is_regex=is_regex,
                file_glob=file_glob,
                max_results=max_results,
            )
        except Exception as exc:
            return ToolResult(status="error", output=f"Search failed: {exc}", target=query, error=str(exc))

        if not matches:
            return ToolResult(
                status="ok",
                output=f"No matches found for {query!r}" + (f" in {path}" if path else ""),
                target=query,
            )
        lines = [f"{m.path}:{m.line}: {m.text}" for m in matches]
        header = f"Found {len(matches)} match(es)" + (" (capped)" if len(matches) >= max_results else "")
        full = header + "\n" + "\n".join(lines)
        return ToolResult(status="ok", output=full, target=query, raw_output=full)


class OutlineTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="outline",
            description=(
                "Inspect repository structure or extract class/function signatures and line ranges "
                "from a source file via AST before reading full code."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative file path for AST symbol outline, or directory path (empty for repo root) to list files.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max files when listing a directory (default 150).",
                    },
                },
                "required": [],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_path = str(args.get("path") or "").strip()
        limit = min(400, max(10, int(args.get("limit") or 150)))
        try:
            if not raw_path:
                files = ctx.fs.list_files("", limit=limit)
                body = f"Repository files (showing {len(files)}):\n" + "\n".join(files)
                return ToolResult(status="ok", output=body, target=".", raw_output=body)

            norm = ctx.fs.normalize_rel_path(raw_path)
            full_path = ctx.fs.root / norm
            if full_path.is_dir():
                files = ctx.fs.list_files(norm, limit=limit)
                body = f"Directory {norm}/ (showing {len(files)}):\n" + "\n".join(files)
                return ToolResult(status="ok", output=body, target=norm, raw_output=body)

            source = ctx.fs.read_text(norm)
            total_lines = len(source.splitlines())
            symbols = ctx.symbols.extract_symbols(norm, source)
            body = format_outline(norm, symbols, total_lines)
            return ToolResult(status="ok", output=body, target=norm, raw_output=body)
        except Exception as exc:
            return ToolResult(status="error", output=f"Outline failed: {exc}", target=raw_path, error=str(exc))


class ReadTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="read",
            description=(
                "Read a 1-indexed inclusive line range [start, end] of a file with line numbers. "
                "Prefer reading targeted ranges guided by outline/search."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to the file."},
                    "start": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "end": {
                        "type": "integer",
                        "description": "1-indexed inclusive end line (default start + 149).",
                    },
                },
                "required": ["path"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return ToolResult(status="error", output="Missing required argument: path", error="missing path")
        try:
            norm = ctx.fs.normalize_rel_path(raw_path)
            start = max(1, int(args.get("start") or 1))
            req_end = int(args.get("end") or (start + 149))
            if req_end < start:
                req_end = start
            lines, total, digest = ctx.fs.read_lines(norm, start, req_end)
            actual_start = 1 if total == 0 else min(start, total)
            actual_end = 0 if total == 0 else min(req_end, total)
            if total == 0:
                # Keep strict <path>:<start>-<end> format even for empty files
                target = f"{norm}:1-1"
                body = f"{norm} (empty file, 0 lines)"
            else:
                target = f"{norm}:{actual_start}-{actual_end}"
                numbered = [
                    f"{ln}| {text}" for ln, text in enumerate(lines, start=actual_start)
                ]
                header = f"{norm} lines {actual_start}-{actual_end} of {total} [hash={digest}]:"
                body = header + "\n" + "\n".join(numbered)
            return ToolResult(
                status="ok",
                output=body,
                target=target,
                content_hash=digest,
                raw_output=body,
                metadata={"path": norm, "start": actual_start, "end": actual_end, "total_lines": total},
            )
        except Exception as exc:
            return ToolResult(status="error", output=f"Read failed: {exc}", target=raw_path, error=str(exc))


class EditTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="edit",
            description=(
                "Edit an existing file via unique search-and-replace hunks, or create/overwrite a file. "
                "Python files are syntax-checked via AST before writing."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to target file."},
                    "mode": {
                        "type": "string",
                        "enum": ["replace", "create"],
                        "description": "Use 'replace' for existing files or 'create' to create/overwrite.",
                    },
                    "old_str": {
                        "type": "string",
                        "description": "Exact unique snippet to replace (for single-hunk replace).",
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Replacement text (for single-hunk replace).",
                    },
                    "edits": {
                        "type": "array",
                        "description": "Optional list of {old_str, new_str} hunks applied atomically.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_str": {"type": "string"},
                                "new_str": {"type": "string"},
                            },
                            "required": ["old_str", "new_str"],
                        },
                    },
                    "content": {
                        "type": "string",
                        "description": "Full file content when mode='create'.",
                    },
                },
                "required": ["path"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        raw_path = str(args.get("path") or "").strip()
        if not raw_path:
            return ToolResult(status="error", output="Missing required argument: path", error="missing path")
        try:
            norm = ctx.fs.normalize_rel_path(raw_path)
        except Exception as exc:
            return ToolResult(status="error", output=f"Invalid path: {exc}", target=raw_path, error=str(exc))

        mode = str(args.get("mode") or ("create" if "content" in args and "old_str" not in args and "edits" not in args else "replace"))
        original = ctx.fs.read_text(norm) if ctx.fs.exists(norm) else None

        if mode == "create":
            content = args.get("content")
            if content is None:
                return ToolResult(
                    status="error",
                    output="mode='create' requires 'content' argument.",
                    target=norm,
                    error="missing content",
                )
            outcome, final_text = apply_edits_atomic(
                rel_path=norm,
                original_content=original,
                create_content=str(content),
            )
        else:
            raw_edits = args.get("edits")
            hunks: list[EditHunk] = []
            if isinstance(raw_edits, list) and raw_edits:
                for item in raw_edits:
                    if isinstance(item, dict):
                        hunks.append(
                            EditHunk(
                                old_str=str(item.get("old_str") or ""),
                                new_str=str(item.get("new_str") or ""),
                            )
                        )
            elif "old_str" in args and "new_str" in args:
                hunks.append(EditHunk(old_str=str(args["old_str"]), new_str=str(args["new_str"])))
            else:
                return ToolResult(
                    status="error",
                    output="Provide either (old_str, new_str) or edits=[{old_str, new_str}].",
                    target=norm,
                    error="missing edit hunks",
                )
            outcome, final_text = apply_edits_atomic(
                rel_path=norm,
                original_content=original,
                hunks=hunks,
            )

        if not outcome.ok or final_text is None:
            return ToolResult(status="error", output=outcome.message, target=norm, error=outcome.message)

        try:
            if ctx.checkpoint is not None:
                ctx.checkpoint.record_before_edit(step=ctx.step, rel_path=norm)
            ctx.fs.write_text(norm, final_text)
        except Exception as exc:
            return ToolResult(status="error", output=f"Failed to write {norm}: {exc}", target=norm, error=str(exc))

        ctx.ledger.record_edit(norm, ctx.step)
        output = outcome.message
        if outcome.diff_preview:
            output += "\n```diff\n" + outcome.diff_preview + "\n```"
        return ToolResult(
            status="ok",
            output=output,
            target=norm,
            raw_output=output,
            metadata={"mutated_path": norm, "match_tier": outcome.match_tier},
        )


class RunTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="run",
            description=(
                "Run a shell command (e.g. pytest, python reproduction script, git status) "
                "inside the isolated workspace."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {
                        "type": "integer",
                        "description": "Optional hard timeout in seconds (default 120, max 300).",
                    },
                },
                "required": ["command"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        command = str(args.get("command") or "").strip()
        if not command:
            return ToolResult(status="error", output="Missing required argument: command", error="missing command")
        hard_timeout = min(300, max(5, int(args.get("timeout") or 120)))
        idle_timeout = min(hard_timeout, 60)

        out = await ctx.shell.run(
            command,
            idle_timeout_sec=idle_timeout,
            hard_timeout_sec=hard_timeout,
            on_output=ctx.on_shell_output,
        )
        raw = out.combined
        if out.timed_out:
            msg = (
                f"Command timed out ({out.timeout_kind} timeout after {out.duration_ms}ms).\n"
                + (raw[-2000:] if raw else "(no output)")
            )
            return ToolResult(
                status="timeout",
                output=msg,
                target=command[:200],
                raw_output=raw,
                error=f"{out.timeout_kind}_timeout",
                metadata={"exit_code": out.exit_code, "duration_ms": out.duration_ms},
            )

        status = "ok" if out.exit_code == 0 else "error"
        # Track verification attempts in ConstraintLedger
        cmd_lower = command.lower()
        if any(tok in cmd_lower for tok in ("pytest", "unittest", "python", "tox", "nose")):
            ctx.ledger.record_verify(command, ctx.step, passed=(out.exit_code == 0))

        header = f"[exit_code={out.exit_code}, duration={out.duration_ms}ms, cwd={ctx.shell.cwd}]"
        if out.truncated:
            header += " [raw output capped at memory limit]"
        full = f"{header}\n{raw}" if raw else f"{header}\n(no output)"
        return ToolResult(
            status=status,
            output=full,
            target=command[:200],
            raw_output=full,
            error=None if out.exit_code == 0 else f"exit_code={out.exit_code}",
            metadata={"exit_code": out.exit_code, "duration_ms": out.duration_ms},
        )


class ReadLogTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="read_log",
            description=(
                "Retrieve full un-truncated output lines from an earlier event stored in SQLite "
                "when a tool output was truncated or folded."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "event_id": {"type": "integer", "description": "Event ID referenced in truncation notice."},
                    "start": {"type": "integer", "description": "1-indexed start line (default 1)."},
                    "end": {"type": "integer", "description": "1-indexed inclusive end line (default 120)."},
                },
                "required": ["event_id"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        try:
            event_id = int(args["event_id"])
            start = max(1, int(args.get("start") or 1))
            requested_end = max(start, int(args.get("end") or (start + 149)))
            # Cap single read_log page to 200 lines so ObservationPolicy never double-truncates it
            capped_end = min(requested_end, start + 199)
            snippet, total = ctx.read_event_log(event_id, start, capped_end)
            actual_end = min(capped_end, total) if total > 0 else 0
            target = f"event:{event_id}:{start}-{actual_end}"
            header = f"Event #{event_id} lines {start}-{actual_end} of {total}:"
            footer = (
                f"\n[More lines available: call read_log(event_id={event_id}, start={actual_end + 1}, "
                f"end={min(total, actual_end + 200)})]"
                if actual_end < total
                else ""
            )
            return ToolResult(status="ok", output=f"{header}\n{snippet}{footer}", target=target)
        except Exception as exc:
            return ToolResult(status="error", output=f"read_log failed: {exc}", target="", error=str(exc))


class PlanTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="plan",
            description=(
                "Record or update your concrete implementation plan (files/functions to modify, "
                "input/output behavior, and verification method) in the persistent Constraint Ledger."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "plan": {"type": "string", "description": "Concise implementation & verification plan."},
                    "target_files": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Relative paths of files expected to be modified.",
                    },
                },
                "required": ["plan"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        plan_text = str(args.get("plan") or "").strip()
        if not plan_text:
            return ToolResult(status="error", output="plan must be non-empty.", error="empty plan")
        ctx.ledger.plan = plan_text
        raw_files = args.get("target_files") or []
        if isinstance(raw_files, list):
            ctx.ledger.target_files = [str(f).replace("\\", "/") for f in raw_files if str(f).strip()]
        return ToolResult(
            status="ok",
            output="Plan saved to persistent Constraint Ledger. Proceed with targeted implementation and verification.",
            target="",
        )


class FinishTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="finish",
            description=(
                "Declare the task complete after verifying your code changes. "
                "Subject to deterministic Stop Gate checks."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise summary of root cause, edits made, and verification results.",
                    }
                },
                "required": ["summary"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        summary = str(args.get("summary") or "").strip()
        return ToolResult(
            status="ok",
            output=summary or "Task finished.",
            target="",
        )


class DelegateExploreTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="delegate_explore",
            description=(
                "Launch an isolated read-only exploration sidechain to investigate a broad question "
                "across the repository without polluting the main conversation context."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Specific codebase question for the read-only explorer.",
                    }
                },
                "required": ["question"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        question = str(args.get("question") or "").strip()
        if not question:
            return ToolResult(status="error", output="Missing required argument: question", error="missing question")
        if ctx.spawn_explorer is None:
            return ToolResult(
                status="error",
                output="Explorer sidechain is disabled in current configuration.",
                target=question[:120],
                error="explorer_disabled",
            )
        try:
            report = await ctx.spawn_explorer(question)
            return ToolResult(status="ok", output=report, target=question[:120], raw_output=report)
        except Exception as exc:
            return ToolResult(
                status="error",
                output=f"delegate_explore failed: {exc}",
                target=question[:120],
                error=str(exc),
            )


class GlobTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="glob",
            description=(
                "Find repository files matching a glob pattern (e.g. '**/test_*.py', '*.toml'). "
                "Much faster than text search when locating files by name or path."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern such as '**/*.py' or '*test*.py'."},
                    "path": {"type": "string", "description": "Optional relative subdirectory to scope matching."},
                    "limit": {"type": "integer", "description": "Max files to return (default 100, max 300)."},
                },
                "required": ["pattern"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        pattern = str(args.get("pattern") or "").strip()
        if not pattern:
            return ToolResult(status="error", output="Missing required argument: pattern", error="missing pattern")
        path = str(args.get("path") or "").strip()
        limit = min(300, max(1, int(args.get("limit") or 100)))
        try:
            files = ctx.fs.glob_files(pattern, path=path, limit=limit)
        except Exception as exc:
            return ToolResult(status="error", output=f"glob failed: {exc}", target=pattern, error=str(exc))
        if not files:
            return ToolResult(
                status="ok",
                output=f"No files matched pattern {pattern!r}" + (f" in {path}" if path else ""),
                target=pattern,
            )
        header = f"Matched {len(files)} file(s)" + (" (capped)" if len(files) >= limit else "")
        body = header + "\n" + "\n".join(files)
        return ToolResult(status="ok", output=body, target=pattern, raw_output=body)


class FindSymbolTool(BaseTool):
    def __init__(self) -> None:
        super().__init__(
            name="find_symbol",
            description=(
                "Find AST-verified definitions (with line ranges & signatures) and cross-file "
                "references/call sites for a class, function, or method name."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "Exact symbol identifier (e.g. 'bishop88_mpp')."},
                    "path": {"type": "string", "description": "Optional relative subdirectory to scope lookup."},
                    "max_refs": {"type": "integer", "description": "Maximum reference lines to return (default 50)."},
                },
                "required": ["symbol"],
            },
        )

    async def execute(self, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        symbol = str(args.get("symbol") or "").strip()
        if not symbol:
            return ToolResult(status="error", output="Missing required argument: symbol", error="missing symbol")
        path = str(args.get("path") or "").strip()
        max_refs = min(150, max(1, int(args.get("max_refs") or 50)))
        try:
            report = find_symbol_cross_file(
                fs=ctx.fs,
                extractor=ctx.symbols,
                symbol_name=symbol,
                path=path,
                max_refs=max_refs,
            )
            return ToolResult(status="ok", output=report, target=symbol, raw_output=report)
        except Exception as exc:
            return ToolResult(status="error", output=f"find_symbol failed: {exc}", target=symbol, error=str(exc))


def build_default_tool_registry(
    *,
    enable_explorer: bool = False,
    include_finish: bool = True,
) -> ToolRegistry:
    registry = ToolRegistry()
    for tool in (
        SearchTool(),
        GlobTool(),
        OutlineTool(),
        FindSymbolTool(),
        ReadTool(),
        EditTool(),
        RunTool(),
        ReadLogTool(),
        PlanTool(),
    ):
        registry.register(tool)
    if include_finish:
        registry.register(FinishTool())
    if enable_explorer:
        registry.register(DelegateExploreTool())
    return registry
