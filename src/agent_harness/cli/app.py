"""Interactive Rich + prompt_toolkit streaming CLI (Claude Code / MiniMax Code style)."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from agent_harness.cli.commands import SLASH_COMMANDS, expand_at_mentions, handle_slash_command
from agent_harness.config import CourseConfig, RuntimeEnv
from agent_harness.core.session import InteractiveSession, SessionCallbacks
from agent_harness.llm.gateway import UnifiedLLMGateway
from agent_harness.llm.router import RoleRouter
from agent_harness.policies.permission_guard import ApprovalDecision, PermissionMode
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.types import TokenUsage, ToolCall, ToolResult


def _detect_git_branch(workspace: Path) -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(workspace),
            capture_output=True,
            text=True,
            timeout=3,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "no-git"
    except Exception:
        return "no-git"


def _summarize_tool_args(tc: ToolCall) -> str:
    args = tc.arguments
    if tc.name == "read":
        s = args.get("start", 1)
        e = args.get("end", s + 149)
        return f"{args.get('path', '')}:{s}-{e}"
    if tc.name in ("outline", "edit"):
        return str(args.get("path", ""))
    if tc.name == "search":
        q = str(args.get("query", ""))
        p = str(args.get("path", ""))
        return f"{q!r}" + (f" in {p}" if p else "")
    if tc.name == "glob":
        return str(args.get("pattern", ""))
    if tc.name == "find_symbol":
        return str(args.get("symbol", ""))
    if tc.name == "run":
        cmd = str(args.get("command", ""))
        return cmd if len(cmd) <= 85 else cmd[:82] + "..."
    if tc.name == "read_log":
        return f"event #{args.get('event_id')} L{args.get('start', 1)}-{args.get('end', 150)}"
    if tc.name == "plan":
        return (str(args.get("plan", "")).splitlines()[0][:70]) if args.get("plan") else ""
    return str(args)[:80]


class _LiveStreamRenderer:
    """Streams LLM reasoning, assistant prose, tool cards, and live shell output cleanly."""

    def __init__(self, console: Console, ui_state: dict[str, Any]) -> None:
        self.console = console
        self.ui_state = ui_state
        self._phase: str = ""  # "" | "reasoning" | "content" | "shell"
        self._reasoning_chars: int = 0
        self._shell_lines_printed: int = 0

    def reset_turn_display(self) -> None:
        self._phase = ""
        self._reasoning_chars = 0
        self._shell_lines_printed = 0

    def on_llm_start(self, round_idx: int, model: str) -> None:
        self._phase = ""
        self._reasoning_chars = 0
        if round_idx > 1:
            self.console.print(f"\n[dim]── turn step #{round_idx} ({model}) ──[/dim]")

    def on_llm_delta(self, kind: str, chunk: str) -> None:
        if kind == "reasoning":
            self._reasoning_chars += len(chunk)
            if not self.ui_state.get("show_thinking", True):
                return
            if self._phase != "reasoning":
                if self._phase:
                    self.console.print()
                self.console.print("[dim italic]thinking › [/dim italic]", end="")
                self._phase = "reasoning"
            self.console.print(Text(chunk, style="dim italic"), end="", soft_wrap=True)
        elif kind == "content":
            if self._phase != "content":
                if self._phase:
                    self.console.print("\n")
                self._phase = "content"
            self.console.print(chunk, end="", markup=False, highlight=False, soft_wrap=True)

    def on_llm_end(self, usage: TokenUsage, latency_ms: int) -> None:
        if self._phase:
            self.console.print()
        self._phase = ""
        if usage.prompt_tokens or usage.completion_tokens:
            self.console.print(
                f"[dim]  [{latency_ms / 1000:.1f}s | in={usage.prompt_tokens:,} "
                f"(cache {usage.cache_hit_rate:.0%}) | out={usage.completion_tokens:,} "
                f"(reason {usage.reasoning_tokens:,})][/dim]"
            )

    def on_tool_start(self, step: int, tc: ToolCall) -> None:
        self._phase = ""
        self._shell_lines_printed = 0
        summary = _summarize_tool_args(tc)
        self.console.print(
            f"  [bold cyan]●[/bold cyan] [bold]{tc.name}[/bold] [dim]{summary}[/dim]"
        )

    def on_shell_output(self, stream_name: str, chunk: str) -> None:
        # Cap live streamed lines per command so noisy builds don't flood terminal
        if self._shell_lines_printed >= 30:
            return
        lines = chunk.splitlines()
        style = "dim red" if stream_name == "stderr" else "dim"
        for ln in lines:
            if self._shell_lines_printed >= 30:
                self.console.print("    [dim]... (live output capped; full output captured in SQLite)[/dim]")
                break
            self.console.print(Text("    " + ln[:160], style=style))
            self._shell_lines_printed += 1

    def on_tool_end(self, step: int, tc: ToolCall, res: ToolResult, dur_ms: int) -> None:
        icon = "[green]✓[/green]" if res.status == "ok" else "[red]✗[/red]"
        first_line = (res.output or "").splitlines()[0][:110] if res.output else res.status
        self.console.print(f"    {icon} [dim]({dur_ms}ms)[/dim] {first_line}", markup=True)
        # Render compact diff preview immediately when an edit succeeds
        if tc.name == "edit" and res.status == "ok" and "```diff\n" in (res.output or ""):
            diff_part = res.output.split("```diff\n", 1)[1].rsplit("\n```", 1)[0]
            diff_lines = diff_part.splitlines()
            preview = "\n".join(diff_lines[:24])
            if len(diff_lines) > 24:
                preview += f"\n... ({len(diff_lines) - 24} more lines; run /diff for full diff)"
            self.console.print(Syntax(preview, "diff", theme="monokai", line_numbers=False))


def _build_completer(session: InteractiveSession):
    from prompt_toolkit.completion import Completer, Completion

    class HarnessCompleter(Completer):
        def __init__(self) -> None:
            self._cached_files: list[str] | None = None

        def _files(self) -> list[str]:
            if self._cached_files is None:
                try:
                    self._cached_files = session.fs.list_files("", limit=400)
                except Exception:
                    self._cached_files = []
            return self._cached_files

        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            # Slash command completion at start of line
            if text.startswith("/") and " " not in text:
                for cmd, desc in SLASH_COMMANDS.items():
                    if cmd.startswith(text.lower()):
                        yield Completion(cmd, start_position=-len(text), display_meta=desc)
                return
            # @file completion anywhere in prompt
            word = document.get_word_before_cursor(WORD=True)
            if word.startswith("@"):
                prefix = word[1:].replace("\\", "/")
                for rel in self._files():
                    if prefix.lower() in rel.lower():
                        yield Completion("@" + rel, start_position=-len(word), display_meta="file")

    return HarnessCompleter()


def _prompt_approval_sync(console: Console, tc: ToolCall) -> ApprovalDecision:
    summary = _summarize_tool_args(tc)
    console.print(
        Panel(
            f"[bold yellow]Tool:[/bold yellow] {tc.name}\n[bold yellow]Target:[/bold yellow] {summary}",
            title="Permission Approval Required (mode=ask)",
            border_style="yellow",
        )
    )
    while True:
        try:
            ans = console.input("[bold yellow]Allow? [y]es / [n]o / [a]lways for this tool > [/bold yellow]").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "deny"
        if ans in ("y", "yes", ""):
            return "allow"
        if ans in ("a", "always"):
            return "always"
        if ans in ("n", "no"):
            return "deny"


async def run_cli_async(args: argparse.Namespace) -> int:
    console = Console()
    workspace = Path(args.workspace).resolve()
    if not workspace.is_dir():
        console.print(f"[red]Workspace directory does not exist: {workspace}[/red]")
        return 1

    cfg_path = Path(args.config).resolve()
    if cfg_path.is_file():
        course_cfg = CourseConfig.from_file(cfg_path)
    else:
        course_cfg = CourseConfig(
            model="qoder-cn/dmodel",
            params={"protocol": "chat_completions", "temperature": 0.0, "max_tokens": 8192, "stream": True},
            limit=40,
            metric="repeat_reads",
        )

    model = args.model or course_cfg.model
    params = dict(course_cfg.params)
    if args.protocol:
        params["protocol"] = args.protocol

    try:
        runtime_env = RuntimeEnv.from_env(require_api_key=True)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/red]")
        console.print("[dim]Example (PowerShell): $env:NEWAPI_KEY = '<your-key>'[/dim]")
        return 1

    if args.db:
        db_path = Path(args.db).resolve()
    else:
        ws_digest = hashlib.sha256(str(workspace).lower().encode("utf-8")).hexdigest()[:8]
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in workspace.name)[:32] or "workspace"
        db_path = Path.home() / ".agent-harness" / "projects" / f"{safe_name}_{ws_digest}" / "chat_sessions.db"
    store = SQLiteEventStore(db_path)
    gateway = UnifiedLLMGateway(
        api_key=runtime_env.api_key,
        base_url=runtime_env.base_url,
        rpm_override=runtime_env.rpm_limit,
        concurrency_override=runtime_env.max_concurrency,
    )
    router = RoleRouter(
        provider=gateway,
        default_model=model,
        default_params=params,
        strict_single_model=runtime_env.strict_single_model,
        role_models=runtime_env.role_models,
    )

    ui_state: dict[str, Any] = {"show_thinking": not args.no_thinking}
    renderer = _LiveStreamRenderer(console, ui_state)
    callbacks = SessionCallbacks(
        on_llm_start=renderer.on_llm_start,
        on_llm_delta=renderer.on_llm_delta,
        on_llm_end=renderer.on_llm_end,
        on_tool_start=renderer.on_tool_start,
        on_tool_end=renderer.on_tool_end,
        on_shell_output=renderer.on_shell_output,
    )

    mode: PermissionMode = args.mode
    confirm_fn = (lambda tc: _prompt_approval_sync(console, tc)) if not args.prompt else None

    session = InteractiveSession(
        workspace_root=workspace,
        router=router,
        store=store,
        permission_mode=mode,
        confirm_fn=confirm_fn,
        callbacks=callbacks,
    )

    if args.resume:
        ok, msg = session.resume_session(args.resume)
        console.print(f"[{'green' if ok else 'red'}]{msg}[/{'green' if ok else 'red'}]")

    try:
        # Non-interactive one-shot mode (`-p "..."`, like `claude -p` / `codex exec`)
        if args.prompt:
            expanded, _ = expand_at_mentions(args.prompt, session)
            outcome = await session.send_turn(expanded)
            if outcome.error:
                console.print(f"[red]Error: {outcome.error}[/red]")
                return 1
            return 0

        # Interactive banner
        branch = _detect_git_branch(workspace)
        instr_names = ", ".join(x.path.name for x in session.loaded_instructions) or "none"
        banner = (
            f"[bold cyan]Agent Harness CLI[/bold cyan]  [dim]v0.1 (Microkernel + SQLite Session Tree)[/dim]\n"
            f"Workspace : [bold]{workspace}[/bold]  ([magenta]{branch}[/magenta])\n"
            f"Model     : [bold green]{session.router.default_model}[/bold green]  "
            f"Protocol: [cyan]{session.router.default_params.get('protocol', 'chat_completions')}[/cyan]  "
            f"Mode: [bold yellow]{session.permission.mode}[/bold yellow]\n"
            f"Session   : [bold]{session.run_id}[/bold]  Instructions: [dim]{instr_names}[/dim]\n"
            f"[dim]Type /help for commands, @file to attach code, Ctrl-C to interrupt a turn, /exit to quit.[/dim]"
        )
        console.print(Panel(banner, border_style="cyan"))

        from prompt_toolkit import PromptSession
        from prompt_toolkit.formatted_text import HTML
        from prompt_toolkit.history import FileHistory

        hist_file = Path.home() / ".agent-harness" / "cli_input_history.txt"
        hist_file.parent.mkdir(parents=True, exist_ok=True)
        completer = _build_completer(session)

        def _bottom_toolbar() -> HTML:
            st = session.get_stats()
            return HTML(
                f" <b>[{st['mode']}]</b> "
                f"| {st['model']} ({st['protocol']}) "
                f"| session: {st['session_id']} "
                f"| ctx: ~{st['est_context_tokens']:,} ({st['context_pct']:.1f}%) "
                f"| cache: {st['cache_hit_rate']:.0%} "
                f"| undo: {st['checkpoints']} "
            )

        pt_session: PromptSession[str] = PromptSession(
            history=FileHistory(str(hist_file)),
            completer=completer,
            complete_while_typing=False,
            bottom_toolbar=_bottom_toolbar,
        )

        while True:
            try:
                user_raw = await pt_session.prompt_async("\n❯ ")
            except KeyboardInterrupt:
                console.print("[dim](Use /exit or Ctrl-D to quit)[/dim]")
                continue
            except EOFError:
                break

            user_line = user_raw.strip()
            if not user_line:
                continue

            if user_line.startswith("/"):
                cmd_res = handle_slash_command(
                    user_line, session=session, console=console, ui_state=ui_state
                )
                if cmd_res.should_exit:
                    break
                if cmd_res.inject_prompt:
                    user_line = cmd_res.inject_prompt
                else:
                    continue

            expanded, attached = expand_at_mentions(user_line, session)
            if attached:
                console.print(f"[dim]Attached: {', '.join(attached)}[/dim]")

            renderer.reset_turn_display()
            turn_task = asyncio.create_task(session.send_turn(expanded))
            try:
                outcome = await turn_task
            except KeyboardInterrupt:
                turn_task.cancel()
                try:
                    outcome = await turn_task
                except asyncio.CancelledError:
                    outcome = None
                console.print("\n[yellow]Interrupted current turn. Session history preserved.[/yellow]")
                continue

            if outcome and outcome.interrupted:
                console.print("\n[yellow]Turn interrupted.[/yellow]")
            elif outcome and outcome.error:
                console.print(f"\n[red]Turn error: {outcome.error}[/red]")

        console.print(f"[dim]Session saved in SQLite as {session.run_id}. Goodbye![/dim]")
        return 0
    finally:
        await session.close()
        await gateway.close()
        store.close()


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive Coding Agent Harness CLI")
    p.add_argument("-w", "--workspace", default=".", help="Repository workspace directory (default: cwd)")
    p.add_argument("--config", default="config.json", help="Path to config.json")
    p.add_argument("--model", default=None, help="Override active model ID")
    p.add_argument("--protocol", choices=["chat_completions", "responses"], default=None)
    p.add_argument("--mode", choices=["ask", "auto", "plan"], default="ask", help="Initial permission mode")
    p.add_argument("--resume", default=None, help="Resume an existing session by ID prefix")
    p.add_argument("--db", default=None, help="SQLite session store path")
    p.add_argument("--no-thinking", action="store_true", help="Hide live reasoning stream by default")
    p.add_argument("-p", "--prompt", default=None, help="Non-interactive single-prompt execution mode")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_cli_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(run_cli_async(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
