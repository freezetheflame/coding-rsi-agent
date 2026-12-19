"""Slash command handlers and `@path` file-mention expansion for the interactive CLI."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from agent_harness.core.session import InteractiveSession
from agent_harness.llm.profiles import BUILTIN_PROFILES

SLASH_COMMANDS: dict[str, str] = {
    "/help": "Show all slash commands and shortcuts",
    "/new": "Start a brand-new conversation session",
    "/sessions": "List recent persisted SQLite sessions",
    "/resume": "Resume a session by ID prefix: /resume <id>",
    "/fork": "Fork current conversation into a new branch session",
    "/rollback": "Rollback last N turns: /rollback [n=1]",
    "/compact": "Compact earlier history now (keeps Constraint Ledger & read_log)",
    "/plan": "Show or clear current Constraint Ledger plan (/plan clear)",
    "/diff": "Display syntax-highlighted git diff of current workspace",
    "/undo": "Revert the most recent file edit checkpoint",
    "/model": "Show or switch active model: /model <model_id>",
    "/protocol": "Switch API wire protocol: /protocol <chat_completions|responses>",
    "/mode": "Switch permission mode: /mode <ask|auto|plan>",
    "/thinking": "Toggle live reasoning display: /thinking <on|off>",
    "/stats": "Show detailed token, Prefix Cache, and context usage ledger",
    "/tools": "List registered coding tools",
    "/init": "Ask agent to scan repository and draft a concise AGENTS.md",
    "/exit": "Exit interactive CLI",
    "/quit": "Exit interactive CLI",
}

AT_FILE_RE = re.compile(r"(?<!\w)@([A-Za-z0-9_./\\-]+)")


@dataclass
class CommandResult:
    handled: bool
    should_exit: bool = False
    inject_prompt: str | None = None


def expand_at_mentions(text: str, session: InteractiveSession, *, max_file_chars: int = 8_000) -> tuple[str, list[str]]:
    """Expand valid `@relative/path` mentions by appending targeted file previews."""
    mentioned: list[str] = []
    blocks: list[str] = []
    seen: set[str] = set()

    for m in AT_FILE_RE.finditer(text):
        raw = m.group(1).rstrip(".,;:!?)")
        if not raw or raw in seen:
            continue
        seen.add(raw)
        try:
            norm = session.fs.normalize_rel_path(raw)
            full = session.fs.root / norm
            if not full.is_file():
                continue
            content = session.fs.read_text(norm)
            lines = content.splitlines()
            preview_lines = [f"{i}| {ln}" for i, ln in enumerate(lines[:200], start=1)]
            body = "\n".join(preview_lines)
            if len(body) > max_file_chars:
                body = body[:max_file_chars] + "\n...[file preview truncated]"
            elif len(lines) > 200:
                body += f"\n...[showing lines 1-200 of {len(lines)}; use read() for more]"
            mentioned.append(norm)
            blocks.append(f"<attached_file path=\"{norm}\" total_lines=\"{len(lines)}\">\n{body}\n</attached_file>")
        except Exception:
            continue

    if not blocks:
        return (text, [])
    return (text + "\n\n" + "\n\n".join(blocks), mentioned)


def handle_slash_command(
    raw_line: str,
    *,
    session: InteractiveSession,
    console: Console,
    ui_state: dict[str, Any],
) -> CommandResult:
    """Execute a `/` command; returns CommandResult."""
    stripped = raw_line.strip()
    if not stripped.startswith("/"):
        return CommandResult(handled=False)

    parts = stripped.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit"):
        return CommandResult(handled=True, should_exit=True)

    if cmd == "/help":
        tbl = Table(title="Slash Commands", show_header=True, header_style="bold cyan", box=None)
        tbl.add_column("Command", style="bold green", no_wrap=True)
        tbl.add_column("Description")
        for k, desc in SLASH_COMMANDS.items():
            tbl.add_row(k, desc)
        console.print(tbl)
        console.print(
            "[dim]Tips: Use @path/to/file to attach a file inline; press Ctrl-C mid-turn to interrupt safely.[/dim]"
        )
        return CommandResult(handled=True)

    if cmd == "/new":
        new_id = session.start_new_session()
        console.print(f"[green]Started fresh session:[/green] [bold]{new_id}[/bold]")
        return CommandResult(handled=True)

    if cmd == "/sessions":
        rows = session.list_sessions(limit=15)
        if not rows:
            console.print("[dim]No persisted interactive sessions found yet.[/dim]")
            return CommandResult(handled=True)
        tbl = Table(title="Recent Sessions (SQLite)", header_style="bold cyan")
        tbl.add_column("Session ID", style="bold")
        tbl.add_column("Model")
        tbl.add_column("Steps", justify="right")
        tbl.add_column("LLM Calls", justify="right")
        tbl.add_column("Cache Hit", justify="right")
        for r in rows:
            pt = int(r.get("total_prompt_tokens") or 0)
            ct = int(r.get("total_cached_tokens") or 0)
            hit = f"{100.0 * ct / pt:.0f}%" if pt > 0 else "-"
            mark = " *" if r["run_id"] == session.run_id else ""
            tbl.add_row(
                f"{r['run_id']}{mark}",
                str(r.get("model") or ""),
                str(r.get("steps") or 0),
                str(r.get("llm_calls") or 0),
                hit,
            )
        console.print(tbl)
        return CommandResult(handled=True)

    if cmd == "/resume":
        if not arg:
            console.print("[yellow]Usage: /resume <session_id_prefix> (run /sessions to list)[/yellow]")
            return CommandResult(handled=True)
        ok, msg = session.resume_session(arg)
        style = "green" if ok else "red"
        console.print(f"[{style}]{msg}[/{style}]")
        return CommandResult(handled=True)

    if cmd == "/fork":
        new_id = session.fork_session()
        console.print(f"[green]Forked current session into new branch:[/green] [bold]{new_id}[/bold]")
        return CommandResult(handled=True)

    if cmd == "/rollback":
        n = 1
        if arg:
            try:
                n = int(arg)
            except ValueError:
                console.print("[red]Usage: /rollback [positive integer][/red]")
                return CommandResult(handled=True)
        ok, msg = session.rollback(n)
        console.print(f"[{'green' if ok else 'yellow'}]{msg}[/{'green' if ok else 'yellow'}]")
        return CommandResult(handled=True)

    if cmd == "/compact":
        ok, msg = session.manual_compact()
        console.print(f"[{'green' if ok else 'yellow'}]{msg}[/{'green' if ok else 'yellow'}]")
        return CommandResult(handled=True)

    if cmd == "/plan":
        if arg.lower() == "clear":
            session.ledger.plan = ""
            session.ledger.target_files.clear()
            console.print("[green]Cleared Constraint Ledger plan.[/green]")
            return CommandResult(handled=True)
        rendered = session.ledger.render()
        if not rendered:
            console.print("[dim]Constraint Ledger is currently empty.[/dim]")
        else:
            console.print(Panel(Markdown(rendered), title="Constraint Ledger", border_style="cyan"))
        return CommandResult(handled=True)

    if cmd == "/diff":
        diff = session.fs.git_diff()
        if not diff.strip():
            console.print("[dim]Working tree has no uncommitted changes.[/dim]")
        else:
            console.print(Syntax(diff[:12000], "diff", theme="monokai", line_numbers=False))
            if len(diff) > 12000:
                console.print(f"[dim]... truncated ({len(diff)} total chars)[/dim]")
        return CommandResult(handled=True)

    if cmd == "/undo":
        res = session.undo_edit()
        console.print(f"[{'green' if res.ok else 'yellow'}]{res.message}[/{'green' if res.ok else 'yellow'}]")
        return CommandResult(handled=True)

    if cmd == "/model":
        if not arg:
            console.print(f"Active model: [bold cyan]{session.router.default_model}[/bold cyan]")
            console.print("Known profiles: " + ", ".join(BUILTIN_PROFILES.keys()))
            return CommandResult(handled=True)
        session.set_model(arg)
        console.print(f"[green]Switched model to:[/green] [bold cyan]{session.router.default_model}[/bold cyan]")
        return CommandResult(handled=True)

    if cmd == "/protocol":
        if not arg:
            cur = session.router.default_params.get("protocol", "chat_completions")
            console.print(f"Active protocol: [bold cyan]{cur}[/bold cyan] (options: chat_completions, responses)")
            return CommandResult(handled=True)
        try:
            session.set_protocol(arg)
            console.print(
                f"[green]Switched protocol to:[/green] [bold cyan]{session.router.default_params['protocol']}[/bold cyan]"
            )
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
        return CommandResult(handled=True)

    if cmd == "/mode":
        if not arg:
            console.print(f"Active mode: [bold cyan]{session.permission.mode}[/bold cyan] (options: ask, auto, plan)")
            return CommandResult(handled=True)
        mode_val = arg.lower()
        if mode_val not in ("ask", "auto", "plan"):
            console.print("[red]Invalid mode. Choose from: ask, auto, plan[/red]")
            return CommandResult(handled=True)
        session.set_mode(mode_val)  # type: ignore[arg-type]
        console.print(f"[green]Switched permission mode to:[/green] [bold yellow]{mode_val}[/bold yellow]")
        return CommandResult(handled=True)

    if cmd == "/thinking":
        if arg.lower() in ("on", "true", "1"):
            ui_state["show_thinking"] = True
        elif arg.lower() in ("off", "false", "0"):
            ui_state["show_thinking"] = False
        else:
            ui_state["show_thinking"] = not bool(ui_state.get("show_thinking", True))
        state_str = "ON" if ui_state["show_thinking"] else "OFF"
        console.print(f"[green]Live reasoning display:[/green] [bold]{state_str}[/bold]")
        return CommandResult(handled=True)

    if cmd == "/tools":
        tbl = Table(title="Registered Coding Tools", header_style="bold cyan")
        tbl.add_column("Tool", style="bold green")
        tbl.add_column("Description")
        for name in sorted(session.tools.names()):
            tool = session.tools.get(name)
            if tool:
                tbl.add_row(name, tool.description)
        console.print(tbl)
        return CommandResult(handled=True)

    if cmd == "/stats":
        st = session.get_stats()
        tbl = Table(title=f"Session Telemetry ({st['session_id']})", header_style="bold cyan")
        tbl.add_column("Metric", style="bold")
        tbl.add_column("Value", justify="right")
        tbl.add_row("Model / Protocol", f"{st['model']} ({st['protocol']})")
        tbl.add_row("Permission Mode", st["mode"])
        tbl.add_row("LLM Calls / Tool Steps", f"{st['llm_calls']} / {st['tool_steps']}")
        tbl.add_row("Messages / Compactions", f"{st['messages']} / {st['compactions']}")
        tbl.add_row(
            "Est. Active Context",
            f"~{st['est_context_tokens']:,} / {st['context_window']:,} tok ({st['context_pct']:.1f}%)",
        )
        tbl.add_row("Prompt Tokens (Total)", f"{st['prompt_tokens']:,}")
        tbl.add_row(
            "Prefix Cache Hits",
            f"{st['cached_tokens']:,} ({st['cache_hit_rate']:.1%})",
        )
        tbl.add_row("Uncached Prompt Tokens", f"{st['uncached_prompt_tokens']:,}")
        tbl.add_row(
            "Completion / Reasoning Tokens",
            f"{st['completion_tokens']:,} / {st['reasoning_tokens']:,}",
        )
        tbl.add_row("Weighted Token Cost (Eq. 3)", f"{st['weighted_tokens']:,.1f}")
        tbl.add_row("Undo Checkpoints Available", str(st["checkpoints"]))
        if st["instructions_loaded"]:
            tbl.add_row("Loaded Instructions", ", ".join(st["instructions_loaded"]))
        console.print(tbl)
        return CommandResult(handled=True)

    if cmd == "/init":
        init_prompt = (
            "Scan this repository using `glob` and `outline` (read pyproject.toml / package.json / README.md as needed) "
            "and create a concise, Codex-style directory-page `AGENTS.md` (strictly under 100 lines) summarizing: "
            "1) project architecture map, 2) build & test verification commands, and 3) key engineering invariants."
        )
        console.print("[cyan]Launching `/init` repository scan to draft AGENTS.md...[/cyan]")
        return CommandResult(handled=True, inject_prompt=init_prompt)

    console.print(f"[yellow]Unknown command `{cmd}`. Type /help for available commands.[/yellow]")
    return CommandResult(handled=True)
