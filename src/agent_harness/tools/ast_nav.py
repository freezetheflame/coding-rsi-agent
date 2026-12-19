"""AST-powered code symbol navigation (Python stdlib ast + extensible multi-language seam)."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from agent_harness.core.seams import SymbolExtractor, SymbolInfo


class PythonAstSymbolExtractor:
    """Zero-dependency Python AST outline extractor with exact line spans & signatures."""

    def supports(self, rel_path: str) -> bool:
        return Path(rel_path).suffix.lower() in (".py", ".pyi")

    def extract_symbols(self, rel_path: str, source: str) -> list[SymbolInfo]:
        try:
            tree = ast.parse(source, filename=rel_path)
        except SyntaxError:
            return []

        symbols: list[SymbolInfo] = []

        def _fmt_args(args: ast.arguments) -> str:
            parts: list[str] = []
            for a in args.posonlyargs:
                parts.append(a.arg)
            if args.posonlyargs:
                parts.append("/")
            for a in args.args:
                parts.append(a.arg)
            if args.vararg:
                parts.append(f"*{args.vararg.arg}")
            elif args.kwonlyargs:
                parts.append("*")
            for a in args.kwonlyargs:
                parts.append(a.arg)
            if args.kwarg:
                parts.append(f"**{args.kwarg.arg}")
            return ", ".join(parts)

        def _visit(node: ast.AST, parent: str = "") -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    bases = ", ".join(ast.unparse(b) for b in child.bases) if child.bases else ""
                    sig = f"class {child.name}({bases})" if bases else f"class {child.name}"
                    symbols.append(
                        SymbolInfo(
                            name=child.name,
                            kind="class",
                            start_line=child.lineno,
                            end_line=child.end_lineno or child.lineno,
                            signature=sig,
                            parent=parent,
                        )
                    )
                    _visit(child, parent=f"{parent}.{child.name}" if parent else child.name)
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    prefix = "async def" if isinstance(child, ast.AsyncFunctionDef) else "def"
                    ret = f" -> {ast.unparse(child.returns)}" if child.returns else ""
                    sig = f"{prefix} {child.name}({_fmt_args(child.args)}){ret}"
                    kind = (
                        "method"
                        if parent
                        else ("async_function" if isinstance(child, ast.AsyncFunctionDef) else "function")
                    )
                    symbols.append(
                        SymbolInfo(
                            name=child.name,
                            kind=kind,
                            start_line=child.lineno,
                            end_line=child.end_lineno or child.lineno,
                            signature=sig,
                            parent=parent,
                        )
                    )

        _visit(tree)
        return symbols


class RegexFallbackExtractor:
    """Lightweight fallback outline extractor for JS/TS/Go/Rust/C/C++ files."""

    PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("class", re.compile(r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_]\w*)")),
        ("struct", re.compile(r"^\s*(?:pub\s+)?(?:struct|enum|trait|interface)\s+([A-Za-z_]\w*)")),
        (
            "function",
            re.compile(
                r"^\s*(?:export\s+)?(?:async\s+)?(?:function|fn|func)\s+([A-Za-z_]\w*)"
            ),
        ),
    )

    def supports(self, rel_path: str) -> bool:
        return Path(rel_path).suffix.lower() in (
            ".js",
            ".ts",
            ".tsx",
            ".jsx",
            ".go",
            ".rs",
            ".java",
            ".c",
            ".cpp",
            ".h",
            ".hpp",
        )

    def extract_symbols(self, rel_path: str, source: str) -> list[SymbolInfo]:
        out: list[SymbolInfo] = []
        for idx, line in enumerate(source.splitlines(), start=1):
            for kind, pat in self.PATTERNS:
                m = pat.match(line)
                if m:
                    out.append(
                        SymbolInfo(
                            name=m.group(1),
                            kind=kind,
                            start_line=idx,
                            end_line=idx,
                            signature=line.strip()[:120],
                        )
                    )
                    break
        return out


class CompositeSymbolExtractor:
    """Pluggable multi-language SymbolExtractor registry (Python AST default)."""

    def __init__(self) -> None:
        self._extractors: list[SymbolExtractor] = [
            PythonAstSymbolExtractor(),
            RegexFallbackExtractor(),
        ]

    def register(self, extractor: SymbolExtractor, *, prepend: bool = True) -> None:
        if prepend:
            self._extractors.insert(0, extractor)
        else:
            self._extractors.append(extractor)

    def supports(self, rel_path: str) -> bool:
        return any(e.supports(rel_path) for e in self._extractors)

    def extract_symbols(self, rel_path: str, source: str) -> list[SymbolInfo]:
        for e in self._extractors:
            if e.supports(rel_path):
                return e.extract_symbols(rel_path, source)
        return []


def format_outline(rel_path: str, symbols: list[SymbolInfo], total_lines: int) -> str:
    if not symbols:
        return f"{rel_path} ({total_lines} lines): no top-level symbols detected."
    lines = [f"{rel_path} ({total_lines} lines):"]
    for sym in symbols:
        indent = "  " if sym.parent else ""
        span = (
            f"L{sym.start_line}-{sym.end_line}"
            if sym.end_line > sym.start_line
            else f"L{sym.start_line}"
        )
        lines.append(f"  {indent}[{span}] {sym.signature}")
    return "\n".join(lines)


def find_symbol_cross_file(
    *,
    fs: Any,
    extractor: SymbolExtractor,
    symbol_name: str,
    path: str = "",
    max_refs: int = 60,
) -> str:
    """Locate definitions (AST-verified) and call/reference sites across the repository."""
    name = symbol_name.strip()
    if not name:
        return "Symbol name must be non-empty."

    pattern = rf"\b{re.escape(name)}\b"
    matches = fs.search(pattern, path=path, is_regex=True, max_results=max_refs * 2)
    if not matches:
        return f"No definitions or references found for symbol {name!r}" + (f" in {path}" if path else ".")

    # Inspect candidate files with AST/SymbolExtractor to separate exact definitions from references
    candidate_files = sorted({m.path for m in matches})
    definitions: list[tuple[str, SymbolInfo]] = []
    def_lines_by_file: dict[str, set[int]] = {}

    for rel in candidate_files:
        if not extractor.supports(rel):
            continue
        try:
            source = fs.read_text(rel)
        except Exception:
            continue
        for sym in extractor.extract_symbols(rel, source):
            if sym.name == name:
                definitions.append((rel, sym))
                def_lines_by_file.setdefault(rel, set()).add(sym.start_line)

    references = [
        m for m in matches if m.line not in def_lines_by_file.get(m.path, set())
    ][:max_refs]

    out: list[str] = [f"Symbol lookup for `{name}`:"]
    out.append(f"\nDefinitions ({len(definitions)}):")
    if definitions:
        for rel, sym in definitions:
            parent_prefix = f"{sym.parent}." if sym.parent else ""
            span = f"L{sym.start_line}-{sym.end_line}" if sym.end_line > sym.start_line else f"L{sym.start_line}"
            out.append(f"  {rel}:{span} ({sym.kind}) {parent_prefix}{sym.signature}")
    else:
        out.append("  (none detected via AST)")

    out.append(f"\nReferences / Call sites ({len(references)}):")
    if references:
        for m in references:
            out.append(f"  {m.path}:{m.line}: {m.text}")
    else:
        out.append("  (none)")
    return "\n".join(out)
