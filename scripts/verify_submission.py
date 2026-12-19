#!/usr/bin/env python3
"""Strict automated validator for all course deliverables and invariants."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agent_harness.core.versioning import verify_patches_apply_cleanly
from agent_harness.storage.projector import READ_TARGET_RE, compute_metric

REQUIRED_FILES = [
    "report.docx",
    "README.md",
    "run.py",
    "config.json",
    "changes.jsonl",
    "runs.jsonl",
    "results.jsonl",
]
REQUIRED_DIRS = ["src", "changes"]
SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"NEWAPI_KEY\s*=\s*['\"]sk-"),
]


def verify(
    root: Path,
    *,
    allow_partial: bool = False,
    expected_results: int | None = 4813,
) -> list[str]:
    errors: list[str] = []

    # 1. Check required files & directories
    for fname in REQUIRED_FILES:
        p = root / fname
        if not p.is_file():
            if allow_partial and fname in ("report.docx", "changes.jsonl", "runs.jsonl", "results.jsonl"):
                continue
            errors.append(f"Missing required file: {fname}")
    for dname in REQUIRED_DIRS:
        if not (root / dname).is_dir():
            errors.append(f"Missing required directory: {dname}/")

    # 2. Scan src/, run.py, README.md, config.json for leaked API keys
    for check_path in [root / "run.py", root / "README.md", root / "config.json", *(root / "src").rglob("*.py")]:
        if not check_path.is_file():
            continue
        text = check_path.read_text(encoding="utf-8", errors="ignore")
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                errors.append(f"Possible API secret leaked in {check_path.relative_to(root)}")

    # 3. Validate config.json
    cfg_path = root / "config.json"
    cfg: dict = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for key in ("model", "params", "limit", "metric"):
                if key not in cfg:
                    errors.append(f"config.json missing key: {key}")
            if not isinstance(cfg.get("params"), dict):
                errors.append("config.json 'params' must be an object")
            if not isinstance(cfg.get("limit"), int) or cfg["limit"] <= 0:
                errors.append("config.json 'limit' must be a positive integer")
        except Exception as exc:
            errors.append(f"config.json invalid JSON: {exc}")

    # 4. Validate changes/1.patch & 2.patch apply cleanly
    if not allow_partial or ((root / "changes" / "1.patch").exists() and (root / "changes" / "2.patch").exists()):
        patch_res = verify_patches_apply_cleanly(root)
        for pname, (ok, msg) in patch_res.items():
            if not ok:
                errors.append(f"changes/{pname} failed verification: {msg}")

    # 5. Validate runs.jsonl and results.jsonl consistency
    runs_path = root / "runs.jsonl"
    results_path = root / "results.jsonl"
    runs_by_key: dict[tuple[str, str], list[dict]] = defaultdict(list)

    if runs_path.is_file():
        for lineno, line in enumerate(runs_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"runs.jsonl:{lineno} invalid JSON: {exc}")
                continue
            for k in ("task_id", "version", "step", "action", "target", "result"):
                if k not in row:
                    errors.append(f"runs.jsonl:{lineno} missing key '{k}'")
            if row.get("version") not in ("V0", "V1", "V2"):
                errors.append(f"runs.jsonl:{lineno} invalid version: {row.get('version')}")
            if not isinstance(row.get("action"), str) or not isinstance(row.get("target"), str):
                errors.append(f"runs.jsonl:{lineno} action and target must be strings")
            res = row.get("result") or {}
            if res.get("status") not in ("ok", "error", "timeout"):
                errors.append(f"runs.jsonl:{lineno} invalid result.status: {res.get('status')}")
            if row.get("action") == "read" and res.get("status") == "ok":
                if not READ_TARGET_RE.match(row.get("target", "")):
                    errors.append(f"runs.jsonl:{lineno} read target format invalid: {row.get('target')}")
                if not res.get("hash"):
                    errors.append(f"runs.jsonl:{lineno} successful read missing result.hash")
            runs_by_key[(str(row.get("task_id")), str(row.get("version")))].append(row)

    # Check continuous 1..N steps per (task_id, version)
    for key, rows in runs_by_key.items():
        steps = [r["step"] for r in rows]
        if steps != list(range(1, len(rows) + 1)):
            errors.append(f"runs.jsonl non-continuous steps for {key}: {steps[:10]}")

    if results_path.is_file():
        seen_results: set[tuple[str, str]] = set()
        result_lines = [
            ln for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if not allow_partial and expected_results is not None and len(result_lines) != expected_results:
            errors.append(f"results.jsonl expected {expected_results} lines, found {len(result_lines)}")

        limit = int(cfg.get("limit") or 0)
        metric_name = str(cfg.get("metric") or "repeat_reads")
        for lineno, line in enumerate(result_lines, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"results.jsonl:{lineno} invalid JSON: {exc}")
                continue
            key = (str(row.get("task_id")), str(row.get("version")))
            if key in seen_results:
                errors.append(f"results.jsonl:{lineno} duplicate (task_id, version): {key}")
            seen_results.add(key)

            stop = row.get("stop")
            if stop not in ("finish", "limit", "error", "timeout"):
                errors.append(f"results.jsonl:{lineno} invalid stop reason: {stop}")
            step_rows = runs_by_key.get(key, [])
            if row.get("steps") != len(step_rows):
                errors.append(
                    f"results.jsonl:{lineno} steps={row.get('steps')} != runs.jsonl count={len(step_rows)} for {key}"
                )
            if stop == "limit" and limit and row.get("steps") != limit:
                errors.append(
                    f"results.jsonl:{lineno} stop='limit' requires steps=={limit}, got {row.get('steps')}"
                )
            if stop == "finish" and (not step_rows or step_rows[-1].get("action") != "finish"):
                errors.append(f"results.jsonl:{lineno} stop='finish' must end with finish step in runs.jsonl")
            if not isinstance(row.get("patch"), str):
                errors.append(f"results.jsonl:{lineno} patch must be string")
            expected_metric = compute_metric(metric_name, step_rows)
            if row.get("metric") != expected_metric:
                errors.append(
                    f"results.jsonl:{lineno} metric={row.get('metric')} != recomputed {expected_metric} for {key}"
                )

    # 6. Validate changes.jsonl (2 rows + valid step references)
    changes_path = root / "changes.jsonl"
    if changes_path.is_file():
        clines = [ln for ln in changes_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not allow_partial and len(clines) != 2:
            errors.append(f"changes.jsonl must have exactly 2 lines, found {len(clines)}")
        for idx, ln in enumerate(clines, start=1):
            row = json.loads(ln)
            rd = row.get("round")
            if rd not in (1, 2):
                errors.append(f"changes.jsonl:{idx} round must be 1 or 2")
            before_ver = "V0" if rd == 1 else "V1"
            after_ver = "V1" if rd == 1 else "V2"
            for field, ver in (("before", before_ver), ("after", after_ver)):
                ref = row.get(field)
                if not isinstance(ref, list) or len(ref) != 2:
                    errors.append(f"changes.jsonl:{idx} '{field}' must be [task_id, step]")
                elif runs_by_key:
                    tid, st = str(ref[0]), int(ref[1])
                    step_rows = runs_by_key.get((tid, ver), [])
                    if not any(r["step"] == st for r in step_rows):
                        errors.append(
                            f"changes.jsonl:{idx} '{field}' [{tid}, {st}] not found in runs.jsonl for {ver}"
                        )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify course submission integrity")
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--allow-partial", action="store_true", help="Skip total line count check during dev")
    parser.add_argument(
        "--expected-results",
        type=int,
        default=None,
        help="Expected line count in results.jsonl (defaults to manifest-derived count or 4813)",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional manifest JSONL; auto-computes expected results = dev1 + dev2 + 2*test",
    )
    args = parser.parse_args()

    expected = args.expected_results
    if expected is None and args.manifest:
        from agent_harness.orchestration.manifest import load_manifest_file

        tasks = load_manifest_file(args.manifest)
        d1 = sum(1 for t in tasks if t.split == "dev_round_1")
        d2 = sum(1 for t in tasks if t.split == "dev_round_2")
        ts = sum(1 for t in tasks if t.split == "test")
        expected = d1 + d2 + 2 * ts
    if expected is None:
        expected = 4813

    errs = verify(Path(args.root).resolve(), allow_partial=args.allow_partial, expected_results=expected)
    if errs:
        print(f"VERIFICATION FAILED ({len(errs)} error(s)):")
        for e in errs[:50]:
            print(f"  - {e}")
        return 1
    print("VERIFICATION PASSED (all checked invariants satisfied).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
