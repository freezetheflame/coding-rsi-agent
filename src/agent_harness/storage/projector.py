"""Deterministic projection from SQLite Event Store to course JSONL deliverables.

Enforces every hard schema invariant required by the course specification:
- Continuous 1-based step numbering per (task_id, version)
- All successful `read` steps carry target "<posix_rel_path>:<start>-<end>" and result.hash
- Exact repeat_reads calculation (0 when steps>0 with no repeats; null when steps==0)
- Exact step count alignment between runs.jsonl and results.jsonl
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from agent_harness.storage.sqlite_store import SQLiteEventStore

READ_TARGET_RE = re.compile(r"^[^\\:]+:\d+-\d+$")


def compute_repeat_reads(step_rows: list[dict[str, Any]]) -> int | None:
    """Compute course-defined repeat_reads metric from a run's runs.jsonl rows.

    Returns None when there are no step logs (e.g. error/timeout before step 1).
    Returns 0 when there are logs and no repeated successful reads.
    """
    if not step_rows:
        return None
    seen: Counter[tuple[str, str]] = Counter()
    for row in step_rows:
        if row.get("action") != "read":
            continue
        res = row.get("result") or {}
        if res.get("status") != "ok":
            continue
        target = str(row.get("target") or "")
        digest = str(res.get("hash") or "")
        if target and digest:
            seen[(target, digest)] += 1
    return sum(max(0, count - 1) for count in seen.values())


def compute_overlap_reads(step_rows: list[dict[str, Any]]) -> int:
    """Count successful `read` steps whose line range overlaps an earlier unchanged read of the same file."""
    seen_ranges: dict[str, list[tuple[int, int]]] = {}
    overlaps = 0
    for row in step_rows:
        act = row.get("action")
        res = row.get("result") or {}
        tgt = str(row.get("target") or "")
        if act == "edit" and res.get("status") == "ok":
            seen_ranges.pop(tgt, None)
        elif act == "read" and res.get("status") == "ok" and ":" in tgt:
            fpath, span = tgt.rsplit(":", 1)
            parts = span.split("-")
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                s, e = int(parts[0]), int(parts[1])
                prev = seen_ranges.setdefault(fpath, [])
                if any(not (e < ps or s > pe) for ps, pe in prev):
                    overlaps += 1
                prev.append((s, e))
    return overlaps


def compute_wasted_steps(step_rows: list[dict[str, Any]]) -> int | None:
    """Deterministic process metric computable solely from runs.jsonl:

    wasted_steps = non-ok tool steps (error/timeout)
                 + read_log truncation-recovery churn steps
                 + overlapping reads on unchanged files.
    Returns None when step_rows is empty (steps == 0), else non-negative int.
    """
    if not step_rows:
        return None
    non_ok = sum(1 for r in step_rows if (r.get("result") or {}).get("status") != "ok")
    read_log_churn = sum(1 for r in step_rows if r.get("action") == "read_log")
    overlap_reads = compute_overlap_reads(step_rows)
    return non_ok + read_log_churn + overlap_reads


def compute_metric(metric_name: str, step_rows: list[dict[str, Any]]) -> int | float | None:
    """Dispatch metric computation by config.json metric name."""
    if metric_name == "repeat_reads":
        return compute_repeat_reads(step_rows)
    if metric_name == "wasted_steps":
        return compute_wasted_steps(step_rows)
    if not step_rows:
        return None
    if metric_name == "overlap_reads":
        return compute_overlap_reads(step_rows)
    if metric_name == "tool_errors":
        return sum(1 for r in step_rows if (r.get("result") or {}).get("status") == "error")
    if metric_name == "edit_errors":
        return sum(
            1
            for r in step_rows
            if r.get("action") == "edit" and (r.get("result") or {}).get("status") == "error"
        )
    raise ValueError(f"Unsupported metric_name: {metric_name}")


def project_step_events(
    *,
    task_id: str,
    version: str,
    step_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert raw SQLite step_action rows into validated runs.jsonl dicts."""
    rows: list[dict[str, Any]] = []
    for expected_step, ev in enumerate(step_events, start=1):
        step = int(ev["step"])
        if step != expected_step:
            raise ValueError(
                f"Invariant violation in {task_id} ({version}): "
                f"expected step {expected_step}, got {step}"
            )
        action = str(ev["action"] or "")
        target = str(ev["target"] or "")
        status = str(ev["status"] or "error")
        payload = json.loads(ev.get("payload_json") or "{}")
        result: dict[str, Any] = {"status": status}

        if action == "read" and status == "ok":
            content_hash = ev.get("content_hash") or payload.get("hash")
            if not READ_TARGET_RE.match(target):
                raise ValueError(
                    f"Invariant violation: successful read target '{target}' "
                    "must match '<posix_rel_path>:<start>-<end>'"
                )
            if not content_hash:
                raise ValueError(
                    f"Invariant violation: successful read at {task_id} step {step} missing hash"
                )
            result["hash"] = str(content_hash)

        rows.append(
            {
                "task_id": task_id,
                "version": version,
                "step": step,
                "action": action,
                "target": target,
                "result": result,
            }
        )
    return rows


def export_run_to_dir(
    store: SQLiteEventStore,
    run_id: str,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """Write single-run runs.jsonl and results.jsonl into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(f"Run not found: {run_id}")

    step_events = store.get_step_events(run_id)
    run_rows = project_step_events(
        task_id=run["task_id"],
        version=run["version"],
        step_events=step_events,
    )
    metric_val = compute_metric(run["metric_name"], run_rows)
    result_row = {
        "task_id": run["task_id"],
        "version": run["version"],
        "steps": len(run_rows),
        "stop": run["stop_reason"] or "error",
        "metric": metric_val,
        "patch": run["patch"] or "",
    }

    runs_path = out / "runs.jsonl"
    results_path = out / "results.jsonl"
    with runs_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in run_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with results_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(result_row, ensure_ascii=False) + "\n")
    return runs_path, results_path


def export_all_official(
    store: SQLiteEventStore,
    runs_path: str | Path,
    results_path: str | Path,
    *,
    versions: list[str] | None = None,
) -> tuple[int, int]:
    """Deterministically export all official runs from SQLite to merged JSONL files."""
    runs_p = Path(runs_path)
    results_p = Path(results_path)
    runs_p.parent.mkdir(parents=True, exist_ok=True)
    results_p.parent.mkdir(parents=True, exist_ok=True)

    official_runs = store.get_official_runs()
    if versions:
        allowed = set(versions)
        official_runs = [r for r in official_runs if r["version"] in allowed]

    total_step_lines = 0
    total_result_lines = 0
    with (
        runs_p.open("w", encoding="utf-8", newline="\n") as rf,
        results_p.open("w", encoding="utf-8", newline="\n") as resf,
    ):
        for run in official_runs:
            step_events = store.get_step_events(run["run_id"])
            run_rows = project_step_events(
                task_id=run["task_id"],
                version=run["version"],
                step_events=step_events,
            )
            metric_val = compute_metric(run["metric_name"], run_rows)
            for row in run_rows:
                rf.write(json.dumps(row, ensure_ascii=False) + "\n")
                total_step_lines += 1
            res_row = {
                "task_id": run["task_id"],
                "version": run["version"],
                "steps": len(run_rows),
                "stop": run["stop_reason"] or "error",
                "metric": metric_val,
                "patch": run["patch"] or "",
            }
            resf.write(json.dumps(res_row, ensure_ascii=False) + "\n")
            total_result_lines += 1

    return total_step_lines, total_result_lines
