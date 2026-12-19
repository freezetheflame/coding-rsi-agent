"""SQL-powered TrajectoryMiner for data-driven RSI root-cause attribution."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from agent_harness.storage.projector import (
    compute_overlap_reads,
    compute_repeat_reads,
    compute_wasted_steps,
    project_step_events,
)
from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.types import VersionTag


@dataclass
class DiagnosticReport:
    version: VersionTag
    metric_name: str
    total_runs: int
    non_empty_patches: int
    edited_runs: int
    finish_runs: int
    stop_counts: dict[str, int]
    mean_steps: float
    mean_first_edit_step: float | None
    mean_metric: float | None
    total_repeat_reads: int
    total_overlap_reads: int
    total_read_log_steps: int
    total_tool_errors: int
    cache_hit_rate: float
    tool_error_breakdown: list[dict[str, Any]] = field(default_factory=list)
    repeat_read_hotspots: list[dict[str, Any]] = field(default_factory=list)
    overlap_read_hotspots: list[dict[str, Any]] = field(default_factory=list)
    bloated_patch_anomalies: list[dict[str, Any]] = field(default_factory=list)
    post_edit_rereads: list[dict[str, Any]] = field(default_factory=list)
    representative_traces: list[dict[str, Any]] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            f"# Trajectory Diagnostic Report — Version {self.version}",
            "",
            "## 1. Executive Summary",
            f"- Official runs analyzed: **{self.total_runs}**",
            f"- Clean `finish` completions: **{self.finish_runs}/{self.total_runs}** ({100.0 * self.finish_runs / max(1, self.total_runs):.1f}%)",
            f"- Runs that executed at least one `edit`: **{self.edited_runs}/{self.total_runs}** (mean first edit step: **{f'{self.mean_first_edit_step:.1f}' if self.mean_first_edit_step else 'N/A'}**)",
            f"- Non-empty patches: **{self.non_empty_patches}/{self.total_runs}** ({100.0 * self.non_empty_patches / max(1, self.total_runs):.1f}%)",
            f"- Stop breakdown: `{json.dumps(self.stop_counts)}`",
            f"- Mean action steps: **{self.mean_steps:.2f}**",
            f"- Primary metric (`{self.metric_name}`) mean: **{f'{self.mean_metric:.2f}' if self.mean_metric is not None else 'N/A'}**",
            f"- Waste breakdown across suite: `tool_errors={self.total_tool_errors}`, `overlap_reads={self.total_overlap_reads}`, `read_log_churn={self.total_read_log_steps}`, `exact_repeat_reads={self.total_repeat_reads}`",
            f"- Aggregate Prefix Cache hit rate: **{self.cache_hit_rate:.1%}**",
            "",
            "## 2. Tool Error Breakdown & Concrete Failing Commands",
        ]
        if self.tool_error_breakdown:
            for item in self.tool_error_breakdown[:10]:
                lines.append(
                    f"- `{item['action']}` ({item['status']}): **{item['cnt']}x** | sample target: `{item['sample_target']}` | err: `{item['sample_error']}`"
                )
        else:
            lines.append("- No tool errors recorded.")

        lines.append("\n## 3. Overlapping Unchanged Read Hotspots (Same File, Overlapping Lines Without Intervening Edit)")
        if self.overlap_read_hotspots:
            for h in self.overlap_read_hotspots[:12]:
                lines.append(
                    f"- Task `{h['task_id']}` file `{h['path']}`: **{h['overlap_count']}** overlapping reads across steps {h['steps']} (ranges: {h['ranges'][:6]})"
                )
        else:
            lines.append("- No overlapping unchanged reads detected.")

        if self.bloated_patch_anomalies:
            lines.append("\n## 4. Bloated Patch / Line-Ending (CRLF->LF) Anomalies (>30KB Diffs)")
            for a in self.bloated_patch_anomalies[:8]:
                lines.append(
                    f"- Task `{a['task_id']}`: patch size **{a['patch_bytes']:,} bytes** ({a['diff_lines']} diff lines) — check CRLF preservation in `fs_provider.write_text`!"
                )

        lines.append("\n## 5. Exact Repeat-Read & Post-Edit Re-Read Signals")
        if self.repeat_read_hotspots:
            for h in self.repeat_read_hotspots[:8]:
                lines.append(
                    f"- Exact repeat: `{h['task_id']}` `{h['target']}` (hash `{h['content_hash']}`): {h['read_count']}x at steps {h['steps']}"
                )
        if self.post_edit_rereads:
            for p in self.post_edit_rereads[:8]:
                lines.append(
                    f"- Post-edit re-read: `{p['task_id']}` `{p['path']}` edited at step {p['edit_step']}, re-read at step {p['reread_step']} (hash changed: {p['hash_changed']})"
                )
        if not self.repeat_read_hotspots and not self.post_edit_rereads:
            lines.append("- None.")

        lines.append("\n## 6. Representative High-Friction Trajectories (Exact [task_id, step] Evidence)")
        for trace in self.representative_traces[:5]:
            lines.append(
                f"\n### Task `{trace['task_id']}` (stop={trace['stop']}, steps={trace['steps']}, "
                f"{self.metric_name}={trace['metric']}, first_edit={trace['first_edit']}, patch_bytes={trace['patch_bytes']})"
            )
            for s in trace["steps_excerpt"]:
                lines.append(
                    f"  - step {s['step']}: `{s['action']}` target=`{s['target']}` status=`{s['status']}`"
                    + (f" hash=`{s['hash']}`" if s.get("hash") else "")
                    + (f" err=`{s['error']}`" if s.get("error") else "")
                )

        return "\n".join(lines)


class TrajectoryMiner:
    """Queries SQLite Event Store to aggregate systematic harness failure & waste patterns."""

    def __init__(self, store: SQLiteEventStore) -> None:
        self.store = store

    def analyze(self, version: VersionTag, *, top_k_traces: int = 5) -> DiagnosticReport:
        runs = self.store.get_official_runs(version=version)
        total_runs = len(runs)
        metric_name = str(runs[0].get("metric_name") or "wasted_steps") if runs else "wasted_steps"
        if total_runs == 0:
            return DiagnosticReport(
                version=version,
                metric_name=metric_name,
                total_runs=0,
                non_empty_patches=0,
                edited_runs=0,
                finish_runs=0,
                stop_counts={},
                mean_steps=0.0,
                mean_first_edit_step=None,
                mean_metric=None,
                total_repeat_reads=0,
                total_overlap_reads=0,
                total_read_log_steps=0,
                total_tool_errors=0,
                cache_hit_rate=0.0,
            )

        non_empty = sum(1 for r in runs if (r.get("patch") or "").strip())
        finish_runs = sum(1 for r in runs if r.get("stop_reason") == "finish")
        stop_counts: dict[str, int] = {}
        for r in runs:
            sr = str(r.get("stop_reason") or "error")
            stop_counts[sr] = stop_counts.get(sr, 0) + 1

        mean_steps = sum(int(r.get("steps") or 0) for r in runs) / total_runs
        total_prompt = sum(int(r.get("total_prompt_tokens") or 0) for r in runs)
        total_cached = sum(int(r.get("total_cached_tokens") or 0) for r in runs)
        cache_hit = (total_cached / total_prompt) if total_prompt > 0 else 0.0

        first_edit_steps: list[int] = []
        total_repeat_reads = 0
        total_overlap_reads = 0
        total_read_log = 0
        total_tool_errors = 0
        wasted_values: list[float] = []
        overlap_hotspots: list[dict[str, Any]] = []
        bloated_patches: list[dict[str, Any]] = []
        post_edit_rereads: list[dict[str, Any]] = []
        per_run_stats: list[tuple[dict[str, Any], int | None, int | None]] = []

        for r in runs:
            step_evs = self.store.get_step_events(r["run_id"])
            proj = project_step_events(task_id=r["task_id"], version=r["version"], step_events=step_evs)
            rr = compute_repeat_reads(proj) or 0
            ov = compute_overlap_reads(proj)
            ws = compute_wasted_steps(proj)
            rl = sum(1 for e in proj if e["action"] == "read_log")
            te = sum(1 for e in proj if e["result"]["status"] != "ok")

            total_repeat_reads += rr
            total_overlap_reads += ov
            total_read_log += rl
            total_tool_errors += te
            if r.get("metric_value") is not None:
                wasted_values.append(float(r["metric_value"]))
            elif ws is not None:
                wasted_values.append(float(ws))

            first_ed = next(
                (int(e["step"]) for e in step_evs if e["action"] == "edit" and e["status"] == "ok"),
                None,
            )
            if first_ed is not None:
                first_edit_steps.append(first_ed)

            patch_str = r.get("patch") or ""
            if len(patch_str) > 30_000:
                bloated_patches.append(
                    {
                        "task_id": r["task_id"],
                        "patch_bytes": len(patch_str),
                        "diff_lines": len(patch_str.splitlines()),
                    }
                )

            # Collect per-file overlapping read hotspots and post-edit re-reads
            seen_by_file: dict[str, list[tuple[int, int, int]]] = {}
            overlap_by_file: dict[str, list[tuple[int, str]]] = {}
            last_read_hash: dict[str, str] = {}
            edited_step_by_file: dict[str, int] = {}

            for ev in step_evs:
                act = ev["action"]
                tgt = str(ev["target"] or "")
                st = int(ev["step"])
                if act == "edit" and ev["status"] == "ok":
                    seen_by_file.pop(tgt, None)
                    edited_step_by_file[tgt] = st
                elif act == "read" and ev["status"] == "ok" and ":" in tgt:
                    fpath, span = tgt.rsplit(":", 1)
                    parts = span.split("-")
                    h = str(ev.get("content_hash") or "")
                    if fpath in edited_step_by_file:
                        prev_h = last_read_hash.get(fpath, "")
                        post_edit_rereads.append(
                            {
                                "task_id": r["task_id"],
                                "path": fpath,
                                "edit_step": edited_step_by_file[fpath],
                                "reread_step": st,
                                "hash_changed": bool(prev_h and h and prev_h != h),
                            }
                        )
                        del edited_step_by_file[fpath]
                    last_read_hash[fpath] = h
                    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                        s, e = int(parts[0]), int(parts[1])
                        prev = seen_by_file.setdefault(fpath, [])
                        if any(not (e < ps or s > pe) for ps, pe, _ in prev):
                            overlap_by_file.setdefault(fpath, []).append((st, span))
                        prev.append((s, e, st))

            for fpath, hits in overlap_by_file.items():
                if hits:
                    overlap_hotspots.append(
                        {
                            "task_id": r["task_id"],
                            "path": fpath,
                            "overlap_count": len(hits),
                            "steps": [st for st, _ in hits],
                            "ranges": [sp for _, sp in hits],
                        }
                    )

            per_run_stats.append((r, ws, first_ed))

        overlap_hotspots.sort(key=lambda x: x["overlap_count"], reverse=True)
        bloated_patches.sort(key=lambda x: x["patch_bytes"], reverse=True)

        # Tool error breakdown with concrete failing targets
        err_rows = self.store.query(
            """
            SELECT e.action, e.status, e.target, e.payload_json
            FROM events e
            JOIN runs r ON e.run_id = r.run_id
            WHERE r.is_official = 1 AND r.version = ?
              AND e.event_type = 'step_action' AND e.status != 'ok'
            """,
            (version,),
        )
        err_groups: Counter[tuple[str, str, str]] = Counter()
        sample_target_by_grp: dict[tuple[str, str, str], str] = {}
        for er in err_rows:
            payload = json.loads(er.get("payload_json") or "{}")
            err_msg = str(payload.get("error") or "")[:80]
            grp = (str(er["action"]), str(er["status"]), err_msg)
            err_groups[grp] += 1
            sample_target_by_grp.setdefault(grp, str(er.get("target") or "")[:90])

        formatted_errors = [
            {
                "action": act,
                "status": st,
                "cnt": cnt,
                "sample_error": emsg,
                "sample_target": sample_target_by_grp[(act, st, emsg)],
            }
            for (act, st, emsg), cnt in err_groups.most_common(12)
        ]

        # Exact repeat-read hotspots
        rr_rows = self.store.query(
            """
            SELECT r.task_id, e.target, e.content_hash,
                   COUNT(*) AS read_count,
                   GROUP_CONCAT(e.step, ',') AS steps_csv
            FROM events e
            JOIN runs r ON e.run_id = r.run_id
            WHERE r.is_official = 1 AND r.version = ?
              AND e.event_type = 'step_action'
              AND e.action = 'read' AND e.status = 'ok'
              AND e.content_hash IS NOT NULL
            GROUP BY r.run_id, e.target, e.content_hash
            HAVING COUNT(*) > 1
            ORDER BY read_count DESC
            LIMIT 15
            """,
            (version,),
        )
        rr_hotspots = [
            {
                "task_id": r["task_id"],
                "target": r["target"],
                "content_hash": r["content_hash"],
                "read_count": int(r["read_count"]),
                "steps": [int(s) for s in str(r["steps_csv"]).split(",") if s.isdigit()],
            }
            for r in rr_rows
        ]

        # Representative high-friction trajectories
        per_run_stats.sort(
            key=lambda x: (
                x[1] if x[1] is not None else 0,
                0 if x[0].get("stop_reason") == "finish" else 1,
                0 if x[2] is not None else 1,
            ),
            reverse=True,
        )
        traces: list[dict[str, Any]] = []
        for r, ws, first_ed in per_run_stats[:top_k_traces]:
            step_evs = self.store.get_step_events(r["run_id"])
            excerpt = []
            for ev in step_evs[:30]:
                payload = json.loads(ev.get("payload_json") or "{}")
                excerpt.append(
                    {
                        "step": int(ev["step"]),
                        "action": ev["action"],
                        "target": str(ev["target"] or "")[:100],
                        "status": ev["status"],
                        "hash": ev.get("content_hash"),
                        "error": str(payload.get("error") or "")[:90],
                    }
                )
            traces.append(
                {
                    "task_id": r["task_id"],
                    "stop": r.get("stop_reason"),
                    "steps": int(r.get("steps") or 0),
                    "metric": r.get("metric_value") if r.get("metric_value") is not None else ws,
                    "first_edit": first_ed,
                    "patch_bytes": len(r.get("patch") or ""),
                    "steps_excerpt": excerpt,
                }
            )

        mean_metric = (sum(wasted_values) / len(wasted_values)) if wasted_values else None
        mean_first_edit = (sum(first_edit_steps) / len(first_edit_steps)) if first_edit_steps else None

        return DiagnosticReport(
            version=version,
            metric_name=metric_name,
            total_runs=total_runs,
            non_empty_patches=non_empty,
            edited_runs=len(first_edit_steps),
            finish_runs=finish_runs,
            stop_counts=stop_counts,
            mean_steps=mean_steps,
            mean_first_edit_step=mean_first_edit,
            mean_metric=mean_metric,
            total_repeat_reads=total_repeat_reads,
            total_overlap_reads=total_overlap_reads,
            total_read_log_steps=total_read_log,
            total_tool_errors=total_tool_errors,
            cache_hit_rate=cache_hit,
            tool_error_breakdown=formatted_errors,
            repeat_read_hotspots=rr_hotspots,
            overlap_read_hotspots=overlap_hotspots[:15],
            bloated_patch_anomalies=bloated_patches[:10],
            post_edit_rereads=post_edit_rereads[:15],
            representative_traces=traces,
        )
