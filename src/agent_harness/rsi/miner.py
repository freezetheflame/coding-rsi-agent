"""SQL-powered TrajectoryMiner for data-driven RSI root-cause attribution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from agent_harness.storage.sqlite_store import SQLiteEventStore
from agent_harness.types import VersionTag


@dataclass
class DiagnosticReport:
    version: VersionTag
    total_runs: int
    non_empty_patches: int
    stop_counts: dict[str, int]
    mean_steps: float
    mean_metric: float | None
    total_repeat_reads: int
    cache_hit_rate: float
    tool_error_breakdown: list[dict[str, Any]] = field(default_factory=list)
    repeat_read_hotspots: list[dict[str, Any]] = field(default_factory=list)
    post_edit_rereads: list[dict[str, Any]] = field(default_factory=list)
    representative_traces: list[dict[str, Any]] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = [
            f"# Trajectory Diagnostic Report — Version {self.version}",
            "",
            "## 1. Executive Summary",
            f"- Official runs analyzed: **{self.total_runs}**",
            f"- Non-empty patches: **{self.non_empty_patches}** ({(100.0 * self.non_empty_patches / max(1, self.total_runs)):.1f}%)",
            f"- Stop breakdown: `{json.dumps(self.stop_counts)}`",
            f"- Mean action steps: **{self.mean_steps:.2f}**",
            f"- Primary metric (`repeat_reads`) mean: **{self.mean_metric if self.mean_metric is not None else 'N/A'}** (total repeats: **{self.total_repeat_reads}**)",
            f"- Aggregate Prefix Cache hit rate: **{self.cache_hit_rate:.1%}**",
            "",
            "## 2. Tool Error Breakdown (Top Bottlenecks)",
        ]
        if self.tool_error_breakdown:
            for item in self.tool_error_breakdown[:10]:
                lines.append(
                    f"- `{item['action']}` ({item['status']}): {item['cnt']} occurrences | sample: `{item['sample_error']}`"
                )
        else:
            lines.append("- No tool errors recorded.")

        lines.append("\n## 3. Repeat-Read Hotspots (Exact Same Target & Content Hash)")
        if self.repeat_read_hotspots:
            for h in self.repeat_read_hotspots[:12]:
                lines.append(
                    f"- Task `{h['task_id']}` target `{h['target']}` (hash `{h['content_hash']}`): "
                    f"read {h['read_count']}x at steps {h['steps']}"
                )
        else:
            lines.append("- No repeat reads recorded.")

        lines.append("\n## 4. Post-Edit Re-Reads & Staleness Signals")
        if self.post_edit_rereads:
            for p in self.post_edit_rereads[:10]:
                lines.append(
                    f"- Task `{p['task_id']}` file `{p['path']}`: edited at step {p['edit_step']}, "
                    f"re-read at step {p['reread_step']} (hash changed: {p['hash_changed']})"
                )
        else:
            lines.append("- No post-edit re-read anomalies detected.")

        lines.append("\n## 5. Representative High-Friction Trajectories (Exact [task_id, step] Evidence)")
        for trace in self.representative_traces[:5]:
            lines.append(
                f"\n### Task `{trace['task_id']}` (stop={trace['stop']}, steps={trace['steps']}, "
                f"metric={trace['metric']}, patch={'yes' if trace['has_patch'] else 'no'})"
            )
            for s in trace["steps_excerpt"]:
                lines.append(
                    f"  - step {s['step']}: `{s['action']}` target=`{s['target']}` "
                    f"status=`{s['status']}`"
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
        if total_runs == 0:
            return DiagnosticReport(
                version=version,
                total_runs=0,
                non_empty_patches=0,
                stop_counts={},
                mean_steps=0.0,
                mean_metric=None,
                total_repeat_reads=0,
                cache_hit_rate=0.0,
            )

        non_empty = sum(1 for r in runs if (r.get("patch") or "").strip())
        stop_counts: dict[str, int] = {}
        for r in runs:
            sr = str(r.get("stop_reason") or "error")
            stop_counts[sr] = stop_counts.get(sr, 0) + 1

        mean_steps = sum(int(r.get("steps") or 0) for r in runs) / total_runs
        valid_metrics = [float(r["metric_value"]) for r in runs if r.get("metric_value") is not None]
        mean_metric = (sum(valid_metrics) / len(valid_metrics)) if valid_metrics else None
        total_repeat_reads = int(sum(valid_metrics))

        total_prompt = sum(int(r.get("total_prompt_tokens") or 0) for r in runs)
        total_cached = sum(int(r.get("total_cached_tokens") or 0) for r in runs)
        cache_hit = (total_cached / total_prompt) if total_prompt > 0 else 0.0

        # 1. Tool error breakdown
        tool_errors = self.store.query(
            """
            SELECT e.action, e.status, COUNT(*) AS cnt, MIN(e.payload_json) AS sample_payload
            FROM events e
            JOIN runs r ON e.run_id = r.run_id
            WHERE r.is_official = 1 AND r.version = ?
              AND e.event_type = 'step_action' AND e.status != 'ok'
            GROUP BY e.action, e.status
            ORDER BY cnt DESC
            LIMIT 15
            """,
            (version,),
        )
        formatted_errors: list[dict[str, Any]] = []
        for row in tool_errors:
            payload = json.loads(row.get("sample_payload") or "{}")
            formatted_errors.append(
                {
                    "action": row["action"],
                    "status": row["status"],
                    "cnt": int(row["cnt"]),
                    "sample_error": str(payload.get("error") or "")[:160],
                }
            )

        # 2. Repeat-read hotspots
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
            LIMIT 20
            """,
            (version,),
        )
        hotspots = [
            {
                "task_id": r["task_id"],
                "target": r["target"],
                "content_hash": r["content_hash"],
                "read_count": int(r["read_count"]),
                "steps": [int(s) for s in str(r["steps_csv"]).split(",") if s.isdigit()],
            }
            for r in rr_rows
        ]

        # 3. Post-edit re-reads (helps detect stale cache bugs in Round 2!)
        post_edit_rereads: list[dict[str, Any]] = []
        for r in runs[:150]:
            steps = self.store.get_step_events(r["run_id"])
            last_read_hash_by_file: dict[str, str] = {}
            edited_step_by_file: dict[str, int] = {}
            for ev in steps:
                act = ev["action"]
                tgt = str(ev["target"] or "")
                if act == "read" and ev["status"] == "ok":
                    fpath = tgt.split(":", 1)[0]
                    h = str(ev.get("content_hash") or "")
                    if fpath in edited_step_by_file:
                        prev_h = last_read_hash_by_file.get(fpath, "")
                        post_edit_rereads.append(
                            {
                                "task_id": r["task_id"],
                                "path": fpath,
                                "edit_step": edited_step_by_file[fpath],
                                "reread_step": int(ev["step"]),
                                "hash_changed": bool(prev_h and h and prev_h != h),
                            }
                        )
                        del edited_step_by_file[fpath]
                    last_read_hash_by_file[fpath] = h
                elif act == "edit" and ev["status"] == "ok":
                    edited_step_by_file[tgt] = int(ev["step"])

        # 4. Top-K representative high-friction trajectories
        ranked = sorted(
            runs,
            key=lambda r: (
                float(r["metric_value"] or 0),
                1 if r.get("stop_reason") in ("limit", "error", "timeout") else 0,
                int(r.get("steps") or 0),
            ),
            reverse=True,
        )
        traces: list[dict[str, Any]] = []
        for r in ranked[:top_k_traces]:
            step_evs = self.store.get_step_events(r["run_id"])
            excerpt = []
            for ev in step_evs[:30]:
                payload = json.loads(ev.get("payload_json") or "{}")
                excerpt.append(
                    {
                        "step": int(ev["step"]),
                        "action": ev["action"],
                        "target": ev["target"],
                        "status": ev["status"],
                        "hash": ev.get("content_hash"),
                        "error": str(payload.get("error") or "")[:120],
                    }
                )
            traces.append(
                {
                    "task_id": r["task_id"],
                    "stop": r.get("stop_reason"),
                    "steps": int(r.get("steps") or 0),
                    "metric": r.get("metric_value"),
                    "has_patch": bool((r.get("patch") or "").strip()),
                    "steps_excerpt": excerpt,
                }
            )

        return DiagnosticReport(
            version=version,
            total_runs=total_runs,
            non_empty_patches=non_empty,
            stop_counts=stop_counts,
            mean_steps=mean_steps,
            mean_metric=mean_metric,
            total_repeat_reads=total_repeat_reads,
            cache_hit_rate=cache_hit,
            tool_error_breakdown=formatted_errors,
            repeat_read_hotspots=hotspots,
            post_edit_rereads=post_edit_rereads[:20],
            representative_traces=traces,
        )
