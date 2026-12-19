"""SQLite (WAL mode) Append-Only Event Tree Store & Task Queue.

Design principles:
- Model-visible means logged (DeepSeek Harness).
- Session tree via parent_event_id + branch_id (Pi).
- Watermark crash recovery & locality-aware scheduling (MiniMax Code Bunny).
- Zero-duplication official run tracking per (task_id, version).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from agent_harness.types import RunResult, StopReason, TaskSpec, TokenUsage, VersionTag

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    version TEXT NOT NULL,
    repo TEXT NOT NULL DEFAULT '',
    split TEXT NOT NULL DEFAULT '',
    model TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'running',
    stop_reason TEXT,
    steps INTEGER NOT NULL DEFAULT 0,
    metric_name TEXT NOT NULL DEFAULT 'repeat_reads',
    metric_value REAL,
    patch TEXT NOT NULL DEFAULT '',
    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
    total_cached_tokens INTEGER NOT NULL DEFAULT 0,
    total_cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_reasoning_tokens INTEGER NOT NULL DEFAULT 0,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    error_message TEXT NOT NULL DEFAULT '',
    started_at REAL NOT NULL,
    finished_at REAL,
    is_official INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_runs_task_version
    ON runs (task_id, version, is_official);

CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    parent_event_id INTEGER,
    branch_id TEXT NOT NULL DEFAULT 'main',
    seq INTEGER NOT NULL,
    step INTEGER,
    event_type TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL DEFAULT '',
    target TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',
    content_hash TEXT,
    payload_json TEXT NOT NULL DEFAULT '{}',
    raw_output TEXT,
    created_at REAL NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

CREATE INDEX IF NOT EXISTS idx_events_run_seq
    ON events (run_id, seq);

CREATE INDEX IF NOT EXISTS idx_events_run_step
    ON events (run_id, step, event_type);

CREATE INDEX IF NOT EXISTS idx_events_action_target
    ON events (event_type, action, target, status);

CREATE TABLE IF NOT EXISTS task_queue (
    task_id TEXT NOT NULL,
    version TEXT NOT NULL,
    repo TEXT NOT NULL,
    env_key TEXT NOT NULL,
    split TEXT NOT NULL,
    task_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    worker_id TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    heartbeat_at REAL,
    last_run_id TEXT,
    updated_at REAL NOT NULL,
    PRIMARY KEY (task_id, version)
);

CREATE INDEX IF NOT EXISTS idx_queue_status_locality
    ON task_queue (version, status, repo, env_key, task_id);
"""


class SQLiteEventStore:
    """Thread-safe SQLite WAL storage for events, runs, and batch task queue."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()
        self._run_seq: dict[str, int] = {}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Runs & Append-Only Events
    # ------------------------------------------------------------------
    def create_run(
        self,
        *,
        task: TaskSpec,
        version: VersionTag,
        model: str,
        metric_name: str,
        run_id: str | None = None,
    ) -> str:
        rid = run_id or f"{task.instance_id}__{version}__{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO runs (
                    run_id, task_id, version, repo, split, model,
                    status, metric_name, started_at, is_official
                ) VALUES (?, ?, ?, ?, ?, ?, 'running', ?, ?, 0)
                """,
                (rid, task.instance_id, version, task.repo, task.split, model, metric_name, now),
            )
            self._conn.commit()
            self._run_seq[rid] = 0
        return rid

    def append_event(
        self,
        *,
        run_id: str,
        event_type: str,
        step: int | None = None,
        parent_event_id: int | None = None,
        branch_id: str = "main",
        role: str = "",
        action: str = "",
        target: str = "",
        status: str = "",
        content_hash: str | None = None,
        payload: dict[str, Any] | None = None,
        raw_output: str | None = None,
    ) -> int:
        now = time.time()
        payload_json = json.dumps(payload or {}, ensure_ascii=False)
        with self._lock:
            seq = self._run_seq.get(run_id, 0) + 1
            self._run_seq[run_id] = seq
            cur = self._conn.execute(
                """
                INSERT INTO events (
                    run_id, parent_event_id, branch_id, seq, step,
                    event_type, role, action, target, status,
                    content_hash, payload_json, raw_output, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    parent_event_id,
                    branch_id,
                    seq,
                    step,
                    event_type,
                    role,
                    action,
                    target,
                    status,
                    content_hash,
                    payload_json,
                    raw_output,
                    now,
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def finish_run(
        self,
        *,
        run_id: str,
        stop_reason: StopReason,
        steps: int,
        metric_value: int | float | None,
        patch: str,
        usage: TokenUsage,
        llm_calls: int,
        error_message: str = "",
        mark_official: bool = True,
    ) -> None:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT task_id, version FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown run_id: {run_id}")
            if mark_official:
                self._conn.execute(
                    "UPDATE runs SET is_official = 0 WHERE task_id = ? AND version = ?",
                    (row["task_id"], row["version"]),
                )
            self._conn.execute(
                """
                UPDATE runs
                SET status = ?,
                    stop_reason = ?,
                    steps = ?,
                    metric_value = ?,
                    patch = ?,
                    total_prompt_tokens = ?,
                    total_cached_tokens = ?,
                    total_cache_write_tokens = ?,
                    total_completion_tokens = ?,
                    total_reasoning_tokens = ?,
                    llm_calls = ?,
                    error_message = ?,
                    finished_at = ?,
                    is_official = ?
                WHERE run_id = ?
                """,
                (
                    "completed" if stop_reason in ("finish", "limit") else stop_reason,
                    stop_reason,
                    steps,
                    metric_value,
                    patch,
                    usage.prompt_tokens,
                    usage.cached_tokens,
                    usage.cache_write_tokens,
                    usage.completion_tokens,
                    usage.reasoning_tokens,
                    llm_calls,
                    error_message,
                    now,
                    1 if mark_official else 0,
                    run_id,
                ),
            )
            self._conn.commit()
            self._run_seq.pop(run_id, None)

    def read_event_output(
        self,
        event_id: int,
        start_line: int = 1,
        end_line: int = 120,
    ) -> tuple[str, int]:
        """On-demand retrieval of full raw tool output stored in SQLite (MiniMax Table 6)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT raw_output, payload_json FROM events WHERE event_id = ?",
                (event_id,),
            ).fetchone()
        if row is None:
            raise KeyError(f"Event #{event_id} not found")
        raw = row["raw_output"]
        if raw is None:
            payload = json.loads(row["payload_json"] or "{}")
            raw = str(payload.get("output") or payload.get("content") or "")
        lines = raw.splitlines()
        total = len(lines)
        if total == 0:
            return ("", 0)
        s = max(1, start_line)
        e = min(total, max(s, end_line))
        numbered = [f"{i}| {lines[i - 1]}" for i in range(s, e + 1)]
        return ("\n".join(numbered), total)

    def get_step_events(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch ordered action-step events for deterministic runs.jsonl projection."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT event_id, step, action, target, status, content_hash, payload_json
                FROM events
                WHERE run_id = ? AND event_type = 'step_action' AND step IS NOT NULL
                ORDER BY step ASC, event_id ASC
                """,
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_official_runs(self, version: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if version:
                rows = self._conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE is_official = 1 AND version = ?
                    ORDER BY task_id ASC
                    """,
                    (version,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM runs
                    WHERE is_official = 1
                    ORDER BY version ASC, task_id ASC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return dict(row) if row else None

    def list_recent_runs(self, *, split: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            if split:
                rows = self._conn.execute(
                    "SELECT * FROM runs WHERE split = ? ORDER BY started_at DESC LIMIT ?",
                    (split, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM runs ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def find_run_by_prefix(self, prefix: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM runs WHERE run_id LIKE ? ORDER BY started_at DESC LIMIT 1",
                (f"{prefix}%",),
            ).fetchone()
        return dict(row) if row else None

    def get_run_events(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM events WHERE run_id = ? ORDER BY seq ASC, event_id ASC",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Read-only analytical query helper (used by RSI TrajectoryMiner)."""
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Batch Task Queue (Locality-aware + Watermark Crash Recovery)
    # ------------------------------------------------------------------
    def enqueue_tasks(self, tasks: list[TaskSpec], version: VersionTag) -> int:
        now = time.time()
        inserted = 0
        with self._lock:
            for t in tasks:
                cur = self._conn.execute(
                    """
                    INSERT OR IGNORE INTO task_queue (
                        task_id, version, repo, env_key, split, task_json,
                        status, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        t.instance_id,
                        version,
                        t.repo,
                        t.resolved_env_key(),
                        t.split,
                        json.dumps(
                            {
                                "instance_id": t.instance_id,
                                "repo": t.repo,
                                "base_commit": t.base_commit,
                                "problem_statement": t.problem_statement,
                                "split": t.split,
                                "env_key": t.env_key,
                                "metadata": t.metadata,
                            },
                            ensure_ascii=False,
                        ),
                        now,
                    ),
                )
                inserted += cur.rowcount
            self._conn.commit()
        return inserted

    def recover_stale_tasks(self, version: VersionTag, stale_after_sec: int = 180) -> int:
        """Reset RUNNING tasks whose worker crashed/exited without finishing."""
        cutoff = time.time() - stale_after_sec
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE task_queue
                SET status = 'PENDING', worker_id = NULL, updated_at = ?
                WHERE version = ?
                  AND status = 'RUNNING'
                  AND (heartbeat_at IS NULL OR heartbeat_at < ?)
                """,
                (time.time(), version, cutoff),
            )
            self._conn.commit()
            return cur.rowcount

    def claim_next_task(self, version: VersionTag, worker_id: str) -> TaskSpec | None:
        """Atomically claim next PENDING task ordered by (repo, env_key) locality."""
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT task_id, task_json FROM task_queue
                WHERE version = ? AND status = 'PENDING'
                ORDER BY repo ASC, env_key ASC, task_id ASC
                LIMIT 1
                """,
                (version,),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                """
                UPDATE task_queue
                SET status = 'RUNNING',
                    worker_id = ?,
                    attempts = attempts + 1,
                    heartbeat_at = ?,
                    updated_at = ?
                WHERE task_id = ? AND version = ?
                """,
                (worker_id, now, now, row["task_id"], version),
            )
            self._conn.commit()
        data = json.loads(row["task_json"])
        return TaskSpec(**data)

    def heartbeat(self, task_id: str, version: VersionTag) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE task_queue SET heartbeat_at = ?, updated_at = ? WHERE task_id = ? AND version = ?",
                (time.time(), time.time(), task_id, version),
            )
            self._conn.commit()

    def mark_queue_done(self, task_id: str, version: VersionTag, run_result: RunResult) -> None:
        status = "DONE" if run_result.stop in ("finish", "limit") else run_result.stop.upper()
        with self._lock:
            self._conn.execute(
                """
                UPDATE task_queue
                SET status = ?, last_run_id = ?, updated_at = ?
                WHERE task_id = ? AND version = ?
                """,
                (status, run_result.run_id, time.time(), task_id, version),
            )
            self._conn.commit()

    def queue_stats(self, version: VersionTag) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM task_queue WHERE version = ? GROUP BY status",
                (version,),
            ).fetchall()
        return {r["status"]: int(r["cnt"]) for r in rows}
