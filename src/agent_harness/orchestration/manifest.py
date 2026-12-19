"""Thin task manifest loader supporting course manifests, local JSON/JSONL, and HF SWE-bench.

Strictly strips gold `patch` and `test_patch` fields so zero evaluation leakage reaches the agent.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from agent_harness.types import TaskSpec


def _row_to_task(row: dict[str, Any], default_split: str = "dev") -> TaskSpec:
    """Convert any SWE-bench or course manifest row into a leak-free TaskSpec."""
    instance_id = str(row.get("instance_id") or row.get("task_id") or "").strip()
    if not instance_id:
        raise ValueError(f"Task row missing instance_id/task_id: {list(row.keys())}")
    repo = str(row.get("repo") or "").strip()
    base_commit = str(row.get("base_commit") or "").strip()
    problem_statement = str(row.get("problem_statement") or "").strip()
    split = str(row.get("split") or row.get("batch") or default_split).strip()
    env_key = str(row.get("environment_setup_commit") or row.get("version") or repo).strip()
    # Explicitly NEVER copy `patch` or `test_patch`
    return TaskSpec(
        instance_id=instance_id,
        repo=repo,
        base_commit=base_commit,
        problem_statement=problem_statement,
        split=split,
        env_key=f"{repo}@{env_key}" if env_key and env_key != repo else repo,
        metadata={
            "created_at": row.get("created_at", ""),
            "version_tag": row.get("version", ""),
        },
    )


def load_manifest_file(path: str | Path, *, split: str | None = None) -> list[TaskSpec]:
    """Load tasks from a JSON, JSONL, or CSV manifest file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest file not found: {p}")

    rows: list[dict[str, Any]] = []
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    elif suffix == ".json":
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            rows = data
        elif isinstance(data, dict):
            # Support grouped manifest like {"dev_round_1": [...], "dev_round_2": [...], "test": [...]}
            for grp, items in data.items():
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            copy = dict(item)
                            copy.setdefault("split", grp)
                            rows.append(copy)
                        elif isinstance(item, str):
                            rows.append({"instance_id": item, "split": grp})
    elif suffix == ".csv":
        with p.open("r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported manifest extension: {p.suffix}")

    tasks = [_row_to_task(r) for r in rows]
    if split:
        tasks = [t for t in tasks if t.split == split]
    return tasks


def load_swe_bench_hf(
    *,
    dataset_name: str = "princeton-nlp/SWE-bench",
    split: str = "dev",
    cache_jsonl: str | Path | None = None,
) -> list[TaskSpec]:
    """Load official full SWE-bench split via HuggingFace `datasets`, stripping gold patches."""
    if cache_jsonl and Path(cache_jsonl).exists():
        return load_manifest_file(cache_jsonl)

    try:
        from datasets import load_dataset  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "Install `datasets` (`pip install datasets`) or pass --task-file / --manifest."
        ) from exc

    ds = load_dataset(dataset_name, split=split)
    tasks: list[TaskSpec] = []
    for idx, row in enumerate(ds):
        assigned_split = split
        if split == "dev":
            # Default temporary split (113 + 112) until official course manifest overrides it
            assigned_split = "dev_round_1" if idx < 113 else "dev_round_2"
        tasks.append(_row_to_task(dict(row), default_split=assigned_split))

    if cache_jsonl:
        out = Path(cache_jsonl)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as f:
            for t in tasks:
                f.write(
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
                    )
                    + "\n"
                )
    return tasks


def find_task_by_id(
    instance_id: str,
    *,
    manifest_path: str | Path | None = None,
    cache_dir: str | Path = "data",
) -> TaskSpec:
    """Resolve a single TaskSpec by instance_id from manifest or cached HF SWE-bench."""
    if manifest_path:
        for t in load_manifest_file(manifest_path):
            if t.instance_id == instance_id:
                return t
        raise KeyError(f"Task {instance_id} not found in manifest {manifest_path}")

    cache = Path(cache_dir)
    for split_name in ("dev", "test"):
        tasks = load_swe_bench_hf(
            split=split_name,
            cache_jsonl=cache / f"swebench_{split_name}.jsonl",
        )
        for t in tasks:
            if t.instance_id == instance_id:
                return t
    raise KeyError(f"Task {instance_id} not found in princeton-nlp/SWE-bench (dev/test)")
