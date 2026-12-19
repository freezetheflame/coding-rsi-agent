"""Tests for strict submission verification and ZIP packaging invariants."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, PROJECT_ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_submission_validator_and_packager_end_to_end(tmp_path: Path):
    verifier = _load_script("verify_submission")
    packager = _load_script("package_submission")

    root = tmp_path / "submission"
    (root / "src").mkdir(parents=True)
    (root / "changes").mkdir(parents=True)

    (root / "src" / "mod.py").write_text("X = 0\n", encoding="utf-8", newline="\n")
    (root / "changes" / "1.patch").write_text(
        "diff --git a/mod.py b/mod.py\n--- a/mod.py\n+++ b/mod.py\n@@ -1 +1 @@\n-X = 0\n+X = 1\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "changes" / "2.patch").write_text(
        "diff --git a/mod.py b/mod.py\n--- a/mod.py\n+++ b/mod.py\n@@ -1 +1 @@\n-X = 1\n+X = 2\n",
        encoding="utf-8",
        newline="\n",
    )
    (root / "report.docx").write_bytes(b"PK\x03\x04dummy-docx")
    (root / "README.md").write_text("# Demo\n", encoding="utf-8")
    (root / "run.py").write_text("print('ok')\n", encoding="utf-8")
    (root / "config.json").write_text(
        json.dumps({"model": "demo", "params": {"temperature": 0.0}, "limit": 5, "metric": "repeat_reads"}),
        encoding="utf-8",
    )

    runs_rows = [
        {"task_id": "t1", "version": "V0", "step": 1, "action": "read", "target": "a.py:1-10", "result": {"status": "ok", "hash": "1111aaaa"}},
        {"task_id": "t1", "version": "V0", "step": 2, "action": "read", "target": "a.py:1-10", "result": {"status": "ok", "hash": "1111aaaa"}},
        {"task_id": "t1", "version": "V0", "step": 3, "action": "finish", "target": "", "result": {"status": "ok"}},
        {"task_id": "t2", "version": "V1", "step": 1, "action": "read", "target": "b.py:1-5", "result": {"status": "ok", "hash": "2222bbbb"}},
        {"task_id": "t2", "version": "V1", "step": 2, "action": "finish", "target": "", "result": {"status": "ok"}},
        {"task_id": "t3", "version": "V2", "step": 1, "action": "finish", "target": "", "result": {"status": "ok"}},
    ]
    (root / "runs.jsonl").write_text(
        "\n".join(json.dumps(r) for r in runs_rows) + "\n",
        encoding="utf-8",
    )
    results_rows = [
        {"task_id": "t1", "version": "V0", "steps": 3, "stop": "finish", "metric": 1, "patch": ""},
        {"task_id": "t2", "version": "V1", "steps": 2, "stop": "finish", "metric": 0, "patch": ""},
        {"task_id": "t3", "version": "V2", "steps": 1, "stop": "finish", "metric": 0, "patch": ""},
    ]
    (root / "results.jsonl").write_text(
        "\n".join(json.dumps(r) for r in results_rows) + "\n",
        encoding="utf-8",
    )
    changes_rows = [
        {"round": 1, "problem": "p1", "change": "c1", "before": ["t1", 2], "after": ["t2", 1]},
        {"round": 2, "problem": "p2", "change": "c2", "before": ["t2", 1], "after": ["t3", 1]},
    ]
    (root / "changes.jsonl").write_text(
        "\n".join(json.dumps(r) for r in changes_rows) + "\n",
        encoding="utf-8",
    )

    errs = verifier.verify(root, allow_partial=True)
    assert errs == []

    zip_path = tmp_path / "20260001.zip"
    packager.package(root, "20260001", zip_path, allow_partial=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        # Must NOT have an outer student-id wrapper directory
        assert "report.docx" in names
        assert "run.py" in names
        assert "config.json" in names
        assert "src/mod.py" in names
        assert "changes/1.patch" in names
        assert "changes/2.patch" in names
        assert not any(n.startswith("20260001/") for n in names)


def test_docker_image_naming_and_tier_a_manifest_leak_free():
    from agent_harness.orchestration.docker_sandbox import official_swebench_image

    assert (
        official_swebench_image("django__django-11790")
        == "docker.io/swebench/sweb.eval.x86_64.django_1776_django-11790:latest"
    )
    manifest = PROJECT_ROOT / "manifests" / "tier_a_verified_mini.jsonl"
    if manifest.is_file():
        rows = [json.loads(ln) for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 90
        ids = [r["instance_id"] for r in rows]
        assert len(ids) == len(set(ids))
        for r in rows:
            assert "patch" not in r and "test_patch" not in r and "hints_text" not in r

