#!/usr/bin/env python3
"""Package compliant <student_id>.zip with exact 7 files + 2 folders at archive root."""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from verify_submission import REQUIRED_FILES, verify


def package(
    root: Path,
    student_id: str,
    out_zip: Path,
    *,
    allow_partial: bool = False,
    expected_results: int | None = 4813,
) -> None:
    errs = verify(root, allow_partial=allow_partial, expected_results=expected_results)
    if errs:
        raise RuntimeError("Submission verification failed:\n" + "\n".join(f"- {e}" for e in errs))

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in REQUIRED_FILES:
            fpath = root / fname
            if fpath.is_file():
                zf.write(fpath, arcname=fname)

        for folder in ("src", "changes"):
            base = root / folder
            for path in sorted(base.rglob("*")):
                if "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
                    continue
                if path.is_file():
                    arc = path.relative_to(root).as_posix()
                    zf.write(path, arcname=arc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create compliant <student_id>.zip")
    parser.add_argument("--student-id", required=True)
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--expected-results", type=int, default=None)
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    expected = args.expected_results
    if expected is None and args.manifest:
        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from agent_harness.orchestration.manifest import load_manifest_file

        tasks = load_manifest_file(args.manifest)
        d1 = sum(1 for t in tasks if t.split == "dev_round_1")
        d2 = sum(1 for t in tasks if t.split == "dev_round_2")
        ts = sum(1 for t in tasks if t.split == "test")
        expected = d1 + d2 + 2 * ts
    if expected is None:
        expected = 4813

    root = Path(args.root).resolve()
    out_zip = root / f"{args.student_id}.zip"
    package(root, args.student_id, out_zip, allow_partial=args.allow_partial, expected_results=expected)
    print(f"Created compliant archive: {out_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
