"""Version materialization for V0, V1, and V2 via git apply on isolated src/ copies.

Ensures `src/` stays clean as V0 while V1 applies `changes/1.patch` and V2 applies
`changes/1.patch` followed by `changes/2.patch`.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

from agent_harness.types import VersionTag


def _hash_tree_and_patches(src_dir: Path, patches: list[Path]) -> str:
    h = hashlib.sha256()
    for path in sorted(src_dir.rglob("*")):
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        if path.is_file():
            rel = path.relative_to(src_dir).as_posix()
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(path.read_bytes())
            h.update(b"\0")
    for p in patches:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes() if p.exists() else b"")
        h.update(b"\0")
    return h.hexdigest()[:12]


def _apply_patch(target_dir: Path, patch_file: Path) -> None:
    content = patch_file.read_text(encoding="utf-8")
    if not content.strip():
        raise RuntimeError(f"Patch file is empty: {patch_file}")

    # Isolate git apply from any enclosing repository (e.g., project root `.git`),
    # otherwise git apply treats cwd as a subdirectory filter and silently skips hunks!
    env = dict(os.environ)
    env["GIT_CEILING_DIRECTORIES"] = str(target_dir.parent.resolve())
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)

    before_digest = _hash_tree_and_patches(target_dir, [])

    # Check cleanly first
    check = subprocess.run(
        ["git", "apply", "--check", str(patch_file.resolve())],
        cwd=str(target_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check.returncode != 0:
        raise RuntimeError(
            f"Patch {patch_file.name} failed git apply --check in {target_dir}:\n"
            f"{check.stderr or check.stdout}"
        )
    proc = subprocess.run(
        ["git", "apply", str(patch_file.resolve())],
        cwd=str(target_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Patch {patch_file.name} failed git apply in {target_dir}:\n"
            f"{proc.stderr or proc.stdout}"
        )
    after_digest = _hash_tree_and_patches(target_dir, [])
    if after_digest == before_digest:
        raise RuntimeError(
            f"Invariant violation: {patch_file.name} exited 0 but modified zero bytes in {target_dir}"
        )


def materialize_version(
    project_root: Path,
    version: VersionTag,
    *,
    cache_root: Path | None = None,
) -> Path:
    """Return the importable `src` path for V0, V1, or V2."""
    src_dir = (project_root / "src").resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source directory not found: {src_dir}")

    if version == "V0":
        return src_dir

    changes_dir = (project_root / "changes").resolve()
    patch_files: list[Path] = []
    if version == "V1":
        patch_files = [changes_dir / "1.patch"]
    elif version == "V2":
        patch_files = [changes_dir / "1.patch", changes_dir / "2.patch"]
    else:
        raise ValueError(f"Unsupported version: {version}")

    for pf in patch_files:
        if not pf.exists():
            raise FileNotFoundError(f"Required patch for {version} missing: {pf}")

    cache_base = (cache_root or (project_root / ".version_cache")).resolve()
    cache_base.mkdir(parents=True, exist_ok=True)
    digest = _hash_tree_and_patches(src_dir, patch_files)
    target_dir = cache_base / f"{version}_{digest}"
    marker = target_dir / ".materialized_ok"

    if marker.exists():
        return target_dir

    if target_dir.exists():
        shutil.rmtree(target_dir)

    shutil.copytree(
        src_dir,
        target_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )
    for pf in patch_files:
        _apply_patch(target_dir, pf)
    marker.write_text(f"{version}:{digest}\n", encoding="utf-8")
    return target_dir


def verify_patches_apply_cleanly(project_root: Path) -> dict[str, tuple[bool, str]]:
    """Verify 1.patch (V0->V1) and 2.patch (V1->V2) apply cleanly onto a temp copy of src/."""
    import tempfile

    results: dict[str, tuple[bool, str]] = {}
    src_dir = (project_root / "src").resolve()
    changes_dir = (project_root / "changes").resolve()

    with tempfile.TemporaryDirectory(prefix="verify_patches_") as tmp:
        work = Path(tmp) / "src"
        shutil.copytree(src_dir, work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("1.patch", "2.patch"):
            pf = changes_dir / name
            if not pf.exists():
                results[name] = (False, f"Missing {pf}")
                continue
            try:
                _apply_patch(work, pf)
                results[name] = (True, "ok")
            except Exception as exc:
                results[name] = (False, str(exc))
                # Do not attempt 2.patch if 1.patch failed
                if name == "1.patch":
                    results["2.patch"] = (False, "Skipped because 1.patch failed")
                    break
    return results
