"""Two-Speed RSI Verification Gate (Gate 1: pytest invariants; Gate 2: canary non-inferiority)."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GateResult:
    passed: bool
    gate_name: str
    summary: str
    details: str = ""


class TwoSpeedVerifier:
    """Enforces objective quality & invariant gates before accepting any RSI patch."""

    def __init__(self, project_root: str | Path) -> None:
        self.project_root = Path(project_root).resolve()

    def run_gate1_unit_invariants(self, candidate_src_dir: str | Path) -> GateResult:
        """Run full pytest suite against an isolated candidate `src/` copy."""
        tests_dir = self.project_root / "tests"
        if not tests_dir.exists():
            return GateResult(
                passed=True,
                gate_name="gate1_unit_invariants",
                summary="No tests/ directory found; skipped.",
            )

        env = dict(os.environ)
        env["PYTHONPATH"] = str(Path(candidate_src_dir).resolve())
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(tests_dir)],
            cwd=str(self.project_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode == 0:
            return GateResult(
                passed=True,
                gate_name="gate1_unit_invariants",
                summary="All unit & course-invariant tests passed.",
                details=combined[-2000:],
            )
        return GateResult(
            passed=False,
            gate_name="gate1_unit_invariants",
            summary=f"pytest failed with exit code {proc.returncode}.",
            details=combined[-3000:],
        )

    @staticmethod
    def evaluate_canary_non_inferiority(
        *,
        baseline_metrics: list[float],
        candidate_metrics: list[float],
        baseline_patch_count: int,
        candidate_patch_count: int,
        lower_is_better: bool = True,
    ) -> GateResult:
        """Evaluate Gate 2 paired canary slice improvement under non-inferiority."""
        if not baseline_metrics or len(baseline_metrics) != len(candidate_metrics):
            return GateResult(
                passed=False,
                gate_name="gate2_canary_non_inferiority",
                summary="Invalid or empty paired canary metrics.",
            )
        b_mean = sum(baseline_metrics) / len(baseline_metrics)
        c_mean = sum(candidate_metrics) / len(candidate_metrics)
        improved = (c_mean < b_mean) if lower_is_better else (c_mean > b_mean)
        non_inferior = candidate_patch_count >= baseline_patch_count
        passed = improved and non_inferior
        summary = (
            f"Canary paired mean: {b_mean:.3f} -> {c_mean:.3f}; "
            f"non-empty patches: {baseline_patch_count} -> {candidate_patch_count}."
        )
        return GateResult(
            passed=passed,
            gate_name="gate2_canary_non_inferiority",
            summary=summary,
        )
