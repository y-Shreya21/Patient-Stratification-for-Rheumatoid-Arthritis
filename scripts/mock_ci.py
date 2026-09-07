#!/usr/bin/env python3
"""Mock GitHub Actions CI Pipeline Runner.

Replicates all steps defined in .github/workflows/ci.yml:
1. Ruff Lint Check
2. Bandit Static Security Analysis
3. PyTest Unit Test Suite
4. Deep Learning Pipeline Smoke Test
"""

from __future__ import annotations

import os
import subprocess  # nosec B404
import sys
import time
from typing import NamedTuple


class StepResult(NamedTuple):
    name: str
    command: str
    exit_code: int
    duration_s: float
    output: str


def run_step(name: str, cmd: list[str], env: dict[str, str] | None = None) -> StepResult:
    print(f"\n{'='*70}")
    print(f"🚀 [CI Step] {name}")
    print(f"   Command: {' '.join(cmd)}")
    print(f"{'='*70}")

    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    start_time = time.time()
    try:
        proc = subprocess.run(  # nosec B603
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=merged_env,
            check=False,
        )
        duration = time.time() - start_time
        print(proc.stdout)
        status_icon = "✅ PASSED" if proc.returncode == 0 else f"❌ FAILED (exit code {proc.returncode})"
        print(f"--> {name}: {status_icon} in {duration:.2f}s")
        return StepResult(name, " ".join(cmd), proc.returncode, duration, proc.stdout)
    except Exception as e:
        duration = time.time() - start_time
        print(f"--> {name}: ❌ EXCEPTION: {e}")
        return StepResult(name, " ".join(cmd), 1, duration, str(e))


def main() -> int:
    print("=" * 70)
    print("🏥 PATIENT STRATIFICATION FOR RA — LOCAL CI RUNNER (MOCK GITHUB ACTIONS)")
    print("=" * 70)

    python_bin = sys.executable
    steps = [
        ("1. Ruff Lint Check", [python_bin, "-m", "ruff", "check", "src", "scripts", "tests"], None),
        ("2. Bandit Static Security Analysis", [python_bin, "-m", "bandit", "-r", "src", "scripts"], None),
        ("3. PyTest Unit Tests", [python_bin, "-m", "pytest", "-v"], {"MPLBACKEND": "Agg"}),
        (
            "4. Deep Learning Smoke Test (Mock Mode)",
            [python_bin, "scripts/train_dl.py", "--config", "configs/deep_learning.yaml"],
            {"MPLBACKEND": "Agg"},
        ),
    ]

    results: list[StepResult] = []
    total_start = time.time()

    for name, cmd, env in steps:
        res = run_step(name, cmd, env)
        results.append(res)
        if res.exit_code != 0:
            print(f"\n⚠️ CI Pipeline aborted due to failure at step: {name}")
            break

    total_duration = time.time() - total_start
    all_passed = all(r.exit_code == 0 for r in results) and len(results) == len(steps)

    print("\n" + "=" * 70)
    print("📊 CI PIPELINE EXECUTION SUMMARY")
    print("=" * 70)
    for r in results:
        badge = "✅ PASS" if r.exit_code == 0 else "❌ FAIL"
        print(f"[{badge}] {r.name:<45} ({r.duration_s:.2f}s)")

    print(f"\nTotal Pipeline Time: {total_duration:.2f}s")
    if all_passed:
        print("🎉 ALL MOCK CI STEPS PASSED SUCCESSFULLY! Ready for GitHub Actions.")
        return 0
    else:
        print("❌ ONE OR MORE CI STEPS FAILED. Please review logs above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
