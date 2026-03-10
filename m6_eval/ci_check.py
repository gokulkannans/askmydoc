"""
M6 - CI Pipeline Runner
========================
Reads eval_report.json and exits with code 0 (pass) or 1 (fail).

This is what your CI system calls after running evaluator.py.

In GitHub Actions:
  - Exit 0 → green checkmark, deployment proceeds
  - Exit 1 → red X, deployment blocked

Real-world analogy:
  Like a quality control inspector at a factory.
  Every batch gets tested. If quality drops below threshold,
  the batch is held and the line stops until fixed.
  Your RAG system is the factory. This script is the inspector.
"""

import json
import sys
from pathlib import Path


def run_ci_check(report_path: str = "eval_report.json") -> bool:
    """
    Read eval report and return True if CI should pass.
    Exits with appropriate code for CI systems.
    """
    path = Path(report_path)

    if not path.exists():
        print(f"❌ CI FAIL: Report not found at {report_path}")
        print(f"   Run: python evaluator.py first")
        sys.exit(1)

    with open(path) as f:
        report = json.load(f)

    thresholds = report["thresholds"]
    avg_f = report["avg_faithfulness"]
    avg_ar = report["avg_answer_relevancy"]
    avg_cr = report["avg_context_recall"]

    print(f"\n{'═' * 55}")
    print(f"  🤖 RAG CI PIPELINE CHECK")
    print(f"  Report: {report['timestamp']}")
    print(f"{'═' * 55}\n")

    failures = []

    # Check each metric against threshold
    checks = [
        ("Faithfulness", avg_f, thresholds["faithfulness"]),
        ("Answer Relevancy", avg_ar, thresholds["answer_relevancy"]),
        ("Context Recall", avg_cr, thresholds["context_recall"]),
    ]

    for name, score, threshold in checks:
        passed = score >= threshold
        icon = "✅" if passed else "❌"
        gap = f"(Δ {score - threshold:+.3f})"
        print(f"  {icon} {name:<20} {score:.3f} / {threshold}  {gap}")
        if not passed:
            failures.append(f"{name}: {score:.3f} < {threshold}")

    # Sample pass rate
    pass_rate = report["pass_rate"]
    rate_ok = pass_rate >= 0.75
    icon = "✅" if rate_ok else "❌"
    print(f"  {icon} {'Sample pass rate':<20} {pass_rate:.0%} / 75%")
    if not rate_ok:
        failures.append(f"Pass rate: {pass_rate:.0%} < 75%")

    print(f"\n{'─' * 55}")

    if failures:
        print(f"\n  ❌ CI FAILED — {len(failures)} check(s) did not meet threshold:\n")
        for f in failures:
            print(f"     • {f}")
        print(f"""
  HOW TO INVESTIGATE:
    1. Open eval_report.json → check 'failures' section
    2. Run evaluator.py with verbose=True on failing samples
    3. Common root causes:
       • Faithfulness dropped  → check system prompt in M5
       • Context recall dropped → check chunk size / retriever in M1-M4
       • Answer relevancy dropped → check LLM temperature / model
""")
        sys.exit(1)

    else:
        print(f"\n  ✅ CI PASSED — all checks met thresholds")
        print(f"     {report['passed']}/{report['total_samples']} eval samples passed")
        print(f"\n  Safe to deploy. 🚀\n")
        sys.exit(0)


if __name__ == "__main__":
    report_file = sys.argv[1] if len(sys.argv) > 1 else "eval_report.json"
    run_ci_check(report_file)
