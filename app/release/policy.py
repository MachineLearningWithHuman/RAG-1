"""Release approval policy.

A release candidate is approved only when every check passes:

1. absolute_quality: the evaluation is complete, has enough samples,
   and meets every Phase 22 threshold (RAGAS metrics, citation validity,
   abstention correctness) and the p95 latency / error-rate SLOs,
   recomputed from the report's metrics through the evaluation contract
   (app.observability.release_gate), never trusting its status;
2. regression: the evaluation compared the candidate against a baseline
   and found no deterioration beyond the allowed tolerance. No baseline
   means no approval; the first release passes only when its own
   passing run was saved as the baseline (--save-baseline);
3. integrity: prompt hash, dataset version and hash, model identifiers,
   configuration and a clean git commit are present and match
   (app.release.manifest.check_integrity);
4. evaluation: the evaluation pipeline's own verdict is "passed" (a
   failed sample is never treated as missing data);
5. security_tests: the tenant-isolation and auth tests ran against real
   PostgreSQL and none failed or were skipped.
"""

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ElementTree
from dataclasses import asdict, dataclass, field
from pathlib import Path

from app.observability.evaluation_contract import RAGEvaluationMetrics
from app.observability.release_gate import evaluate_release
from app.release.manifest import PROJECT_ROOT



@dataclass
class ReleaseDecision:
    approved: bool
    checks: dict = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def run_security_tests(path: str = "tests/security") -> dict:
    """Run the security suite and count its results (JUnit XML)."""

    with tempfile.TemporaryDirectory() as directory:
        junit = Path(directory) / "security.xml"
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", path, "-q", "-p", "no:cacheprovider",
             f"--junitxml={junit}"],
            cwd=PROJECT_ROOT, capture_output=True, text=True,
        )
        counts = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0}
        if junit.exists():
            root = ElementTree.parse(junit).getroot()
            for suite in root.iter("testsuite"):
                for key in counts:
                    counts[key] += int(suite.get(key, 0))
    return {"ran": True, "exit_code": completed.returncode, **counts}


def decide_release(
    report: dict,
    integrity_failures: list[str],
    security: dict | None,
    *,
    comparison: dict | None = None,
    first_release: bool = True,
    **gate_options,
) -> ReleaseDecision:
    """Combine every release check. gate_options go to
    app.observability.release_gate.evaluate_release (thresholds,
    minimum_sample_count, SLOs)."""

    checks, reasons = {}, []

    def record(name, passed, details, failures):
        checks[name] = {"passed": passed, **details}
        reasons.extend(f"{name}: {failure}" for failure in failures)

    # 1. Absolute quality and service level, over the evaluation contract.
    contract = RAGEvaluationMetrics.from_report(report)
    gate = evaluate_release(contract, **gate_options)
    record(
        "absolute_quality", gate["approved"],
        {"metrics": contract.model_dump(), "thresholds": gate["thresholds"],
         "slo": gate["slo"], "minimum_sample_count": gate["minimum_sample_count"]},
        gate["failures"],
    )

    # 2. Regression against the baseline. "baseline_created" is the first
    # release: this run passed every other evaluation check and became the
    # baseline, so there is no earlier release to regress from.
    regression = report.get("regression_status") or (report.get("regression") or {}).get("status")
    # Once a release has been approved, a new baseline cannot stand in for
    # the comparison (deleting the baseline must not bypass regression).
    accepted = ("passed", "baseline_created") if first_release else ("passed",)
    regression_passed = regression in accepted
    details = {"status": regression}
    if comparison is not None:
        details["comparison"] = comparison
    record(
        "regression", regression_passed, details,
        [] if regression_passed else [
            "no baseline to compare against" if regression in (None, "no_baseline")
            else "an earlier release was approved; compare against its baseline"
            if regression == "baseline_created"
            else f"status {regression}"
        ],
    )

    # 3. Integrity.
    record("integrity", not integrity_failures, {}, integrity_failures)

    # 4. The evaluation pipeline's own verdict.
    status = report.get("status")
    record(
        "evaluation", status == "passed",
        {"evaluation_id": report.get("evaluation_id"), "status": status,
         "pipeline_reasons": report.get("reasons", [])},
        [] if status == "passed" else [f"evaluation status {status!r}"],
    )

    # 5. Security tests.
    if not security or not security.get("ran"):
        record("security_tests", False, {}, ["not run"])
    else:
        security_failures = []
        if security.get("tests", 0) == 0:
            security_failures.append("no tests collected")
        if security.get("failures") or security.get("errors"):
            security_failures.append(
                f"{security.get('failures')} failed, {security.get('errors')} errors"
            )
        if security.get("skipped"):
            # Skipped means PostgreSQL was unavailable: isolation unverified.
            security_failures.append(f"{security['skipped']} skipped")
        if security.get("exit_code") not in (0, None) and not security_failures:
            security_failures.append(f"pytest exit code {security['exit_code']}")
        record("security_tests", not security_failures,
               {key: security.get(key) for key in ("tests", "failures", "errors", "skipped")},
               security_failures)

    return ReleaseDecision(
        approved=all(check["passed"] for check in checks.values()),
        checks=checks,
        reasons=reasons,
    )
