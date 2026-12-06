"""Validate a RAG release candidate and record the decision in MLflow.

    python -m scripts.validate_release [--evaluate [--save-baseline]]
                                       [--report PATH] [--manifest PATH]
                                       [--skip-security-tests]

Without --evaluate, uses the report of the last evaluation run
(python -m scripts.run_evaluation). Metrics only ever come from a real
evaluation report, never from placeholder values.

Checks absolute quality and SLOs, regression against the baseline (with
uncertainty), integrity (git commit, prompt / dataset / code hashes,
model digests, embedding dimension, configuration) and the security
tests; logs the candidate to MLflow, records the decision on the run,
writes reports/releases/<release_id>/<evaluation_id>.json and, when
approved, reports/releases/production.json.

Exit code 0 when approved, 1 when rejected. Requires Ollama, Qdrant,
PostgreSQL and the MLflow tracking server.
"""

import argparse
import json
import sys
from pathlib import Path

from app.release.manifest import RELEASE_CONFIG_PATH
from app.release.pipeline import DEFAULT_REPORT, ReleaseRejected, execute_release_pipeline


def main():
    # MLflow prints an emoji link; a cp1252 console or pipe on Windows
    # cannot encode it and would crash after the run was logged.
    sys.stdout.reconfigure(errors="backslashreplace")

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--evaluate", action="store_true",
                        help="run the evaluation first instead of reading --report")
    parser.add_argument("--save-baseline", action="store_true",
                        help="with --evaluate: save a passing run as the first baseline")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--manifest", type=Path, default=RELEASE_CONFIG_PATH)
    parser.add_argument("--skip-security-tests", action="store_true",
                        help="log the experiment without tests/security (cannot be approved)")
    args = parser.parse_args()

    try:
        result = execute_release_pipeline(
            report_path=args.report,
            manifest_path=args.manifest,
            run_evaluation=args.evaluate,
            save_baseline=args.save_baseline,
            run_security=not args.skip_security_tests,
        )
    except ReleaseRejected as rejected:
        print(json.dumps(rejected.result, indent=2))
        raise SystemExit(1) from None
    except FileNotFoundError as missing:
        raise SystemExit(str(missing)) from None

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
