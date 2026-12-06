"""Compare evaluation runs: a model-selection scorecard.

    python -m scripts.compare_experiments BASELINE.json CANDIDATE.json [CANDIDATE.json ...]

Each argument is a report written by python -m scripts.run_evaluation
(reports/evaluation/runs/<evaluation_id>.json). Every candidate is
compared with the baseline; runs on a different evaluation dataset are
refused. Prints the scorecard and writes it to
reports/evaluation/comparisons/<baseline>_vs_<candidate>.json.
"""

import argparse
import json
from pathlib import Path

from app.observability.experiment_comparison import compare_evaluation_reports

OUTPUT_DIRECTORY = Path("reports/evaluation/comparisons")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def print_scorecard(name: str, comparison: dict) -> None:
    print(f"\n=== {name}")
    if not comparison["comparable"]:
        print("NOT COMPARABLE:", comparison["reason"])
        return
    print("changed:", ", ".join(comparison["configuration_changes"]) or "nothing")
    for warning in comparison["warnings"]:
        print("WARNING:", warning)
    print(f"{'metric':24} {'base':>7} {'cand':>7} {'delta':>7} {'95% CI':>17} {'n':>4}  status")
    for metric, row in comparison["metrics"].items():
        ci = row.get("ci95")
        ci_text = "-" if not ci else f"[{ci[0]:+.3f},{ci[1]:+.3f}]"
        delta = row.get("delta")
        print(f"{metric:24} {fmt(row.get('baseline')):>7} {fmt(row.get('candidate')):>7} "
              f"{'-' if delta is None else f'{delta:+.3f}':>7} {ci_text:>17} "
              f"{row.get('paired_samples', '-'):>4}  {row['status']}"
              f"{'' if row.get('passes_absolute_threshold', True) else ' (below threshold)'}")
    for metric, row in comparison["service_level"].items():
        print(f"{metric:24} {fmt(row['baseline'], 1):>7} {fmt(row['candidate'], 1):>7}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidates", type=Path, nargs="+")
    args = parser.parse_args()

    baseline = load(args.baseline)
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    for path in args.candidates:
        candidate = load(path)
        comparison = compare_evaluation_reports(baseline, candidate)
        print_scorecard(f"{baseline.get('evaluation_id')} -> {candidate.get('evaluation_id')}", comparison)
        out = OUTPUT_DIRECTORY / f"{baseline.get('evaluation_id')}_vs_{candidate.get('evaluation_id')}.json"
        out.write_text(json.dumps(comparison, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
