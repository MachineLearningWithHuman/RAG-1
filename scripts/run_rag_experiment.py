"""Log a release candidate to MLflow and decide on it.

Kept for the Phase 23 lessons; the implementation is
scripts/validate_release.py (same options):

    python -m scripts.run_rag_experiment [--report PATH] [--skip-security-tests]
"""

from scripts.validate_release import main

if __name__ == "__main__":
    main()
