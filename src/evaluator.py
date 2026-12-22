"""Compatibility entry point for the quality evaluator named in docs/metrics.md (`src/evaluator.py`).

The implementation lives in the `evaluation` package (src/evaluation/); this module is a thin, tested
adapter so the documented path and `python -m evaluator` keep working:

    PYTHONPATH=src python3 -m evaluator score --run results/<run_id> --stream <stream.json>
    from evaluator import evaluate, POLICY_VERSION
"""
from evaluation import POLICY_STATUS, POLICY_VERSION, aggregate_reports, evaluate, score_run, write_report
from evaluation.cli import main

__all__ = ["POLICY_STATUS", "POLICY_VERSION", "aggregate_reports", "evaluate", "score_run", "write_report",
           "main"]

if __name__ == "__main__":
    raise SystemExit(main())
