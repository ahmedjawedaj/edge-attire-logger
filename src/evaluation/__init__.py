"""Quality evaluator for EdgeLog records (EVAL-01/02/03, interface IF-05).

Public entry points:

    from evaluation import evaluate, score_run, aggregate_reports, POLICY_VERSION
    evaluate(run_dir="results/<run_id>", stream="data/manifests/streams/<id>.json", labels=None)

Command line: `PYTHONPATH=src python3 -m evaluation score --run ... --stream ... [--labels ...]`
(see src/evaluation/cli.py). The scoring rules and their worked examples live in docs/SCORING_POLICY.md;
the rules implemented here are candidates until DATA-02/human QA accept them.
"""
from .inputs import AttributeLabels, InputError, RunBundle, StreamLabels, load_labels, load_run, load_stream
from .policy import POLICY_ID, POLICY_STATUS, POLICY_VERSION, policy_block
from .report import (SUMMARY_FIELDS, aggregate_reports, blocked_report, evaluate, score_run, write_report)
from .scoring import build_targets, classify_records, poisson_upper_rate

__all__ = ["AttributeLabels", "InputError", "RunBundle", "StreamLabels", "load_labels", "load_run",
           "load_stream", "POLICY_ID", "POLICY_STATUS", "POLICY_VERSION", "policy_block", "SUMMARY_FIELDS",
           "aggregate_reports", "blocked_report", "evaluate", "score_run", "write_report", "build_targets",
           "classify_records", "poisson_upper_rate"]
