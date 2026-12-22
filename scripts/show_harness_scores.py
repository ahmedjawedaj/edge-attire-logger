#!/usr/bin/env python3
"""Reprint Task 2/3 harness quality scores from saved quality_report.json files.

Does NOT re-run the VLM. Reads results on disk only.

  python3 scripts/show_harness_scores.py
  python3 scripts/show_harness_scores.py --run results/b0_data08_ordinary_p1e_c1_v1_20261106_130122
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _val(x):
    if isinstance(x, dict) and "value" in x:
        return x.get("value")
    return x


def _row(name: str, report: dict) -> dict:
    # Prefer flat quality_summary_fields when present (defence-friendly).
    qs = report.get("quality_summary_fields") or {}
    recall = report.get("recall") or {}
    err = report.get("error_rates") or {}
    attrs = report.get("attributes") or {}
    agg = (attrs.get("aggregate") or {}) if isinstance(attrs, dict) else {}
    hall = attrs.get("hallucination_over_absent_annotations") if isinstance(attrs, dict) else None
    return {
        "run": name,
        "entry_recall": qs.get("entry_recall")
        or _val((recall.get("novelty_target_recall") or {})),
        "passage_recall": _val(recall.get("passage_entry_recall")),
        "duplicates": qs.get("duplicate_records", err.get("duplicate_records")),
        "false_records": qs.get("false_records", err.get("false_records")),
        "attr_accuracy": qs.get("attribute_accuracy")
        or _val(agg.get("accuracy_strict")),
        "hallucination": qs.get("hallucination_rate") or _val(hall),
        "time_to_post_p50_ms": qs.get("time_to_post_p50_ms"),
        "official_status": report.get("official_status"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, action="append", default=[])
    ap.add_argument("--results-root", type=Path, default=REPO / "results")
    args = ap.parse_args()

    runs = list(args.run)
    if not runs:
        for p in sorted(args.results_root.glob("b0_*/quality_report.json")):
            runs.append(p.parent)

    if not runs:
        print("No quality_report.json found under results/b0_*")
        return 1

    print("=" * 88)
    print("HARNESS SCORES (saved quality_report.json — no VLM re-run)")
    print("=" * 88)
    hdr = f"{'run':48} {'entry':>7} {'pass':>7} {'dup':>5} {'false':>5} {'attr':>6} {'hall':>6}"
    print(hdr)
    print("-" * 88)
    for run in runs:
        run = Path(run)
        qp = run / "quality_report.json" if run.is_dir() else run
        if qp.is_dir():
            qp = qp / "quality_report.json"
        if not qp.is_file():
            print(f"{run.name:48} MISSING quality_report.json")
            continue
        r = _row(qp.parent.name, _load(qp))
        print(
            f"{r['run'][:48]:48} "
            f"{str(r['entry_recall']):>7} {str(r['passage_recall']):>7} "
            f"{str(r['duplicates']):>5} {str(r['false_records']):>5} "
            f"{str(r['attr_accuracy']):>6} {str(r['hallucination']):>6}"
        )
    print("=" * 88)
    print("Source files: results/b0_*/quality_report.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
