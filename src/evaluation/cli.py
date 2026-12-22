"""Quality evaluator command line (EVAL-02 / IF-05).

From the repository root:

    PYTHONPATH=src python3 -m evaluation score \\
        --run results/<run_id> \\
        --stream data/manifests/streams/<stream_id>.json \\
        --labels data/manifests/attributes_v1.json \\
        --out results/<run_id>/quality_report.json

Explicit files instead of a run directory:

    PYTHONPATH=src python3 -m evaluation score --run-manifest <path> --jobs <path> --records <path> \\
        --stream <path> --out <path>

Ordinary and crowded stress runs are scored separately and combined per class:

    PYTHONPATH=src python3 -m evaluation merge --report a.json --report b.json --out suite_quality.json

`PYTHONPATH=src` can be omitted when the file is run directly (python3 src/evaluation/cli.py ...).
"""
import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):  # python3 src/evaluation/cli.py ... from the repository root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evaluation import policy, report as report_mod
    from evaluation.inputs import InputError
else:
    from . import policy, report as report_mod
    from .inputs import InputError


def _print_blocked(report, out_path, stream_out=print):
    blocked = report["blocked"]
    stream_out(f"BLOCKED: {blocked['what'] or 'input'} did not pass validation")
    stream_out(f"  {blocked['message']}")
    for problem in blocked["problems"]:
        stream_out(f"  [{problem['severity']}] {problem['code']} {problem['where']}: {problem['message']}")
    stream_out("  no recall, rate or accuracy was computed from this evidence (policy D16)")
    if out_path:
        stream_out(f"  blocked report written to {out_path}")


def _print_summary(report, out_path, stream_out=print):
    inputs, records = report["inputs"], report["records"]
    recall = report["recall"]["novelty_target_recall"]
    sampled = report["recall"]["novelty_target_recall_sampled"]
    passage = report["recall"]["passage_entry_recall"]
    rates, delay = report["error_rates"], report["delay"]
    aggregate = report["attributes"]["aggregate"]["accuracy_strict"]
    halluc = report["attributes"]["hallucination_over_absent_annotations"]

    def shown(block, suffix=""):
        return f"{block['value']}{suffix}" if block["value"] is not None else f"null ({block['reason']})"

    stream_out(f"run {inputs['run'].get('run_id')} vs stream {inputs['stream'].get('stream_id')} "
               f"[{report['stream_class']['value']}] policy {report['policy']['policy_version']} "
               f"({report['policy']['policy_status']})")
    stream_out(f"  novelty target recall (definite):  {shown(recall)} "
               f"[{recall['numerator']}/{recall['denominator']}]"
               + (f", {recall['excluded_ambiguous_targets']} target(s) excluded as ambiguous"
                  if recall.get("excluded_ambiguous_targets") else ""))
    stream_out(f"  novelty recall (sampled targets):  {shown(sampled)} "
               f"[{sampled['numerator']}/{sampled['denominator']}]")
    stream_out(f"  passage entry recall (passages):   {shown(passage)} "
               f"[{passage['numerator']}/{passage['denominator']}]")
    if report["recall"]["miss_reasons"]:
        stream_out(f"  misses by reason: {report['recall']['miss_reasons']}")
    stream_out(f"  records: {records['records_total']} total = {records['hits']} hit, "
               f"{records['duplicates']} duplicate, {records['false_records']} false, "
               f"{records['unscored_unidentified_person']} unidentified-person, "
               f"{records['unscored_ambiguous_multi_person']} ambiguous-multi-person, "
               f"{records['unscored_ineligible_target']} ineligible, "
               f"{records['unscored_unannotated_stream']} unannotated-stream, {records['orphan']} orphan")
    stream_out(f"  per footage hour ({rates['footage_hours_observed']} h source coverage"
               f"{', partial' if rates['footage_partial'] else ''}"
               f"{', low-duration' if rates['low_duration'] else ''}): "
               f"duplicates {shown(rates['duplicate_records_per_footage_hour'])}, "
               f"false {shown(rates['false_records_per_footage_hour'])}")
    for name in ("duplicate_records", "false_records"):
        block = report["thresholds"][name]
        stream_out(f"  {name.replace('_', ' ')}: {block['observed_count']} observed, 95 % upper bound "
                   f"{block['poisson95_upper_per_hour']}/h vs limit "
                   f"{report['thresholds']['teacher_max_per_footage_hour']}/h "
                   f"(upper bound below limit: {block['upper_bound_below_threshold']})")
    stream_out(f"  threshold acceptance: certified={report['thresholds']['acceptance']['certified']} "
               f"({len(report['thresholds']['acceptance']['reasons'])} reason(s))")
    crowded = report["crowded_diagnostic"]
    if crowded["multi_person_frames"]:
        stream_out(f"  crowded diagnostic: {crowded['multi_person_frames']} multi-person frame(s), "
                   f"{crowded['frames_with_fewer_records_than_people']} under, "
                   f"{crowded['frames_with_more_records_than_people']} over, "
                   f"{crowded['frames_with_matching_count']} matching counts (no per-subject claim)")
    dist = delay["entry_to_post"]
    stream_out(f"  entry-to-post (n={dist['n']}, {'1x' if delay['reportable_at_1x'] else 'non-1x'}): "
               f"p50={dist['p50']} s p95={dist['p95']} s; "
               f"queue wait p50={delay['components']['queue_wait_s']['p50']} s; "
               f"censored {len(delay['censored'])}")
    stream_out(f"  attribute accuracy (strict): {shown(aggregate)} "
               f"[{aggregate['numerator']}/{aggregate['denominator']}]; "
               f"hallucination {shown(halluc)} [{halluc['numerator']}/{halluc['denominator']}]")
    outputs = report["outputs"]
    stream_out(f"  outputs: valid {outputs['jobs_with_valid_json']}, schema violations "
               f"{outputs['jobs_with_schema_violations']}, malformed/truncated "
               f"{outputs['jobs_malformed_or_truncated']}, request failures {outputs['jobs_request_failed']}, "
               f"censored in flight {outputs['jobs_censored_in_flight']}; empty answers "
               f"{outputs['abstention_jobs']}")
    completeness = report["run_completeness"]
    stream_out(f"  run completeness: {completeness['report_completeness']} "
               f"(status={completeness['run_completion_status']}, drain_complete={completeness['drain_complete']})")
    stream_out(f"  official use: blocked={report['official_use']['blocked']} by "
               f"{[b['code'] for b in report['official_use']['blockers']]}")
    for line in report["limitations"]:
        stream_out(f"  limitation: {line}")
    if out_path:
        stream_out(f"  report written to {out_path}")


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m evaluation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")

    score = sub.add_parser("score", help="score one run against one stream (and optional labels)",
                           description="Score one finalized run. All inputs are explicit files.")
    score.add_argument("--run", type=Path, help="results/<run_id> directory")
    score.add_argument("--run-manifest", type=Path, help="explicit run_manifest.json")
    score.add_argument("--jobs", type=Path, help="explicit jobs.jsonl")
    score.add_argument("--records", type=Path, help="explicit records.jsonl")
    score.add_argument("--stream", type=Path, required=True, help="versioned stream manifest with events")
    score.add_argument("--labels", type=Path, help="attribute label release (optional)")
    score.add_argument("--stream-class", choices=[c for c in policy.STREAM_CLASSES if c != "unclassified"],
                       help="declare the stream class when the manifest does not")
    score.add_argument("--attribute-scope", choices=("single_person_frames", "all_hit_frames"),
                       default="single_person_frames", help="OPEN-2 default: single-person frames only")
    score.add_argument("--out", type=Path, help="report path (default <run>/quality_report.json)")
    score.add_argument("--quiet", action="store_true", help="write the report without the text summary")

    merge = sub.add_parser("merge", help="aggregate reports per stream class, never pooled")
    merge.add_argument("--report", type=Path, action="append", required=True, help="repeatable report path")
    merge.add_argument("--out", type=Path, required=True)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    if args.command == "merge":
        reports = [json.loads(Path(p).read_text()) for p in args.report]
        bundle = report_mod.aggregate_reports(reports)
        report_mod.write_report(bundle, args.out)
        for cls, block in bundle["by_stream_class"].items():
            recall = block["entry_recall"]
            print(f"{cls}: {block['n_runs']} run(s), entry recall {recall['value']} "
                  f"[{recall['numerator']}/{recall['denominator']}], duplicates {block['duplicate_records']}, "
                  f"false {block['false_records']}")
        print(f"written {args.out} ({bundle['pooled_reason']})")
        return 0

    if not args.run and not (args.run_manifest and args.jobs and args.records):
        parser.error("give --run <results/run_id> or all of --run-manifest, --jobs and --records")
    given = {"run": args.run, "run_manifest": args.run_manifest, "jobs": args.jobs, "records": args.records,
             "stream": args.stream, "labels": args.labels}
    out_path = args.out or (Path(args.run) / "quality_report.json" if args.run else None)
    try:
        report = report_mod.evaluate(run_dir=args.run, stream=args.stream, labels=args.labels,
                                     manifest_path=args.run_manifest, jobs_path=args.jobs,
                                     records_path=args.records, stream_class=args.stream_class,
                                     attribute_scope=args.attribute_scope)
    except InputError as exc:
        # Corrupted or missing evidence: a blocked report, never a headline metric (policy D16).
        report = report_mod.blocked_report(exc, given)
        if out_path:
            report_mod.write_report(report, out_path)
        print(f"INPUT ERROR: {exc}", file=sys.stderr)
        if not args.quiet:
            _print_blocked(report, out_path)
        return 2
    if out_path:
        report_mod.write_report(report, out_path)
    if not args.quiet:
        _print_summary(report, out_path)
    elif not out_path:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
