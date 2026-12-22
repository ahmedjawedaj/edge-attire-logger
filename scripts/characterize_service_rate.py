#!/usr/bin/env python3
"""BASE-06 diagnostic: real-model service times and the offer rate at which the queue starts to grow.

    python scripts/characterize_service_rate.py --image <frame.jpg>            # plan only (default)
    python scripts/characterize_service_rate.py --image <frame.jpg> --run       # measure (Pi)

Route (approved): a **sparse DIAGNOSTIC replay stream at 1x**. The frozen B0 interval of 30 s of
source time is never touched; instead the stream itself carries one frame every N seconds of source
time. `BaselineScheduler` offers a frame as soon as it reaches the next 30 s tick, so with N >= 30
every frame becomes a job (`sampling_skip == 0`) and, at speed 1.0,

    offer interval in wall clock == frame spacing in the manifest.

Each point runs the trusted CLI once, unchanged, with the real model:

    python run.py baseline --config configs/b0_teacher.yaml --stream <manifest> --speed 1.0 \
           --wall-limit <bound> --note <marker>

`run.py baseline` has no output cap of its own and `src/config.validate_request` requires
max_tokens 4096, so every service time here is a **full native answer**, not the 16-token BASE-04
probe. There is no `--mock-vlm` path in this tool at all, and a child that reports a mock scope is
refused as evidence.

What this measures, and what it does not:
  * Measured, from the child's own artifacts: full per-job service time, its distribution, the queue
    wait per job in offer order, the event-driven queue series, offered/accepted/processed/failed/
    pending accounting, and whatever memory/thermal/power fields the run really recorded.
  * Capacity is discussed as 1/mean service time. The median and p95 are reported separately, and the
    reciprocal of the median is never presented as a stable rate.
  * A verdict is `backlog_growing`, `no_backlog_observed` or `inconclusive`, and it is reached only
    after every PRECONDITION below is assessed: the child's protocol proof against the frozen B0
    contract, clean artifact loading, counters recomputed from the job lines, finite timing, and
    arrival gaps that actually match the declared offer interval. `pending > 0` on its own is NOT
    backlog proof (the last job can be healthy in-flight work); "every wait below one service time"
    is NOT a no-backlog result; and a partial, failed or unfinished cohort can never earn a quiet
    verdict, though it can still carry growth evidence as a reported `censored` point.
  * A complete-answer observation is one the server finished on its own (`finish_reason == "stop"`).
    The 4096-token budget is a budget, not a guarantee: a `length` finish is a **truncation**, kept
    with its own raw elapsed time and never counted as service capacity. Schema violations on a
    complete answer stay raw flagged data and are never repaired.
  * NOT a maximum stable rate, NOT a stability proof, NOT an optimization, NOT Gate B / BASE-08
    acceptance, and NOT a quality result: records are kept as raw evidence and parse statuses are
    reported as parse outcomes only. Attribute accuracy, hallucination, recall and duplicate rates
    need BASE-08 labels and are out of scope here.
  * One repeated frame means no content diversity; a few repeats cannot establish long-run stability.

Nothing is written or run without `--run`. Artifacts stay under the ignored results/ tree.
"""
import argparse
import csv
import datetime
import json
import os
import platform
import re
import shlex
import subprocess
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from characterize_child import (CHAR_THERMAL_DEFAULTS, discover_child, finite, inventory,  # noqa: E402
                                preflight_board_cool_enough, read_json_object, read_jsonl_objects,
                                run_child, sha256_file)
from characterize_pipeline import UsageError as PipelineUsageError  # noqa: E402
from characterize_pipeline import (build_stream_manifest, distribution, image_info,  # noqa: E402
                                   load_b0_interval, pct)

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results"
DEFAULT_CONFIG = REPO / "configs" / "b0_teacher.yaml"
DEFAULT_INTERVALS = "400,900"
DEFAULT_OFFERS = 3
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]")
REPLAY_SPEED = 1.0                 # the approved route is 1x; this tool never replays at another speed

# The frame root approved for BASE-06, recorded so a report can state whether it used that workload.
APPROVED_FRAME = {
    "path": "results/example/frame.jpg",
    "sha256": "eb98a5f979a47518eb16b5bd9564c495dbc226200ba24900e5bd794104e9fb4e",
    "note": "known-good 800x600 Pi frame approved for the BASE-06 matrix",
}
# Planning-only service estimate used to size the wall bounds. It comes from an earlier historical
# diagnostic run whose stream is no longer usable, so it is never reported as a result or compared
# against: every verdict below is computed from the service times measured in that same point.
PLANNING_SERVICE_S = 600.0
# Team-declared scheduling-jitter allowance for "the job started as soon as it was offered". It is a
# reporting choice of ours, NOT a spec threshold and not a latency target.
DEFAULT_JITTER_TOLERANCE_S = 1.0
# Team-declared allowance for "the frame arrived when the manifest said it would". Also a reporting
# choice of ours, not a spec threshold: the source paces on the wall clock, so a healthy run lands
# within milliseconds and a late or suspended source shows up as a deviation.
DEFAULT_CADENCE_TOLERANCE_S = 1.0
NO_BACKLOG_RULES = (
    "complete-answer observations >= 3",
    "the full planned cohort was offered",
    "the child run finished with status completed",
    "no truncated answer and no unknown termination",
    "every queue wait <= the team-declared jitter tolerance",
    "no pending jobs at the end",
    "no failed jobs and no job stopped in flight",
    "measured service p95 < the offer interval",
)
BACKLOG_RULES = (
    "observations that reached the server >= 3 (complete answers plus truncations)",
    "at least 2 consecutive queue-wait increases, each larger than the jitter tolerance",
)
# Checks that must hold before any verdict at all; each is assessed, not merely recorded.
PRECONDITIONS = (
    "the child's recorded protocol matches the frozen B0 contract the plan declared",
    "every job line loaded cleanly (no malformed or skipped line)",
    "the job counters reconcile with the job lines, recomputed here",
    "every complete-answer observation carries finite timing",
    "the observed arrival gaps match the declared offer interval within the cadence tolerance",
)
# jobs.jsonl parse_status values that mean the model call did not complete, so there is no service time.
FAILED_STATUSES = {"request_error", "watchdog_cancelled", "worker_error", "bad_response",
                   "input_integrity_error"}
STOPPED_STATUSES = {"stopped_in_flight"}
# The five per-request cache-off checks a baseline run really observes, and the sixth repeat control
# that only a Gate A smoke adds. An unmodified B0 run never sends the two extra repeat requests, so its
# repeat control is legitimately "not run" and the strict six-check proof is absent by design. BASE-06
# therefore requires the *observed per-request* proof and reports the six-check scope beside it.
OBSERVED_CACHE_CHECKS = ("launch_flags_cache_off", "every_request_cache_prompt_false",
                         "cache_n_zero_all", "cached_tokens_zero_all", "all_prompt_tokens_reprocessed")
REPEAT_CACHE_CHECK = "identical_repeats_same_prompt_n"
# Parse states that describe a generation which ended on its own. Whether the *answer* was complete is
# decided by the server's finish_reason, not by whether the JSON parsed: a schema violation is raw
# flagged data on a complete answer, and `no_json` is a complete generation that simply had no record.
COMPLETE_PARSE_STATUSES = {"ok", "ok_schema_violation", "no_json"}


class UsageError(Exception):
    """Bad input from the command line; reported as a plain message, never a traceback."""


# ---- small helpers ---------------------------------------------------------------------------

def git_commit(path):
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def mean_of(values):
    clean = [v for v in values if v is not None]
    return round(sum(clean) / len(clean), 3) if clean else None


def parse_intervals(text, min_interval_s):
    """"400,900" -> [400.0, 900.0]; each must clear the frozen sampling interval."""
    intervals = []
    for item in str(text).split(","):
        if not item.strip():
            continue
        try:
            value = float(item)
        except ValueError as exc:
            raise UsageError(f"--offer-intervals entry {item.strip()!r} is not a number") from exc
        if not value > 0 or value != value or value in (float("inf"), float("-inf")):
            raise UsageError(f"--offer-intervals entry {item.strip()!r} must be a finite positive "
                             f"number of seconds")
        if value < min_interval_s:
            raise UsageError(
                f"--offer-intervals entry {value:g} s is shorter than the frozen B0 sampling interval "
                f"({min_interval_s:g} s). Below it the scheduler starts skipping frames, so the frame "
                f"spacing would no longer equal the offer interval and this route's cadence claim "
                f"would not hold. Use an interval >= {min_interval_s:g} s.")
        if value in intervals:
            raise UsageError(f"--offer-intervals lists {value:g} s twice; each interval is one point")
        intervals.append(value)
    if not intervals:
        raise UsageError("--offer-intervals is empty; give at least one interval in seconds")
    return intervals


def planned_wall_s(offer_interval_s, offers, service_s=PLANNING_SERVICE_S):
    """When the last job would finish: completion_k = max(offer_k, completion_{k-1}) + service."""
    completion = 0.0
    for k in range(offers):
        completion = max(k * offer_interval_s, completion) + service_s
    return round(completion, 1)


# ---- plan ------------------------------------------------------------------------------------

def baseline_command(python_bin, config_path, manifest_path, wall_limit_s, marker, passthrough):
    """The exact `run.py baseline` command for one point: frozen config, 1x, real model, bounded."""
    cmd = [str(python_bin), str(REPO / "run.py"), "baseline",
           "--config", str(config_path), "--stream", str(manifest_path),
           "--speed", str(REPLAY_SPEED), "--wall-limit", str(wall_limit_s), "--note", marker]
    for flag, value in passthrough:
        if value:
            cmd += [flag, str(value)]
    return cmd


def build_plan(frame, frame_path, data_root, out_dir, intervals, offers, config_facts, python_bin,
               passthrough, jitter_tolerance_s=DEFAULT_JITTER_TOLERANCE_S, note=None,
               cadence_tolerance_s=DEFAULT_CADENCE_TOLERANCE_S):
    """Everything the session would do, as data: one point per offer interval."""
    points = []
    for offer_interval_s in intervals:
        point_id = f"offer_{offer_interval_s:g}s"
        stream_id = SAFE_NAME.sub("_", f"diagbase06_{point_id}_x{offers}")[:64]
        planned = planned_wall_s(offer_interval_s, offers)
        wall_limit = round(planned * 1.5 + 600, 1)
        manifest_path = out_dir / f"stream_manifest_{point_id}.json"
        marker = f"BASE-06 service rate {out_dir.name} point={point_id}"
        points.append({
            "point_id": point_id,
            "offer_interval_s": offer_interval_s,
            "offers": offers,
            "fps": 1.0 / offer_interval_s,
            "stream_id": stream_id,
            "manifest_path": str(manifest_path),
            "declared_duration_s": round(offers * offer_interval_s, 3),
            "expected_enqueue_span_s": round((offers - 1) * offer_interval_s, 3),
            "expected_offer_times_s": [round(k * offer_interval_s, 4) for k in range(offers)],
            "planned_wall_s": planned,
            "planned_wall_note": f"assumes {PLANNING_SERVICE_S:g} s per job for sizing the bound only",
            "wall_limit_s": wall_limit,
            "timeout_s": round(wall_limit + 900, 1),
            "marker": marker,
            "command": baseline_command(python_bin, config_facts["path"], manifest_path, wall_limit,
                                        marker, passthrough),
            "env": {"EDGELOG_DATA_ROOT": str(data_root)},
        })
    return {
        "tool": "scripts/characterize_service_rate.py",
        "task": "BASE-06 service rate and offer-rate sweep (diagnostic, real model, 1x)",
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "note": note,
        "code_commit": git_commit(REPO),
        "host": {"hostname": platform.node(), "machine": platform.machine(),
                 "os": f"{platform.system()} {platform.release()}", "python": platform.python_version()},
        "frame": frame,
        "frame_path": frame_path,
        "data_root": str(data_root),
        "approved_frame": APPROVED_FRAME,
        "frame_is_the_approved_base06_frame": frame["sha256"] == APPROVED_FRAME["sha256"],
        "config": config_facts,
        "route": {
            "name": "sparse_diagnostic_stream_1x",
            "replay_speed": REPLAY_SPEED,
            "description": "one frame every N s of source time, replayed at 1x, so the frozen 30 s B0 "
                           "sampling interval offers one job every N s and no frame is skipped",
            "frozen_interval_s": config_facts["description_interval_seconds"],
            "cadence_expectation": "sampling_skip == 0 and offered == frames for every point",
        },
        "out_dir": str(out_dir),
        "python": str(python_bin),
        "offers": offers,
        "jitter_tolerance_s": jitter_tolerance_s,
        "jitter_tolerance_basis": "team-declared scheduling-jitter allowance for reporting; not a "
                                  "spec threshold and not a latency target",
        "cadence_tolerance_s": cadence_tolerance_s,
        "cadence_tolerance_basis": "team-declared allowance for how far an observed arrival gap may "
                                   "sit from the declared offer interval; not a spec threshold",
        "preconditions": list(PRECONDITIONS),
        "no_backlog_rules": list(NO_BACKLOG_RULES),
        "backlog_rules": list(BACKLOG_RULES),
        "passthrough": {flag: str(value) for flag, value in passthrough if value},
        "points": points,
        "limits_and_claims": [
            "full native output: run.py baseline has no output cap and validate_request requires "
            "max_tokens 4096, so these are complete answers, not the 16-token BASE-04 probe",
            "capacity is discussed as 1/mean service time; the median and p95 are reported separately "
            "and the reciprocal of the median is not a stable rate",
            "pending jobs alone are not backlog growth: the last job can be healthy in-flight work",
            "a verdict of no_backlog_observed needs every rule in no_backlog_rules; anything else is "
            "inconclusive, and an unmet rule is named rather than guessed",
            "this is a bracket from a few points on one repeated frame: no maximum stable rate, no "
            "general stability claim, no optimization and no Gate B / BASE-08 acceptance",
            "no quality result: records are raw evidence and parse statuses are parse outcomes only; "
            "accuracy, hallucination, recall and duplicates need BASE-08 labels",
            "the stream is sparse, so it is not footage: this measures model/service capacity and "
            "cannot produce busy_source_loss (BASE-05 owns the capture side at a real 30 FPS)",
            "only the Raspberry Pi 5 produces official timing/memory/power evidence; a host run is a "
            "host diagnostic",
        ],
    }


# ---- child evidence --------------------------------------------------------------------------

def unavailable(reasons, field, why):
    reasons[field] = why
    return None


def cache_off_observed(manifest):
    """(verified, basis): the per-request cache-off proof, without demanding the repeat control.

    The harness reports two scopes. `baseline_cache_observed_requests_verified` (and the matching
    `cache_off_observed_requests_verified` in verification.json) is the per-request proof every
    baseline run can carry: cache-off launch flags, `cache_prompt=false` on every request, `cache_n`
    and `cached_tokens` zero, and every prompt token reprocessed. `baseline_cache_disabled_verified`
    is the strict six-check Gate A proof, which additionally needs the two repeat requests that an
    unmodified B0 run does not send. Requiring the six-check proof here would reject every honest B0
    point, so this asserts the observed scope only - and a missing proof is never read as true.
    """
    flag = manifest.get("baseline_cache_observed_requests_verified")
    if flag is True:
        return True, "run manifest baseline_cache_observed_requests_verified is true"
    if flag is False:
        return False, "run manifest baseline_cache_observed_requests_verified is false"
    checks = manifest.get("cache_checks") if isinstance(manifest.get("cache_checks"), dict) else {}
    if all(checks.get(name) is True for name in OBSERVED_CACHE_CHECKS):
        return True, ("legacy fallback: the five observed per-request checks in cache_checks are each "
                      "explicitly true; the repeat control is not required here and is reported "
                      "separately")
    missing = [name for name in OBSERVED_CACHE_CHECKS if checks.get(name) is not True]
    return False, (f"no observed per-request cache proof: "
                   f"baseline_cache_observed_requests_verified is {flag!r} and cache_checks "
                   f"{missing} are not explicitly true. A missing proof is never treated as true.")


def job_outcome(job):
    """How one job ended, from the child's own contract fields.

    The parse status decides failures; the server's `finish_reason` decides whether the *answer* was a
    complete one. A 4096-token budget is a budget, not a guarantee: `finish_reason == "length"` means
    the budget ran out, so that job is a truncation observation and never a complete-answer
    observation. A missing or unexpected termination state is `unknown_termination`, not a success.
    """
    status = str(job.get("parse_status") or "")
    finish = job.get("finish_reason")
    if status in STOPPED_STATUSES:
        return "stopped_in_flight"
    if status in FAILED_STATUSES or (job.get("error") and status not in COMPLETE_PARSE_STATUSES):
        return "failed"
    if finish == "length" or status == "truncated":
        return "truncated"
    if finish == "stop" and status in COMPLETE_PARSE_STATUSES:
        return "completed"
    return "unknown_termination"


# Outcomes whose job actually occupied the server, so their queue wait is a real scheduling fact.
RAN_OUTCOMES = ("completed", "truncated")


def job_rows(jobs):
    """One row per job line, with the finite values we can actually use."""
    rows = []
    for index, job in enumerate(jobs):
        start, end = finite(job.get("start_mono")), finite(job.get("end_mono"))
        timings = job.get("timings") if isinstance(job.get("timings"), dict) else {}
        outcome = job_outcome(job)
        elapsed = None if start is None or end is None else round(end - start, 3)
        violations = job.get("schema_violations")
        rows.append({
            "offer_index": index,
            "job_id": job.get("job_id"),
            "outcome": outcome,
            "parse_status": job.get("parse_status"),
            "finish_reason": job.get("finish_reason"),
            "schema_violations": (len(violations) if isinstance(violations, list) else None),
            "source_ts": finite(job.get("source_ts")),
            "enqueue_mono": finite(job.get("enqueue_mono")),
            "queue_wait_s": finite(job.get("queue_wait_s")),
            "elapsed_s": elapsed,
            # A service time is only claimed for a complete answer; a truncation keeps its raw
            # elapsed time under its own label and never joins the service distribution.
            "service_s": elapsed if outcome == "completed" else None,
            "elapsed_to_truncation_s": elapsed if outcome == "truncated" else None,
            "encoder_s": _ms_to_s(timings.get("t_img_encode_ms")),
            "image_prefill_s": _ms_to_s(timings.get("t_img_decode_ms")),
            "prefill_total_s": _ms_to_s(timings.get("prompt_ms")),
            "decode_s": _ms_to_s(timings.get("predicted_ms")),
            "generated_tokens": timings.get("predicted_n"),
            "n_img_tokens": timings.get("n_img_tokens"),
            "n_people": job.get("n_people"),
        })
    for row in rows:                                  # text prefill is what prefill leaves over
        parts = [row["prefill_total_s"], row["encoder_s"], row["image_prefill_s"]]
        row["text_prefill_s"] = (None if any(p is None for p in parts)
                                 else round(parts[0] - parts[1] - parts[2], 3))
    return rows


def _ms_to_s(value):
    number = finite(value)
    return None if number is None else round(number / 1000.0, 3)


def queue_series(run_dir):
    """(series, facts): an event-driven step series of the queue, straight from queue_trace.csv.

    The series is built from the worker/source events (enqueue, start, finish, end) because those are
    guaranteed. Any periodic `sample` rows are reported with their *observed* cadence and are not
    required: on a sparse stream the source loop sleeps for a whole offer interval, so nothing here
    assumes a fixed heartbeat and no value is interpolated between events.
    """
    path = Path(run_dir) / "queue_trace.csv"
    if not path.exists():
        return [], {"trace_rows": 0, "problem": "queue_trace.csv does not exist"}
    try:
        rows = list(csv.DictReader(path.read_text(errors="replace").splitlines()))
    except OSError as exc:
        return [], {"trace_rows": 0, "problem": f"queue_trace.csv cannot be read ({exc})"}
    events, samples, first_mono = [], [], None
    for row in rows:
        mono = finite_str(row.get("mono"))
        if mono is None:
            continue
        first_mono = mono if first_mono is None else min(first_mono, mono)
        entry = {"mono": mono, "event": row.get("event"), "job_id": row.get("job_id") or "",
                 "queue_len": int_str(row.get("queue_len")), "in_flight": int_str(row.get("in_flight")),
                 "processed": int_str(row.get("processed")), "failed": int_str(row.get("failed"))}
        (samples if entry["event"] == "sample" else events).append(entry)
    for entry in events:
        entry["t_rel_s"] = round(entry["mono"] - first_mono, 3) if first_mono is not None else None
    sample_gaps = [round(b["mono"] - a["mono"], 3) for a, b in zip(samples, samples[1:])]
    queue_lens = [e["queue_len"] for e in events if e["queue_len"] is not None]
    facts = {
        "trace_rows": len(rows),
        "event_rows_used": len(events),
        "event_kinds": sorted({e["event"] for e in events if e["event"]}),
        "periodic_sample_rows": len(samples),
        "periodic_sample_gap_p50_s": pct(sample_gaps, 50),
        "periodic_sample_gap_max_s": max(sample_gaps, default=None),
        "sampling_note": "the series is event-driven (enqueue/start/finish/end); periodic sample rows "
                         "are reported as observed and nothing is interpolated between events",
        "max_queue_len": max(queue_lens, default=None),
        "queue_len_at_end": queue_lens[-1] if queue_lens else None,
    }
    return events, facts


def finite_str(value):
    try:
        return finite(float(value))
    except (TypeError, ValueError):
        return None


def int_str(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def summarize_point(run_dir, point, plan, cadence_tolerance_s=DEFAULT_CADENCE_TOLERANCE_S):
    """Everything the report says about one point, read from the child's own saved evidence."""
    run_dir = Path(run_dir)
    reasons = {}
    manifest, manifest_problem = read_json_object(run_dir / "run_manifest.json")
    detail, detail_problem = read_json_object(run_dir / "metrics_detail.json")
    jobs, job_problems = read_jsonl_objects(run_dir / "jobs.jsonl")
    if manifest_problem:
        reasons["child_run_manifest"] = manifest_problem
    if detail_problem:
        reasons["metrics_detail"] = detail_problem
    if job_problems:
        reasons["jobs_jsonl"] = "; ".join(job_problems)

    scope = manifest.get("evidence_scope")
    launch = manifest.get("runtime_launch_command")
    real_model = isinstance(launch, list) and "mock" not in str(scope).lower()
    child_status = manifest.get("run_completion_status")
    acct = manifest.get("job_frame_accounting") if isinstance(
        manifest.get("job_frame_accounting"), dict) else {}
    rows = job_rows(jobs)
    completed = [r for r in rows if r["outcome"] == "completed"]
    truncated = [r for r in rows if r["outcome"] == "truncated"]
    unknown = [r for r in rows if r["outcome"] == "unknown_termination"]
    ran = [r for r in rows if r["outcome"] in RAN_OUTCOMES]
    service = [r["service_s"] for r in completed if r["service_s"] is not None]
    waits = [r["queue_wait_s"] for r in completed]
    ran_waits = [r["queue_wait_s"] for r in ran]
    enqueues = [r["enqueue_mono"] for r in rows if r["enqueue_mono"] is not None]
    events, trace_facts = queue_series(run_dir)
    loader_problems = [p for p in (manifest_problem, detail_problem) if p] + list(job_problems)

    service_mean = mean_of(service)
    counts = {
        "offers_planned": point["offers"],
        "frames_seen": acct.get("frames_seen"),
        "sampling_skip": acct.get("sampling_skip"),
        "offered": acct.get("offered"),
        "accepted": acct.get("accepted"),
        "dropped_jobs": acct.get("dropped_jobs"),
        "processed": acct.get("processed"),
        "failed_by_accounting": acct.get("failed"),
        "pending_total": acct.get("pending"),
        "job_lines_recorded": len(rows),
        "complete_answer_observations": len(completed),
        "ran_observations": len(ran),
        "truncated_observations": len(truncated),
        "unknown_termination_jobs": len(unknown),
        "failed_jobs": sum(1 for r in rows if r["outcome"] == "failed"),
        "stopped_in_flight": sum(1 for r in rows if r["outcome"] == "stopped_in_flight"),
        "complete_answers_with_invalid_timing": sum(
            1 for r in completed if r["service_s"] is None or r["queue_wait_s"] is None),
        "schema_violation_answers": sum(1 for r in completed if (r["schema_violations"] or 0) > 0),
        "records_posted": detail.get("records_posted"),
        "parse_status_counts": _counts([r["parse_status"] for r in rows]),
        "finish_reason_counts": _counts([r["finish_reason"] for r in rows]),
        "outcome_counts": _counts([r["outcome"] for r in rows]),
        "configured_max_tokens": (manifest.get("generator_limits_and_watchdog") or {}).get("max_tokens")
        if isinstance(manifest.get("generator_limits_and_watchdog"), dict) else None,
        "answer_completeness_note": (
            "complete-answer observations are jobs the server finished on its own "
            "(finish_reason 'stop'); the configured max_tokens is a budget, not a guarantee, so "
            "finish_reason 'length' is counted as a truncation with its own elapsed time and never as "
            "a service observation. Schema violations on a complete answer stay raw flagged data and "
            "are never repaired; no quality judgement is made from any of these counts."),
    }
    pending_total = counts["pending_total"]
    if isinstance(pending_total, int):
        counts["pending_never_started"] = max(0, pending_total - counts["stopped_in_flight"])
    else:
        counts["pending_never_started"] = None
    counts["pending_note"] = ("pending counts jobs still queued or in flight when the run ended; a "
                              "single pending job can be healthy in-flight work and is not by itself "
                              "evidence of a growing backlog")

    # Arrival cadence is validated, not just displayed: a late or suspended source produces gaps that
    # are not the declared interval, and then no rate can be claimed at that interval.
    gaps = [round(b - a, 3) for a, b in zip(enqueues, enqueues[1:])]
    interval = point["offer_interval_s"]
    deviations = [round(gap - interval, 3) for gap in gaps]
    max_deviation = max((abs(d) for d in deviations), default=None)
    # The gaps we can check are the ones between jobs that actually reached the worker: a job left
    # queued at the bound has no enqueue line of its own. Whether the *whole planned cohort* arrived
    # is a separate question, answered by offered_matches_planned and the cohort block below.
    gaps_expected = max(0, len(enqueues) - 1)
    if gaps_expected == 0 or len(gaps) != gaps_expected or max_deviation is None:
        gaps_ok = None                               # not assessable: no rate claim is possible
    else:
        gaps_ok = max_deviation <= cadence_tolerance_s
    cadence = {
        "offer_interval_s": interval,
        "expected_offer_times_s": point["expected_offer_times_s"],
        "sampling_skip_is_zero": acct.get("sampling_skip") == 0 if acct else None,
        "offered_matches_planned": (acct.get("offered") == point["offers"]
                                   if acct.get("offered") is not None else None),
        "observed_enqueue_intervals_s": gaps,
        "observed_gap_deviations_s": deviations,
        "max_abs_gap_deviation_s": max_deviation,
        "gaps_observed": len(gaps),
        "gaps_expected": gaps_expected,
        "cadence_tolerance_s": cadence_tolerance_s,
        "observed_gaps_match_declared_interval": gaps_ok,
        "cadence_validation_note": (
            "the arrival gaps above are measured from the child's enqueue timestamps and compared "
            "with the declared offer interval using the team-declared cadence tolerance. No source "
            "FPS is inferred: if the gaps do not match, the offer rate for this point is not the "
            "declared one and no rate claim is made."),
        "observed_enqueue_span_s": (round(enqueues[-1] - enqueues[0], 3) if len(enqueues) > 1 else None),
        "declared_duration_s": point["declared_duration_s"],
        "child_observation_window_seconds": finite(manifest.get("observation_window_seconds")),
        "declared_vs_observed_note": (
            "the manifest's duration_s (and the child's observation_window_seconds, which is derived "
            "from it) is last frame timestamp + one frame period. ReplaySource stops at the last "
            "frame and does not wait out that final period, so the observed first-to-last enqueue "
            "span is one offer interval shorter. Both are reported; no tail is invented."),
        "run_wall_s": finite(manifest.get("run_wall_s")),
        "cold_load_s": finite(manifest.get("cold_load_s")),
    }

    # The counters are recomputed here from the job lines instead of trusting the child's own
    # accounting_ok flag, so a skipped or malformed line cannot pass unnoticed.
    processed, failed_acct = acct.get("processed"), acct.get("failed")
    stopped_count = counts["stopped_in_flight"]
    reconciliation = {
        "child_accounting_ok": manifest.get("accounting_ok") is True,
        "offered_equals_accepted": (acct.get("offered") == acct.get("accepted")
                                    if acct.get("offered") is not None else None),
        "accepted_equals_processed_failed_pending": (
            acct.get("accepted") == (processed or 0) + (failed_acct or 0) + (pending_total or 0)
            if None not in (acct.get("accepted"), processed, failed_acct, pending_total) else None),
        "job_lines_equal_processed_failed_stopped": (
            len(rows) == (processed or 0) + (failed_acct or 0) + stopped_count
            if None not in (processed, failed_acct) else None),
        "every_job_line_classified": (
            len(rows) == len(completed) + len(truncated) + len(unknown) + counts["failed_jobs"]
            + stopped_count),
        "every_complete_answer_has_finite_timing": counts["complete_answers_with_invalid_timing"] == 0,
        "no_job_line_was_skipped": not job_problems,
    }
    reconciliation_ok = all(value is True for value in reconciliation.values())

    # Protocol proof: the frozen-B0 contract is assessed, not merely recorded. A host run with the
    # same pinned models and runtime is a valid diagnostic; it is simply never official Pi evidence.
    gen_limits = (manifest.get("generator_limits_and_watchdog")
                  if isinstance(manifest.get("generator_limits_and_watchdog"), dict) else {})
    child_artifact_shas = {a.get("sha256") for a in (manifest.get("model_artifacts") or [])
                           if isinstance(a, dict)}
    expected_shas = set(plan["config"]["model_artifact_sha256"])
    preflight = manifest.get("preflight") if isinstance(manifest.get("preflight"), dict) else {}
    cache_observed, cache_basis = cache_off_observed(manifest)
    protocol = {
        "config_sha256_matches_plan": manifest.get("config_sha256") == plan["config"]["sha256"],
        "config_id_is_b0": str(manifest.get("config_id") or "").startswith("B0"),
        "replay_speed_is_1x": (finite(manifest.get("replay_speed")) == REPLAY_SPEED
                               and manifest.get("replay_speed_label") == "1x"),
        "max_tokens_is_the_b0_budget": gen_limits.get("max_tokens") == plan["config"]["max_tokens"],
        "sampling_verified_by_child": manifest.get("sampling_verified") is True,
        "cache_off_observed_per_request": cache_observed,
        "model_artifacts_match_the_config": bool(child_artifact_shas) and child_artifact_shas == expected_shas,
        "runtime_commit_matches_the_config": (manifest.get("llama_cpp_commit")
                                              == plan["config"]["runtime_commit"]),
        "input_preflight_passed": preflight.get("ok") is True,
        "real_model_run": real_model,
    }
    protocol_ok = all(value is True for value in protocol.values())
    guards = {
        "config_id": manifest.get("config_id"),
        "config_sha256_recorded_by_child": manifest.get("config_sha256"),
        "stream_manifest_sha256_recorded_by_child": manifest.get("stream_manifest_sha256"),
        "replay_speed": manifest.get("replay_speed"),
        "replay_speed_label": manifest.get("replay_speed_label"),
        "sampling_verified": manifest.get("sampling_verified"),
        "sampling_effective": manifest.get("sampling_effective"),
        # Both cache scopes are reported; only the observed per-request one is required here.
        "cache_off_observed_requests_verified": cache_observed,
        "cache_off_observed_basis": cache_basis,
        "cache_off_full_six_check_proof": manifest.get("baseline_cache_disabled_verified"),
        "cache_repeat_check_run": manifest.get("cache_repeat_check_run"),
        "cache_scope_note": (
            "BASE-06 requires the observed per-request cache-off proof. The strict six-check proof "
            "additionally needs the two repeat requests that an unmodified B0 run does not send, so "
            "its absence here is expected and is reported as a separate Gate A scope, never inferred "
            "and never required for this measurement."),
        "cache_checks": manifest.get("cache_checks"),
        "generator_limits_and_watchdog": manifest.get("generator_limits_and_watchdog"),
        "model_artifacts": manifest.get("model_artifacts"),
        "llama_cpp_commit": manifest.get("llama_cpp_commit"),
        "code_commit": manifest.get("code_commit"),
        "real_model_run": real_model,
        "preflight": manifest.get("preflight"),
        "protocol_checks": protocol,
        "protocol_ok": protocol_ok,
        "pi_device_evidence": "pi_device_evidence" in str(scope or ""),
        "provenance_note": (
            "every check above is assessed against the plan's own config SHA-256, the B0 artifact "
            "hashes and the pinned llama.cpp commit. A host run with the same pinned models and "
            "runtime is a valid diagnostic measurement but never official Pi evidence; a mock child "
            "is never accepted; anything unknown or mismatched makes the point inconclusive and the "
            "raw numbers are still preserved."),
    }
    if not real_model:
        unavailable(reasons, "service_times",
                    f"the child did not run a real model (scope {scope!r}, launch {launch!r}): these "
                    f"are not service times and the point is not evidence")
    if loader_problems:
        unavailable(reasons, "evidence_integrity",
                    "the child's artifacts did not load cleanly, so the classification cannot be "
                    f"trusted: {'; '.join(loader_problems)}")

    telemetry = manifest.get("telemetry_summary")
    if not isinstance(telemetry, dict):
        unavailable(reasons, "telemetry_summary",
                    "the child recorded no telemetry summary (not a Pi run, or telemetry disabled)")
    for field in ("entry_recall", "duplicate_records", "false_records", "attribute_accuracy",
                  "hallucination_rate"):
        unavailable(reasons, field,
                    "needs BASE-08 ground-truth labels; BASE-06 reports no quality value")

    # Scope of the cohort: a partial or unfinished experiment can still carry growth evidence, but it
    # can never earn a quiet verdict and it is never a completed point of the matrix.
    cohort = {
        "offers_planned": point["offers"],
        "offered_matches_planned": cadence["offered_matches_planned"],
        "child_run_completed": child_status == "completed",
        "cohort_complete": (cadence["offered_matches_planned"] is True
                            and child_status == "completed" and not loader_problems),
        "censored_reasons": [reason for reason, applies in (
            (f"only {counts['offered']} of {point['offers']} planned offers were made",
             cadence["offered_matches_planned"] is not True),
            (f"the child run ended as {child_status!r}, not 'completed'", child_status != "completed"),
            ("the child's artifacts did not load cleanly", bool(loader_problems)),
            (f"{counts['truncated_observations']} answer(s) hit the token budget",
             counts["truncated_observations"] > 0),
            (f"{counts['unknown_termination_jobs']} job(s) ended in an unknown state",
             counts["unknown_termination_jobs"] > 0),
            (f"{counts['failed_jobs']} job(s) failed", counts["failed_jobs"] > 0),
        ) if applies],
    }
    cohort["censored"] = bool(cohort["censored_reasons"])
    return {
        "point_id": point["point_id"],
        "child_run_id": manifest.get("run_id") or run_dir.name,
        "child_run_dir": str(run_dir),
        "evidence_scope": scope,
        "child_status": child_status,
        "child_manifest_finalized": child_status not in (None, "running"),
        "stream_end_reason": manifest.get("stream_end_reason"),
        "drain_end_reason": manifest.get("drain_end_reason"),
        "accounting_checks": manifest.get("accounting_checks"),
        "accounting_ok": manifest.get("accounting_ok"),
        "reconciliation": reconciliation,
        "reconciliation_ok": reconciliation_ok,
        "loader_problems": loader_problems,
        "cohort": cohort,
        "counts": counts,
        "cadence": cadence,
        "guards": guards,
        "service": {
            "n": len(service),
            "mean_s": service_mean,
            "p50_s": pct(service, 50),
            "p95_s": pct(service, 95),
            "min_s": min(service, default=None),
            "max_s": max(service, default=None),
            "service_rate_jobs_per_hour_from_mean": (round(3600.0 / service_mean, 3)
                                                     if service_mean else None),
            "basis_note": "capacity uses 1/mean service time; the median and p95 are reported here "
                          "for spread only and 1/median is not a stable rate",
        },
        "elapsed_to_truncation": dict(
            distribution([r["elapsed_to_truncation_s"] for r in truncated]),
            label="raw elapsed time of answers that hit the token budget (finish_reason 'length'); "
                  "these are not service observations and imply nothing about quality"),
        "stages": {name: distribution([r[name] for r in completed])
                   for name in ("encoder_s", "image_prefill_s", "text_prefill_s", "prefill_total_s",
                                "decode_s", "queue_wait_s", "service_s")},
        "generated_tokens": distribution([finite(r["generated_tokens"]) for r in completed]),
        "image_tokens_seen": sorted({r["n_img_tokens"] for r in completed if r["n_img_tokens"]}),
        "queue_waits_in_offer_order_s": waits,
        "queue_wait_increments_s": [round(b - a, 3) for a, b in zip(waits, waits[1:])
                                    if a is not None and b is not None],
        "ran_queue_waits_in_offer_order_s": ran_waits,
        "ran_queue_wait_increments_s": [round(b - a, 3) for a, b in zip(ran_waits, ran_waits[1:])
                                        if a is not None and b is not None],
        "queue_trace": trace_facts,
        "queue_series_rows": events,
        "telemetry_summary": telemetry if isinstance(telemetry, dict) else None,
        "job_rows": rows,
        "unavailable_metrics_and_reasons": reasons,
        "child_artifacts": sorted(p.name for p in run_dir.iterdir()) if run_dir.exists() else [],
    }


def _counts(values):
    out = {}
    for value in values:
        key = str(value)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


# ---- verdicts --------------------------------------------------------------------------------

def assess_point(summary, point, jitter_tolerance_s):
    """backlog_growing / no_backlog_observed / inconclusive, with every rule named.

    Two corrections are deliberate here. `pending > 0` is never on its own evidence of growth,
    because the last offered job can simply still be in flight; growth has to come from the queue
    waits of completed jobs. And "every wait below one service time" is not a no-backlog result: the
    waits have to be inside a declared jitter tolerance, with no pending, no failure and a measured
    p95 service below the offer interval.
    """
    service, counts, cohort = summary["service"], summary["counts"], summary["cohort"]
    cadence = summary["cadence"]
    waits = [w for w in summary["queue_waits_in_offer_order_s"] if w is not None]
    ran_waits = [w for w in summary["ran_queue_waits_in_offer_order_s"] if w is not None]
    increments = summary["ran_queue_wait_increments_s"]
    completed = counts["complete_answer_observations"]
    ran = counts["ran_observations"]
    interval = point["offer_interval_s"]

    # Preconditions: no verdict at all until the evidence itself is trustworthy.
    blockers = []
    if not summary["guards"]["real_model_run"]:
        blockers.append(f"the child did not run a real model (scope {summary['evidence_scope']!r}, "
                        f"launch {summary['guards']['model_artifacts'] and 'recorded' or 'absent'}): "
                        f"a mock child is never accepted as service evidence")
    if not summary["guards"]["protocol_ok"]:
        failed_checks = [name for name, ok in summary["guards"]["protocol_checks"].items() if ok is not True]
        blockers.append(f"the child's protocol proof did not pass every check "
                        f"({', '.join(failed_checks)}); the frozen-B0 contract is unproven for this "
                        f"point, so no capacity claim is made and the raw numbers stay as they are")
    if summary["loader_problems"]:
        blockers.append(f"the child's artifacts did not load cleanly, so no job line can be trusted: "
                        f"{'; '.join(summary['loader_problems'])}")
    if not summary["reconciliation_ok"]:
        failed_checks = [name for name, ok in summary["reconciliation"].items() if ok is not True]
        blockers.append(f"the job counters do not reconcile with the job lines "
                        f"({', '.join(failed_checks)})")
    if summary["child_manifest_finalized"] is False:
        blockers.append(f"the child was stopped before finalizing its manifest (still "
                        f"{summary['child_status']!r}), so its evidence is partial")
    if cadence["sampling_skip_is_zero"] is False:
        blockers.append(f"the source skipped {counts['sampling_skip']} frame(s), so the frame spacing "
                        f"did not equal the offer interval for this point")
    if cadence["observed_gaps_match_declared_interval"] is not True:
        blockers.append(
            f"the observed arrival gaps {cadence['observed_enqueue_intervals_s']} s do not match the "
            f"declared {interval:g} s interval within the {cadence['cadence_tolerance_s']:g} s cadence "
            f"tolerance ({cadence['gaps_observed']} of {cadence['gaps_expected']} gap(s), largest "
            f"deviation {cadence['max_abs_gap_deviation_s']} s), so this point did not run at the rate "
            f"it declares and no rate claim is made")

    run_consecutive, best_run = 0, 0
    for value in increments:
        run_consecutive = run_consecutive + 1 if value > jitter_tolerance_s else 0
        best_run = max(best_run, run_consecutive)
    growth = {
        "ran_observations_at_least_3": ran >= 3,
        "two_consecutive_wait_increases_above_tolerance": best_run >= 2,
    }
    quiet = {
        "complete_answers_at_least_3": completed >= 3,
        "full_planned_cohort_offered": cohort["offered_matches_planned"] is True,
        "child_run_completed": cohort["child_run_completed"],
        "no_truncated_or_unknown_termination": (counts["truncated_observations"] == 0
                                                and counts["unknown_termination_jobs"] == 0),
        "every_wait_within_jitter_tolerance": bool(waits) and all(w <= jitter_tolerance_s for w in waits),
        "no_pending_jobs": counts["pending_total"] == 0,
        "no_failed_or_stopped_jobs": counts["failed_jobs"] == 0 and counts["stopped_in_flight"] == 0,
        "service_p95_below_offer_interval": (service["p95_s"] is not None
                                             and service["p95_s"] < interval),
    }
    rho = {
        "rho_from_mean": round(service["mean_s"] / interval, 4) if service["mean_s"] else None,
        "rho_from_p95": round(service["p95_s"] / interval, 4) if service["p95_s"] else None,
        "basis_note": "load = mean service time / offer interval; above 1 the offer rate exceeds the "
                      "measured service rate, but the verdict below rests on the observed queue "
                      "waits, not on this ratio",
    }

    if blockers:
        verdict, why = "inconclusive", blockers
    elif all(growth.values()):
        verdict = "backlog_growing"
        why = [f"the queue wait rose on {best_run + 1} consecutive jobs that reached the server "
               f"(waits {ran_waits} s, increments {increments} s), each step larger than the "
               f"{jitter_tolerance_s:g} s jitter tolerance",
               f"this is accumulation measured during this run over {ran} job(s) that reached the "
               f"server ({completed} of them complete answers); it is not an unbounded-growth proof, "
               f"and the increments above are the evidence to read"]
        if cohort["censored"]:
            why.append("the cohort is censored, so this point is growth evidence but not a completed "
                       f"point of the matrix: {'; '.join(cohort['censored_reasons'])}")
    elif all(quiet.values()):
        verdict = "no_backlog_observed"
        why = [f"{completed} complete answers out of the full planned cohort of {point['offers']}, "
               f"child run completed, every queue wait within {jitter_tolerance_s:g} s, no pending, "
               f"failed, truncated or unknown-termination job, and measured service p95 "
               f"{service['p95_s']} s below the {interval:g} s offer interval"]
    else:
        verdict = "inconclusive"
        why = ([f"backlog rule not met: {name}" for name, ok in growth.items() if not ok]
               + [f"no-backlog rule not met: {name}" for name, ok in quiet.items() if not ok])
        if counts["pending_total"]:
            why.append(f"{counts['pending_total']} job(s) pending at the end "
                       f"({counts['pending_never_started']} never started, "
                       f"{counts['stopped_in_flight']} stopped in flight); pending alone is not "
                       f"backlog growth")
        if cohort["censored"]:
            why.append(f"censored cohort: {'; '.join(cohort['censored_reasons'])}")
    return {
        "point_id": point["point_id"],
        "offer_interval_s": interval,
        "verdict": verdict,
        "reasons": why,
        "jitter_tolerance_s": jitter_tolerance_s,
        "jitter_tolerance_basis": "team-declared reporting allowance, not a spec threshold",
        "cadence_tolerance_s": cadence["cadence_tolerance_s"],
        "preconditions_met": not blockers,
        "preconditions": list(PRECONDITIONS),
        "backlog_conditions": growth,
        "no_backlog_conditions": quiet,
        "load": rho,
        "complete_answer_observations": completed,
        "ran_observations": ran,
        "truncated_observations": counts["truncated_observations"],
        "unknown_termination_jobs": counts["unknown_termination_jobs"],
        "pending_total": counts["pending_total"],
        "failed_jobs": counts["failed_jobs"],
        "stopped_in_flight": counts["stopped_in_flight"],
        "cohort_complete": cohort["cohort_complete"],
        "censored": cohort["censored"],
        "censored_reasons": cohort["censored_reasons"],
        "protocol_ok": summary["guards"]["protocol_ok"],
    }


def assess_matrix(verdicts, service_n_total, frame_is_approved, censored_points=()):
    """The bracket across points: ordered, or declared inconsistent. Never a maximum."""
    quiet = sorted((v for v in verdicts if v["verdict"] == "no_backlog_observed"),
                   key=lambda v: v["offer_interval_s"])
    growing = sorted((v for v in verdicts if v["verdict"] == "backlog_growing"),
                     key=lambda v: v["offer_interval_s"])
    unclear = [v["point_id"] for v in verdicts if v["verdict"] == "inconclusive"]
    fastest_quiet = quiet[0]["offer_interval_s"] if quiet else None
    slowest_growing = growing[-1]["offer_interval_s"] if growing else None
    if fastest_quiet is not None and slowest_growing is not None:
        # An ordered bracket needs the growing interval to be the *faster* offer rate. Anything else
        # (a crossing or an equal pair) is a contradiction between points, not a boundary.
        if slowest_growing < fastest_quiet:
            statement = (f"no backlog observed at one job per {fastest_quiet:g} s; backlog growing at "
                         f"one job per {slowest_growing:g} s. The transition lies between them and was "
                         f"not measured directly.")
            transition = "bracketed"
        else:
            crossing = sorted({v["point_id"] for v in quiet + growing
                               if (v["verdict"] == "no_backlog_observed"
                                   and v["offer_interval_s"] <= slowest_growing)
                               or (v["verdict"] == "backlog_growing"
                                   and v["offer_interval_s"] >= fastest_quiet)})
            statement = (f"the points contradict each other: a backlog grew at one job per "
                         f"{slowest_growing:g} s while a slower-or-equal rate of one job per "
                         f"{fastest_quiet:g} s was quiet. A faster offer rate cannot be quieter than a "
                         f"slower one, so no boundary is claimed. Re-run {', '.join(crossing)} on a "
                         f"quiet machine and check the per-point preconditions before reading any "
                         f"transition from this matrix.")
            transition = "inconsistent"
            fastest_quiet = slowest_growing = None
    elif fastest_quiet is not None:
        statement = (f"no backlog observed at one job per {fastest_quiet:g} s; no point in this matrix "
                     f"showed a growing backlog, so the transition is not bracketed.")
        transition = "lower_bound_only"
    elif slowest_growing is not None:
        statement = (f"backlog growing at one job per {slowest_growing:g} s; no point in this matrix "
                     f"was quiet, so the transition is not bracketed.")
        transition = "upper_bound_only"
    else:
        statement = "no point produced a usable verdict; the transition is unknown."
        transition = "unknown"
    return {
        "transition": transition,
        "statement": statement,
        "fastest_offer_interval_with_no_backlog_observed_s": fastest_quiet,
        "slowest_offer_interval_with_backlog_growing_s": slowest_growing,
        "inconclusive_points": unclear,
        "censored_points": sorted(censored_points),
        "full_matrix_completion": transition == "bracketed" and not censored_points and not unclear,
        "complete_answer_observations_total": service_n_total,
        "used_the_approved_base06_frame": frame_is_approved,
        "claim_limits": [
            "this is a bracket between measured points, not a maximum stable offer rate",
            f"{service_n_total} complete-answer observation(s) on one repeated frame cannot establish "
            f"long-run stability, content-independent behaviour or thermal steady state",
            "no optimization, no Gate B / BASE-08 acceptance and no quality value is claimed",
        ] + ([f"censored points ({', '.join(sorted(censored_points))}) carry growth evidence only and "
              f"do not complete the matrix"] if censored_points else []),
    }


# ---- reporting -------------------------------------------------------------------------------

JOB_COLUMNS = ["point_id", "offer_interval_s", "offer_index", "job_id", "outcome", "parse_status",
               "finish_reason", "schema_violations", "source_ts", "enqueue_rel_s", "queue_wait_s",
               "service_s", "elapsed_to_truncation_s", "elapsed_s", "encoder_s", "image_prefill_s",
               "text_prefill_s", "prefill_total_s", "decode_s", "generated_tokens", "n_img_tokens",
               "n_people"]
POINT_COLUMNS = ["point_id", "offer_interval_s", "offers_planned", "status", "verdict",
                 "preconditions_met", "protocol_ok", "reconciliation_ok", "cohort_complete",
                 "censored", "complete_answer_observations", "ran_observations",
                 "truncated_observations", "unknown_termination_jobs", "service_mean_s",
                 "service_p50_s", "service_p95_s", "service_min_s", "service_max_s",
                 "service_rate_jobs_per_hour_from_mean", "load_rho_from_mean", "load_rho_from_p95",
                 "offered", "processed", "failed_jobs", "stopped_in_flight", "pending_total",
                 "pending_never_started", "sampling_skip", "gaps_match_declared_interval",
                 "max_abs_gap_deviation_s", "max_queue_len", "queue_len_at_end",
                 "observed_enqueue_span_s", "declared_duration_s", "run_wall_s", "cold_load_s",
                 "configured_max_tokens", "child_status", "evidence_scope", "child_run_id", "failure"]


def cell(value):
    """Unmeasured stays empty, never 0; a measured 0 stays 0."""
    return "" if value is None else value


def job_table(points):
    rows = []
    for entry in points:
        summary = entry.get("summary") or {}
        enqueues = [r["enqueue_mono"] for r in summary.get("job_rows") or []
                    if r["enqueue_mono"] is not None]
        base = min(enqueues) if enqueues else None
        for row in summary.get("job_rows") or []:
            rel = (None if base is None or row["enqueue_mono"] is None
                   else round(row["enqueue_mono"] - base, 3))
            rows.append({"point_id": entry["point_id"],
                         "offer_interval_s": entry["offer_interval_s"],
                         "enqueue_rel_s": cell(rel),
                         **{k: cell(row.get(k)) for k in JOB_COLUMNS
                            if k not in ("point_id", "offer_interval_s", "enqueue_rel_s")}})
    return rows


def point_table(points):
    rows = []
    for entry in points:
        summary, verdict = entry.get("summary") or {}, entry.get("assessment") or {}
        service, counts = summary.get("service") or {}, summary.get("counts") or {}
        trace, cadence = summary.get("queue_trace") or {}, summary.get("cadence") or {}
        load = verdict.get("load") or {}
        rows.append({
            "point_id": entry["point_id"], "offer_interval_s": entry["offer_interval_s"],
            "offers_planned": entry.get("offers"), "status": entry["status"],
            "verdict": cell(verdict.get("verdict")),
            "preconditions_met": cell(verdict.get("preconditions_met")),
            "protocol_ok": cell((summary.get("guards") or {}).get("protocol_ok")),
            "reconciliation_ok": cell(summary.get("reconciliation_ok")),
            "cohort_complete": cell((summary.get("cohort") or {}).get("cohort_complete")),
            "censored": cell((summary.get("cohort") or {}).get("censored")),
            "complete_answer_observations": cell(counts.get("complete_answer_observations")),
            "ran_observations": cell(counts.get("ran_observations")),
            "truncated_observations": cell(counts.get("truncated_observations")),
            "unknown_termination_jobs": cell(counts.get("unknown_termination_jobs")),
            "gaps_match_declared_interval": cell(cadence.get("observed_gaps_match_declared_interval")),
            "max_abs_gap_deviation_s": cell(cadence.get("max_abs_gap_deviation_s")),
            "configured_max_tokens": cell(counts.get("configured_max_tokens")),
            "child_status": cell(summary.get("child_status")),
            "service_mean_s": cell(service.get("mean_s")), "service_p50_s": cell(service.get("p50_s")),
            "service_p95_s": cell(service.get("p95_s")), "service_min_s": cell(service.get("min_s")),
            "service_max_s": cell(service.get("max_s")),
            "service_rate_jobs_per_hour_from_mean":
                cell(service.get("service_rate_jobs_per_hour_from_mean")),
            "load_rho_from_mean": cell(load.get("rho_from_mean")),
            "load_rho_from_p95": cell(load.get("rho_from_p95")),
            "offered": cell(counts.get("offered")), "processed": cell(counts.get("processed")),
            "failed_jobs": cell(counts.get("failed_jobs")),
            "stopped_in_flight": cell(counts.get("stopped_in_flight")),
            "pending_total": cell(counts.get("pending_total")),
            "pending_never_started": cell(counts.get("pending_never_started")),
            "sampling_skip": cell(counts.get("sampling_skip")),
            "max_queue_len": cell(trace.get("max_queue_len")),
            "queue_len_at_end": cell(trace.get("queue_len_at_end")),
            "observed_enqueue_span_s": cell(cadence.get("observed_enqueue_span_s")),
            "declared_duration_s": cell(cadence.get("declared_duration_s")),
            "run_wall_s": cell(cadence.get("run_wall_s")),
            "cold_load_s": cell(cadence.get("cold_load_s")),
            "evidence_scope": cell(summary.get("evidence_scope")),
            "child_run_id": cell(summary.get("child_run_id")),
            "failure": cell(entry.get("failure")),
        })
    return rows


TERMINAL_STATUSES = {
    "running": "the session is still in progress (this is a checkpoint, not a final report)",
    "completed": "every planned point ran and produced usable evidence",
    "stopped_on_failure": "a point failed to run; the session stopped there and the rest were not run",
    "canceled_by_user": "the user interrupted the session; the points already measured are kept",
    "error": "the parent itself failed; see parent_error.json",
}


def write_outputs(out_dir, plan, points, status, matrix=None, parent_error=None):
    jobs, summary_rows = job_table(points), point_table(points)
    for name, columns, rows in (("jobs.csv", JOB_COLUMNS, jobs),
                                ("points.csv", POINT_COLUMNS, summary_rows)):
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    for entry in points:
        series = (entry.get("summary") or {}).get("queue_series_rows") or []
        if not series:
            continue
        with open(out_dir / f"queue_series_{entry['point_id']}.csv", "w", newline="",
                  encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["t_rel_s", "mono", "event", "job_id", "queue_len",
                                                   "in_flight", "processed", "failed"])
            writer.writeheader()
            writer.writerows(series)
    (out_dir / "results.json").write_text(json.dumps(
        {"plan": plan, "status": status, "status_meaning": TERMINAL_STATUSES.get(status),
         "written_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
         "points_with_evidence": sum(1 for p in points if p["status"] == "ok"),
         "points_planned": len(plan["points"]), "matrix": matrix, "parent_error": parent_error,
         "points": points}, indent=2))
    write_report(out_dir, plan, points, status, matrix)
    return summary_rows


def write_report(out_dir, plan, points, status, matrix):
    lines = ["# BASE-06 service rate and offer-rate sweep (diagnostic, real model, 1x)", "",
             f"Generated {plan['generated_at']} by `{plan['tool']}`.",
             f"Terminal status: **{status}** - {TERMINAL_STATUSES.get(status, 'unknown state')}.",
             f"{sum(1 for p in points if p['status'] == 'ok')} of {len(plan['points'])} planned "
             f"point(s) produced usable evidence.", ""]
    if matrix:
        lines += ["## Outcome", "", f"**{matrix['statement']}**", "",
                  f"* transition: `{matrix['transition']}`",
                  f"* full matrix completion: {matrix['full_matrix_completion']}",
                  f"* complete-answer observations in total: "
                  f"{matrix['complete_answer_observations_total']}",
                  f"* used the approved BASE-06 frame: {matrix['used_the_approved_base06_frame']}"]
        if matrix["inconclusive_points"]:
            lines.append(f"* inconclusive points: {', '.join(matrix['inconclusive_points'])}")
        if matrix["censored_points"]:
            lines.append(f"* censored points (growth evidence only, not a completed point): "
                         f"{', '.join(matrix['censored_points'])}")
        lines += [""] + [f"* {limit}" for limit in matrix["claim_limits"]]
    lines += ["", "## What these numbers are", ""]
    lines += [f"* {claim}" for claim in plan["limits_and_claims"]]
    frame = plan["frame"]
    lines += ["", "## Workload and route", "",
              f"* Frame: `{frame['path']}` {frame['width']}x{frame['height']}, {frame['bytes']} bytes, "
              f"sha256 `{frame['sha256']}`",
              f"* Approved BASE-06 frame: {plan['frame_is_the_approved_base06_frame']} "
              f"(approved sha256 `{plan['approved_frame']['sha256']}`)",
              f"* Route: {plan['route']['description']} (replay speed "
              f"{plan['route']['replay_speed']}, frozen interval "
              f"{plan['route']['frozen_interval_s']} s)",
              f"* Config: `{plan['config']['path']}` ({plan['config']['config_id']}, B0-valid "
              f"{plan['config']['b0_valid']}, max_tokens {plan['config']['max_tokens']}, sha256 "
              f"`{plan['config']['sha256']}`)",
              f"* Jitter tolerance: {plan['jitter_tolerance_s']:g} s - "
              f"{plan['jitter_tolerance_basis']}",
              f"* Cadence tolerance: {plan['cadence_tolerance_s']:g} s - "
              f"{plan['cadence_tolerance_basis']}", "",
              "Before any verdict, every one of these preconditions is assessed:", ""]
    lines += [f"* {rule}" for rule in plan["preconditions"]]
    lines += ["", "A verdict of `no_backlog_observed` requires all of:", ""]
    lines += [f"* {rule}" for rule in plan["no_backlog_rules"]]
    lines += ["", "A verdict of `backlog_growing` requires all of:", ""]
    lines += [f"* {rule}" for rule in plan["backlog_rules"]]
    lines += ["", "Anything else is `inconclusive`, with the unmet rule named. `pending > 0` on its "
                  "own is not backlog growth: the last offered job can still be in flight. A partial, "
                  "failed or canceled point can still carry growth evidence when it finalized cleanly, "
                  "but it is reported as censored and never completes the matrix.", "",
              "## Points", "",
              "| " + " | ".join(POINT_COLUMNS) + " |", "|" + "---|" * len(POINT_COLUMNS)]
    for row in point_table(points):
        lines.append("| " + " | ".join(str(row[c]) if row[c] != "" else "-" for c in POINT_COLUMNS) + " |")
    for entry in points:
        summary, verdict = entry.get("summary") or {}, entry.get("assessment") or {}
        lines += ["", f"### {entry['point_id']} (one job per {entry['offer_interval_s']:g} s)", "",
                  f"* run status: `{entry['status']}`"
                  + (f" - {entry['failure']}" if entry.get("failure") else ""),
                  f"* verdict: **{verdict.get('verdict', 'not assessed')}**"]
        lines += [f"  * {reason}" for reason in verdict.get("reasons", [])]
        if summary:
            cadence, counts = summary["cadence"], summary["counts"]
            service, trace = summary["service"], summary["queue_trace"]
            lines += [
                f"* child run: `{summary['child_run_id']}` in `{summary['child_run_dir']}` "
                f"(scope {summary['evidence_scope']}, status {summary['child_status']})",
                f"* cadence: sampling_skip zero: {cadence['sampling_skip_is_zero']}, offered matches "
                f"planned: {cadence['offered_matches_planned']}, observed enqueue intervals "
                f"{cadence['observed_enqueue_intervals_s']} s, deviations "
                f"{cadence['observed_gap_deviations_s']} s, gaps match the declared "
                f"{cadence['offer_interval_s']:g} s interval within "
                f"{cadence['cadence_tolerance_s']:g} s: "
                f"{cadence['observed_gaps_match_declared_interval']}. "
                f"{cadence['cadence_validation_note']}",
                f"* cohort: complete {summary['cohort']['cohort_complete']}, censored "
                f"{summary['cohort']['censored']}"
                + (f" ({'; '.join(summary['cohort']['censored_reasons'])})"
                   if summary["cohort"]["censored_reasons"] else ""),
                f"* protocol proof: ok {summary['guards']['protocol_ok']}, checks "
                f"{summary['guards']['protocol_checks']}; Pi device evidence "
                f"{summary['guards']['pi_device_evidence']}. {summary['guards']['provenance_note']}",
                f"* counters reconcile (recomputed here): {summary['reconciliation_ok']} "
                f"{summary['reconciliation']}",
                f"* answers: {counts['complete_answer_observations']} complete, "
                f"{counts['truncated_observations']} truncated at the "
                f"{counts['configured_max_tokens']}-token budget (elapsed "
                f"{summary['elapsed_to_truncation']['p50']} s p50, kept separately), "
                f"{counts['unknown_termination_jobs']} unknown termination, "
                f"{counts['schema_violation_answers']} complete answer(s) with schema violations "
                f"(raw, never repaired). {counts['answer_completeness_note']}",
                f"* source span: observed first-to-last enqueue "
                f"{cadence['observed_enqueue_span_s']} s versus declared duration "
                f"{cadence['declared_duration_s']} s (child window "
                f"{cadence['child_observation_window_seconds']} s). "
                f"{cadence['declared_vs_observed_note']}",
                f"* service: n {service['n']}, mean {service['mean_s']} s, p50 {service['p50_s']} s, "
                f"p95 {service['p95_s']} s, min {service['min_s']} s, max {service['max_s']} s; "
                f"{service['service_rate_jobs_per_hour_from_mean']} jobs/hour from the mean. "
                f"{service['basis_note']}",
                f"* load: {verdict.get('load', {}).get('rho_from_mean')} from the mean, "
                f"{verdict.get('load', {}).get('rho_from_p95')} from p95",
                f"* queue waits of complete answers in offer order: "
                f"{summary['queue_waits_in_offer_order_s']} s (increments "
                f"{summary['queue_wait_increments_s']} s); of every job that reached the server: "
                f"{summary['ran_queue_waits_in_offer_order_s']} s (increments "
                f"{summary['ran_queue_wait_increments_s']} s, the growth evidence)",
                f"* counts: offered {counts['offered']}, processed {counts['processed']}, reached the "
                f"server {counts['ran_observations']}, failed {counts['failed_jobs']}, stopped in "
                f"flight {counts['stopped_in_flight']}, pending {counts['pending_total']} (never "
                f"started {counts['pending_never_started']}). {counts['pending_note']}",
                f"* parse statuses (parse outcomes only, no quality judgement): "
                f"{counts['parse_status_counts']}",
                f"* queue trace: {trace.get('event_rows_used')} event row(s) "
                f"{trace.get('event_kinds')}, max queue length {trace.get('max_queue_len')}, "
                f"periodic sample rows {trace.get('periodic_sample_rows')} with observed p50 gap "
                f"{trace.get('periodic_sample_gap_p50_s')} s. {trace.get('sampling_note')}",
                f"* guards: sampling verified {summary['guards']['sampling_verified']}, cache off "
                f"observed per request {summary['guards']['cache_off_observed_requests_verified']} "
                f"({summary['guards']['cache_off_observed_basis']}), full six-check proof "
                f"{summary['guards']['cache_off_full_six_check_proof']} with repeat control run "
                f"{summary['guards']['cache_repeat_check_run']}, speed "
                f"{summary['guards']['replay_speed']} ({summary['guards']['replay_speed_label']}), "
                f"real model run {summary['guards']['real_model_run']}. "
                f"{summary['guards']['cache_scope_note']}",
                f"* telemetry: {summary['telemetry_summary']}",
            ]
            reasons = summary.get("unavailable_metrics_and_reasons") or {}
            if reasons:
                lines += ["", "Unavailable for this point:", ""]
                lines += [f"* `{field}`: {why}" for field, why in sorted(reasons.items())]
    lines += ["", "## Evidence", "",
              "* this session: `plan.json`, `points.csv`, `jobs.csv`, "
              "`queue_series_<point>.csv`, `results.json`, `child_logs/`",
              "* generated streams: " + ", ".join(f"`{Path(p['manifest_path']).name}`"
                                                  for p in plan["points"]),
              "* child runs are preserved untouched in their own `results/diag_*` folders", ""]
    (out_dir / "report.md").write_text("\n".join(lines))


# ---- execution -------------------------------------------------------------------------------

def check_out_dir(out_dir):
    """Generated streams and child evidence belong in the ignored results/ tree."""
    out_dir = Path(out_dir).expanduser().resolve()
    inside_repo = out_dir == REPO or REPO in out_dir.parents
    if inside_repo and RESULTS not in out_dir.parents and out_dir != RESULTS:
        raise UsageError(f"--out-dir {out_dir} is inside the repository but not under {RESULTS} "
                         f"(generated streams and child evidence must stay in the ignored results/ tree)")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise UsageError(f"--out-dir {out_dir} already exists and is not empty; "
                         f"give a new folder (an existing session is never overwritten or reset)")
    return out_dir


def b0_config_facts(config_path):
    """Config facts, refusing anything that is not the guarded B0 baseline.

    `src/config.validate_b0` returns no reasons at all for a config whose id does not start with
    `B0`, so a `DIAG_*` config would silently switch off every B0 check. BASE-06 therefore requires a
    B0 id *and* an empty validate_b0 result: the guard must actually run.
    """
    interval_s, facts = load_b0_interval(config_path)
    if not str(facts.get("config_id") or "").startswith("B0"):
        raise UsageError(
            f"--config {config_path} has config_id {facts.get('config_id')!r}, which does not start "
            f"with 'B0'. src/config.validate_b0 skips every check for a non-B0 id, so such a config "
            f"would run with no baseline guard at all. BASE-06 requires the frozen B0 config.")
    if facts.get("max_tokens") != 4096:
        raise UsageError(f"--config {config_path} declares max_tokens {facts.get('max_tokens')}; "
                         f"BASE-06 measures full native answers, which need the B0 value 4096")
    # The provenance the child's own manifest is checked against later. These values are already
    # guarded against manifests/models.json by validate_b0, which load_b0_interval just enforced.
    sys.path.insert(0, str(REPO / "src"))
    import config as b0_config
    cfg = b0_config.load_config(config_path)
    facts = dict(facts)
    facts["model_artifact_sha256"] = sorted({cfg["model"]["language_artifact_sha256"],
                                             cfg["model"]["vision_artifact_sha256"]})
    facts["runtime_commit"] = cfg["runtime"]["commit"]
    facts["runtime_patches"] = cfg["runtime"].get("patches")
    facts["context_size"] = cfg["runtime"].get("context_size")
    facts["request_timeout_seconds"] = cfg["run_limits"].get("request_timeout_seconds")
    facts["thinking_enabled"] = cfg["runtime"].get("thinking_enabled")
    return interval_s, facts


def not_run_point(point, reason):
    return {"point_id": point["point_id"], "offer_interval_s": point["offer_interval_s"],
            "offers": point["offers"], "status": "not_run", "failure": reason,
            "command": point["command"], "child_log": None, "child_run_dir": None,
            "summary": None, "assessment": None, "child_process": None}


def run_point(point, out_dir, child_runner, plan):
    """Run one point and return its row. The verdict is separate from whether the run worked."""
    manifest = build_stream_manifest(plan["frame"], point["stream_id"], point["fps"], point["offers"],
                                     plan["frame_path"])
    manifest["purpose"] = (
        f"DIAGNOSTIC BASE-06 offer-rate probe: one frame every {point['offer_interval_s']:g} s of "
        f"source time so the frozen 30 s B0 interval offers one job every "
        f"{point['offer_interval_s']:g} s at 1x; not footage, not evaluation data")
    manifest["cadence_note"] = (
        "frames are spaced at the offer interval, which is >= the frozen 30 s sampling interval, so "
        "every frame clears the next tick and becomes a job (sampling_skip must be 0). duration_s is "
        "the last frame timestamp plus one frame period; ReplaySource stops at the last frame, so the "
        "observed enqueue span is one interval shorter.")
    Path(point["manifest_path"]).write_text(json.dumps(manifest))

    log_path = out_dir / "child_logs" / f"{point['point_id']}.log"
    before = sorted(inventory(RESULTS))
    env = dict(os.environ)
    env.update(point["env"])
    child = child_runner(point["command"], env, log_path, point["timeout_s"])
    run_dir, discovery_problem = discover_child(RESULTS, before, point["marker"])
    row = {"point_id": point["point_id"], "offer_interval_s": point["offer_interval_s"],
           "offers": point["offers"],
           "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "command": point["command"], "child_process": child,
           "child_log": str(log_path.relative_to(out_dir)), "child_run_dir": None,
           "stream_manifest_sha256": sha256_file(point["manifest_path"]),
           "status": "failed", "failure": None, "summary": None, "assessment": None}
    stray = ""
    if child.get("child_still_running") or child.get("descendants_still_running"):
        left = ("the child process" if child.get("child_still_running")
                else f"a descendant in its process group {child.get('process_group')}")
        stray = (f" WARNING: {left} is still running after the full stop escalation "
                 f"({'; '.join(child.get('escalation') or [])}); check for a stray llama-server")
    interrupted = child.get("status") in ("interrupted", "thermal_stop")
    if run_dir is None:
        # An interrupted child may not have got far enough to create its folder; that is still a
        # cancellation, not a failure of the measurement.
        row["status"] = "canceled" if interrupted else "failed"
        row["failure"] = (f"{'canceled: ' + str(child.get('detail')) + '; ' if interrupted else ''}"
                          f"child run folder not identified: {discovery_problem}{stray}")
        return row
    row["child_run_dir"] = str(run_dir)
    row["summary"] = summarize_point(run_dir, point, plan, plan["cadence_tolerance_s"])
    row["assessment"] = assess_point(row["summary"], point, plan["jitter_tolerance_s"])
    if interrupted:
        row["status"] = "canceled"
        row["failure"] = f"canceled: {child.get('detail')}{stray}"
    elif child.get("status") == "timeout":
        row["failure"] = f"{child.get('detail')}{stray}"
    elif child.get("returncode") != 0 and row["summary"]["child_status"] not in ("completed",
                                                                                "incomplete"):
        row["failure"] = (f"run.py baseline exited {child.get('returncode')} (child status "
                          f"{row['summary']['child_status']}){stray}")
    else:
        # A point whose child ran is usable evidence even when the run is "incomplete" (the wall
        # bound left jobs pending): the verdict decides what the evidence supports, not this status.
        row["status"] = "ok"
        row["failure"] = stray.strip() or None
    return row


def default_child_runner(command, env, log_path, timeout_s, log=print, thermal_guard=None):
    """Run one `run.py baseline` child in its own session, with a bound."""
    bound = "none" if timeout_s is None else f"{timeout_s:g} s"
    return run_child(command, log_path, timeout_s=timeout_s, cwd=REPO, env=env, log=log,
                     thermal_guard=thermal_guard,
                     header=[f"env EDGELOG_DATA_ROOT={env.get('EDGELOG_DATA_ROOT')}", f"bound: {bound}"])


def execute(plan, out_dir, child_runner, checkpoint=None):
    """Run every point in order and leave a usable report whatever happens."""
    (out_dir / "child_logs").mkdir(parents=True, exist_ok=True)
    points, status, parent_error = [], "running", None
    checkpoint = checkpoint or (lambda *args: None)

    def pending(from_index, reason):
        return [not_run_point(p, reason) for p in plan["points"][from_index:]]

    try:
        checkpoint(pending(0, "not run yet: the session has not reached this point"), "running", None)
        for i, point in enumerate(plan["points"]):
            print(f"[{point['point_id']}] {shlex.join(point['command'])}", flush=True)
            row = run_point(point, out_dir, child_runner, plan)
            points.append(row)
            verdict = (row.get("assessment") or {}).get("verdict", "not assessed")
            print(f"[{point['point_id']}] run {row['status']}, verdict {verdict}"
                  + (f": {row['failure']}" if row["failure"] else ""), flush=True)
            if row["status"] == "ok":
                checkpoint(points + pending(i + 1, "not run yet: the session has not reached this "
                                                   "point"), "running", None)
                continue
            status = "canceled_by_user" if row["status"] == "canceled" else "stopped_on_failure"
            points += pending(i + 1, f"not run: the session "
                                     f"{'was canceled' if row['status'] == 'canceled' else 'stopped'} "
                                     f"after {point['point_id']}")
            break
        else:
            status = "completed"
    except KeyboardInterrupt:
        status = "canceled_by_user"
        parent_error = {"error": "KeyboardInterrupt", "where": "parent, between child runs",
                        "detail": "interrupted by the user; the points already measured are kept"}
        points += pending(len(points), "not run: the user interrupted the session")
        print(f"INTERRUPTED: {parent_error['detail']}", flush=True)
    except Exception as exc:
        status = "error"
        parent_error = {"error": f"{type(exc).__name__}: {exc}", "where": "parent",
                        "traceback": traceback.format_exc(limit=8)}
        points += pending(len(points), f"not run: the parent failed with {type(exc).__name__}")
        print(f"PARENT ERROR: {parent_error['error']}", flush=True)
    verdicts = [p["assessment"] for p in points if p.get("assessment")]
    observations = sum((p["summary"]["service"]["n"] for p in points if p.get("summary")), 0)
    censored = [p["point_id"] for p in points
                if (p.get("summary") or {}).get("cohort", {}).get("censored")]
    matrix = assess_matrix(verdicts, observations, plan["frame_is_the_approved_base06_frame"], censored)
    return points, status, matrix, parent_error


def main(argv=None, child_runner=default_child_runner):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True,
                        help="the known-good frame to repeat as every offered frame (JPEG)")
    parser.add_argument("--offer-intervals", default=DEFAULT_INTERVALS,
                        help=f"comma-separated offer intervals in seconds, one point each "
                             f"(default: {DEFAULT_INTERVALS}); each must be >= the frozen 30 s "
                             f"sampling interval")
    parser.add_argument("--offers", type=int, default=DEFAULT_OFFERS,
                        help=f"jobs offered per point (default: {DEFAULT_OFFERS})")
    parser.add_argument("--jitter-tolerance-s", type=float, default=DEFAULT_JITTER_TOLERANCE_S,
                        help=f"team-declared queue-wait allowance for 'started when offered' "
                             f"(default: {DEFAULT_JITTER_TOLERANCE_S:g} s). A reporting choice, not a "
                             f"spec threshold.")
    parser.add_argument("--cadence-tolerance-s", type=float, default=DEFAULT_CADENCE_TOLERANCE_S,
                        help=f"team-declared allowance for how far an observed arrival gap may sit "
                             f"from the declared offer interval (default: "
                             f"{DEFAULT_CADENCE_TOLERANCE_S:g} s). A point whose gaps miss it cannot "
                             f"claim its declared rate. Also not a spec threshold.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG),
                        help="frozen B0 config (read, never changed); a non-B0 id is refused")
    parser.add_argument("--out-dir", help="output folder (default: results/charsvc_<frame>_<timestamp>)")
    parser.add_argument("--python", default=sys.executable, help="interpreter for the child run.py")
    parser.add_argument("--platform")
    parser.add_argument("--backend")
    parser.add_argument("--server-bin")
    parser.add_argument("--model-dir")
    parser.add_argument("--port")
    parser.add_argument("--note", help="free-text purpose, stored in the plan and the report")
    parser.add_argument("--thermal-c", type=float, default=CHAR_THERMAL_DEFAULTS["thermal_c"],
                        help=f"parent+child thermal abort threshold in C "
                             f"(default: {CHAR_THERMAL_DEFAULTS['thermal_c']:g})")
    parser.add_argument("--thermal-hold-s", type=float, default=CHAR_THERMAL_DEFAULTS["thermal_hold_s"],
                        help=f"seconds above --thermal-c before abort "
                             f"(default: {CHAR_THERMAL_DEFAULTS['thermal_hold_s']:g})")
    parser.add_argument("--start-max-c", type=float, default=CHAR_THERMAL_DEFAULTS["start_max_c"],
                        help=f"refuse --run if the board is already this hot "
                             f"(default: {CHAR_THERMAL_DEFAULTS['start_max_c']:g})")
    parser.add_argument("--no-abort-on-throttle", action="store_true",
                        help="do not stop when the Pi soft-temp throttle bit is set")
    parser.add_argument("--run", action="store_true",
                        help="actually generate the streams and run the child points (default: plan only)")
    args = parser.parse_args(argv)

    try:
        if args.offers < 1:
            raise UsageError(f"--offers must be at least 1, got {args.offers}")
        if not args.jitter_tolerance_s >= 0 or args.jitter_tolerance_s != args.jitter_tolerance_s:
            raise UsageError(f"--jitter-tolerance-s must be zero or positive, "
                             f"got {args.jitter_tolerance_s!r}")
        if not args.cadence_tolerance_s >= 0 or args.cadence_tolerance_s != args.cadence_tolerance_s:
            raise UsageError(f"--cadence-tolerance-s must be zero or positive, "
                             f"got {args.cadence_tolerance_s!r}")
        config_path = Path(args.config).expanduser()
        if not config_path.exists():
            raise UsageError(f"--config {config_path} does not exist")
        interval_s, config_facts = b0_config_facts(config_path)
        intervals = parse_intervals(args.offer_intervals, interval_s)
        frame = image_info(args.image)
        data_root, frame_path = Path(frame["path"]).parent, Path(frame["path"]).name
        stem = SAFE_NAME.sub("_", Path(frame["path"]).stem)[:40] or "frame"
        default_out = RESULTS / f"charsvc_{stem}_{datetime.datetime.now():%Y%m%d_%H%M%S}"
        out_dir = check_out_dir(args.out_dir or default_out)
        passthrough = [("--platform", args.platform), ("--backend", args.backend),
                       ("--server-bin", args.server_bin), ("--model-dir", args.model_dir),
                       ("--port", args.port),
                       ("--fault-thermal-c", args.thermal_c),
                       ("--fault-thermal-hold-s", args.thermal_hold_s)]
        plan = build_plan(frame, frame_path, data_root, out_dir, intervals, args.offers, config_facts,
                          args.python, passthrough, args.jitter_tolerance_s, args.note,
                          args.cadence_tolerance_s)
        plan["thermal_guard"] = {
            "thermal_c": args.thermal_c, "thermal_hold_s": args.thermal_hold_s,
            "start_max_c": args.start_max_c,
            "abort_on_throttle": not args.no_abort_on_throttle,
        }
    except (UsageError, PipelineUsageError) as exc:
        sys.exit(f"characterize_service_rate: {exc}")

    if not args.run:
        print("PLAN ONLY (nothing written, nothing run). Add --run to execute.\n")
        print(f"frame      {frame['path']} {frame['width']}x{frame['height']} "
              f"sha256 {frame['sha256'][:12]} "
              f"(approved BASE-06 frame: {plan['frame_is_the_approved_base06_frame']})")
        print(f"config     {config_facts['path']} ({config_facts['config_id']}, B0-valid "
              f"{config_facts['b0_valid']}, interval {interval_s:g} s, max_tokens "
              f"{config_facts['max_tokens']})")
        print(f"route      {plan['route']['name']} at {REPLAY_SPEED:g}x; "
              f"{plan['route']['cadence_expectation']}")
        print(f"tolerance  jitter {plan['jitter_tolerance_s']:g} s, cadence "
              f"{plan['cadence_tolerance_s']:g} s (both team-declared reporting choices)")
        print(f"proof      child config SHA {config_facts['sha256'][:12]}, artifacts "
              f"{[s[:12] for s in config_facts['model_artifact_sha256']]}, runtime "
              f"{str(config_facts['runtime_commit'])[:12]} - each asserted per point")
        total = 0.0
        for point in plan["points"]:
            total += point["planned_wall_s"]
            print(f"  {point['point_id']:>14s}  {point['offers']} offer(s) every "
                  f"{point['offer_interval_s']:g} s; planned wall "
                  f"{point['planned_wall_s'] / 60:.1f} min ({point['planned_wall_note']}), "
                  f"wall-limit {point['wall_limit_s']:g} s, bound {point['timeout_s']:g} s")
            print(f"                  declared duration {point['declared_duration_s']:g} s, expected "
                  f"enqueue span {point['expected_enqueue_span_s']:g} s")
        print(f"\nplanned total {total / 60:.1f} min of Pi time (estimate only, at "
              f"{PLANNING_SERVICE_S:g} s per job)")
        print(f"out dir    {out_dir}  [created only with --run]")
        print(f"data root  {plan['points'][0]['env']['EDGELOG_DATA_ROOT']} "
              f"(frame path in each manifest: {frame_path})")
        print("\ncommands, run in this order:")
        for point in plan["points"]:
            print(f"  [{point['point_id']}] " + shlex.join(point["command"]))
        print("\nLimits of this measurement:")
        for claim in plan["limits_and_claims"]:
            print(f"  - {claim}")
        return 0

    cool = preflight_board_cool_enough(args.start_max_c)
    if not cool["ok"]:
        sys.exit(f"characterize_service_rate: thermal preflight blocked --run: {cool['reason']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    (out_dir / "thermal_preflight.json").write_text(json.dumps(cool, indent=2))

    guard = plan["thermal_guard"]

    def guarded_child_runner(command, env, log_path, timeout_s, log=print):
        return child_runner(command, env, log_path, timeout_s, log=log, thermal_guard=guard)

    def checkpoint(points, status, matrix):
        write_outputs(out_dir, plan, points, status, matrix)

    points, status, matrix, parent_error = execute(plan, out_dir, guarded_child_runner, checkpoint)
    if parent_error:
        (out_dir / "parent_error.json").write_text(json.dumps(
            dict(parent_error, when=datetime.datetime.now().astimezone().isoformat(timespec="seconds")),
            indent=2))
    write_outputs(out_dir, plan, points, status, matrix, parent_error)
    print(f"\n{status.upper()} ({TERMINAL_STATUSES.get(status)})")
    print(f"outcome: {matrix['statement']}")
    for point in points:
        verdict = (point.get("assessment") or {}).get("verdict", "not assessed")
        print(f"  {point['point_id']}: run {point['status']}, verdict {verdict}")
    print(f"evidence: {out_dir}/points.csv, jobs.csv, queue_series_*.csv, results.json, report.md")
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
