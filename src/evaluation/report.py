"""Assemble the quality report (IF-05) from loaded inputs, and aggregate reports per stream class.

`score_run()` returns one JSON-serialisable report: policy block, input provenance, targets, recall with
both denominators, footage-hour error rates, entry-to-post distribution with queue delay, attribute
accuracy/hallucination/coverage, output validity and run completeness, plus `quality_summary_fields` for
the additive columns in metrics_summary.csv.

A value of `null` always carries counts and a reason. Zero is only written where zero was measured.
"""
import datetime
import json
from pathlib import Path

from . import policy, scoring
from .inputs import InputError, cross_validate, load_labels, load_run, load_stream

SUMMARY_FIELDS = ("entry_recall", "entry_hits", "entry_targets", "duplicate_records",
                  "duplicate_records_per_hour", "false_records", "false_records_per_hour",
                  "time_to_post_p50_ms", "time_to_post_p95_ms", "attribute_accuracy", "hallucination_rate")


def _ms(seconds):
    return None if seconds is None else round(seconds * 1000, 1)


def score_run(run, stream, labels=None, attribute_scope="single_person_frames"):
    """Score one finalized run against one stream's events and (optionally) its attribute labels.

    The persisted evidence is cross-checked against the scored stream first (policy D23): contradictory
    evidence raises `InputError` here, before any metric exists, so no number is ever derived from a
    frame that cannot come from this stream or from a record that belongs to another run.
    """
    cross = cross_validate(run, stream)
    targets = scoring.build_targets(stream.events)
    classified, record_summary = scoring.classify_records(run, stream, targets)
    jobs_by_id, _ = scoring.job_index(run.jobs)

    eligible = [t for t in targets if t.eligible]
    # Only targets whose *every* piece of evidence is ambiguous leave the definite denominator (D19).
    ambiguous = [t for t in eligible if t.ambiguous_only]
    definite = [t for t in eligible if not t.ambiguous_only]
    # Kept in the denominator although they also have unattributable records: reported, never hidden.
    mixed = [t for t in definite if t.ambiguous_record_ids]
    for target in definite:
        if target.hit_record_id is None:
            target.miss_reason = scoring.miss_reason(target, jobs_by_id, classified, run.pending)
    for target in ambiguous:
        target.miss_reason = "ambiguous_multi_person_frame_only"
    hits = [t for t in definite if t.hit_record_id is not None]
    # Captured by a job that never finished: in the all-targets denominator, but kept out of the sampled
    # one, where a miss would read as a model failure (policy D22).
    pending_only = [t for t in definite if t.pending_job_ids and not t.sampled_job_ids]
    sampled = [t for t in definite if t.sampled_job_ids]
    sampled_hits = [t for t in sampled if t.hit_record_id is not None]
    repeats = [t for t in definite if len(t.events) > 1]
    singles = [t for t in definite if len(t.events) == 1]
    miss_reasons = {}
    for target in definite:
        if target.hit_record_id is None:
            miss_reasons[target.miss_reason] = miss_reasons.get(target.miss_reason, 0) + 1

    counts = record_summary["by_class"]
    footage = scoring.footage_seconds(run, stream)
    hours_exact = footage["seconds"] / 3600.0 if footage["seconds"] else None
    hours = round(hours_exact, 6) if hours_exact else None
    low_duration = bool(footage["seconds"] and footage["seconds"] < policy.LOW_DURATION_FOOTAGE_S)
    undefined_hours = "observed footage duration is unknown: hourly rates are undefined, raw counts stand"
    if not stream.annotation_complete:      # policy D15: no annotation, no false/duplicate accounting
        hours_exact = None
        undefined_hours = (f"stream is not annotated ({stream.annotation_basis}): false and duplicate records "
                           "cannot be distinguished from unannotated people")

    speed = run.replay_speed
    measured, censored = scoring.delay_rows(targets, classified, jobs_by_id, speed)
    entry_to_post = scoring.distribution([m["entry_to_post_s"] for m in measured])
    delay = {
        "entry_to_post": entry_to_post,
        "components": {name: scoring.distribution([m[name] for m in measured]) for name in
                       ("entry_to_capture_s", "capture_to_enqueue_s", "queue_wait_s", "service_s",
                        "post_write_s", "capture_to_post_s")},
        "queue_delay_included": True,
        "clock": "host monotonic seconds; entry time mapped onto the capture clock of the matched job",
        "replay_speed": speed,
        "replay_speed_label": run.manifest.get("replay_speed_label"),
        "reportable_at_1x": speed == 1.0,
        "footage_time_equivalent_note": ("delays are wall-clock at this replay speed; multiply by "
                                         f"{speed:g} for footage-time equivalence" if speed != 1.0 else None),
        "censored": censored,
        "censored_note": "targets with no finalized hit record are listed, never averaged away (policy D12)",
        "measured": measured,
    }

    attributes = scoring.score_attributes(classified, run, targets, labels, scope=attribute_scope)
    outputs = scoring.output_validity(run, stream, targets, classified)
    completeness = scoring.run_completeness(run, classified)
    evidence = scoring.raw_evidence_check(run)
    crowded = scoring.crowded_diagnostic(run, stream, targets,
                                         record_summary["records_per_multi_person_frame"])

    recall_all = policy.ratio(len(hits), len(definite),
                              "no definitely scorable eligible novelty target in this stream: novelty "
                              "recall is undefined (not 0 and not perfect)",
                              {"excluded_ambiguous_targets": len(ambiguous)})
    recall_sampled = policy.ratio(len(sampled_hits), len(sampled),
                                  "no definitely scorable eligible target was captured by a sampled frame")
    # Physical passages: did the system log anything at all while this person was walking through (D18)?
    passages = [e for e in stream.events if e.eligible]
    passage_records = record_summary["passage_records"]
    detected = [e for e in passages if passage_records.get(e.event_id)]
    passage_sampled = [e for e in passages
                       if any(e.visible_at(j.get("source_ts")) for j in run.jobs
                              if isinstance(j.get("source_ts"), (int, float)))]
    passage_sampled_detected = [e for e in passage_sampled if passage_records.get(e.event_id)]
    passage_recall = policy.ratio(
        len(detected), len(passages), "no eligible annotated passage in this stream",
        {"definition": "annotated passages during which at least one record was captured, whatever class "
                       "that record received; a correct A-A gives 2/2 here and 1/1 novelty recall with one "
                       "duplicate (policy D18)"})
    passage_recall_sampled = policy.ratio(
        len(passage_sampled_detected), len(passage_sampled),
        "no eligible annotated passage was captured by a sampled frame")
    report = {
        "report_type": "a2_quality_report",
        "policy": policy.policy_block(),
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "official_status": "unofficial: candidate scoring policy, labels not frozen (Gate B not complete)",
        "inputs": {
            "run": run.provenance, "stream": stream.provenance,
            "attribute_labels": labels.provenance if labels else
            {"labels_path": None, "reason": "no attribute label file supplied: attribute metrics stay absent"},
            "stream_manifest_matches_run": _stream_matches(run, stream),
            "cross_evidence": cross,
            "notes": run.notes + stream.notes + (labels.notes if labels else []),
            "problems": run.problems + stream.problems + (labels.problems if labels else []),
            "problems_note": "non-blocking problems only: a blocking problem produces a blocked report "
                             "with no headline metric (policy D16)",
        },
        "stream_class": {"value": stream.stream_class, "source": stream.stream_class_source,
                         "pooling": "ordinary and crowded stress results are never pooled (policy D13)"},
        "targets": {
            "targets_total": len(targets), "targets_eligible": len(eligible),
            "targets_ineligible": len(targets) - len(eligible),
            "targets_definitely_scorable": len(definite), "targets_ambiguous_excluded": len(ambiguous),
            "consecutive_repeat_targets": len(repeats), "single_event_targets": len(singles),
            "events_in_stream": len(stream.events),
            "eligible_passages": len(passages),
            "definition": "maximal run of consecutive same-subject events; one record expected per target",
            "passage_definition": "one annotated passage = one person walking through once; an A-A target "
                                  "contains two passages (policy D18)",
            "detail": [t.describe() for t in targets],
        },
        "recall": {
            "novelty_target_recall": recall_all,
            "novelty_target_recall_sampled": recall_sampled,
            "passage_entry_recall": passage_recall,
            "passage_entry_recall_sampled": passage_recall_sampled,
            "primary": "novelty_target_recall",
            "primary_note": "the novelty figure fills the entry_recall summary column because the teacher "
                            "requires one record per new person; the passage figure answers 'was anything "
                            "logged while this person walked through' (OPEN-6)",
            "denominator_note": "novelty denominators exclude ambiguous multi-person-only targets (D19); "
                                "the sampled variants separate sampling misses from model misses (OPEN-3)",
            "by_target_kind": {
                "consecutive_repeat": policy.ratio(sum(1 for t in repeats if t.hit_record_id), len(repeats),
                                                   "no consecutive-repeat target in this stream"),
                "single_event": policy.ratio(sum(1 for t in singles if t.hit_record_id), len(singles),
                                             "no single-event target in this stream"),
            },
            "ambiguity": {
                "targets_excluded": len(ambiguous),
                "excluded_target_indices": [t.index for t in ambiguous],
                "ambiguous_records": counts["unscored_ambiguous_multi_person"],
                "targets_with_ambiguous_and_definite_evidence": len(mixed),
                "mixed_evidence_target_indices": [t.index for t in mixed],
                "reason": "records from frames with more than one annotated person cannot be attributed to "
                          "a subject (policy D19); a target is excluded only when *every* piece of "
                          "evidence about it is ambiguous. A target that was also captured alone stays in "
                          "the denominator, because that frame answers 'was this person logged?' without "
                          "an identity, and its ambiguous records stay unscored",
            },
            "overcount_unknown_people_count": {
                "records": counts["unscored_overcount_unknown_people_count"],
                "people_count_exact": stream.people_count_exact,
                "basis": stream.people_count_basis,
                "reason": policy.PEOPLE_COUNT_SEMANTICS,
            },
            "pending_jobs": {
                "targets_captured_only_by_pending_jobs": len(pending_only),
                "target_indices": [t.index for t in pending_only],
                "attribution": completeness["pending_jobs"]["attribution"],
                "reason": completeness["pending_jobs"]["reason"],
                "note": "a target whose only captured frame belongs to a job that never completed is a "
                        "censored miss in the primary recall and is excluded from the sampled denominator, "
                        "so it is never read as a model failure (policy D22)",
            },
            "misses": len(definite) - len(hits), "miss_reasons": miss_reasons,
            "missed_targets": [t.describe() for t in definite if t.hit_record_id is None],
            "undetected_passages": [{"event_id": e.event_id, "subject_id": e.subject_id,
                                     "entry_t": e.entry_t, "exit_t": e.exit_t,
                                     "sampled": e in passage_sampled}
                                    for e in passages if not passage_records.get(e.event_id)],
        },
        "records": {
            "records_total": record_summary["records_total"],
            "hits": counts["hit"], "duplicates": counts["duplicate"], "false_records": counts["false"],
            "unscored_unidentified_person": counts["unscored_unidentified_person"],
            "unscored_ambiguous_multi_person": counts["unscored_ambiguous_multi_person"],
            "unscored_ineligible_target": counts["unscored_ineligible_target"],
            "unscored_unannotated_stream": counts["unscored_unannotated_stream"],
            "unscored_overcount_unknown_people_count": counts["unscored_overcount_unknown_people_count"],
            "orphan": counts["orphan"] + len(record_summary["orphan_records"]),
            "orphan_detail": record_summary["orphan_records"],
            "job_file_problems": record_summary["job_file_problems"],
            "precedence": "false -> duplicate -> hit; each record is counted exactly once (policy D04)",
            "detail": classified,
        },
        "exposure": {
            "source_coverage_seconds": footage["seconds"], "source_coverage_hours": hours,
            "basis": footage["basis"], "partial": footage["partial"], "reason": footage["reason"],
            "bounds": footage["bounds"],
            "low_duration": low_duration,
            "low_duration_note": (f"less than {policy.LOW_DURATION_FOOTAGE_S / 60:g} min of footage: hourly "
                                  "rates are indicative only" if low_duration else None),
            "note": "exposure is observed source footage, not wall-clock or drain time: a long queue drain "
                    "adds no footage (policy D11/D20)",
        },
        "error_rates": {
            "footage_seconds_observed": footage["seconds"], "footage_hours_observed": hours,
            "footage_basis": footage["basis"], "footage_partial": footage["partial"],
            "footage_reason": footage["reason"],
            "duplicate_records": counts["duplicate"], "false_records": counts["false"],
            "false_and_duplicate_scorable": stream.annotation_complete,
            "scoring_basis": stream.annotation_basis,
            "duplicate_records_per_footage_hour": policy.ratio(counts["duplicate"], hours_exact, undefined_hours,
                                                               {"denominator": hours}),
            "false_records_per_footage_hour": policy.ratio(counts["false"], hours_exact, undefined_hours,
                                                           {"denominator": hours}),
            "teacher_max_per_footage_hour": policy.TEACHER_MAX_PER_FOOTAGE_HOUR,
            "low_duration": low_duration,
            "low_duration_note": ("footage shorter than "
                                  f"{policy.LOW_DURATION_FOOTAGE_S / 60:g} min: hourly rates are indicative "
                                  "only and do not establish the specification's hourly target" if low_duration
                                  else None),
        },
        "delay": delay,
        "attributes": attributes,
        "outputs": outputs,
        "crowded_diagnostic": crowded,
        "run_completeness": completeness,
        "raw_evidence": evidence,
    }
    report["thresholds"] = _thresholds(report, hours_exact, stream, completeness)
    report["official_use"] = scoring.official_use(run, stream, labels, completeness, outputs, evidence,
                                                  delay["reportable_at_1x"])
    report["quality_summary_fields"], report["quality_summary_reasons"] = _summary_fields(report)
    report["limitations"] = _limitations(report, labels, stream, speed)
    return report


def _thresholds(report, hours_exact, stream, completeness):
    """Observed rate, exact one-sided 95 % Poisson upper bound and an explicit refusal to certify (D20)."""
    rates = report["error_rates"]
    limit = policy.TEACHER_MAX_PER_FOOTAGE_HOUR
    blocked = []
    if not stream.annotation_complete:
        blocked.append(f"stream is not annotated ({stream.annotation_basis}): errors cannot be counted")
    if not hours_exact:
        blocked.append(rates["false_records_per_footage_hour"]["reason"])
    if rates["footage_partial"]:
        blocked.append("exposure is partial: footage after the last captured frame was never observed")
    if completeness["report_completeness"] != "complete":
        blocked.append("run is incomplete or censored: "
                       + "; ".join(completeness["incompleteness_reasons"]))
    if report["recall"]["ambiguity"]["ambiguous_records"]:
        blocked.append(f"{report['recall']['ambiguity']['ambiguous_records']} record(s) from multi-person "
                       "frames are unscored, so the error counts are a lower bound")
    if report["recall"]["overcount_unknown_people_count"]["records"]:
        blocked.append(f"{report['recall']['overcount_unknown_people_count']['records']} record(s) exceed "
                       "the annotated people of a frame whose count is not declared exact, so the "
                       "false-record count is a lower bound (policy D24)")
    out = {"teacher_max_per_footage_hour": limit, "confidence": policy.RATE_CONFIDENCE,
           "assumptions": policy.RATE_BOUND_ASSUMPTIONS,
           "exposure_hours": report["exposure"]["source_coverage_hours"],
           "acceptance": {"certified": False,
                          "reasons": [f"scoring policy {policy.POLICY_VERSION} is {policy.POLICY_STATUS}"]
                          + blocked,
                          "note": "the evaluator never certifies the hourly limits; it reports exposure, "
                                  "counts and a bound (policy D20)"}}
    for name, count in (("duplicate_records", rates["duplicate_records"]),
                        ("false_records", rates["false_records"])):
        scorable = rates["false_and_duplicate_scorable"] and hours_exact
        upper = scoring.poisson_upper_rate(count, hours_exact) if scorable else None
        out[name] = {
            "observed_count": count if rates["false_and_duplicate_scorable"] else None,
            "observed_rate_per_hour": rates[f"{name.split('_')[0]}_records_per_footage_hour"]["value"],
            "poisson95_upper_per_hour": upper,
            "observed_rate_below_threshold": (None if not scorable else
                                              rates[f"{name.split('_')[0]}_records_per_footage_hour"]["value"]
                                              <= limit),
            "upper_bound_below_threshold": None if upper is None else upper <= limit,
            "uncertainty": None if upper is not None else
            "not estimated: no scorable error count over a known exposure",
        }
    return out


def _stream_matches(run, stream):
    """Does the scored stream match the one the run declares? Mismatch is reported, never ignored."""
    declared_id = run.manifest.get("stream_id")
    declared_hash = run.manifest.get("stream_manifest_sha256")
    actual_hash = stream.provenance.get("stream_sha256")
    checks = {"stream_id_matches": None, "stream_sha256_matches": None, "problems": []}
    if declared_id is None:
        checks["problems"].append("the run declares no stream_id, so the scored stream cannot be confirmed "
                                  "from the run's own evidence")
    if declared_id is not None:
        checks["stream_id_matches"] = declared_id == stream.stream_id
        if not checks["stream_id_matches"]:
            checks["problems"].append(f"run declares stream_id {declared_id!r}, scored {stream.stream_id!r}")
    if declared_hash and actual_hash:
        checks["stream_sha256_matches"] = declared_hash == actual_hash
        if not checks["stream_sha256_matches"]:
            checks["problems"].append("run was executed against a different stream manifest revision "
                                      f"(run {declared_hash[:12]}, scored {actual_hash[:12]})")
    elif declared_hash and not actual_hash:
        checks["problems"].append("scored stream manifest could not be hashed")
    return checks


def _summary_fields(report):
    """The additive quality columns of templates/metrics_summary.header.csv, with reasons for nulls."""
    recall = report["recall"]["novelty_target_recall"]
    rates = report["error_rates"]
    delay = report["delay"]
    aggregate = report["attributes"]["aggregate"]
    hallucination = report["attributes"]["hallucination_over_absent_annotations"]
    reportable = delay["reportable_at_1x"]
    scorable = rates["false_and_duplicate_scorable"]
    fields = {
        "entry_recall": recall["value"], "entry_hits": recall["numerator"],
        "entry_targets": recall["denominator"],
        "duplicate_records": rates["duplicate_records"] if scorable else None,
        "duplicate_records_per_hour": rates["duplicate_records_per_footage_hour"]["value"],
        "false_records": rates["false_records"] if scorable else None,
        "false_records_per_hour": rates["false_records_per_footage_hour"]["value"],
        "time_to_post_p50_ms": _ms(delay["entry_to_post"]["p50"]) if reportable else None,
        "time_to_post_p95_ms": _ms(delay["entry_to_post"]["p95"]) if reportable else None,
        "attribute_accuracy": aggregate["accuracy_strict"]["value"],
        "hallucination_rate": hallucination["value"],
    }
    reasons = {}
    if recall["value"] is None:
        reasons["entry_recall"] = recall["reason"]
    if not scorable:
        reasons["duplicate_records"] = reasons["false_records"] = rates[
            "false_records_per_footage_hour"]["reason"]
    for column, block in (("duplicate_records_per_hour", rates["duplicate_records_per_footage_hour"]),
                          ("false_records_per_hour", rates["false_records_per_footage_hour"])):
        if block["value"] is None:
            reasons[column] = block["reason"]
    if not reportable:
        reasons["time_to_post_p50_ms"] = reasons["time_to_post_p95_ms"] = (
            f"replay speed {delay['replay_speed']:g}x: entry-to-post is not reportable at 1x "
            "(measured distribution is in the quality report)")
    elif delay["entry_to_post"]["n"] == 0:
        reasons["time_to_post_p50_ms"] = reasons["time_to_post_p95_ms"] = (
            "no target produced a finalized hit record: every entry is censored, see delay.censored")
    if fields["attribute_accuracy"] is None:
        reasons["attribute_accuracy"] = aggregate["accuracy_strict"]["reason"]
    if fields["hallucination_rate"] is None:
        reasons["hallucination_rate"] = hallucination["reason"]
    return fields, reasons


def _limitations(report, labels, stream, speed):
    out = [f"scoring policy {policy.POLICY_VERSION} is {policy.POLICY_STATUS}; counts can change if the team "
           f"settles the open questions differently ({policy.POLICY_DOC})"]
    ambiguity = report["recall"]["ambiguity"]
    if ambiguity["ambiguous_records"] or ambiguity["targets_excluded"]:
        out.append(f"{ambiguity['ambiguous_records']} record(s) and {ambiguity['targets_excluded']} target(s) "
                   "come from frames with several annotated people: records carry no identity, so they are "
                   "unscored and the error counts are a lower bound (policy D19)")
    if ambiguity["targets_with_ambiguous_and_definite_evidence"]:
        out.append(f"{ambiguity['targets_with_ambiguous_and_definite_evidence']} target(s) have both "
                   "unattributable records and a frame that captured them alone: they stay in the recall "
                   "denominator and are judged on the single-person frame only (policy D19)")
    overcount = report["recall"]["overcount_unknown_people_count"]
    if overcount["records"]:
        out.append(f"{overcount['records']} record(s) exceed the people annotated in their captured frame, "
                   f"but are not counted as false records: {overcount['basis']}")
    # Cross-evidence problems are already in inputs.problems below; only the checks that could not run
    # need saying, because a skipped check is weaker evidence, not a clean result.
    for skipped in report["inputs"]["cross_evidence"].get("skipped") or []:
        out.append(f"cross-evidence check skipped: {skipped}")
    if report["thresholds"]["acceptance"]["reasons"][1:]:
        out.append("the specification's hourly limits are not certified by this run: "
                   + "; ".join(report["thresholds"]["acceptance"]["reasons"][1:]))
    if report["official_use"]["blocked"]:
        out.append("official use is blocked by: "
                   + ", ".join(b["code"] for b in report["official_use"]["blockers"]))
    for problem in report["inputs"]["problems"]:
        out.append(f"input problem [{problem['code']}] {problem['where']}: {problem['message']}")
    if labels is None:
        out.append("no attribute label file supplied: attribute accuracy, hallucination and coverage are "
                   "absent, not zero")
    elif labels.provenance.get("status") and "official" not in str(labels.provenance["status"]):
        out.append(f"attribute labels are declared {labels.provenance['status']!r}: not an official score")
    if not stream.annotation_complete:
        out.append(f"stream is not annotated ({stream.annotation_basis}): entry recall, duplicate and false "
                   "records cannot be scored from it; the posted records are reported as unscored evidence")
    if stream.stream_class in ("unclassified", "diagnostic"):
        out.append(f"stream class {stream.stream_class!r}: ordinary/crowded-stress reporting needs a declared "
                   "class before results are compared")
    if report["run_completeness"]["report_completeness"] != "complete":
        out.append("run is incomplete/censored: " + "; ".join(report["run_completeness"]["incompleteness_reasons"]))
    if report["error_rates"]["low_duration"]:
        out.append(report["error_rates"]["low_duration_note"])
    if speed != 1.0:
        out.append(f"replay speed {speed:g}x: time-to-post and drop counts are not 1x figures")
    if report["inputs"]["stream_manifest_matches_run"]["problems"]:
        out += report["inputs"]["stream_manifest_matches_run"]["problems"]
    scope = report["inputs"]["run"].get("evidence_scope")
    if scope and scope != "pi_device_evidence":
        out.append(f"run evidence scope is {scope!r}: not official Pi baseline evidence")
    return out


def blocked_report(error, inputs_given):
    """A report for evidence that cannot be scored: problems and no headline metric (policy D16/D17).

    This keeps the diagnostic visible without ever presenting a recall or an hourly rate derived from
    corrupted or missing evidence.
    """
    reason = str(error)
    return {
        "report_type": "a2_quality_report",
        "report_status": "blocked",
        "policy": policy.policy_block(),
        "generated_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "official_status": "unofficial and unscored: the supplied evidence did not pass input validation",
        "blocked": {"what": error.what if isinstance(error, InputError) else None, "message": reason,
                    "problems": error.problems if isinstance(error, InputError) else [],
                    "blocking_codes": sorted({p["code"] for p in getattr(error, "problems", [])
                                              if p.get("severity") == "blocking"})},
        "inputs": {"given": {k: (str(v) if v is not None else None) for k, v in inputs_given.items()}},
        "quality_summary_fields": {name: None for name in SUMMARY_FIELDS},
        "quality_summary_reasons": {name: "input validation blocked scoring: see blocked.problems"
                                    for name in SUMMARY_FIELDS},
        "official_use": {"blocked": True,
                         "blockers": [{"code": "input_validation_failed", "detail": reason}],
                         "note": "corrupted or missing evidence cannot support any claim (policy D16)"},
        "limitations": ["no metric was computed: the inputs failed validation",
                        "a missing jobs/records file is not a zero-output run; an empty but present file is"],
    }


def evaluate(run_dir=None, stream=None, labels=None, manifest_path=None, jobs_path=None, records_path=None,
             stream_class=None, attribute_scope="single_person_frames"):
    """Load explicit inputs and score them (the function the CLI and src/evaluator.py call)."""
    run_bundle = load_run(run_dir=run_dir, manifest_path=manifest_path, jobs_path=jobs_path,
                          records_path=records_path)
    stream_labels = load_stream(stream, stream_class=stream_class)
    attribute_labels = load_labels(labels)
    return score_run(run_bundle, stream_labels, attribute_labels, attribute_scope=attribute_scope)


def write_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2))
    return path


def aggregate_reports(reports):
    """Group per-run reports by stream class and recompute rates inside each class only (policy D13)."""
    groups = {}
    blocked = [r for r in reports if r.get("report_status") == "blocked"]
    seen_runs, duplicates = {}, []
    for report in reports:
        if report.get("report_status") == "blocked":
            continue        # unscored evidence contributes no counts to any class
        cls = report["stream_class"]["value"]
        # The same run supplied twice (a copied report, a shell glob) would double its counts and its
        # exposure: it is counted once and the repetition is reported.
        this_run = report["inputs"]["run"].get("run_id")
        if this_run is not None and this_run in seen_runs:
            duplicates.append({"run_id": this_run, "report_path": report.get("report_path"),
                               "first_report_path": seen_runs[this_run],
                               "reason": "a run_id may appear once in an aggregate: counts and exposure "
                                         "would otherwise be doubled"})
            continue
        if this_run is not None:
            seen_runs[this_run] = report.get("report_path")
        group = groups.setdefault(cls, {"runs": [], "targets_definite": 0, "targets_ambiguous": 0,
                                        "ambiguous_records": 0, "passages": 0, "passages_detected": 0,
                                        "hits": 0, "duplicates": 0,
                                        "false_records": 0, "footage_seconds": 0.0,
                                        "footage_unknown_runs": [], "delays_s": [], "censored_entries": 0,
                                        "policy_versions": set(), "unscorable_runs": [],
                                        "official_use_blocked_runs": []})
        run_id = report["inputs"]["run"].get("run_id")
        group["runs"].append(run_id)
        group["targets_definite"] += report["targets"]["targets_definitely_scorable"]
        group["targets_ambiguous"] += report["targets"]["targets_ambiguous_excluded"]
        group["ambiguous_records"] += report["records"]["unscored_ambiguous_multi_person"]
        group["passages"] += report["targets"]["eligible_passages"]
        group["passages_detected"] += report["recall"]["passage_entry_recall"]["numerator"] or 0
        group["hits"] += report["records"]["hits"]
        if report["official_use"]["blocked"]:
            group["official_use_blocked_runs"].append(run_id)
        seconds = report["error_rates"]["footage_seconds_observed"]
        if not report["error_rates"].get("false_and_duplicate_scorable", True):
            # an unannotated run contributes no error counts and no footage denominator (policy D15)
            group["unscorable_runs"].append(run_id)
        elif seconds:
            group["duplicates"] += report["records"]["duplicates"]
            group["false_records"] += report["records"]["false_records"]
            group["footage_seconds"] += seconds
        else:
            group["duplicates"] += report["records"]["duplicates"]
            group["false_records"] += report["records"]["false_records"]
            group["footage_unknown_runs"].append(run_id)
        if report["delay"]["reportable_at_1x"]:
            group["delays_s"] += [m["entry_to_post_s"] for m in report["delay"]["measured"]]
        group["censored_entries"] += len(report["delay"]["censored"])
        group["policy_versions"].add(report["policy"]["policy_version"])

    out = {"by_stream_class": {}, "pooled": None,
           "pooled_reason": "ordinary and crowded stress results are reported separately (policy D13)",
           "policy_version": policy.POLICY_VERSION,
           "blocked_reports": [(r.get("blocked") or {}).get("message") for r in blocked],
           "blocked_reports_note": "reports blocked by input validation contribute no counts (policy D16)",
           "duplicate_reports_ignored": duplicates, "reports_given": len(reports),
           "reports_aggregated": sum(len(g["runs"]) for g in groups.values())}
    for cls, group in groups.items():
        hours_exact = group["footage_seconds"] / 3600.0 if group["footage_seconds"] else None
        hours = round(hours_exact, 6) if hours_exact else None
        undefined = "footage duration unknown for at least one run in this class"
        out["by_stream_class"][cls] = {
            "runs": group["runs"], "n_runs": len(group["runs"]),
            "entry_recall": policy.ratio(group["hits"], group["targets_definite"],
                                         "no definitely scorable target in this class"),
            "novelty_target_recall": policy.ratio(group["hits"], group["targets_definite"],
                                                  "no definitely scorable target in this class"),
            "passage_entry_recall": policy.ratio(group["passages_detected"], group["passages"],
                                                 "no eligible passage in this class"),
            "targets_ambiguous_excluded": group["targets_ambiguous"],
            "ambiguous_records": group["ambiguous_records"],
            "official_use_blocked_runs": group["official_use_blocked_runs"],
            "duplicate_records": group["duplicates"], "false_records": group["false_records"],
            "footage_seconds_observed": round(group["footage_seconds"], 3) or None,
            "footage_hours_observed": hours,
            "footage_unknown_runs": group["footage_unknown_runs"],
            "runs_without_false_duplicate_scoring": group["unscorable_runs"],
            "duplicate_records_per_footage_hour": policy.ratio(group["duplicates"], hours_exact, undefined,
                                                               {"denominator": hours}),
            "false_records_per_footage_hour": policy.ratio(group["false_records"], hours_exact, undefined,
                                                           {"denominator": hours}),
            "entry_to_post_1x": scoring.distribution(group["delays_s"]),
            "censored_entries": group["censored_entries"],
            "low_duration": bool(group["footage_seconds"] < policy.LOW_DURATION_FOOTAGE_S),
            "policy_versions": sorted(group["policy_versions"]),
        }
    return out
