"""Strict validation of the scorer's explicit evidence (review finding 1 and 2).

Corrupted or missing evidence must stop scoring, never be repaired, dropped or reinterpreted. In
particular a missing `jobs.jsonl`/`records.jsonl` is not a valid zero-output run, a malformed timestamp is
not a zero, and an invalid label row is not an excuse to guess a nearby key.

Each check appends a problem dict with a stable code:

    {"code": "field_not_finite_number", "severity": "blocking"|"note", "where": "jobs.jsonl:3.source_ts",
     "message": "..."}

`blocking` problems make the loader raise `InputError`; the CLI then writes a *blocked* report that carries
the problems and no headline metric. `note` problems are carried into the report so the reader sees them.
"""
import math

from . import policy

BLOCKING = "blocking"
NOTE = "note"

SUPPORTED_KEY_FIELDS = ("subject_id", "view", "recording_day")
REQUIRED_KEY_FIELD = "subject_id"


def problem(code, where, message, severity=BLOCKING):
    return {"code": code, "severity": severity, "where": where, "message": message}


def blocking(problems):
    return [p for p in problems if p["severity"] == BLOCKING]


def finite_number(value):
    """A real measurement: int/float, not bool, not NaN/Inf."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(problems, value, where, what, allow_zero=True, required=True, code_prefix=""):
    """Validate one numeric field; returns the value or None (and records why it is unusable)."""
    if value is None:
        if required:
            problems.append(problem(f"{code_prefix}field_missing", where, f"{what} is missing"))
        return None
    if isinstance(value, bool):
        problems.append(problem(f"{code_prefix}field_bool", where, f"{what} is a boolean, not a number"))
        return None
    if not finite_number(value):
        problems.append(problem(f"{code_prefix}field_not_finite_number", where,
                                f"{what} is not a finite number: {value!r}"))
        return None
    if value < 0 or (value == 0 and not allow_zero):
        problems.append(problem(f"{code_prefix}field_out_of_range", where,
                                f"{what} must be {'>= 0' if allow_zero else '> 0'}, got {value!r}"))
        return None
    return float(value)


def _text(problems, value, where, what, severity=BLOCKING):
    if not isinstance(value, str) or not value.strip():
        problems.append(problem("field_not_string", where, f"{what} must be a non-empty string, got {value!r}",
                                severity))
        return None
    return value


def require_object(problems, value, where, what):
    if not isinstance(value, dict):
        problems.append(problem("json_not_object", where, f"{what} must be a JSON object, got "
                                                          f"{type(value).__name__}"))
        return False
    return True


# ---- run bundle -----------------------------------------------------------------------------------
MONO_FIELDS = ("capture_mono", "enqueue_mono", "start_mono", "end_mono", "post_mono")


def validate_run(manifest, jobs, records, files):
    """Problems in one run bundle. `files` maps logical name -> {"path", "exists", "lines"}."""
    problems = []
    for name in ("jobs", "records"):
        info = files.get(name) or {}
        if not info.get("exists"):
            problems.append(problem("evidence_file_missing", info.get("path") or name,
                                    f"{name}.jsonl is missing: a missing evidence file is not an empty "
                                    "result and cannot be scored as a zero-output run"))
    if not require_object(problems, manifest, files.get("manifest", {}).get("path", "run_manifest.json"),
                          "run manifest"):
        return problems
    _text(problems, manifest.get("run_id"), "run_manifest.json.run_id", "run_id")
    # Required identity and clock: never defaulted. A missing replay_speed would publish a non-1x latency
    # as a 1x figure (D12), and a missing stream_id leaves the scored stream unverifiable (D23).
    if manifest.get("replay_speed") is None:
        problems.append(problem("replay_speed_undeclared", "run_manifest.json.replay_speed",
                                "replay_speed is not declared: the evaluator will not assume 1x, because "
                                "entry-to-post from a sped-up replay is not a 1x figure (policy D12/D23)"))
    else:
        _number(problems, manifest.get("replay_speed"), "run_manifest.json.replay_speed", "replay_speed",
                allow_zero=False)
    if manifest.get("stream_id") is None:
        problems.append(problem("stream_identity_undeclared", "run_manifest.json.stream_id",
                                "the run does not declare which stream it replayed: the scored stream "
                                "cannot be confirmed and is never assumed (policy D23)"))
    if manifest.get("observation_window_seconds") is not None:
        _number(problems, manifest.get("observation_window_seconds"),
                "run_manifest.json.observation_window_seconds", "observation_window_seconds")

    seen_jobs = set()
    for i, job in enumerate(jobs, start=1):
        where = f"jobs.jsonl:{i}"
        if not require_object(problems, job, where, "job line"):
            continue
        job_id = _text(problems, job.get("job_id"), f"{where}.job_id", "job_id")
        if job_id:
            if job_id in seen_jobs:
                problems.append(problem("duplicate_id", f"{where}.job_id",
                                        f"job_id {job_id!r} appears more than once"))
            seen_jobs.add(job_id)
        _number(problems, job.get("source_ts"), f"{where}.source_ts", "source_ts")
        present = {}
        for name in MONO_FIELDS:
            if name in job and job.get(name) is not None:
                value = _number(problems, job.get(name), f"{where}.{name}", name)
                if value is not None:
                    present[name] = value
        ordered = [(n, present[n]) for n in MONO_FIELDS if n in present]
        for (prev_name, prev), (name, value) in zip(ordered, ordered[1:]):
            if value + 1e-6 < prev:
                problems.append(problem("timestamps_inconsistent", f"{where}.{name}",
                                        f"{name} {value} is before {prev_name} {prev}"))
        if job.get("queue_wait_s") is not None:
            _number(problems, job.get("queue_wait_s"), f"{where}.queue_wait_s", "queue_wait_s")
        status = job.get("parse_status")
        if status is not None and status not in policy.KNOWN_PARSE_STATUSES:
            problems.append(problem("unrecognised_parse_status", f"{where}.parse_status",
                                    f"parse_status {status!r} is not in the agreed job status set; the "
                                    "integration owner must map it before official use", NOTE))

    seen_records = set()
    for i, record in enumerate(records, start=1):
        where = f"records.jsonl:{i}"
        if not require_object(problems, record, where, "record line"):
            continue
        record_id = _text(problems, record.get("record_id"), f"{where}.record_id", "record_id")
        if record_id:
            if record_id in seen_records:
                problems.append(problem("duplicate_id", f"{where}.record_id",
                                        f"record_id {record_id!r} appears more than once"))
            seen_records.add(record_id)
        job_id = _text(problems, record.get("job_id"), f"{where}.job_id", "job_id")
        index = record.get("person_index")
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            problems.append(problem("person_index_invalid", f"{where}.person_index",
                                    f"person_index must be a non-negative integer, got {index!r}"))
        if "attributes" in record and not isinstance(record.get("attributes"), dict):
            problems.append(problem("attributes_not_object", f"{where}.attributes",
                                    "attributes is not an object: kept as model evidence, scored as a "
                                    "record without usable attribute values", NOTE))
        if job_id and seen_jobs and job_id not in seen_jobs:
            problems.append(problem("record_without_job", f"{where}.job_id",
                                    f"record refers to job {job_id!r}, which has no line in jobs.jsonl: "
                                    "its post time is unknown", NOTE))
    problems += validate_pending_jobs(manifest, jobs, records)
    return problems


# ---- pending description jobs (IF-04.pending_jobs) -------------------------------------------------
PENDING_TIME_FIELDS = ("source_ts", "capture_mono", "enqueue_mono", "start_mono")


def validate_pending_jobs(manifest, jobs, records):
    """Problems in the run manifest's frame-level pending-job references (policy D22).

    The references decide whether an uncredited passage was captured or never sampled, so a contradictory
    one must block scoring rather than move a miss into the wrong column: unsupported version, duplicate
    ids, non-finite timestamps, unknown states, and a reference for a job that already posted a record.
    An absent block is not a problem - it means an older run, reported as attribution unknown.
    """
    problems = []
    block = manifest.get("pending_jobs")
    if block is None or block == "not_reported_by_this_scheduler_version":
        return problems
    where0 = "run_manifest.json.pending_jobs"
    if not require_object(problems, block, where0, "pending_jobs"):
        return problems
    version = block.get("version")
    if version not in policy.SUPPORTED_PENDING_JOBS_VERSIONS:
        problems.append(problem("pending_jobs_version_unsupported", f"{where0}.version",
                                f"pending-job reference version {version!r} is not one of "
                                f"{list(policy.SUPPORTED_PENDING_JOBS_VERSIONS)}: this evaluator cannot "
                                "read it, and guessing its meaning would change miss attribution"))
        return problems
    entries = block.get("jobs")
    if not isinstance(entries, list):
        problems.append(problem("field_not_list", f"{where0}.jobs", "pending_jobs.jobs must be a list"))
        return problems
    posted_jobs = {r.get("job_id") for r in records if isinstance(r, dict)}
    seen = set()
    for i, entry in enumerate(entries):
        where = f"{where0}.jobs[{i}]"
        if not require_object(problems, entry, where, "pending job reference"):
            continue
        job_id = _text(problems, entry.get("job_id"), f"{where}.job_id", "job_id")
        if job_id:
            if job_id in seen:
                problems.append(problem("duplicate_id", f"{where}.job_id",
                                        f"pending job_id {job_id!r} is referenced more than once"))
            seen.add(job_id)
            if job_id in posted_jobs:
                problems.append(problem("pending_job_contradicts_record", f"{where}.job_id",
                                        f"job {job_id!r} is declared pending but already posted a record: "
                                        "a job cannot be both pending and a posted output"))
        _text(problems, entry.get("frame_id"), f"{where}.frame_id", "frame_id")
        _text(problems, entry.get("source_id"), f"{where}.source_id", "source_id")
        for name in PENDING_TIME_FIELDS:
            value = entry.get(name)
            if value is None and name == "start_mono":
                continue            # only known once the worker picked the job up
            _number(problems, value, f"{where}.{name}", name)
        state = entry.get("state")
        if state not in policy.PENDING_JOB_STATES:
            problems.append(problem("pending_job_state_unknown", f"{where}.state",
                                    f"pending job state {state!r} is not one of "
                                    f"{list(policy.PENDING_JOB_STATES)}"))
    declared = block.get("pending_declared")
    if declared is not None and not isinstance(declared, bool) and isinstance(declared, int) \
            and declared != len(entries):
        problems.append(problem("pending_jobs_count_mismatch", f"{where0}.pending_declared",
                                f"{len(entries)} pending reference(s) for {declared} declared pending "
                                "job(s): the run's own references and counters disagree", NOTE))
    if block.get("reconciles_with_accounting") is False:
        problems.append(problem("pending_jobs_unreconciled", where0,
                                "the run reports that its pending references do not reconcile with its job "
                                f"accounting: {block.get('problems')}", NOTE))
    return problems


# ---- cross-evidence: the persisted run against the stream it is scored against (D23) --------------
TIME_TOLERANCE_S = 1e-3      # composed manifests round source timestamps to 3-4 decimals


def frame_reference(frame_id):
    """(source prefix, frame index) of a `<source_id>:<index>` frame reference, or (None, None)."""
    if not isinstance(frame_id, str) or ":" not in frame_id:
        return None, None
    prefix, _, tail = frame_id.rpartition(":")
    if not tail.isdigit():
        return prefix or None, None
    return prefix or None, int(tail)


def validate_cross(manifest, jobs, records, stream):
    """Problems found by comparing one run's own evidence with the stream it is scored against.

    The producer writes every field compared here (`src/record_sink.py`, `src/baseline_scheduler.py`), so
    a disagreement means the evidence is not what it claims to be - a frame that cannot exist in this
    stream, a record from another run, a lost record line - and it must stop scoring instead of becoming
    a false record, a missing duplicate or extra exposure. Returns (problems, what was compared).
    """
    problems = []
    stream_id = stream.stream_id
    duration = stream.duration_s if finite_number(stream.duration_s) else None
    fps = stream.fps if finite_number(stream.fps) and stream.fps else None
    upper = (duration + 1.0 / fps) if (duration is not None and fps) else duration
    frames = stream.frames or []
    summary = {"stream_id": stream_id, "stream_duration_s": duration, "stream_frames_declared": len(frames),
               "jobs_checked": 0, "records_checked": 0, "frame_references_checked": 0,
               "frame_references_unparsed": 0, "model_input_hash_compared": 0,
               "skipped": [], "semantics": "the model-input hash equals the source frame hash for the B0 "
                                           "full-frame baseline; a future cropped input legitimately "
                                           "differs, so that comparison is a note, never a block"}
    if stream_id is None:
        summary["skipped"].append("stream manifest declares no stream_id: identity not compared")
    if upper is None:
        summary["skipped"].append("stream declares no usable duration: captured frame times not bounded")
    if not frames:
        summary["skipped"].append("stream manifest lists no frames: frame-level references not compared")

    jobs_by_id, record_counts = {}, {}
    for i, job in enumerate(jobs, start=1):
        if not isinstance(job, dict):
            continue
        where = f"jobs.jsonl:{i}"
        summary["jobs_checked"] += 1
        job_id = job.get("job_id")
        if isinstance(job_id, str):
            jobs_by_id.setdefault(job_id, job)
        ts = job.get("source_ts")
        if finite_number(ts) and upper is not None and (ts < -TIME_TOLERANCE_S or ts > upper + TIME_TOLERANCE_S):
            problems.append(problem("job_source_ts_outside_stream", f"{where}.source_ts",
                                    f"job {job_id!r} was captured at source_ts {ts}, which is outside the "
                                    f"scored stream 0..{round(upper, 3)} s: that frame cannot come from "
                                    "this stream, so it may neither be scored nor counted as observed "
                                    "footage (policy D23)"))
        source_id = job.get("source_id")
        if source_id is not None and stream_id is not None and str(source_id) != str(stream_id):
            problems.append(problem("source_identity_mismatch", f"{where}.source_id",
                                    f"job {job_id!r} declares source_id {source_id!r} but is scored "
                                    f"against stream {stream_id!r}"))
        prefix, index = frame_reference(job.get("frame_id"))
        if job.get("frame_id") is None:
            continue
        if prefix is not None and stream_id is not None and prefix != str(stream_id):
            problems.append(problem("source_identity_mismatch", f"{where}.frame_id",
                                    f"job {job_id!r} names frame {job['frame_id']!r}, which belongs to "
                                    f"source {prefix!r}, not to the scored stream {stream_id!r}"))
            continue
        if index is None:
            summary["frame_references_unparsed"] += 1
            continue
        if not frames:
            continue
        summary["frame_references_checked"] += 1
        if index >= len(frames):
            problems.append(problem("frame_reference_outside_stream", f"{where}.frame_id",
                                    f"job {job_id!r} names frame index {index}, but the stream declares "
                                    f"{len(frames)} frames"))
            continue
        frame = frames[index] if isinstance(frames[index], dict) else {}
        declared_t = frame.get("t")
        if finite_number(ts) and finite_number(declared_t) and abs(ts - declared_t) > TIME_TOLERANCE_S:
            problems.append(problem("frame_reference_time_mismatch", f"{where}.frame_id",
                                    f"job {job_id!r} names frame {index}, which the stream places at "
                                    f"{declared_t} s, but the job records source_ts {ts}"))
        digest, declared_sha = job.get("image_sha256"), frame.get("sha256")
        if isinstance(digest, str) and isinstance(declared_sha, str):
            summary["model_input_hash_compared"] += 1
            if digest != declared_sha:
                problems.append(problem("model_input_differs_from_source_frame", f"{where}.image_sha256",
                                        f"the bytes job {job_id!r} sent to the model hash to "
                                        f"{digest[:12]}, while the stream declares {declared_sha[:12]} for "
                                        f"frame {index}. For the B0 full-frame baseline these are the same "
                                        "image; a cropped or resized model input legitimately differs, so "
                                        "this is reported, not blocked", NOTE))

    for i, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            continue
        where = f"records.jsonl:{i}"
        summary["records_checked"] += 1
        job_id = record.get("job_id")
        record_counts[job_id] = record_counts.get(job_id, 0) + 1
        run_id = record.get("run_id")
        if run_id is not None and manifest.get("run_id") is not None and run_id != manifest["run_id"]:
            problems.append(problem("record_run_id_mismatch", f"{where}.run_id",
                                    f"record {record.get('record_id')!r} belongs to run {run_id!r}, not to "
                                    f"the run being scored ({manifest['run_id']!r})"))
        job = jobs_by_id.get(job_id)
        if job is None:
            continue
        rec_ts, job_ts = record.get("source_ts"), job.get("source_ts")
        if finite_number(rec_ts) and finite_number(job_ts) and abs(rec_ts - job_ts) > TIME_TOLERANCE_S:
            problems.append(problem("record_job_field_mismatch", f"{where}.source_ts",
                                    f"record {record.get('record_id')!r} records source_ts {rec_ts} while "
                                    f"its job {job_id!r} was captured at {job_ts}: the record is scored "
                                    "against the frame its job captured (policy D02)"))
        for field in ("source_id", "frame_id"):
            mine, theirs = record.get(field), job.get(field)
            if mine is not None and theirs is not None and str(mine) != str(theirs):
                problems.append(problem("record_job_field_mismatch", f"{where}.{field}",
                                        f"record {record.get('record_id')!r} declares {field} {mine!r}, "
                                        f"its job {job_id!r} declares {theirs!r}"))

    for job_id, job in jobs_by_id.items():
        declared = job.get("n_records_posted")
        if declared is None or isinstance(declared, bool) or not isinstance(declared, int):
            continue
        actual = record_counts.get(job_id, 0)
        if actual != declared:
            problems.append(problem("record_count_mismatch", f"jobs.jsonl.{job_id}.n_records_posted",
                                    f"job {job_id!r} reports {declared} posted record(s) but "
                                    f"records.jsonl holds {actual} line(s) for it. The producer syncs the "
                                    "records line before the job line, so this evidence is incomplete and "
                                    "a missing duplicate or hit cannot be ruled out (policy D23)"))
    return problems, summary


# ---- stream labels --------------------------------------------------------------------------------
def _interval(problems, raw, where, what, lo, hi):
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        problems.append(problem("interval_malformed", where, f"{what} must be a [start, end] pair, got {raw!r}"))
        return None
    start = _number(problems, raw[0], f"{where}[0]", f"{what} start")
    end = _number(problems, raw[1], f"{where}[1]", f"{what} end")
    if start is None or end is None:
        return None
    if end <= start:
        # Intervals are half-open [start, end) (inputs.in_interval), so start == end would cover nothing.
        problems.append(problem("interval_reversed", where,
                                f"{what} {start}..{end} is reversed or empty (intervals are [start, end))"))
        return None
    if (lo is not None and start + 1e-6 < lo) or (hi is not None and end > hi + 1e-6):
        problems.append(problem("interval_outside_bounds", where,
                                f"{what} {start}..{end} is outside the allowed range "
                                f"{lo}..{hi}"))
        return None
    return (start, end)


def validate_stream(manifest, path):
    """Problems in one stream manifest; also returns the validated duration (None when undefined)."""
    problems = []
    if not require_object(problems, manifest, str(path), "stream manifest"):
        return problems, None
    _text(problems, manifest.get("stream_id"), f"{path}.stream_id", "stream_id")
    fps = _number(problems, manifest.get("fps"), f"{path}.fps", "fps", allow_zero=False)
    duration = None
    if manifest.get("duration_s") is not None:
        duration = _number(problems, manifest.get("duration_s"), f"{path}.duration_s", "duration_s",
                           allow_zero=False)
    elif manifest.get("frames"):
        last = manifest["frames"][-1]
        last_t = last.get("t") if isinstance(last, dict) else None
        if finite_number(last_t) and fps:
            duration = last_t + 1.0 / fps
        else:
            problems.append(problem("duration_unknown", f"{path}.duration_s",
                                    "duration_s is missing and cannot be derived from the frame list", NOTE))
    else:
        problems.append(problem("duration_unknown", f"{path}.duration_s",
                                "duration_s is missing: footage-hour denominators are undefined", NOTE))
    if manifest.get("stream_class") is not None and manifest["stream_class"] not in policy.STREAM_CLASSES:
        problems.append(problem("stream_class_unknown", f"{path}.stream_class",
                                f"stream_class {manifest['stream_class']!r} is not one of "
                                f"{list(policy.STREAM_CLASSES)}"))
    if manifest.get("annotation_complete") is not None and not isinstance(manifest["annotation_complete"], bool):
        problems.append(problem("field_not_bool", f"{path}.annotation_complete",
                                "annotation_complete must be true or false"))
    exact = manifest.get(policy.PEOPLE_COUNT_EXACT_FIELD)
    if exact is not None and not isinstance(exact, bool):
        problems.append(problem("field_not_bool", f"{path}.{policy.PEOPLE_COUNT_EXACT_FIELD}",
                                f"{policy.PEOPLE_COUNT_EXACT_FIELD} must be true or false: it declares "
                                "that the annotation names every person in frame (policy D24)"))

    events = manifest.get("events")
    if events is not None and not isinstance(events, list):
        problems.append(problem("field_not_list", f"{path}.events", "events must be a list"))
        events = None
    seen_events = set()
    for i, event in enumerate(events or [], start=1):
        where = f"{path}.events[{i - 1}]"
        if not require_object(problems, event, where, "event"):
            continue
        event_id = _text(problems, event.get("event_id"), f"{where}.event_id", "event_id")
        if event_id:
            if event_id in seen_events:
                problems.append(problem("duplicate_id", f"{where}.event_id",
                                        f"event_id {event_id!r} appears more than once"))
            seen_events.add(event_id)
        _text(problems, event.get("subject_id"), f"{where}.subject_id", "subject_id")
        entry = _number(problems, event.get("entry_t"), f"{where}.entry_t", "entry_t")
        exit_ = _number(problems, event.get("exit_t"), f"{where}.exit_t", "exit_t")
        if entry is not None and exit_ is not None:
            if exit_ <= entry:
                problems.append(problem("interval_reversed", where,
                                        f"event window {entry}..{exit_} is reversed or empty"))
            elif duration is not None and exit_ > duration + 1e-6:
                problems.append(problem("interval_outside_bounds", where,
                                        f"event window ends at {exit_}, after the stream duration {duration}"))
            else:
                for j, raw in enumerate(event.get("visible_intervals") or []):
                    _interval(problems, raw, f"{where}.visible_intervals[{j}]", "visible interval",
                              entry, exit_)
                second = []
                for j, raw in enumerate(event.get("second_person_intervals") or []):
                    span = _interval(problems, raw, f"{where}.second_person_intervals[{j}]",
                                     "second-person interval", 0.0, duration)
                    if span:
                        second.append(span)
                overlapping = [(a, b) for (a, b), (c, d) in zip(sorted(second), sorted(second)[1:])
                               if d is not None and c < b - TIME_TOLERANCE_S]
                if overlapping:
                    problems.append(problem("second_person_intervals_overlap",
                                            f"{where}.second_person_intervals",
                                            "overlapping second-person intervals describe one presence "
                                            "twice; they are merged into a single anonymous person, so the "
                                            "people count of a frame does not depend on how the annotator "
                                            "split the interval (policy D24)", NOTE))
        if event.get("eligible") is not None and not isinstance(event["eligible"], bool):
            problems.append(problem("field_not_bool", f"{where}.eligible", "eligible must be true or false"))

    for i, other in enumerate(manifest.get("other_people") or [], start=1):
        where = f"{path}.other_people[{i - 1}]"
        if not require_object(problems, other, where, "other_people entry"):
            continue
        intervals = other.get("intervals")
        if not isinstance(intervals, list) or not intervals:
            problems.append(problem("field_not_list", f"{where}.intervals",
                                    "other_people entry needs a non-empty intervals list"))
            continue
        for j, raw in enumerate(intervals):
            _interval(problems, raw, f"{where}.intervals[{j}]", "interval", 0.0, duration)

    for i, segment in enumerate(manifest.get("segments") or [], start=1):
        where = f"{path}.segments[{i - 1}]"
        if not require_object(problems, segment, where, "segment"):
            continue
        _text(problems, segment.get("kind"), f"{where}.kind", "segment kind")
        _interval(problems, [segment.get("t_start"), segment.get("t_end")], where, "segment window",
                  0.0, duration)
    return problems, duration


# ---- attribute labels -----------------------------------------------------------------------------
def validate_labels(doc, path):
    """Problems in an attribute-label release; returns (problems, key_fields)."""
    problems = []
    if not require_object(problems, doc, str(path), "attribute label release"):
        return problems, None
    _text(problems, doc.get("labels_version"), f"{path}.labels_version",
          "labels_version (the release this score is traceable to)")
    for optional in ("guide_version", "schema_version"):
        if doc.get(optional) is None:
            problems.append(problem("field_missing", f"{path}.{optional}",
                                    f"{optional} is not declared by the release", NOTE))
    if doc.get("status") is None:
        problems.append(problem("field_missing", f"{path}.status",
                                "the release does not declare a status; the evaluator will not assume one",
                                NOTE))

    declared = doc.get("key_fields")
    key_fields = None
    if declared is None:
        key_fields = SUPPORTED_KEY_FIELDS
    elif not isinstance(declared, list) or not declared:
        problems.append(problem("label_key_fields_invalid", f"{path}.key_fields",
                                "key_fields must be a non-empty list"))
    else:
        unknown = [f for f in declared if f not in SUPPORTED_KEY_FIELDS]
        if unknown:
            problems.append(problem("label_key_fields_invalid", f"{path}.key_fields",
                                    f"unsupported key field(s) {unknown}; supported: "
                                    f"{list(SUPPORTED_KEY_FIELDS)}"))
        elif len(set(declared)) != len(declared):
            problems.append(problem("label_key_fields_invalid", f"{path}.key_fields",
                                    f"key_fields must be unique, got {declared}"))
        elif REQUIRED_KEY_FIELD not in declared:
            problems.append(problem("label_key_fields_invalid", f"{path}.key_fields",
                                    f"key_fields must include {REQUIRED_KEY_FIELD!r}"))
        else:
            key_fields = tuple(declared)

    rows = doc.get("keys")
    if not isinstance(rows, list):
        problems.append(problem("field_not_list", f"{path}.keys", "the release needs a 'keys' list"))
        return problems, key_fields
    vocabulary = policy.label_vocabulary()
    seen = {}
    for i, row in enumerate(rows, start=1):
        where = f"{path}.keys[{i - 1}]"
        if not require_object(problems, row, where, "label row"):
            continue
        if key_fields:
            key = tuple(row.get(f) for f in key_fields)
            for f, value in zip(key_fields, key):
                _text(problems, value, f"{where}.{f}", f"key field {f}")
            if all(isinstance(v, str) and v.strip() for v in key):
                if key in seen:
                    problems.append(problem("label_key_duplicate", where,
                                            f"label key {key} is declared twice (rows {seen[key]} and {i}): "
                                            "a duplicate or contradictory key blocks scoring"))
                seen[key] = i
        attributes = row.get("attributes")
        if not isinstance(attributes, dict):
            problems.append(problem("field_not_object", f"{where}.attributes",
                                    "attributes must be an object of attribute -> label value"))
            continue
        absent = sorted(set(vocabulary) - set(attributes))
        if absent:
            problems.append(problem("label_attributes_incomplete", f"{where}.attributes",
                                    f"the release declares no value for {absent} on this key; those pairs "
                                    "stay coverage gaps and are counted in the coverage denominator, not "
                                    "as perfect coverage (policy D25). Use unknown/not_visible to state "
                                    "that a labeller could not see an attribute", NOTE))
        for attribute, value in attributes.items():
            if attribute not in vocabulary:
                problems.append(problem("label_attribute_unknown", f"{where}.attributes.{attribute}",
                                        f"{attribute!r} is not in templates/description_schema.json"))
            elif value not in vocabulary[attribute]:
                problems.append(problem("label_value_not_in_schema", f"{where}.attributes.{attribute}",
                                        f"label value {value!r} is not an allowed value for {attribute}"))
    return problems, key_fields
