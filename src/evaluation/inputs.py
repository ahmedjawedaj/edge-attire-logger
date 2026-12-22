"""Load the scorer's inputs from explicit files (IF-02/IF-04/IF-05): no mutable global paths.

Three inputs, each versioned and hashed into the report:
  run bundle     results/<run_id>/{run_manifest.json, jobs.jsonl, records.jsonl}  (or explicit paths)
  stream labels  data/manifests/streams/<stream_id>.json : events, segments, duration, class
  attributes     a clothing-label release keyed by subject x view x recording day (optional)

Missing inputs stay missing and corrupted inputs stop the run (validate.py, policy D16/D17). Nothing is
repaired, re-timed, dropped or invented here; every gap becomes a problem code the report carries.
"""
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import policy, validate


class InputError(Exception):
    """The evaluator cannot use an input; scoring is not attempted and the problems are reported."""

    def __init__(self, message, problems=None, what=None):
        super().__init__(message)
        self.problems = problems or []
        self.what = what


def raise_if_blocking(problems, what):
    """Stop before scoring when the evidence itself is unusable (policy D16)."""
    blockers = validate.blocking(problems)
    if blockers:
        lines = "; ".join(f"[{p['code']}] {p['where']}: {p['message']}" for p in blockers[:5])
        more = "" if len(blockers) <= 5 else f" (+{len(blockers) - 5} more)"
        raise InputError(f"{what} cannot be scored: {len(blockers)} blocking problem(s): {lines}{more}",
                         problems=problems, what=what)


def sha256_file(path):
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def file_info(path):
    """What is actually on disk: an absent file and an empty file are different results (policy D16)."""
    path = Path(path)
    exists = path.is_file()
    text = path.read_text() if exists else ""
    return {"path": str(path), "exists": exists,
            "lines": sum(1 for line in text.splitlines() if line.strip()) if exists else None,
            "sha256": sha256_file(path), "text": text}


def parse_jsonl(info, what, problems):
    """Parse the lines of a present JSONL file; a broken line is a blocking problem, never a skipped row."""
    rows = []
    if not info["exists"]:
        return rows
    for n, line in enumerate(info["text"].splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            problems.append(validate.problem("json_decode_error", f"{info['path']}:{n}",
                                             f"{what} line {n} is not valid JSON ({exc})"))
    return rows


def read_json(path, what):
    path = Path(path)
    if not path.is_file():
        raise InputError(f"{what} file not found: {path}",
                         problems=[validate.problem("evidence_file_missing", str(path),
                                                    f"{what} file not found")], what=what)
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise InputError(f"{path} is not valid JSON ({exc})",
                         problems=[validate.problem("json_decode_error", str(path), str(exc))],
                         what=what) from exc


# ---- run bundle -----------------------------------------------------------------------------------
@dataclass
class RunBundle:
    manifest: dict
    jobs: list
    records: list
    paths: dict
    provenance: dict
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    #: frame-level references for description jobs that never completed (IF-04.pending_jobs, policy D22)
    pending: dict = field(default_factory=dict)
    #: what the cross-evidence pass compared against the scored stream (policy D23); filled by
    #: `cross_validate`, which needs the stream and therefore runs after both inputs are loaded
    cross_evidence: dict = field(default_factory=dict)

    @property
    def run_id(self):
        return self.manifest.get("run_id")

    @property
    def pending_jobs(self):
        """The pending job references themselves; empty when the run published none."""
        return self.pending.get("jobs") or []

    @property
    def replay_speed(self):
        try:
            return float(self.manifest.get("replay_speed") or 1.0)
        except (TypeError, ValueError):
            return 1.0


def read_pending_jobs(manifest):
    """Normalise the run's frame-level pending-job references (contract IF-04.pending_jobs, policy D22).

    `status` is `referenced` (the run published them), `unreported` (the scheduler version does not report
    them) or `absent` (the field is missing). The attribution of an uncredited passage depends on this:
    without references, a pending job's captured frames are unknown, not evidence of a sampling miss.
    Contradictory references have already been blocked by `validate.validate_pending_jobs`.
    """
    block = manifest.get("pending_jobs")
    accounting = manifest.get("job_frame_accounting") or {}
    declared = accounting.get("pending") if isinstance(accounting, dict) else None
    declared = declared if isinstance(declared, int) and not isinstance(declared, bool) else None
    if isinstance(block, dict):
        jobs = [dict(entry) for entry in (block.get("jobs") or []) if isinstance(entry, dict)]
        counts = {state: sum(1 for e in jobs if e.get("state") == state)
                  for state in policy.PENDING_JOB_STATES}
        return {"status": "referenced", "contract": block.get("contract", policy.PENDING_JOBS_CONTRACT),
                "version": block.get("version"), "jobs": jobs, "counts": counts,
                "references": len(jobs), "pending_declared_by_run": block.get("pending_declared"),
                "pending_declared_by_accounting": declared,
                "reconciles_with_accounting": block.get("reconciles_with_accounting"),
                "run_reported_problems": block.get("problems") or [],
                "semantics": policy.PENDING_JOBS_SEMANTICS}
    status = "unreported" if isinstance(block, str) else "absent"
    return {"status": status, "contract": policy.PENDING_JOBS_CONTRACT, "version": None, "jobs": [],
            "counts": {state: None for state in policy.PENDING_JOB_STATES}, "references": None,
            "pending_declared_by_run": block if isinstance(block, str) else None,
            "pending_declared_by_accounting": declared,
            "reconciles_with_accounting": None, "run_reported_problems": [],
            "semantics": policy.PENDING_JOBS_SEMANTICS,
            "reason": f"the run carries no {policy.PENDING_JOBS_CONTRACT} block ({status}), so the frames "
                      "captured by a job that never completed are unknown (policy D22)"}


def load_run(run_dir=None, manifest_path=None, jobs_path=None, records_path=None):
    """Load one finalized run. Either a results directory or explicit file paths (or a mix)."""
    run_dir = Path(run_dir) if run_dir else None
    manifest_path = Path(manifest_path) if manifest_path else (run_dir / "run_manifest.json" if run_dir else None)
    jobs_path = Path(jobs_path) if jobs_path else (run_dir / "jobs.jsonl" if run_dir else None)
    records_path = Path(records_path) if records_path else (run_dir / "records.jsonl" if run_dir else None)
    if manifest_path is None or jobs_path is None or records_path is None:
        raise InputError("give --run <results/run_id> or all of --run-manifest/--jobs/--records")
    manifest = read_json(manifest_path, "run manifest")
    problems, notes = [], []
    files = {"manifest": file_info(manifest_path), "jobs": file_info(jobs_path),
             "records": file_info(records_path)}
    jobs = parse_jsonl(files["jobs"], "jobs.jsonl", problems)
    records = parse_jsonl(files["records"], "records.jsonl", problems)
    problems += validate.validate_run(manifest, jobs, records, files)
    raise_if_blocking(problems, f"run bundle {manifest_path}")
    if files["jobs"]["exists"] and not jobs:
        notes.append("jobs.jsonl is present and empty: the run accepted no description job")
    if files["records"]["exists"] and not records:
        notes.append("records.jsonl is present and empty: the run posted no record (a real zero-output "
                     "result, not missing evidence)")
    # The harness writes the source revision as code_commit; accept git_commit from other producers.
    commit_field = next((f for f in ("code_commit", "git_commit") if manifest.get(f)), None)
    raw_dirs = {name: (Path(run_dir) / name).is_dir() if run_dir else None
                for name in ("requests", "responses")}
    provenance = {
        "run_dir": str(run_dir) if run_dir else None,
        "run_manifest_path": str(manifest_path), "run_manifest_sha256": files["manifest"]["sha256"],
        "jobs_path": str(jobs_path), "jobs_sha256": files["jobs"]["sha256"],
        "jobs_file_present": files["jobs"]["exists"], "jobs_lines": files["jobs"]["lines"],
        "records_path": str(records_path), "records_sha256": files["records"]["sha256"],
        "records_file_present": files["records"]["exists"], "records_lines": files["records"]["lines"],
        "run_id": manifest.get("run_id"), "config_id": manifest.get("config_id"),
        "evidence_scope": manifest.get("evidence_scope"), "platform": manifest.get("platform"),
        "code_commit": manifest.get(commit_field) if commit_field else None,
        "code_commit_field": commit_field,
        "llama_cpp_commit": manifest.get("llama_cpp_commit"),
        "stream_manifest_declared": manifest.get("stream_manifest"),
        "stream_manifest_sha256_declared": manifest.get("stream_manifest_sha256"),
        "replay_speed": manifest.get("replay_speed"), "replay_speed_label": manifest.get("replay_speed_label"),
        "description_interval_seconds": manifest.get("description_interval_seconds"),
        "raw_exchange_dirs": raw_dirs,
    }
    pending = read_pending_jobs(manifest)
    provenance["pending_jobs_contract"] = pending["contract"]
    provenance["pending_jobs_version"] = pending["version"]
    provenance["pending_jobs_status"] = pending["status"]
    if pending["status"] != "referenced" and pending["pending_declared_by_accounting"]:
        notes.append(f"the run reports {pending['pending_declared_by_accounting']} pending description "
                     f"job(s) but no {pending['contract']} reference: which footage they captured is "
                     "unknown, so those misses are attributed 'pending_attribution_unknown' (policy D22)")
    return RunBundle(manifest=manifest, jobs=jobs, records=records,
                     paths={"manifest": manifest_path, "jobs": jobs_path, "records": records_path},
                     provenance=provenance, problems=problems, notes=notes, pending=pending)


# ---- stream labels --------------------------------------------------------------------------------
@dataclass
class Event:
    event_id: str
    subject_id: str
    entry_t: float
    exit_t: float
    visible_intervals: list
    passage_id: str = None
    recording_day: str = None
    view: str = None
    pattern: str = None
    window_source: str = None
    eligible: bool = True
    ineligible_reason: str = None
    second_person_intervals: list = field(default_factory=list)

    def visible_at(self, t):
        return any(in_interval(t, a, b) for a, b in self.visible_intervals)


@dataclass
class OtherPerson:
    """A declared but unlabelled person (ChokePoint only labels the subject nearest the camera)."""
    label: str
    intervals: list
    source: str = "stream_manifest"

    def visible_at(self, t):
        return any(in_interval(t, a, b) for a, b in self.intervals)


@dataclass
class StreamLabels:
    stream_id: str
    fps: float
    duration_s: float
    stream_class: str
    stream_class_source: str
    events: list
    segments: list
    others: list
    provenance: dict
    annotation_complete: bool = True
    annotation_basis: str = None
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    #: the stream's own frame list, when it declares one: used to cross-check a run's frame references
    frames: list = field(default_factory=list)
    #: True only when the annotation declares that it names every person in frame (policy D24)
    people_count_exact: bool = False
    people_count_basis: str = None

    def segment_at(self, t):
        for s in self.segments:
            if s.get("t_start") is not None and s.get("t_end") is not None \
                    and in_interval(t, s["t_start"], s["t_end"]):
                return s.get("kind")
        return None


def in_interval(t, start, end):
    """The evaluator's one interval rule: every annotated span is half-open, [start, end).

    The composer writes an event's `exit_t` and a segment's `t_end` as the time of the first frame *after*
    the span (last frame time + 1/fps, src/data/compose.py), so the frame at `end` no longer shows that
    person. Both bounds move by the same cross-evidence tolerance, which absorbs the composer's rounding
    (bounds to 3 decimals, frame times to 4) and is far below one frame period.
    """
    tol = validate.TIME_TOLERANCE_S
    return start - tol <= t < end - tol


def _intervals(raw, fallback):
    """Normalise a validated [[t0, t1], ...] list; fall back to the declared window when none is given."""
    out = [(float(pair[0]), float(pair[1])) for pair in raw or []]
    return out or ([fallback] if fallback is not None else [])


def merge_intervals(intervals):
    """Union of half-open [a, b) spans, so one presence split into chunks stays one presence (policy D24).

    Touching spans, [a, b) and [b, c), are one continuous presence and are merged as well."""
    merged = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1] + validate.TIME_TOLERANCE_S:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return [tuple(span) for span in merged]


def classify_stream(manifest, override=None):
    """Return (stream_class, how it was decided). Never guesses 'ordinary' from silence.

    Event windows outrank every declaration and override (FIX-04): a stream with any event whose window_source
    is not `inspected` (a provisional face span, a missing value or anything else) is diagnostic, so a
    relabelled, undeclared or overridden stream can never be scored as official."""
    events = manifest.get("events")
    events = [e for e in events if isinstance(e, dict)] if isinstance(events, list) else []
    if any(e.get("window_source") == policy.PROVISIONAL_WINDOW_SOURCE for e in events):
        return "diagnostic", (f"events[].window_source is {policy.PROVISIONAL_WINDOW_SOURCE} (ground-truth face "
                              "span, not an inspected passage window)")
    uninspected = [e for e in events if e.get("window_source") != policy.INSPECTED_WINDOW_SOURCE]
    if uninspected:
        first = uninspected[0]
        return "diagnostic", (f"event {first.get('event_id')!r} window_source is {first.get('window_source')!r}, "
                              f"not {policy.INSPECTED_WINDOW_SOURCE} ({len(uninspected)} such event(s); only "
                              "inspected passage windows are official)")
    if override:
        return override, "cli_override"
    declared = manifest.get("stream_class")
    if declared in policy.STREAM_CLASSES:
        return declared, "stream_manifest.stream_class"
    if manifest.get("crowded") is True or manifest.get("stress") is True:
        return "crowded_stress", "stream_manifest.crowded/stress flag"
    purpose = str(manifest.get("purpose", "")).upper()
    if purpose.startswith("DIAGNOSTIC"):
        return "diagnostic", "stream_manifest.purpose"
    return "unclassified", "not declared by the stream manifest (declare stream_class or pass --stream-class)"


def load_stream(path, stream_class=None):
    """Load a composed stream manifest with its versioned ground-truth events (validated first)."""
    path = Path(path)
    manifest = read_json(path, "stream manifest")
    problems, duration = validate.validate_stream(manifest, path)
    raise_if_blocking(problems, f"stream manifest {path}")
    notes = []
    events, others = [], []
    for raw in manifest.get("events") or []:
        entry_t, exit_t = float(raw["entry_t"]), float(raw["exit_t"])
        view = raw.get("view") or (f"{manifest.get('portal_direction')}_{manifest.get('camera')}"
                                   if manifest.get("portal_direction") and manifest.get("camera") else None)
        event = Event(
            event_id=raw["event_id"],
            subject_id=str(raw["subject_id"]),
            entry_t=entry_t, exit_t=exit_t,
            visible_intervals=_intervals(raw.get("visible_intervals"), (entry_t, exit_t)),
            passage_id=raw.get("passage_id"), recording_day=raw.get("recording_day"), view=view,
            pattern=raw.get("pattern"), window_source=raw.get("window_source"),
            eligible=raw.get("eligible", True) is not False,
            ineligible_reason=raw.get("ineligible_reason"),
            second_person_intervals=_intervals(raw.get("second_person_intervals"), None),
        )
        events.append(event)
        # One presence, however the annotator chunked it: overlapping or adjacent intervals of the same
        # event describe the same anonymous person, so they are merged instead of counted twice (D24).
        presence = merge_intervals(event.second_person_intervals)
        if presence:
            others.append(OtherPerson(label=f"unidentified_with_{event.event_id}", intervals=presence,
                                      source="event.second_person_intervals"))
    for raw in manifest.get("other_people") or []:
        others.append(OtherPerson(label=raw.get("label") or "unidentified",
                                  intervals=_intervals(raw.get("intervals"), None),
                                  source="stream_manifest.other_people"))
    events.sort(key=lambda e: (e.entry_t, e.event_id))
    cls, cls_source = classify_stream(manifest, stream_class)
    # An unannotated stream is not an empty scene (policy D15): without declared events, a record cannot be
    # called false, because nobody has stated who was in front of the camera.
    declared_complete = manifest.get("annotation_complete")
    if isinstance(declared_complete, bool):
        annotation_complete, basis = declared_complete, "stream_manifest.annotation_complete"
    elif events:
        annotation_complete, basis = True, "stream manifest declares ground-truth events"
    else:
        annotation_complete, basis = False, "stream manifest declares no events and no annotation_complete flag"
        notes.append("stream has no annotated events: presence/absence of people is unknown, so false and "
                     "duplicate records cannot be scored (set annotation_complete true for a stream that is "
                     "genuinely person-free)")
    # Is the people count of a frame exact, or only a lower bound? Never assumed (policy D24).
    declared_exact = manifest.get(policy.PEOPLE_COUNT_EXACT_FIELD)
    if isinstance(declared_exact, bool):
        people_count_exact = declared_exact
        people_count_basis = f"stream_manifest.{policy.PEOPLE_COUNT_EXACT_FIELD}={declared_exact}"
    else:
        people_count_exact = False
        people_count_basis = (f"stream manifest does not declare {policy.PEOPLE_COUNT_EXACT_FIELD}: the "
                              "people count of a frame is a lower bound, so an over-count is reported as "
                              "unscored instead of as a definite false record (policy D24)")
        if any(e.second_person_intervals for e in events):
            notes.append(people_count_basis)
    provenance = {
        "stream_path": str(path), "stream_sha256": sha256_file(path),
        "stream_id": manifest.get("stream_id"), "purpose": manifest.get("purpose"),
        "people_count_exact": people_count_exact, "people_count_basis": people_count_basis,
        "frames_declared": len(manifest.get("frames") or []),
        "labels_version": manifest.get("labels_version") or manifest.get("events_version"),
        "composition": manifest.get("composition"),
        "events_declared": len(manifest.get("events") or []), "events_scored": len(events),
        "window_sources": sorted({e.window_source for e in events if e.window_source}),
        "annotation_complete": annotation_complete, "annotation_basis": basis,
        "duration_s": duration, "fps": manifest.get("fps"),
    }
    return StreamLabels(stream_id=manifest.get("stream_id") or path.stem,
                        fps=float(manifest["fps"]), duration_s=duration,
                        stream_class=cls, stream_class_source=cls_source,
                        events=events, segments=manifest.get("segments") or [], others=others,
                        provenance=provenance, annotation_complete=annotation_complete,
                        annotation_basis=basis, problems=problems, notes=notes,
                        frames=[f for f in (manifest.get("frames") or []) if isinstance(f, dict)],
                        people_count_exact=people_count_exact, people_count_basis=people_count_basis)


def cross_validate(run, stream):
    """Compare the loaded run with the loaded stream before scoring (policy D23).

    Problems are added to the run bundle so the report carries them, and a blocking one raises
    `InputError`, which the CLI turns into a blocked report. Called once per scored run.
    """
    if run.cross_evidence:
        return run.cross_evidence
    problems, summary = validate.validate_cross(run.manifest, run.jobs, run.records, stream)
    run.problems.extend(problems)
    summary["problems"] = problems
    summary["blocking_problems"] = [p["code"] for p in validate.blocking(problems)]
    run.cross_evidence = summary
    raise_if_blocking(problems, f"run bundle {run.provenance.get('run_manifest_path')} against stream "
                                f"{stream.provenance.get('stream_path')}")
    return summary


# ---- attribute labels -----------------------------------------------------------------------------
DEFAULT_KEY_FIELDS = ("subject_id", "view", "recording_day")


@dataclass
class AttributeLabels:
    key_fields: tuple
    rows: dict
    provenance: dict
    problems: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def lookup(self, event):
        """Exact composite-key lookup (policy D17): no fallback across views, days or subjects.

        Returns (attributes, row, key, how) with `how` in {exact, key_fields_missing_on_event, missing}.
        """
        values = {"subject_id": event.subject_id, "view": event.view, "recording_day": event.recording_day}
        key = tuple(values.get(f) for f in self.key_fields)
        if any(v is None or (isinstance(v, str) and not v.strip()) for v in key):
            return None, None, None, "key_fields_missing_on_event"
        key = tuple(str(v) for v in key)
        row = self.rows.get(key)
        if row is None:
            return None, None, key, "missing"
        return row.get("attributes") or {}, row, key, "exact"


def load_labels(path):
    """Load and validate an attribute-label release. None when no label file was supplied."""
    if path is None:
        return None
    path = Path(path)
    doc = read_json(path, "attribute labels")
    problems, key_fields = validate.validate_labels(doc, path)
    raise_if_blocking(problems, f"attribute label release {path}")
    key_fields = tuple(key_fields or DEFAULT_KEY_FIELDS)
    rows = {tuple(str(row[f]) for f in key_fields): row for row in doc["keys"]}
    notes = []
    if set(key_fields) != set(DEFAULT_KEY_FIELDS):
        notes.append(f"release declares the shorter label key {list(key_fields)}: one label set covers every "
                     f"{', '.join(f for f in DEFAULT_KEY_FIELDS if f not in key_fields)} of a subject")
    provenance = {
        "labels_path": str(path), "labels_sha256": sha256_file(path),
        "labels_version": doc.get("labels_version"), "guide_version": doc.get("guide_version"),
        "schema_version": doc.get("schema_version"), "status": doc.get("status"),
        "status_declared": doc.get("status") is not None,
        "key_fields": list(key_fields), "key_fields_declared": doc.get("key_fields") is not None,
        "keys_loaded": len(rows), "keys_declared": len(doc["keys"]),
        "release_sha256_declared": doc.get("release_sha256"), "annotators": doc.get("annotators"),
    }
    return AttributeLabels(key_fields=key_fields, rows=rows, provenance=provenance, problems=problems,
                           notes=notes)
