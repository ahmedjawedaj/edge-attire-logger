"""Versioned scoring policy for the A2 quality evaluator (EVAL-01).

This module holds the *decisions* the scorer implements: value classes, precedence, denominators and
the open questions that still need DATA-02 / human-QA approval. The prose version with worked examples
is docs/SCORING_POLICY.md; both carry the same POLICY_VERSION so a report can be traced to its rules.

Nothing here is an official label or an accepted result: POLICY_STATUS stays `candidate` until the team
approves the rules and the frozen annotation release exists.
"""
from pathlib import Path

POLICY_ID = "EDGELOG-EVAL-SCORING"
POLICY_VERSION = "0.3.0-candidate"
POLICY_STATUS = "candidate_pending_DATA-02_agreement_and_human_QA"
POLICY_DOC = "docs/SCORING_POLICY.md"
EVALUATOR_VERSION = "0.3.0"
INTERFACE = "IF-05"
#: what changed between candidate revisions, so a report can be compared with an older one
POLICY_CHANGELOG = [
    {"version": "0.2.0-candidate",
     "changes": "strict input validation with blocked reports (D16), exact composite label key (D17), "
                "separate passage and novelty recall (D18), ambiguity-safe crowded scoring (D19), "
                "exposure-aware threshold reporting (D20), evidence-based official-use blockers (D21)"},
    {"version": "0.3.0-candidate",
     "changes": "pending-job attribution (D22); a target with a clean single-person opportunity stays in "
                "the definite denominator even when it also has ambiguous records (D19 refined); "
                "blocking cross-validation of the persisted evidence against the scored stream (D23); "
                "exposure can never exceed the declared source footage (D20 refined); an over-count is a "
                "definite false record only where the annotation declares the people count complete, and "
                "presence-only second-person intervals are merged per event (D24); excluded passages "
                "produce no definite false record (OPEN-5 honoured in code); attribute coverage counts "
                "every schema attribute as an opportunity (D25); aggregation refuses a repeated run_id; "
                "corrected in place (EVAL-01 follow-up, no decision changed): true nearest-rank "
                "percentiles, and every annotated interval is half-open [start, end) as the composer "
                "writes it, so the frame at exit_t no longer shows the person"},
]

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent

# ---- attribute value classes (templates/description_schema.json is the source of the enums) --------
SCHEMA_PATH = REPO / "templates" / "description_schema.json"


def label_vocabulary(path=SCHEMA_PATH):
    """{attribute: allowed values} from the project description schema (same file the parser checks).

    Used to validate a label release: a label value outside the schema is a release error, unlike a model
    value outside the schema, which is preserved evidence and scored as wrong.
    """
    import json

    schema = json.loads(Path(path).read_text())
    defs = schema["$defs"]
    item = schema["properties"]["people"]["items"]
    allowed = {}
    for field, spec in item["properties"].items():
        if "$ref" in spec:
            spec = defs[spec["$ref"].rsplit("/", 1)[-1]]
        allowed[field] = set(spec["enum"])
    return allowed


ABSTENTION_VALUES = ("unknown", "not_visible")
#: label value that means "clearly in view and clearly not there" per docs/annotation_guidance.md
ABSENT_VALUE = {"outerwear": "none", "bag": "absent", "glasses": "absent"}
#: hallucination is only defined where the annotation can say "not there"; colours have no absent value
HALLUCINATION_ATTRIBUTES = ("outerwear", "bag", "glasses")
COLOUR_ATTRIBUTES = ("upper_colour", "lower_colour")

# ---- job/output statuses (src/record_parser.py and src/baseline_scheduler.py) ----------------------
PARSE_OK = ("ok",)
PARSE_SCHEMA_VIOLATION = ("ok_schema_violation",)
PARSE_MALFORMED = ("truncated", "no_json", "invalid_json", "bad_response")
PARSE_REQUEST_FAILURE = ("request_error", "watchdog_cancelled", "worker_error", "input_integrity_error")
PARSE_CENSORED = ("stopped_in_flight",)
#: persistence failures from the reliability fixes (REVIEW_CF77430 P1): the raw evidence of this job was
#: not retained, so the job cannot support an official claim even if a record exists
PARSE_EVIDENCE_FAILURE = ("evidence_write_error",)

#: no record can exist for these statuses, so a visible subject sampled by such a job is a censored miss
NO_OUTPUT_STATUSES = PARSE_MALFORMED + PARSE_REQUEST_FAILURE + PARSE_CENSORED + PARSE_EVIDENCE_FAILURE

#: any status outside this set is counted, reported and blocks official use until integration maps it
KNOWN_PARSE_STATUSES = (PARSE_OK + PARSE_SCHEMA_VIOLATION + PARSE_MALFORMED + PARSE_REQUEST_FAILURE
                        + PARSE_CENSORED + PARSE_EVIDENCE_FAILURE)

# ---- pending description jobs (additive IF-04 contract from the B0 scheduler, consumed here) -------
#: `run_manifest.pending_jobs`: frame-level references for accepted jobs that never produced a committed
#: terminal job line. Without them a captured-but-undrained passage is indistinguishable from a sampling
#: miss, so a run that leaves jobs pending without them is attributed `unknown`, never `not_sampled` (D22).
PENDING_JOBS_CONTRACT = "IF-04.pending_jobs"
SUPPORTED_PENDING_JOBS_VERSIONS = ("1.0.0",)
PENDING_JOB_STATES = ("queued", "in_flight", "stopped")
#: a pending reference is evidence that footage was captured, never evidence that a record was posted
PENDING_JOBS_SEMANTICS = ("a pending job reference states that this source frame was captured and queued "
                          "for a description that never completed; it is never counted as posted output, "
                          "a hit, a duplicate, a false record or an attribute sample")

# ---- stream classes: ordinary and crowded stress results are never pooled --------------------------
STREAM_CLASSES = ("ordinary", "crowded_stress", "diagnostic", "unclassified")
#: an event window taken from ground-truth face timestamps (composer --provisional); such a stream is always
#: diagnostic, whatever it declares. Same value as data.passage_validation.PROVISIONAL_WINDOW_SOURCE.
PROVISIONAL_WINDOW_SOURCE = "provisional_gt_span"
#: the only official event window: human-inspected first/last visible frames. An event with any other, or no,
#: window_source makes its stream diagnostic. Same value as data.passage_validation.INSPECTED_WINDOW_SOURCE.
INSPECTED_WINDOW_SOURCE = "inspected"

#: specification target (p.10): at most 2 duplicate and 2 false records per hour of footage
TEACHER_MAX_PER_FOOTAGE_HOUR = 2.0
#: below this much footage an hourly rate is reported but labelled low-duration (docs/metrics.md)
LOW_DURATION_FOOTAGE_S = 1800.0
#: one-sided confidence level for the upper bound on an error rate from short exposure
RATE_CONFIDENCE = 0.95
RATE_BOUND_ASSUMPTIONS = ("exact one-sided upper limit for a homogeneous Poisson process at "
                          "95 % confidence, assuming independent errors and uniform exposure over the "
                          "observed source footage; it bounds the rate, it does not certify compliance")

RECORD_CLASSES = ("hit", "duplicate", "false", "unscored_unidentified_person",
                  "unscored_ambiguous_multi_person", "unscored_ineligible_target",
                  "unscored_unannotated_stream", "unscored_overcount_unknown_people_count", "orphan")

#: A record beyond the people annotated in its captured frame is a *definite* false record only when the
#: annotation release declares that frame's people count complete. `second_person_intervals` state that
#: somebody else was there (presence), not how many, so without the declaration below an over-count is
#: reported as unscored rather than counted against the specification's false-record limit (D24).
PEOPLE_COUNT_EXACT_FIELD = "people_count_exact"
PEOPLE_COUNT_SEMANTICS = (
    "second_person_intervals are presence-only: the people count of a frame is a lower bound unless the "
    "stream declares people_count_exact: true, so an over-count is only a definite false record there")

#: checked in this order; the first matching reason is reported for an uncredited eligible target
MISS_REASON_PRIORITY = (
    "pending_attribution_unknown",     # the run left jobs pending but published no frame-level reference
    "not_sampled",                     # no captured job frame inside the target's visible window
    "logged_only_as_duplicate",        # records existed for this target but every one was a duplicate
    "job_pending_or_unposted",         # captured, but the job never produced a finalized posted result
    "censored_stopped_in_flight",      # captured, but the run was stopped while the request was in flight
    "evidence_write_error",            # sampled, but the job's raw evidence could not be retained
    "request_failure",                 # sampled, request/worker failure
    "malformed_output",                # sampled, model answer could not be parsed (kept as evidence)
    "unrecognised_job_status",         # sampled, job outcome not in the agreed status set
    "empty_output_on_person_frame",    # sampled, model answered {"people": []}
    "no_record_for_visible_subject",   # sampled, output valid, no record assigned to this subject
)

DECISIONS = [
    {"id": "D01", "rule": "A novelty target is a maximal run of consecutive stream events with the same "
                          "subject_id; one posted record per target is expected (A-A = 1 target, A-B-A = 3)."},
    {"id": "D02", "rule": "A record is scored against the people annotated as visible in the source frame it "
                          "was captured from (job.source_ts), never against whoever is in view at post time."},
    {"id": "D03", "rule": "Duplicate adjacency is a property of the posted log: records are ordered by post "
                          "time, and a record whose subject equals the last logged subject is a duplicate. "
                          "If B produces no record, the second A in A-B-A is still a consecutive duplicate."},
    {"id": "D04", "rule": "Precedence per record, exactly one class, no double counting: "
                          "false -> duplicate -> hit. Records that cannot be scored against a label "
                          "(unidentified second person, ineligible target, missing job) are counted in their "
                          "own classes and never silently dropped or converted into hits."},
    {"id": "D05", "rule": "Entry recall is reported over two stated denominators: all eligible targets "
                          "(primary; a sampling miss is a miss) and sampled targets (diagnostic). Misses are "
                          "itemised by reason."},
    {"id": "D06", "rule": "Empty output with opportunities present scores recall 0, never null and never "
                          "perfect; a run with no records is not rewarded for having no false records."},
    {"id": "D07", "rule": "An undefined denominator yields null with counts and a reason, never 0 and never "
                          "100%."},
    {"id": "D08", "rule": "Invalid/malformed/schema-violating output stays visible and unrepaired: values are "
                          "compared as written and counted as wrong when they differ from the label."},
    {"id": "D09", "rule": "Attribute accuracy is reported strictly (model abstention counts as wrong, "
                          "denominator = scorable label pairs) and, separately, over asserted values only, "
                          "with the abstention rate. Primary figure is the strict one."},
    {"id": "D10", "rule": "Hallucination = asserting a value where the annotation says absent/none, over pairs "
                          "annotated absent/none. Asserting a value where the annotation says not_visible is "
                          "reported separately. Colours have no absent value and are excluded with a reason."},
    {"id": "D11", "rule": "Error rates use source-footage hours observed by this run; partial footage is "
                          "flagged, short footage is labelled low-duration."},
    {"id": "D12", "rule": "Source, capture, post, observation and drain clocks stay distinct. Entry-to-post "
                          "delay includes sampling wait and queue delay and is decomposed; non-1x replay is "
                          "flagged as not reportable at 1x."},
    {"id": "D13", "rule": "Ordinary and crowded stress streams are scored and aggregated separately; pooling "
                          "is refused."},
    {"id": "D14", "rule": "Missing labels stay missing: unlabelled people, unlabelled streams and absent "
                          "attribute keys are reported as coverage gaps, not as absence of people or as "
                          "model errors."},
    {"id": "D15", "rule": "A stream with no annotated events (or `annotation_complete: false`) cannot support "
                          "false/duplicate scoring: its records are unscored_unannotated_stream and the rates "
                          "are null with a reason. An unannotated frame is not an empty scene."},
    {"id": "D16", "rule": "Explicit evidence is validated strictly before scoring: non-object JSON/JSONL, "
                          "boolean/NaN/infinite/negative times, invalid or zero FPS, reversed or "
                          "out-of-bounds intervals, duplicate job/record/event IDs, a missing subject and a "
                          "missing jobs/records file all block scoring. A blocked run yields a blocked "
                          "report with the problem codes and no headline metric; a missing evidence file is "
                          "never read as a completed zero-output run. An empty but present file is a real "
                          "zero-output result."},
    {"id": "D17", "rule": "Attribute label lookup is an exact composite key. The default key is "
                          "subject_id x view x recording_day; a shorter key is used only when the release "
                          "declares key_fields. No fallback across views, days or subjects. Duplicate or "
                          "contradictory keys, unsupported key fields, label values outside the schema and a "
                          "missing labels_version block scoring. The release status is recorded verbatim and "
                          "never assumed."},
    {"id": "D18", "rule": "Two recall metrics with separate denominators are reported: passage entry recall "
                          "(annotated passages with at least one record captured during them, whatever its "
                          "class) and novelty target recall (maximal consecutive-subject targets credited by "
                          "a hit). Correct A-A behaviour gives passage recall 2/2 and novelty recall 1/1 with "
                          "one duplicate."},
    {"id": "D19", "rule": "The record schema carries no box or identity, so in a frame with more than one "
                          "annotated person no record can be attributed to a particular person. Such records "
                          "are unscored_ambiguous_multi_person: never a hit, duplicate or attribute sample. "
                          "A target whose only evidence is ambiguous leaves the definite recall denominator "
                          "and is counted as ambiguous. Over-reporting beyond the number of people present "
                          "stays a definite false record, and crowded streams get a count-based diagnostic "
                          "instead of per-subject claims."},
    {"id": "D20", "rule": "Short, partial or censored exposure cannot certify the specification's hourly limits. "
                          "The report gives the observed source-coverage exposure, the observed rate and an "
                          "exact one-sided 95 % Poisson upper bound with its assumptions; acceptance is "
                          "refused while the policy is candidate, labels are unofficial, or the run is "
                          "partial/censored."},
    {"id": "D21", "rule": "Missing raw request/response evidence, evidence_write_error jobs and job statuses "
                          "outside the agreed set block official use of a run, independently of its metric "
                          "values."},
    {"id": "D22", "rule": "A pending description job is attributed from the run's own frame-level pending "
                          "references (IF-04.pending_jobs): a target captured by a queued, in-flight or "
                          "stopped job is a censored miss (job_pending_or_unposted / "
                          "censored_stopped_in_flight), never a sampling miss and never a hit. A pending "
                          "reference is never counted as posted output. A run that reports pending jobs "
                          "without those references is attributed pending_attribution_unknown instead of "
                          "being read as not_sampled, and contradictory references (duplicate ids, "
                          "non-finite timestamps, a reference for a job that already posted a record) "
                          "block scoring."},
    {"id": "D23", "rule": "The persisted evidence is cross-validated against the scored stream before any "
                          "metric is computed: a captured source_ts outside the stream, a job or record "
                          "naming another source, a record whose run_id/source_ts/frame_id contradicts its "
                          "job, a job line claiming more posted records than records.jsonl contains, a "
                          "missing replay_speed or stream_id, and (where the stream lists frames) a "
                          "frame_id whose index does not carry that source_ts all block scoring. The "
                          "model-input hash is compared with the declared source frame hash only as a "
                          "note, because a later cropped input is legitimately a different image."},
    {"id": "D24", "rule": "A people count is only exact where the annotation says so. "
                          "second_person_intervals declare presence, so overlapping intervals of one event "
                          "are merged into one anonymous person and no identity is invented; a record "
                          "beyond the people present is a definite false record only when the stream "
                          "declares people_count_exact: true, otherwise it is "
                          "unscored_overcount_unknown_people_count with its counts visible. Records whose "
                          "captured frame contains an excluded passage are never definite false records "
                          "(OPEN-5)."},
    {"id": "D25", "rule": "Attribute coverage is over every schema attribute of every evaluated record: a "
                          "label release that omits an attribute is a coverage gap, never 100 % coverage."},
]

OPEN_QUESTIONS = [
    {"id": "OPEN-1",
     "question": "How should a frame with a labelled main subject plus an unlabelled second person be "
                 "scored, given that records carry no identity?",
     "default": "Not scored per person: every record from a multi-person frame is "
                "unscored_ambiguous_multi_person, counted with its frame, and the affected target leaves the "
                "definite recall denominator (D19). Only over-reporting beyond the people present stays a "
                "definite false record.",
     "needs": "DATA-02/DATA-09 agreement; ChokePoint only labels the person nearest the camera, and the "
              "teacher schema has no per-person box."},
    {"id": "OPEN-2",
     "question": "Is a count-based crowded diagnostic (records per frame vs people present) the accepted "
                 "stress-test metric, given that per-subject recall is unprovable there?",
     "default": "Yes: crowded streams report people-present vs records-posted counts, ambiguous record "
                "counts and definite over-reporting only, separately from ordinary streams.",
     "needs": "DATA-09 stress annotation and a team decision on what the stress number means."},
    {"id": "OPEN-3",
     "question": "Is a sampling miss (B0's 30 s interval never sees the passage) part of the headline entry "
                 "recall?",
     "default": "Yes: entry_recall over all eligible targets is primary; the sampled-target recall is reported "
                "beside it so the two causes stay separable.",
     "needs": "Team agreement before baseline comparisons are published."},
    {"id": "OPEN-4",
     "question": "Do duplicate/false records posted during the drain window count against the footage hour of "
                 "the stream?",
     "default": "Yes: the record belongs to the footage second of its captured frame, so drain-time posting "
                "does not change the denominator; drain completion is reported separately.",
     "needs": "Team confirmation (affects comparisons with truncated runs)."},
    {"id": "OPEN-5",
     "question": "How are records whose captured frame contains only an ineligible (excluded/unusable) passage "
                 "treated?",
     "default": "unscored_ineligible_target: reported with counts, never a hit and never a false record.",
     "needs": "DATA-08 exclusion list and human QA."},
    {"id": "OPEN-6",
     "question": "Which recall figure is the headline for the specification's 'entry recall', the passage figure or "
                 "the novelty-target figure?",
     "default": "Both are reported with their definitions; the novelty-target figure fills the "
                "`entry_recall` summary column because the specification's requirement is one record per new "
                "person, and the passage figure is reported beside it.",
     "needs": "Team agreement before the baseline table is published."},
    {"id": "OPEN-7",
     "question": "Is the exact one-sided 95 % Poisson upper bound the agreed way to report hourly error "
                 "limits from short footage?",
     "default": "Reported as `poisson95_upper_per_hour` with its assumptions next to the observed rate; "
                "acceptance is never claimed from it.",
     "needs": "Team agreement; an alternative is to report counts and exposure only."},
]


def ratio(numerator, denominator, reason_if_undefined, extra=None):
    """A metric with its counts: value is None (with a reason) when the denominator is undefined."""
    out = {"value": None, "numerator": numerator, "denominator": denominator, "reason": None}
    if denominator:
        out["value"] = round(numerator / denominator, 6)
    else:
        out["reason"] = reason_if_undefined
    if extra:
        out.update(extra)
    return out


def is_abstention(value):
    return value in ABSTENTION_VALUES


def is_assertion(attribute, value):
    """True when the model claims a concrete value (not an abstention, not the absent/none value)."""
    return isinstance(value, str) and not is_abstention(value) and value != ABSENT_VALUE.get(attribute)


def label_is_scorable(value):
    """A label value usable as a right answer: concrete (including absent/none), not unknown/not_visible."""
    return isinstance(value, str) and not is_abstention(value)


def policy_block():
    return {"policy_id": POLICY_ID, "policy_version": POLICY_VERSION, "policy_status": POLICY_STATUS,
            "policy_doc": POLICY_DOC, "interface": INTERFACE, "evaluator_version": EVALUATOR_VERSION,
            "changelog": POLICY_CHANGELOG,
            "decisions": DECISIONS, "open_questions": OPEN_QUESTIONS}
