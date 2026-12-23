# Record scoring policy

Policy `A2-EVAL-SCORING`, version **0.3.0-candidate**, interface **IF-05**.
Status: **candidate_pending_DATA-02_agreement_and_human_QA**. This is a proposal with worked examples and a
matching implementation, not an accepted team rule set and not an official result. Gate B is not complete:
the clothing-label release and the frozen evaluation streams do not exist
yet, so every number produced today comes from synthetic fixtures or diagnostic runs.

Implementation: `src/evaluation/` (`policy.py` carries the same version and the decision/open-question IDs
used below), CLI `python -m evaluation score`, adapter `src/evaluator.py`.
Regressions: `tests/test_quality_evaluator.py` with one fixture per worked example in
`tests/fixtures/evaluation/`.

Version 0.2.0 answered a review of 0.1.0: strict input validation with blocked reports (D16), an exact
composite label key (D17), separate passage and novelty recall (D18), ambiguity-safe crowded scoring (D19),
exposure-aware threshold reporting with a Poisson bound (D20) and evidence-based official-use blockers (D21).

Version **0.3.0** answers an independent adversarial review that reproduced real metric bugs through this
API (findings P1-1, P1-2, P2-3…P2-7, P3-11, P3-12). What changed, with the decision that now states it:

| Was | Is |
|---|---|
| one unattributable record removed a whole target from the recall denominator, hiding a clean missed opportunity on a single-person frame of the same passage | a target leaves the denominator only when **every** piece of evidence about it is ambiguous (§5.1, D19 refined) |
| a captured `source_ts` outside the scored stream became a definite false record and could enlarge the exposure denominator until the Poisson bound read "below the limit" | the persisted evidence is cross-validated against the stream and blocks scoring; exposure can never exceed the declared footage (§1.2, D23, §7.1) |
| a lost `records.jsonl` line silently removed a duplicate; record `run_id`/`source_ts`/`source_id`/`frame_id` were never compared with their job | per-job record counts and record↔job identity are compared and block scoring (§1.2, D23) |
| an over-count record on an **excluded** passage was a definite false record, contradicting OPEN-5 | excluded passages produce no definite false record (§5, D24) |
| `people_present` depended on how the annotator chunked `second_person_intervals`, and an over-count was definite even though those intervals are presence-only | overlapping intervals of one event are merged into one anonymous person, and an over-count is definite only where the stream declares `people_count_exact: true` (§4, §5, D24) |
| a missing `replay_speed` silently became 1× and its latency was published as a 1× figure; a missing `stream_id` was skipped | both are required and block scoring (§1, D23) |
| attribute coverage could read 1.0 on a release that omits an attribute | every schema attribute of an evaluated record is an opportunity (§9, D25) |
| `merge` double-counted a report supplied twice | a repeated `run_id` is counted once and reported (§11) |

Pending-job attribution (D22) was added in the same wave by the integration lane and is unchanged here.

Two implementation bugs were corrected inside 0.3.0-candidate; they make the code do
what this document already said, so no decision changed:

| Was | Is |
|---|---|
| p50/p95 claimed nearest rank but used Python's round-half-to-even, so the p50 of two samples was the larger one (Example 4 read 125.0 s) | true nearest rank: the sorted value at rank ⌈p·n/100⌉ (§8; Example 4 p50 is 10.03 s) |
| event visibility was inclusive at `exit_t`, which the composer writes as the time of the first frame *after* the passage, so that empty frame counted as showing the person | every annotated interval is half-open, `[start, end)`, for events, segments and second persons alike (§4) |

## 1. Inputs, versions and what may be missing

| Input | File | Required fields used | If absent |
|---|---|---|---|
| Run bundle | `results/<run_id>/run_manifest.json`, `jobs.jsonl`, `records.jsonl` | `run_id`, `replay_speed`, `stream_id`, `run_completion_status`, `stream_end_reason`, `drain_end_reason`, `job_frame_accounting`, `windows_mono`; per job `job_id`, `source_ts`, `capture_mono`, `enqueue_mono`, `start_mono`, `end_mono`, `post_mono`, `parse_status`, `n_records_posted`; per record `record_id`, `job_id`, `person_index`, `attributes`, `schema_valid` | required: the evaluator refuses to score |
| Stream labels | `data/manifests/streams/<stream_id>.json` | `stream_id`, `fps`, `duration_s`, `events[{event_id, subject_id, recording_day, entry_t, exit_t}]`, `segments[{kind, t_start, t_end}]` | required |
| Attribute labels | a clothing-label release, e.g. `data/manifests/attributes_v1.json` | `labels_version`, `guide_version`, `schema_version`, `key_fields`, `keys[{subject_id, view, recording_day, attributes}]` | optional: attribute metrics are reported **absent**, never 0 |

One additive run-bundle input, delivered by the B0 scheduler and consumed since 0.2.0:
`run_manifest.pending_jobs`, contract **`IF-04.pending_jobs` 1.0.0** (see §10.1 and D22). It is optional;
an older run without it is attributed `pending_attribution_unknown` rather than read as a sampling miss.

`replay_speed` and `stream_id` are **required** and never defaulted (D23): without the first, entry-to-post
from a 2–4× replay would be published as a 1× figure; without the second, nothing in the run's own evidence
says which stream it replayed.

One additive *stream* field, requested from the composer: `people_count_exact: true|false` (D24). It
declares that the annotation names every person in frame. Absent, it is treated as `false`: the people count
is a lower bound, because `second_person_intervals` state presence, not how many people were there.

The evaluator reads no image files, so it needs no ChokePoint frames and cannot look at predictions while
labels are produced. All paths are explicit CLI arguments; there is no mutable global path.

Candidate extensions the composer/annotation release should add (pending ; the scorer already
reads them and degrades explicitly when they are missing):

- `stream_class`: `ordinary` | `crowded_stress` | `diagnostic`. Without it the report says `unclassified` and
 refuses to assume an ordinary stream. Whatever is declared or passed as `--stream-class`, a stream with any
 event whose `window_source` is not `inspected` (a provisional face span, missing or any other value) is
 scored as `diagnostic`.
- `labels_version` on the stream manifest, next to the existing `composition` block.
- per event `visible_intervals: [[t0, t1], ...]` (defaults to `[[entry_t, exit_t]]`),
 `second_person_intervals: [[t0, t1], ...]`, `eligible: false` + `ineligible_reason` for excluded passages;
 stream-level `other_people: [{label, intervals}]` for people who belong to no labelled passage.

Provenance in every report: SHA-256 of the three input files, label/guide/schema versions, `evidence_scope`,
`platform`, `replay_speed`, the source revision (`code_commit`, or `git_commit` from another producer, with
the field name that was used) and whether the scored stream is the one the run declares (a mismatched
`stream_manifest_sha256` is reported as a problem, never ignored).

### 1.1 Strict input validation (D16/D17)

Every input is validated before scoring. These are **blocking** problems: the loader raises, the CLI writes a
*blocked* report with the problem codes, exit status 2, and no recall, rate or accuracy is produced.

| Problem | Codes |
|---|---|
| `jobs.jsonl` or `records.jsonl` missing | `evidence_file_missing` — a missing file is **not** a zero-output run; a present but empty file is a real zero-output result |
| JSON/JSONL line that is not an object, or not parseable | `json_not_object`, `json_decode_error` |
| boolean, NaN, infinite or negative time; missing `source_ts`/`run_id`/`stream_id`/`event_id`/`subject_id` | `field_bool`, `field_not_finite_number`, `field_out_of_range`, `field_missing`, `field_not_string` |
| job timestamps out of order (e.g. posted before captured) | `timestamps_inconsistent` |
| repeated `job_id`, `record_id` or `event_id` | `duplicate_id` |
| missing, zero, non-numeric FPS; non-positive duration | `field_missing`, `field_out_of_range`, `field_not_finite_number` |
| reversed interval, interval outside the stream or outside its event | `interval_reversed`, `interval_outside_bounds`, `interval_malformed` |
| invalid `replay_speed`, `person_index`, `stream_class`, `annotation_complete` | `field_out_of_range`, `person_index_invalid`, `stream_class_unknown`, `field_not_bool` |
| label release: missing `labels_version`, unsupported/duplicated `key_fields`, duplicate or contradictory key, value outside the schema, unknown attribute | `field_not_string`, `label_key_fields_invalid`, `label_key_duplicate`, `label_value_not_in_schema`, `label_attribute_unknown` |

Non-blocking **notes** are carried into the report and the limitations list, and they block *official use*
(D21) without hiding the diagnostic: a job status outside the agreed set (`unrecognised_parse_status`), a
record whose job line is absent (`record_without_job`), a non-object `attributes` value kept as model
evidence (`attributes_not_object`), an undeclared label `status`/`guide_version`/`schema_version`.

An invalid event is never skipped: dropping it would quietly shrink the recall denominator.

### 1.2 Cross-evidence validation: the run against the stream it is scored against (D23)

Validating each file on its own is not enough. The producer writes the same facts in several places
(`src/baseline_scheduler.py`, `src/record_sink.py`), so a disagreement between them means the evidence is
not what it claims to be — and the adversarial review showed each disagreement turning into a *plausible*
number rather than an error. Before any metric exists, the loaded run is compared with the loaded stream;
these are **blocking**:

| Problem | Code | Why it cannot be scored |
|---|---|---|
| a job's `source_ts` is outside `0 … duration + 1/fps` of the scored stream | `job_source_ts_outside_stream` | that frame cannot come from this stream; it became a definite false record *and* enlarged the footage-hour denominator |
| a job or record names another source, or a `frame_id` belongs to another source | `source_identity_mismatch` | the evidence was produced from a different stream than the one holding the ground truth |
| a `frame_id` index is beyond the stream's frame list, or its declared time is not the job's `source_ts` | `frame_reference_outside_stream`, `frame_reference_time_mismatch` | the frame reference and the capture time contradict each other |
| a record's `run_id` is not the scored run's | `record_run_id_mismatch` | a record from another run would be scored against this stream |
| a record's `source_ts`, `source_id` or `frame_id` contradicts its own job line | `record_job_field_mismatch` | a record is scored against the frame its job captured (D02); if they disagree, neither can be trusted |
| a job line claims more (or fewer) posted records than `records.jsonl` holds for it | `record_count_mismatch` | the sink syncs the records line *before* the job line, so this is incomplete evidence: a lost line silently removes a duplicate |
| `replay_speed` or `stream_id` is not declared | `replay_speed_undeclared`, `stream_identity_undeclared` | a non-1× latency would be published as a 1× figure, and the scored stream would be assumed |

One cross-check is deliberately a **note**, not a block: `model_input_differs_from_source_frame`. For the B0
full-frame baseline the bytes sent to the model *are* the source frame, so `job.image_sha256` equals the
frame's declared `sha256`; a later cropped or resized input legitimately differs, and that is an input
reduction, not corrupt evidence. The check that *is* blocking is the identity of the frame (index and time),
never the hash of the model input.

Checks that cannot run are listed in `inputs.cross_evidence.skipped` and repeated in `limitations` — a
stream with no frame list, or a run whose jobs carry no `frame_id`, is weaker evidence, not a clean result.

## 2. Clocks and windows (D12)

| Clock | Meaning | Used for |
|---|---|---|
| Source/stream time `source_ts` | seconds inside the composed stream | event entry/exit, matching, footage denominators |
| Capture `capture_mono` (+ `capture_wall`) | host monotonic when the frame was produced | anchor between stream time and host time |
| Queue/service `enqueue_mono`, `start_mono`, `end_mono` | host monotonic | queue delay, service time |
| Post `post_mono` (+ `post_wall`) | host monotonic when records and the job line were written and fsynced | log order, entry-to-post |
| Observation window | `windows_mono.t_run0_mono` → `t_stream_end_mono` | the stream was running |
| Drain window | `t_stream_end_mono` → `t_end_mono` | queue drained after the stream ended |

These are never mixed. An entry time is mapped onto the host clock through its own matched job:
`entry_mono = capture_mono − (source_ts − entry_t) / replay_speed`. Monotonic values from different machines
are never subtracted; wall times are display only.

## 3. Novelty targets (D01)

Order the stream's events by `entry_t`. A **target** is a maximal run of consecutive events with the same
`subject_id`. Exactly one posted record per target is expected.

- A-A → **one** target containing two passages. A second record is a consecutive duplicate.
- A-B-A → **three** targets. Three records are correct and none of them is a duplicate.
- A target is *eligible* unless one of its events is marked `eligible: false`; ineligible targets are counted
 and reported separately and never enter a recall denominator (OPEN-5).

A target's visible window is the union of its events' `visible_intervals`; its entry time is the first
event's `entry_t`.

## 4. Matching a record to people (D02)

A posted record belongs to a job, and the job carries the `source_ts` of the frame the model actually saw.
The record is scored against the people annotated as visible **at that source time**: labelled subjects whose
visible interval contains it, plus declared unlabelled people. Whoever is in view when the record is finally
posted is irrelevant — under B0 a record can post minutes later, in the middle of somebody else's passage.

`people_present` in a captured frame = labelled subjects present + declared unlabelled people present.

**One interval rule.** Every annotated time span is half-open, `[start, end)`: an event's
`[entry_t, exit_t)` and its `visible_intervals`, a segment's `[t_start, t_end)`, `second_person_intervals`
and `other_people` intervals. `src/data/compose.py` writes `exit_t` (and `t_end`) as the last frame's time
plus 1/fps, i.e. the time of the first frame that no longer belongs to the span, so a frame captured at
exactly `exit_t` shows nobody from that passage. Both bounds are compared with the same 1 ms tolerance used
by the cross-evidence checks, which absorbs the composer's rounding (bounds to 3 decimals, frame times to 4)
and is far below one frame period. An interval with `end <= start` is empty and blocks scoring
(`interval_reversed`) instead of silently covering nothing. Touching spans, `[a, b)` and `[b, c)`, are one
continuous presence. Implementation: `inputs.in_interval`.

A declared unlabelled person is **one** person per event, whatever intervals the annotation uses:
overlapping or adjacent `second_person_intervals` of the same event are merged into a single presence
(D24), so the count of a frame cannot change because an inspector recorded the same second person in two
passes. No identity is invented for them, and distinct extra people must be declared separately in
`other_people` with their own labels. The count is a **lower bound** unless the stream declares
`people_count_exact: true`.

## 5. Record precedence: false → duplicate → hit (D04)

Records are processed in **posted-log order** (`post_mono`, then `job_id`, then `person_index`), because
"consecutive duplicates in the log" is a property of the log a consumer reads. Within one job, records are
taken in `person_index` order and fill the frame's `people_present` slots; labelled subjects fill slots first
(OPEN-1). Every record ends in exactly one class:

Order matters, and two precedence rules were corrected in 0.3.0: a frame containing an **excluded** passage
is classified before any count-based decision (a passage is usually excluded because its annotation cannot
be trusted, so nothing derived from its people count may become a definite error — OPEN-5 as written), and
an over-count is a definite false record only where the people count is declared exact (D24).

| Class | When | Counted as |
|---|---|---|
| `false` | the captured frame has no annotated person (gap, background, hard negative), or the record exceeds `people_present` in a frame whose count is declared exact | false record |
| `unscored_overcount_unknown_people_count` | the record exceeds `people_present`, but the stream does not declare `people_count_exact` | reported separately with its counts; never a false record and never a hit |
| `duplicate` | the record's target already has a hit (`target_already_logged`), or its subject equals the last logged subject (`consecutive_duplicate_subject`) | duplicate record |
| `hit` | first record for a target whose subject is not the last logged subject | credits the target |
| `unscored_unidentified_person` | the slot belongs to a declared but unlabelled person (second person in the doorway) | reported separately; no credit, no error |
| `unscored_ambiguous_multi_person` | the captured frame contains more than one annotated person (D19) | reported separately with the frame; never a hit, duplicate or attribute sample |
| `unscored_ineligible_target` | the captured frame contains an excluded passage (checked before any count-based rule) | reported separately; never a hit and never a false record |
| `unscored_unannotated_stream` | the stream declares no events and is not declared person-free (D15) | reported separately; false/duplicate rates become null |
| `orphan` | the record has no job line, or its job has no `source_ts` | reported separately; no timestamp is invented |

No record is counted twice, and the nine classes sum to the number of posted records (checked in the tests).
A duplicate never credits a target and never changes the last logged subject. Unscored records do not change
the last logged subject either.

### 5.1 Multi-person frames are ambiguous, not per-subject evidence (D19, OPEN-1/OPEN-2)

The record schema (`templates/description_schema.json`) carries one object per visible person with no box and
no identity, so in a frame with several annotated people nothing in the output says which record is which
person. Assigning "record 0" to the labelled main subject would be an invented identity. Therefore:

- every record from a frame with `people_present > 1` is `unscored_ambiguous_multi_person`, with the frame's
 people count and subjects attached;
- a record **beyond** the number of people present is a count, not an identity claim, so it is a definite
 `false` record **where the count is declared exact** and `unscored_overcount_unknown_people_count`
 otherwise (D24);
- a target whose **only** evidence is such a record is **ambiguous**: it leaves the definite novelty-recall
 denominator and is reported with `targets_ambiguous_excluded`, never credited and never counted as a miss;
- a target that *also* has a frame holding it alone stays **in** the denominator and is judged on that
 frame: a single-person frame answers "was this person logged?" with no identity at all, so one
 unattributable record from a crowded moment of the same passage may not erase a clean missed opportunity.
 Such targets are counted in `recall.ambiguity.targets_with_ambiguous_and_definite_evidence`, their
 ambiguous records stay unscored, and the miss reason is taken from the single-person frames only;
- a multi-person frame that posted *no* record is still a definite miss (`empty_output_on_person_frame`):
 nobody was logged, which needs no identity to establish;
- ambiguous records do not change the last-logged subject, so a later definite record is judged against the
 last *definite* one. This is stated as a limitation of the duplicate chain.
- crowded streams therefore report a **count-based diagnostic** (`crowded_diagnostic`): multi-person frames,
 and how many posted fewer, more or exactly as many records as there were annotated people.

Because ambiguous records are unscored, the duplicate and false counts of a crowded stream are a **lower
bound**; the report says so and refuses threshold certification.

## 6. Two recall metrics with separate denominators (D05, D06, D18, OPEN-3/OPEN-6)

| Metric | Numerator | Denominator | Question it answers |
|---|---|---|---|
| `passage_entry_recall` | eligible annotated passages during which at least one record was captured (any class) | eligible annotated passages | "was anything logged while this person walked through?" |
| `novelty_target_recall` (**primary**, fills the `entry_recall` column) | definitely scorable eligible targets with a hit | definitely scorable eligible targets (ambiguous-only excluded) | "did each *new* person produce exactly one record?" |
| `*_sampled` variants | as above | restricted to passages/targets with at least one captured frame | separates sampling misses from model misses |

Correct behaviour on the worked examples:

| Stream | Passages | Targets | Correct output | `passage_entry_recall` | `novelty_target_recall` | Duplicates |
|---|---|---|---|---|---|---|
| A-A | 2 | 1 | one record | 2/2 if both passages are logged | 1/1 | 1 (the second record) |
| A-B-A | 3 | 3 | three records | 3/3 | 3/3 | 0 |
| A-B-A, B missed | 3 | 3 | A, (B), A | 2/3 | 1/3 | 1 (second A is a consecutive duplicate) |

- Breakdown by target kind (consecutive repeat vs single event), each with its own counts.
- Every uncredited definite target is itemised by the first matching reason in this order:
 `not_sampled`, `logged_only_as_duplicate`, `job_pending_or_unposted`, `evidence_write_error`,
 `request_failure`, `malformed_output`, `unrecognised_job_status`, `empty_output_on_person_frame`,
 `no_record_for_visible_subject`. Undetected passages are listed separately with whether they were sampled.

A run that logs nothing has recall **0.0** whenever at least one eligible target exists, and is never
rewarded for its zero false records. Recall is `null` (with counts and a reason) only when the denominator
itself is undefined — no eligible target, or every eligible target ambiguous (D07/D19).

## 7. Duplicate and false rates per footage hour (D11, OPEN-4)

Denominator = observed **source footage** seconds:

- the full `duration_s` when the run completed and the source reached the end of the stream;
- otherwise the largest captured `source_ts`, flagged `footage_partial: true` with the run status;
- otherwise `null`, and the hourly rates are `null` with a reason while the raw counts stand.

Exposure is **capped at the declared `duration_s`** and can never exceed it (D20). A captured `source_ts`
beyond the stream now blocks scoring (§1.2), and if one ever reaches this computation the cap plus its
reason keeps the footage-hour denominator — and therefore the Poisson bound — inside the footage that
actually exists.

This is **source coverage**, never wall-clock or drain time: a run that spends hours draining its queue has
not observed more footage. The `exposure` block carries the first and last captured `source_ts`, the stream
duration and the declared observation window so the bound is checkable.

A record belongs to the footage second of its captured frame, so posting during the drain window does not
change the denominator; drain completion is reported separately. Footage under 30 minutes sets
`low_duration: true`.

### 7.1 Thresholds are reported, never certified (D20, OPEN-7)

Zero errors in a few minutes of footage say almost nothing about an hourly limit. For each of the duplicate
and false counts the `thresholds` block reports the observed count, the observed rate, and the **exact
one-sided 95 % upper limit** for a homogeneous Poisson process,

```
P(X <= k | rate * hours) = 0.05 (k = 0 gives rate = -ln(0.05)/hours ~ 2.9957/hours)
```

with its assumptions (independent errors, uniform exposure over the observed footage) and
`upper_bound_below_threshold` against the benchmark's 2 per footage hour. `acceptance.certified` is **false**
whenever the policy is candidate, the labels are unofficial, the exposure is partial, the run is incomplete
or censored, ambiguous records make the counts a lower bound, or the stream is unannotated — and the reasons
are listed. The evaluator never writes "pass" or "accepted". Where no count or no exposure exists, the bound
is `null` with `uncertainty: "not estimated"`, never 0 per hour.

## 8. Entry-to-post delay (D12)

For each credited target: `entry_to_post_s = post_mono − entry_mono` of the crediting record, decomposed into
`entry_to_capture_s` (sampling wait), `capture_to_enqueue_s`, `queue_wait_s`, `service_s` and
`post_write_s`; `capture_to_post_s` is reported too. Queue delay is part of the figure, never excluded.
p50/p95/min/max/mean with `n`, plus every measured row. Percentiles are **nearest rank**: p<sub>p</sub> is
the sorted value at 1-based rank ⌈p·n/100⌉ (p50 of two samples is the smaller one; p95 of 20 samples is
the 19th), never an interpolated value. (An earlier implementation used `round(p·n/100 + 0.5)` and
Python's round-half-to-even, so the p50 of two samples was the larger one; that was corrected in place.)

Targets without a finalized hit are **censored** and listed with their reason (missed, pending, failed,
malformed); they are never averaged away or replaced by a default. A run at a replay speed other than 1×
keeps its measured distribution but sets `reportable_at_1x: false`, and the `time_to_post_*` summary columns
stay empty with that reason.

## 9. Attribute accuracy, hallucination and coverage (D09, D10, OPEN-2)

Scored on **hit** records only; duplicates, false records, ambiguous multi-person records and unscored
records are counted as exclusions with their reasons.

The label key is an **exact composite key** (D17): `subject_id × view × recording_day` by default, or exactly
the fields the release declares in `key_fields` (which must be supported, unique and include `subject_id`).
There is no fallback: a label for another view, another recording day or another subject is never used, and a
key that does not exist is a coverage gap (`label_key_resolution: missing`), not a model error. When the
event itself lacks a declared key field the resolution is `key_fields_missing_on_event`. The key is taken
from the passage visible in *that* captured frame, because clothing can differ between recording days and one
A-A target can span two keys. A duplicate or contradictory label key blocks scoring rather than letting the
first row win.

Label value classes, following `docs/annotation_guidance.md`:

| Label value | Effect |
|---|---|
| a concrete value, including `none`/`absent` | scorable: the right answer |
| `unknown` (in view, cannot be judged) | leaves the accuracy denominator; counted in coverage |
| `not_visible` (not in view at all) | leaves the accuracy denominator; counted in coverage |

Metrics per attribute and aggregated, each with counts:

- `accuracy_strict` (**primary**) = exact matches ÷ scorable pairs. A model `unknown`/`not_visible` on a
 scorable pair counts as wrong, so abstention cannot buy accuracy.
- `accuracy_on_asserted` = exact matches ÷ pairs where the model asserted a concrete value, reported with
 `abstention_rate`.
- `hallucination_rate` = assertions ÷ pairs annotated `absent`/`none`, over `outerwear`, `bag` and `glasses`.
 Colours have no absent value and are excluded with that reason (D10).
- `asserted_when_not_visible_rate` = concrete model values ÷ pairs annotated `not_visible`, reported
 separately from hallucination.
- Coverage = scorable pairs ÷ **every schema attribute of every evaluated record** (D25), with `unknown`,
 `not_visible`, missing label field, missing model field and out-of-schema model value counted
 individually. A release that simply omits an attribute therefore lowers coverage instead of reading as
 100 %; `label_attributes_incomplete` names the omitted attributes as a note. To state that a labeller
 could not judge an attribute, use `unknown`/`not_visible` — that is a labelled answer, not an omission.

Strict comparison, no repair (D08): `gray` is not `grey`, `"black, white"` is one wrong value, and a
non-string value is counted as out-of-schema. The schema-violating record still counts as the hit for its
target; the violation is evidence about the model, not a reason to drop or fix the record.

## 10. Model output validity and run completeness

`parse_status` counts straight from `jobs.jsonl`: `ok`, `ok_schema_violation`, `truncated`, `no_json`,
`invalid_json`, `bad_response`, `request_error`, `watchdog_cancelled`, `worker_error`,
`input_integrity_error`, `stopped_in_flight` and `evidence_write_error` (the persistence failure the
reliability fixes introduce). Malformed/truncated/failed jobs stay visible and
become the miss reason for any subject they sampled.

A status outside that agreed set is **not** guessed: it is counted in `unrecognised_parse_statuses`, becomes
the miss reason `unrecognised_job_status`, appears as a non-blocking input problem and blocks official use
until the integration owner maps it (D21). The same applies to missing raw request/response evidence: the
`raw_evidence` block reports whether every job has its saved exchange, and missing evidence blocks official
use regardless of how the metrics look.

Empty answers (`{"people": []}`) are split: `empty_answer_with_person_present` (a missed opportunity) and
`empty_answer_with_no_person` (a correct abstention on an empty frame).

Run completeness from the finalized manifest: completion status, termination reason, stream/drain end
reasons, `drain_complete` (`drain_end_reason == queue_empty` and `pending == 0`), accounting and its check
flag, jobs with no post time, censored jobs, and `report_completeness: complete | partial` with the reasons.
A partial run is still scored; the report says so, and the limitations list repeats it.

### 10.1 Pending description jobs are attributed from the run's own references (D22)

`pending` counts the descriptions a stopped run still owed, but a count cannot say *which* footage they
covered, and a queued job writes no `jobs.jsonl` line at all. Without that information a passage that was
captured and still queued is indistinguishable from a passage the 30 s interval never sampled, which would
blame the sampling policy for a drain that was cut short.

The scheduler therefore publishes `run_manifest.pending_jobs` (contract `IF-04.pending_jobs`, version
`1.0.0`): `{contract, version, states, counts, pending_declared, reconciles_with_accounting, problems,
jobs[]}`, one entry per accepted job with no committed terminal job line, carrying `job_id`, `frame_id`,
`source_id`, `source_ts`, `capture_mono`, `capture_wall`, `enqueue_mono`, `start_mono` (when the worker had
already taken it), `state` (`queued` | `in_flight` | `stopped`) and `jobs_line_written`. It is source
metadata only: no image bytes and no model output, so a pending reference can never become posted output,
a hit, a duplicate, a false record or an attribute sample.

How it is used:

- a target whose visible window contains a pending reference and no completed job is a **censored miss**:
 `job_pending_or_unposted` (`queued`/`in_flight`) or `censored_stopped_in_flight` (`stopped`, which also
 has a censored `jobs.jsonl` row - it is cross-referenced by `job_id`, never counted twice);
- such a target stays in the primary all-targets recall denominator (a miss is a miss, OPEN-3) and is
 **excluded** from the sampled-target denominator, where it would read as a model failure;
 `recall.pending_jobs` reports how many targets this applies to;
- a reference that contradicts the rest of the bundle **blocks** scoring: an unsupported contract version,
 a duplicate or missing `job_id`, a non-finite/negative timestamp, an unknown `state`, or a reference for
 a job that already posted a record (`pending_job_contradicts_record`);
- a run that reports pending jobs but no references yields the miss reason
 `pending_attribution_unknown`, the `pending_jobs_attribution_unknown` official-use blocker and an
 explicit incompleteness reason - never a fabricated `not_sampled`;
- a run whose own `reconciles_with_accounting` is `false` keeps its numbers but gains the
 `pending_jobs_unreconciled` blocker.

## 11. Ordinary and crowded stress results (D13)

Each run is scored against its own stream and carries that stream's class. `python -m evaluation merge`
aggregates per class and sets `pooled: null` with the reason; there is no code path that mixes an ordinary
stream with a crowded stress stream, and an `unclassified` stream is never silently treated as ordinary.

A `run_id` may appear **once** in an aggregate: the same report supplied twice (a copied file, a shell glob)
is counted once and listed in `duplicate_reports_ignored`, together with `reports_given` and
`reports_aggregated`. Otherwise both the error counts and the exposure of that run would double, and the
rates would look unchanged while the counts behind them were wrong.

## 12. Decisions and open questions

| ID | Decision |
|---|---|
| D01 | Maximal consecutive-subject novelty targets; one record expected per target (A-A = 1, A-B-A = 3). |
| D02 | Match on the captured source frame, never on the scene at post time. |
| D03 | Duplicate adjacency is posted-log order; a missed B still leaves the emitted A-A pair a consecutive duplicate. |
| D04 | Precedence false → duplicate → hit, exactly one class per record, with explicit unscored classes. |
| D05 | Two stated recall denominators (all eligible targets, sampled targets) and itemised miss reasons. |
| D06 | Empty output with opportunities is recall 0; no-output runs are never rewarded. |
| D07 | Undefined denominator → null with counts and a reason, never 0 and never perfect. |
| D08 | Invalid/malformed/schema-violating output is compared as written; nothing is repaired. |
| D09 | Strict accuracy is primary; asserted-only accuracy and abstention rate are reported beside it. |
| D10 | Hallucination over absent/none annotations; not_visible assertions reported separately; colours excluded. |
| D11 | Error rates per observed source-footage hour, with partial and low-duration flags. |
| D12 | Source/capture/queue/post/observation/drain clocks stay distinct; delay includes sampling and queue wait; non-1× is not a 1× figure. |
| D13 | Ordinary and crowded stress results are never pooled. |
| D14 | Missing labels stay missing: coverage gaps, not absence of people and not model errors. |
| D15 | A stream with no annotated events cannot support false/duplicate scoring: its records are unscored and the rates are null. An unannotated frame is not an empty scene. |
| D16 | Evidence is validated strictly before scoring; blocking problems produce a blocked report with codes and no headline metric. A missing jobs/records file is never a zero-output run; a present empty file is. |
| D17 | Attribute labels are looked up by an exact composite key (declared `key_fields`); no fallback across views, days or subjects; duplicate/contradictory keys, unsupported key fields, out-of-schema values and a missing `labels_version` block scoring; the release status is recorded, never assumed. |
| D18 | Passage entry recall and novelty target recall are reported separately with their own denominators and definitions. |
| D19 | Multi-person frames are ambiguous: their records are unscored, their targets leave the definite denominator, over-reporting stays a definite false record, and crowded streams get a count-based diagnostic. |
| D20 | Exposure (observed source coverage), observed rate and an exact one-sided 95 % Poisson upper bound are reported; certification is refused while the policy is candidate or the run is partial/censored/ambiguous. |
| D21 | Missing raw request/response evidence, `evidence_write_error` jobs and unrecognised job statuses block official use independently of the metric values. |
| D22 | Pending description jobs are attributed from the run's own frame-level references (`IF-04.pending_jobs`): a captured-but-unfinished job is a censored miss, never a sampling miss and never posted output; contradictory references block scoring; a run with pending jobs and no references is `pending_attribution_unknown`, not `not_sampled` (§10.1). |
| D23 | The persisted evidence is cross-validated against the scored stream before any metric exists: a captured `source_ts` outside the stream, a job/record naming another source, a frame reference whose index or time disagrees, a record contradicting its job, a job line claiming more posted records than exist, and a missing `replay_speed`/`stream_id` all block scoring. The model-input hash is compared with the declared source frame hash as a note only, because a cropped input legitimately differs (§1.2). |
| D24 | A people count is exact only where the annotation says so. `second_person_intervals` are presence-only: overlapping intervals of one event are merged into one anonymous person and no identity is invented; an over-count is a definite false record only when the stream declares `people_count_exact: true`, otherwise it is `unscored_overcount_unknown_people_count`. A frame containing an excluded passage never yields a definite false record (OPEN-5). |
| D25 | Attribute coverage counts every schema attribute of every evaluated record as an opportunity: an incomplete label release is a coverage gap, never 100 % coverage. |

Open questions that need a teammate decision before any official score (defaults are implemented and
reported, and a different decision changes the counts):

| ID | Question | Implemented default | Needs |
|---|---|---|---|
| OPEN-1 | How is a frame with a labelled subject plus an unlabelled second person scored, given that records carry no identity? | not per person: all its records are `unscored_ambiguous_multi_person` and the target leaves the definite denominator; only over-reporting beyond the people present stays a definite false record (D19) | /; ChokePoint labels only the person nearest the camera and the schema has no box |
| OPEN-2 | Is a count-based crowded diagnostic the accepted stress metric, since per-subject recall is unprovable there? | yes: people-present vs records-posted counts, ambiguous record counts and definite over-reporting, kept separate from ordinary streams | stress annotation and a team decision on what the stress number means |
| OPEN-3 | Is a sampling miss part of the headline recall? | yes; the sampled variants are reported next to it | team agreement before baseline comparisons |
| OPEN-4 | Do records posted during the drain count against the stream's footage hour? | yes, by their captured frame; drain completion is reported separately | team confirmation |
| OPEN-5 | How are records on an excluded/unusable passage treated? | `unscored_ineligible_target`: counted, never a hit, never a false record | exclusion list and human QA |
| OPEN-6 | Which figure is the headline "entry recall", the passage one or the novelty one? | both are reported; the novelty figure fills the `entry_recall` summary column | team agreement before the baseline table is published |
| OPEN-7 | Is the exact one-sided 95 % Poisson upper bound the agreed way to report hourly limits from short footage? | reported as `poisson95_upper_per_hour` with its assumptions; acceptance is never claimed from it | team agreement; the alternative is counts and exposure only |

## 13. Worked examples

Each example is a committed fixture in `tests/fixtures/evaluation/`; the expected numbers below are the ones
the tests assert. All use replay speed 1× with `capture_mono = 1000 + source_ts`,
`enqueue = capture + 0.01`, `post = end + 0.01`.

### Example 1 (A-A)

Stream `fx_aa`, 240 s. Subject 0015 passes at 30–40 s and again at 100–110 s; frames are captured at 35 s and
105 s and both produce a record; a third job at 215 s answers with an empty array on a gap frame.

One target, two passages. The 35 s record is the **hit**; the 105 s record is a **duplicate**
(`target_already_logged`). Novelty target recall 1/1 = 1.0 and passage entry recall **2/2** — the two
denominators of D18 on the same stream. Duplicates 1 → 15.0 per footage hour over 240 s of footage
(low-duration; the 95 % upper bound is far above the 2/h limit, so nothing is certified). False records 0,
with a zero-event upper bound of −ln(0.05)/0.0667 h ≈ 44.9/h, which is exactly why short footage cannot
certify the limit. Entry-to-post of the hit = 1040.03 − (1035.0 − 5.0) = **10.03 s**,
of which 5.0 s is the sampling wait and 0.01 s the queue wait. The empty answer on the gap frame is a
correct abstention, not a miss. With perfect attributes: accuracy 5/5, hallucination 0/3.

### Example 2 (A-B-A)

Stream `fx_aba`, 300 s. 0015 at 30–40 s, 0021 at 100–110 s, 0015 again at 170–180 s, all three sampled and
logged. **Three** targets, three hits, zero duplicates, recall 3/3 = 1.0.

Attributes: 0021's `lower_colour` label is `unknown`, so that pair leaves the denominator; the model answers
`unknown` for 0021's glasses where the label is `absent`, which is wrong strictly and excluded from the
asserted-only figure. Aggregate accuracy 12/14 = 0.857143, accuracy on asserted 12/13 = 0.923077, abstention
rate 1/14, coverage 14/15, hallucination 0/7.

If B's record posts *after* the second A's record, the log reads A, A, B: the second A is then the duplicate
and B is still a hit (D03).

### Example 3 (A-B-A with B missed)

Stream `fx_aba_missed_b`, 300 s, same three passages, but no frame is captured during B. The log contains two
records for 0015. The first is a hit; the second is a **duplicate** (`consecutive_duplicate_subject`) because
B was never logged — the emitted A-A pair is a consecutive duplicate even though the stream was A-B-A.

Novelty target recall 1/3 = 0.333333 (misses: `not_sampled` 1 for B, `logged_only_as_duplicate` 1 for the
second A); over sampled targets 1/2 = 0.5; passage entry recall **2/3 = 0.666667**, with B listed in
`undetected_passages` and marked `sampled: false`. Duplicates 1 → 12.0 per footage hour. Delay measured for
one target, two entries censored.

### Example 4 (delayed posting)

Stream `fx_delayed`, 300 s. 0015 passes at 30–40 s and is captured at 35 s, but the description posts at
monotonic 1155.0 — exactly while 0021 is walking through (stream second 155). 0021's own frame is captured at
155 s and posts at 1160.03.

Both records are hits for their own subjects: the delayed record is matched to 0015 from its captured frame,
**not** to 0021 who is in view at post time. Recall 2/2, duplicates 0, false 0. Entry-to-post 125.0 s and
10.03 s (by nearest rank over two samples p50 is 10.03 s, rank ⌈0.5·2⌉ = 1, and p95 is 125.0 s,
rank ⌈0.95·2⌉ = 2); the 125 s includes the service time of a slow
request, and a variant of this fixture moves 65 s of it into the queue wait to show the decomposition adding
up exactly.

### Example 5 (empty gaps, hard negatives, empty answers)

Stream `fx_false_empty`, 240 s, one passage at 30–40 s, a synthetic hard negative at 60–65 s.

- a record from the 5 s gap frame → **false** (`no_annotated_person_in_captured_frame`)
- a record from the 62 s hard negative → **false** (`hard_negative_segment`)
- the 35 s frame of the only subject answers `{"people": []}` → the target is missed
 (`empty_output_on_person_frame`), so recall is **0.0** over one opportunity, not perfect
- a 215 s gap frame answers empty → correct abstention
- a record whose job line is missing → **orphan**, reported with "post time unknown", no guessed timestamp

False records 2 → 30.0 per footage hour. Attribute accuracy is `null` (no hit record) with its reason, not 0.

### Example 6 (second visible person, extra record, excluded passage)

Stream `fx_second_person`, 300 s, declaring `people_count_exact: true` (the fixture states its scene
completely). The passage at 30–40 s declares a second person visible 33–38 s, and the model posts three
records for the 35 s frame. A second passage at 100–110 s is marked `eligible: false` (unusable per the
human passage check) and also gets a record.

`people_present = 2` and the records carry no identity, so records 0 and 1 are both
**unscored_ambiguous_multi_person** (D19) and record 2 is a definite **false** record
(`extra_record_beyond_people_present_in_captured_frame`) — definite *because* the count is declared exact;
without that declaration it would be `unscored_overcount_unknown_people_count` and the false count would be
0 (D24). The record on the excluded passage → **unscored_ineligible_target**: not a hit, not a false
record, and this holds even if it over-counts, because the check runs before any count-based rule (OPEN-5).

Novelty target recall is therefore `null` (0 definitely scorable targets, 1 ambiguous excluded) — the
evaluator does not claim subject 0015 was logged, because nothing in the output says which record is theirs.
Passage entry recall is **1/1**: something *was* logged while they walked through. False records 1 →
12.0 per footage hour, and the crowded diagnostic records one frame with more records than people. Attribute
accuracy is `null`.

### Example 7 (malformed/truncated output, failed request, incomplete run)

Stream `fx_malformed`, 300 s, four subjects, four jobs, no records: `truncated` (finish reason `length`),
`no_json`, `request_error` and one job `stopped_in_flight` with no post time. The run manifest says
`incomplete`, `drain_end_reason: wall_limit`, one pending job.

Recall 0/4 = 0.0 with misses `malformed_output` 2, `request_failure` 1, `job_pending_or_unposted` 1. The
invalid outputs stay counted by status; nothing is repaired. All four entries are censored for delay, so
`time_to_post_*` is empty with that reason rather than an optimistic number. Observed footage is the last
captured frame (245 s, `footage_partial: true`). `report_completeness: partial`, `drain_complete: false`.
No labels are supplied, so attribute metrics are absent rather than zero.

### Example 8 (schema-violating record is scored as written)

Stream `fx_schema_violation`, 240 s. The model writes `upper_colour: "gray"`, `lower_colour: "black, white"`
and `glasses: "present"` where the annotation says `grey`, `black` and `absent`.

The record is still the **hit** for its target (recall 1/1) and keeps `parse_status: ok_schema_violation`
with `schema_valid: false`. Accuracy 2/5 = 0.4: `gray` is not repaired into `grey`. The glasses claim is a
hallucination: 1/3 = 0.333333 over the three pairs annotated absent/none.

### Example 9 (unknown / not_visible / absent labels)

Stream `fx_visibility`, 240 s. Labels: `upper_colour blue`, `lower_colour not_visible`,
`outerwear unknown`, `bag absent`, `glasses not_visible`. The model answers `blue`, `black`, `jacket`,
`present`, `present`.

Scorable pairs: upper (correct) and bag (wrong) → accuracy 1/2 = 0.5, coverage 2/5 = 0.4 with one `unknown`
and two `not_visible` pairs. Hallucination 1/1 (the claimed bag). Asserted-when-not-visible 2/2, reported
separately from hallucination. The hidden attributes never count as model errors in the accuracy figure.

### Example 10 (crowded stress stream stays separate)

Stream `fx_crowded`, 180 s, `stream_class: crowded_stress`: 0015 visible 30–50 s and 0021 visible 40–60 s,
one captured frame at 45 s with two records.

Neither target is credited: both records are **unscored_ambiguous_multi_person**, both targets are
ambiguous-excluded, and novelty target recall is `null` over 0 definitely scorable targets. What the stress
stream does report is the **count-based diagnostic** — one multi-person frame, two people annotated, two
records posted, `frames_with_matching_count: 1` — plus passage entry recall **2/2** and attribute accuracy
`null`. Merging this report with Example 1 produces two separate class blocks with `pooled: null`; the
crowded block carries its ambiguous counts so nobody reads its recall as a model result.

### Example 11 (a run that logs nothing)

Stream `fx_no_records`, 240 s, two subjects, both sampled, both answered with an empty array.

Entry recall **0.0** over 2 targets (`empty_output_on_person_frame` 2). Duplicates 0 and false records 0 are
measured zeros, reported next to the zero recall and the two censored entries so the run cannot read as a
clean result. Attribute accuracy and hallucination are `null` (no hit record).

### Example 12 (an unannotated stream cannot produce false records)

Stream `fx_unannotated`, 120 s, no `events` and no `annotation_complete` flag — the shape of the supplied
campus dry-run stream, whose note says a volunteer was visible "around 88–106 s" but which carries no
annotated ground truth. One frame produces a record, another answers empty.

The record is **`unscored_unannotated_stream`**, not a false record: nobody has stated who was in front of
the camera, so calling it false would invent ground truth (D15). `duplicate_records`, `false_records` and
both hourly rates are `null` with that reason; entry recall is `null` because there is no target. The empty
answer is counted as `empty_answer_with_unknown_frame_contents`, not as a correct abstention. Setting
`annotation_complete: true` (a genuinely person-free background stream) turns the same record into one false
record at 30.0 per footage hour while recall stays `null`.

This is the behaviour of the evaluator on the real supplied diagnostic run, which the test suite checks
directly.

### Example 13 (evidence that cannot be scored)

Not a fixture file but a tested path: take Example 1 and delete `jobs.jsonl`, or corrupt a timestamp, or
duplicate a `record_id`, or give the label release two rows for the same key. The loader raises before any
metric is computed and the CLI writes

```json
{"report_status": "blocked",
 "blocked": {"blocking_codes": ["evidence_file_missing"], "problems": [{"code": "...", "where": "...'"}]},
 "quality_summary_fields": {"entry_recall": null, "false_records": null, "...": null},
 "official_use": {"blocked": true}}
```

with exit status 2. `metrics_collector` refuses to merge a blocked report, so a corrupted run can never
appear in `metrics_summary.csv` as a plausible row. A *present but empty* `records.jsonl` is the opposite
case: a real zero-output run, scored as recall 0 over its opportunities.

## 14. Running it

From the repository root:

```bash
PYTHONPATH=src python3 -m evaluation score \
 --run results/<run_id> \
 --stream data/manifests/streams/<stream_id>.json \
 --labels data/manifests/attributes_v1.json \
 --out results/<run_id>/quality_report.json
```

Explicit files instead of a directory, and a declared class for a stream manifest that has none:

```bash
PYTHONPATH=src python3 -m evaluation score \
 --run-manifest results/<run_id>/run_manifest.json \
 --jobs results/<run_id>/jobs.jsonl --records results/<run_id>/records.jsonl \
 --stream <stream.json> --stream-class crowded_stress --out <report.json>
```

Per-class aggregation over several runs:

```bash
PYTHONPATH=src python3 -m evaluation merge --report a.json --report b.json --out suite_quality.json
```

`python3 src/evaluation/cli.py ...` works without `PYTHONPATH`, and `PYTHONPATH=src python3 -m evaluator ...`
is the adapter named in `docs/metrics.md`. When `results/<run_id>/quality_report.json` exists,
`python3 run.py summarize results/<run_id>` fills the quality columns of `metrics_summary.csv` from it (same
run only) and keeps the evaluator's reason for every metric it reports as null.
