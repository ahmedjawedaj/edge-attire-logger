"""Score posted records against stream events and attribute labels (EVAL-02, policy in policy.py).

Order of work, so each number keeps its denominator:
  1. novelty targets      maximal runs of consecutive same-subject events (A-A = 1, A-B-A = 3)
  2. frame context        which annotated people are visible in the *captured* source frame of a job
  3. record classes       false -> duplicate -> hit in posted-log order, plus the explicit unscored classes
  4. metrics              recall with two denominators, footage-hour error rates, entry-to-post delay,
                          attribute accuracy/hallucination/coverage, output validity, run completeness

Clocks stay distinct: `source_ts` (stream seconds), `capture_mono`/`enqueue_mono`/`start_mono`/`end_mono`/
`post_mono` (host monotonic) and the manifest's observation/drain windows. Delays are never guessed: a
missing timestamp makes the entry censored with a reason.
"""
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import policy


# ---- novelty targets ------------------------------------------------------------------------------
@dataclass
class Target:
    index: int
    subject_id: str
    events: list
    eligible: bool
    ineligible_reason: str = None
    hit_record_id: str = None
    duplicate_record_ids: list = field(default_factory=list)
    ambiguous_record_ids: list = field(default_factory=list)
    sampled_job_ids: list = field(default_factory=list)
    #: sampled jobs whose captured frame holds this target and nobody else: the only frames on which a
    #: record (or its absence) can be attributed to this subject without an identity (policy D19)
    definite_sampled_job_ids: list = field(default_factory=list)
    #: jobs that captured this target but never completed (IF-04.pending_jobs, policy D22); they are not
    #: in `sampled_job_ids`, because a censored job is neither a sampling miss nor a model miss
    pending_job_ids: list = field(default_factory=list)
    pending_job_states: list = field(default_factory=list)
    miss_reason: str = None

    @property
    def entry_t(self):
        return self.events[0].entry_t

    @property
    def exit_t(self):
        return max(e.exit_t for e in self.events)

    @property
    def patterns(self):
        return [e.pattern for e in self.events]

    def visible_at(self, t):
        return any(e.visible_at(t) for e in self.events)

    @property
    def ambiguous_only(self):
        """Every piece of evidence about this target is unattributable (policy D19).

        An ambiguous record removes the target from the definite denominator only when the run never
        captured it alone. If a single-person frame of the same passage exists, that frame answers the
        question "was this person logged?" without any identity, so the target stays scorable and a
        clean empty answer there stays a visible miss.
        """
        return (self.hit_record_id is None and bool(self.ambiguous_record_ids)
                and not self.definite_sampled_job_ids)

    def describe(self):
        return {"target_index": self.index, "subject_id": self.subject_id,
                "event_ids": [e.event_id for e in self.events], "n_events": len(self.events),
                "entry_t": self.entry_t, "exit_t": self.exit_t, "patterns": self.patterns,
                "eligible": self.eligible, "ineligible_reason": self.ineligible_reason,
                "sampled_job_ids": self.sampled_job_ids,
                "definite_sampled_job_ids": self.definite_sampled_job_ids,
                "pending_job_ids": self.pending_job_ids,
                "pending_job_states": self.pending_job_states, "hit_record_id": self.hit_record_id,
                "duplicate_record_ids": self.duplicate_record_ids,
                "ambiguous_record_ids": self.ambiguous_record_ids,
                "definitely_scorable": not self.ambiguous_only, "miss_reason": self.miss_reason}


def build_targets(events):
    """Group stream events into maximal consecutive-subject novelty targets (policy D01)."""
    targets = []
    for event in events:
        if targets and targets[-1].subject_id == event.subject_id:
            targets[-1].events.append(event)
            if not event.eligible:
                targets[-1].eligible = False
                targets[-1].ineligible_reason = (targets[-1].ineligible_reason
                                                 or event.ineligible_reason or "event marked ineligible")
            continue
        targets.append(Target(index=len(targets), subject_id=event.subject_id, events=[event],
                              eligible=event.eligible,
                              ineligible_reason=None if event.eligible
                              else (event.ineligible_reason or "event marked ineligible")))
    return targets


# ---- jobs and their captured frames ---------------------------------------------------------------
def job_index(jobs):
    """{job_id: job}; duplicate job ids are reported rather than overwritten."""
    index, conflicts = {}, []
    for job in jobs:
        jid = job.get("job_id")
        if jid is None:
            conflicts.append("job line without job_id")
            continue
        if jid in index:
            conflicts.append(f"duplicate job_id {jid}")
            continue
        index[jid] = job
    return index, conflicts


def mark_pending_jobs(run, targets):
    """Attach the run's pending-job references to the targets whose footage they captured (policy D22).

    A reference says a frame was captured and queued, never that anything was posted: it only moves an
    uncredited target out of `not_sampled` into a censored miss reason. A job that already has its
    (censored) `jobs.jsonl` row stays in `sampled_job_ids` too; the loader has blocked any reference that
    contradicts a posted record, so nothing is counted twice.
    """
    for entry in getattr(run, "pending_jobs", []) or []:
        ts = entry.get("source_ts")
        if not isinstance(ts, (int, float)) or isinstance(ts, bool):
            continue
        for target in targets:
            if target.visible_at(ts):
                target.pending_job_ids.append(entry.get("job_id"))
                target.pending_job_states.append(entry.get("state"))


def frame_context(stream, targets, source_ts):
    """Who is annotated as visible in the frame captured at `source_ts` (policy D02)."""
    present = [t for t in targets if t.visible_at(source_ts)]
    others = [o for o in stream.others if o.visible_at(source_ts)]
    return {"targets": present, "others": others, "segment": stream.segment_at(source_ts),
            "capacity": len(present) + len(others)}


def _post_key(job):
    """Posted-log order: post time, then job id and record index (policy D03)."""
    post = job.get("post_mono")
    return (0, post) if isinstance(post, (int, float)) else (1, float("inf"))


# ---- record classification ------------------------------------------------------------------------
def classify_records(run, stream, targets):
    """Assign every posted record exactly one class in posted-log order. Returns (rows, summary)."""
    jobs_by_id, conflicts = job_index(run.jobs)
    rows, orphans = [], []
    for record in run.records:
        job = jobs_by_id.get(record.get("job_id"))
        if job is None:
            orphans.append({"record_id": record.get("record_id"), "job_id": record.get("job_id"),
                            "reason": "no job line for this record: post time unknown, not classified"})
            continue
        rows.append({"record": record, "job": job})
    rows.sort(key=lambda r: (_post_key(r["job"]), str(r["job"].get("job_id")),
                             r["record"].get("person_index") or 0))

    # Mark which targets were sampled at all (a captured job frame inside the visible window), and which
    # of those frames hold that target alone - the frames on which its absence is still provable (D19).
    for job in run.jobs:
        ts = job.get("source_ts")
        if not isinstance(ts, (int, float)):
            continue
        ctx = frame_context(stream, targets, ts)
        for target in targets:
            if target.visible_at(ts):
                target.sampled_job_ids.append(job.get("job_id"))
                if ctx["capacity"] == 1 and ctx["targets"] == [target]:
                    target.definite_sampled_job_ids.append(job.get("job_id"))
    mark_pending_jobs(run, targets)

    last_logged_subject = None
    classified, by_class = [], {cls: 0 for cls in policy.RECORD_CLASSES}
    per_job_slots = {}
    passage_records = {event.event_id: [] for event in stream.events}
    multi_person_frames = {}
    for row in rows:
        record, job = row["record"], row["job"]
        ts = job.get("source_ts")
        entry = {"record_id": record.get("record_id"), "job_id": job.get("job_id"),
                 "person_index": record.get("person_index"), "source_ts": ts,
                 "post_mono": job.get("post_mono"), "parse_status": record.get("parse_status"),
                 "schema_valid": record.get("schema_valid"), "subject_id": None, "target_index": None,
                 "class": None, "reason": None}
        if not isinstance(ts, (int, float)):
            entry.update({"class": "orphan", "reason": "job has no source_ts: cannot match a captured frame"})
            classified.append(entry)
            by_class["orphan"] += 1
            continue
        ctx = frame_context(stream, targets, ts)
        slot = per_job_slots.setdefault(job.get("job_id"), 0)
        per_job_slots[job.get("job_id")] = slot + 1
        entry["frame"] = {"segment": ctx["segment"], "people_present": ctx["capacity"],
                          "labelled_subjects": [t.subject_id for t in ctx["targets"]],
                          "unlabelled_people": len(ctx["others"])}
        if stream.annotation_complete:
            for event in stream.events:
                if event.visible_at(ts):
                    passage_records[event.event_id].append(entry["record_id"])
        if ctx["capacity"] > 1:
            multi_person_frames[job.get("job_id")] = multi_person_frames.get(job.get("job_id"), 0) + 1

        if not stream.annotation_complete:
            entry.update({"class": "unscored_unannotated_stream",
                          "reason": f"stream is not annotated ({stream.annotation_basis}): an unannotated "
                                    "frame is not an empty scene, so this record is neither a hit nor a "
                                    "false record (policy D15)"})
            entry["frame"]["people_present"] = None
        elif ctx["capacity"] == 0:
            entry.update({"class": "false",
                          "reason": ("hard_negative_segment" if ctx["segment"] == "hard_negative_synthetic"
                                     else "no_annotated_person_in_captured_frame")})
        elif any(not t.eligible for t in ctx["targets"]):
            # An excluded passage is usually excluded because its annotation cannot be trusted, so
            # nothing derived from its people count may become a definite false record (OPEN-5, D24).
            ineligible = next(t for t in ctx["targets"] if not t.eligible)
            entry.update({"class": "unscored_ineligible_target", "subject_id": ineligible.subject_id,
                          "target_index": ineligible.index,
                          "reason": ineligible.ineligible_reason
                          or "target excluded from scoring (OPEN-5): neither a hit nor a false record"})
        elif slot >= ctx["capacity"]:
            # More records than annotated people in that frame. Definite only where the annotation
            # declares the count complete; otherwise the count is a lower bound (policy D24).
            if stream.people_count_exact:
                entry.update({"class": "false",
                              "reason": "extra_record_beyond_people_present_in_captured_frame"})
            else:
                entry.update({"class": "unscored_overcount_unknown_people_count",
                              "reason": f"{slot + 1} records on a frame annotated with {ctx['capacity']} "
                                        f"person(s), but {stream.people_count_basis}"})
        elif ctx["capacity"] > 1:
            # No box and no identity in the record schema: nothing may be attributed to a person here.
            entry.update({"class": "unscored_ambiguous_multi_person",
                          "reason": f"{ctx['capacity']} annotated people in the captured frame and no "
                                    "identity in the record schema: not attributable to a subject "
                                    "(policy D19 / OPEN-1)"})
            for target in ctx["targets"]:
                target.ambiguous_record_ids.append(entry["record_id"])
        elif not ctx["targets"]:
            entry.update({"class": "unscored_unidentified_person",
                          "reason": "the only annotated person in the captured frame is unlabelled"})
        else:
            # Exactly one annotated person, and they are an eligible target (an ineligible one was
            # already classified above, before any count-based decision).
            target = ctx["targets"][0]
            entry.update({"subject_id": target.subject_id, "target_index": target.index})
            if target.hit_record_id is not None:
                entry.update({"class": "duplicate", "reason": "target_already_logged"})
                target.duplicate_record_ids.append(entry["record_id"])
            elif last_logged_subject == target.subject_id:
                entry.update({"class": "duplicate", "reason": "consecutive_duplicate_subject"})
                target.duplicate_record_ids.append(entry["record_id"])
            else:
                entry.update({"class": "hit", "reason": "first record for a new consecutive subject"})
                target.hit_record_id = entry["record_id"]
                last_logged_subject = target.subject_id
        classified.append(entry)
        by_class[entry["class"]] += 1
    summary = {"records_total": len(run.records), "by_class": by_class, "orphan_records": orphans,
               "job_file_problems": conflicts, "passage_records": passage_records,
               "records_per_multi_person_frame": multi_person_frames}
    return classified, summary


def crowded_diagnostic(run, stream, targets, records_per_frame):
    """Count-based view of multi-person frames: people present vs records posted (policy D19 / OPEN-2).

    No per-subject claim is made here. Under- and over-reporting are counts over frames, which is all the
    record schema can support when several people share a frame.
    """
    frames, under, over, exact = [], 0, 0, 0
    for job in run.jobs:
        ts = job.get("source_ts")
        if not stream.annotation_complete or not isinstance(ts, (int, float)):
            continue
        ctx = frame_context(stream, targets, ts)
        if ctx["capacity"] <= 1:
            continue
        posted = records_per_frame.get(job.get("job_id"), 0)
        frames.append({"job_id": job.get("job_id"), "source_ts": ts, "people_present": ctx["capacity"],
                       "labelled_subjects": [t.subject_id for t in ctx["targets"]],
                       "unlabelled_people": len(ctx["others"]),
                       "records_posted": posted, "parse_status": job.get("parse_status"),
                       "n_records_posted_recorded": job.get("n_records_posted")})
        if posted < ctx["capacity"]:
            under += 1
        elif posted > ctx["capacity"]:
            over += 1
        else:
            exact += 1
    return {
        "semantics": ("count-based only: for frames with more than one annotated person the evaluator "
                      "compares how many people were annotated with how many records were posted. It never "
                      "claims which record belongs to which person, so these frames contribute no hit, "
                      "duplicate or attribute sample (policy D19)."),
        "multi_person_frames": len(frames), "frames_with_fewer_records_than_people": under,
        "frames_with_more_records_than_people": over, "frames_with_matching_count": exact,
        "detail": sorted(frames, key=lambda f: (f["source_ts"], str(f["job_id"]))),
    }


# ---- misses ---------------------------------------------------------------------------------------
def miss_reason(target, jobs_by_id, classified, pending=None):
    """Why an eligible target has no hit, by the documented priority order (policy D05/D22).

    `pending` is the run's pending-job reference block (`RunBundle.pending`). With references, a target
    captured only by a job that never finished is a censored miss. Without them, a run that still reports
    pending jobs cannot distinguish "never sampled" from "captured and still queued", so the attribution
    is reported as unknown rather than fabricated.
    """
    pending = pending or {}
    referenced = pending.get("status") == "referenced"
    pending_states = [s for s in target.pending_job_states]
    if not target.sampled_job_ids and not target.pending_job_ids:
        if not referenced and pending.get("pending_declared_by_accounting"):
            return "pending_attribution_unknown"
        return "not_sampled"
    statuses, unposted = [], False
    for jid in target.sampled_job_ids:
        job = jobs_by_id.get(jid) or {}
        statuses.append(job.get("parse_status"))
        if job.get("post_mono") is None:
            unposted = True
    if target.duplicate_record_ids:
        return "logged_only_as_duplicate"
    if unposted or "queued" in pending_states or "in_flight" in pending_states:
        return "job_pending_or_unposted"
    if "stopped" in pending_states or any(s in policy.PARSE_CENSORED for s in statuses):
        return "censored_stopped_in_flight"
    if any(s in policy.PARSE_EVIDENCE_FAILURE for s in statuses):
        return "evidence_write_error"
    if any(s in policy.PARSE_REQUEST_FAILURE for s in statuses):
        return "request_failure"
    if any(s in policy.PARSE_MALFORMED for s in statuses):
        return "malformed_output"
    if any(s is not None and s not in policy.KNOWN_PARSE_STATUSES for s in statuses):
        return "unrecognised_job_status"
    if not target.sampled_job_ids:
        # Captured only by uncommitted jobs: no model output exists for this target to be judged on.
        return "job_pending_or_unposted"
    # Attribution is only possible on frames holding this target alone; a record from a shared frame
    # says nothing about them, so it must not turn a clean empty answer into "no record for subject".
    scope = set(target.definite_sampled_job_ids or target.sampled_job_ids)
    posted_here = {e["job_id"] for e in classified if e["job_id"] in scope}
    if not posted_here:
        return "empty_output_on_person_frame"
    return "no_record_for_visible_subject"


# ---- exposure: source coverage, not wall or drain time ---------------------------------------------
def footage_seconds(run, stream):
    """Observed **source** coverage in seconds and how it was established (policy D11/D20).

    This is footage the camera/replay actually presented, never wall-clock or drain time: a run that spends
    hours draining its queue has not observed more footage.
    """
    manifest = run.manifest
    status = manifest.get("run_completion_status")
    stream_end = manifest.get("stream_end_reason")
    duration = round(float(stream.duration_s), 3) if stream.duration_s else None
    job_ts = sorted(j.get("source_ts") for j in run.jobs if isinstance(j.get("source_ts"), (int, float)))
    bounds = {"first_captured_source_ts": job_ts[0] if job_ts else None,
              "last_captured_source_ts": job_ts[-1] if job_ts else None,
              "stream_duration_s": duration,
              "observation_window_seconds": manifest.get("observation_window_seconds")}

    def capped(seconds, basis, partial, reason):
        """Observed footage can never exceed the footage the stream declares (policy D20)."""
        if duration is not None and seconds is not None and seconds > duration + 1e-6:
            return {"seconds": duration, "basis": f"{basis}, capped at the declared stream duration",
                    "partial": partial, "bounds": bounds,
                    "reason": (f"the last captured source_ts ({seconds} s) is beyond the declared stream "
                               f"duration ({duration} s), so exposure is capped: a frame that cannot come "
                               "from this stream must not enlarge the footage-hour denominator"
                               + (f". {reason}" if reason else ""))}
        return {"seconds": seconds, "basis": basis, "partial": partial, "reason": reason, "bounds": bounds}

    if duration is not None and status == "completed" and stream_end == "stream_end":
        return capped(duration, "full stream duration_s (the source reached the end of the stream)",
                      False, None)
    if job_ts:
        return capped(round(float(job_ts[-1]), 3),
                      "last captured job frame source_ts (the run did not observe the whole stream)", True,
                      f"run_completion_status={status}, stream_end_reason={stream_end}; footage after "
                      f"{round(float(job_ts[-1]), 3)} s was never observed")
    if duration is not None:
        return capped(duration, "stream duration_s (no captured job frames to bound the observed footage)",
                      True, "no jobs recorded")
    return {"seconds": None, "basis": None, "partial": True,
            "reason": "no stream duration and no captured job frames: footage-hour rates are undefined",
            "bounds": bounds}


def _poisson_cdf(k, mean):
    """P(X <= k) for a Poisson mean (no SciPy; stable through lgamma)."""
    if mean <= 0:
        return 1.0
    total = 0.0
    for i in range(int(k) + 1):
        total += math.exp(-mean + i * math.log(mean) - math.lgamma(i + 1))
    return min(1.0, total)


def poisson_upper_rate(count, hours, confidence=policy.RATE_CONFIDENCE):
    """Exact one-sided upper limit on an hourly rate from `count` errors in `hours` of exposure.

    Solves P(X <= count | rate * hours) = 1 - confidence. For zero errors this is -ln(1 - confidence)/hours
    (about 2.9957/hours at 95 %), which is why short footage with no error cannot certify a low rate.
    """
    if not hours or hours <= 0 or count is None or count < 0:
        return None
    alpha = 1.0 - confidence
    lo, hi = 0.0, max(1.0, (count + 10.0) / hours)
    while _poisson_cdf(count, hi * hours) > alpha:
        hi *= 2.0
        if hi > 1e12:
            return None
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _poisson_cdf(count, mid * hours) > alpha:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2.0, 6)


# ---- delay ----------------------------------------------------------------------------------------
def delay_rows(targets, classified, jobs_by_id, speed):
    """Entry-to-post delay per credited target, decomposed; missing timestamps become censored rows."""
    by_record = {e["record_id"]: e for e in classified}
    measured, censored = [], []
    for target in targets:
        if not target.eligible:
            continue
        if target.hit_record_id is None:
            censored.append({"target_index": target.index, "subject_id": target.subject_id,
                             "reason": target.miss_reason or "no hit record"})
            continue
        entry = by_record[target.hit_record_id]
        job = jobs_by_id.get(entry["job_id"]) or {}
        need = ("capture_mono", "enqueue_mono", "start_mono", "end_mono", "post_mono")
        missing = [k for k in need if not isinstance(job.get(k), (int, float))]
        if missing or not isinstance(job.get("source_ts"), (int, float)):
            censored.append({"target_index": target.index, "subject_id": target.subject_id,
                             "record_id": target.hit_record_id,
                             "reason": f"hit record is missing timestamps {missing or ['source_ts']}: "
                                       "delay not estimated"})
            continue
        sampling_wait = (job["source_ts"] - target.entry_t) / speed
        entry_mono = job["capture_mono"] - sampling_wait
        measured.append({
            "target_index": target.index, "subject_id": target.subject_id,
            "record_id": target.hit_record_id, "job_id": entry["job_id"],
            "entry_t_stream_s": target.entry_t, "captured_source_ts": job["source_ts"],
            "entry_to_post_s": round(job["post_mono"] - entry_mono, 6),
            "entry_to_capture_s": round(sampling_wait, 6),
            "capture_to_enqueue_s": round(job["enqueue_mono"] - job["capture_mono"], 6),
            "queue_wait_s": round(job["start_mono"] - job["enqueue_mono"], 6),
            "service_s": round(job["end_mono"] - job["start_mono"], 6),
            "post_write_s": round(job["post_mono"] - job["end_mono"], 6),
            "capture_to_post_s": round(job["post_mono"] - job["capture_mono"], 6),
        })
    return measured, censored


def distribution(values, unit="s"):
    """p50/p95 (nearest-rank) with n; empty input gives nulls and a reason, never 0."""
    vals = sorted(v for v in values if isinstance(v, (int, float)))
    if not vals:
        return {"n": 0, "p50": None, "p95": None, "min": None, "max": None, "mean": None, "unit": unit,
                "reason": "no measured samples"}

    def q(p):
        # Nearest rank: the sorted value at 1-based rank ceil(p * n / 100). Rounding p * n / 100 + 0.5
        # instead used Python's round-half-to-even and returned the next value whenever p * n / 100 was an
        # odd integer (p50 of [15, 125] gave 125). Same fix as metrics_collector.pct (EVAL-04/05).
        k = max(0, min(len(vals) - 1, math.ceil(p * len(vals) / 100) - 1))
        return vals[k]

    return {"n": len(vals), "p50": q(50), "p95": q(95), "min": vals[0], "max": vals[-1],
            "mean": round(sum(vals) / len(vals), 6), "unit": unit, "reason": None}


# ---- attributes -----------------------------------------------------------------------------------
ATTRIBUTES = ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")


def score_attributes(classified, run, targets, labels, scope="single_person_frames"):
    """Per-attribute/aggregate accuracy, hallucination and visibility/abstention coverage (D08-D10)."""
    records_by_id = {r.get("record_id"): r for r in run.records}
    targets_by_index = {t.index: t for t in targets}
    blank = lambda: {"correct": 0, "scorable": 0, "asserted_correct": 0, "asserted": 0,  # noqa: E731
                     "model_abstained": 0, "label_unknown": 0, "label_not_visible": 0,
                     "label_missing_field": 0, "model_missing_field": 0, "model_out_of_schema": 0,
                     "hallucination_hits": 0, "hallucination_opportunities": 0,
                     "asserted_when_not_visible": 0, "not_visible_opportunities": 0}
    per_attr = {a: blank() for a in ATTRIBUTES}
    excluded = {"no_label_file": 0, "label_key_missing": 0, "multi_person_frame": 0, "not_a_hit": 0,
                "record_not_found": 0}
    key_resolution, pairs_evaluated, records_evaluated = {}, 0, 0
    examples = []
    for entry in classified:
        if entry["class"] != "hit":
            excluded["not_a_hit"] += 1
            continue
        if labels is None:
            excluded["no_label_file"] += 1
            continue
        if scope == "single_person_frames" and (entry.get("frame") or {}).get("people_present", 1) > 1:
            excluded["multi_person_frame"] += 1
            continue
        target = targets_by_index.get(entry["target_index"])
        record = records_by_id.get(entry["record_id"])
        if target is None or record is None:
            excluded["record_not_found"] += 1
            continue
        # The label key comes from the passage visible in *this* captured frame: a subject's clothing can
        # differ between recording days, so an A-A target can span two label keys.
        event = next((e for e in target.events if e.visible_at(entry["source_ts"])), target.events[0])
        attributes, row, key, how = labels.lookup(event)
        key_resolution[how] = key_resolution.get(how, 0) + 1
        if attributes is None:
            excluded["label_key_missing"] += 1
            continue
        predicted = record.get("attributes")
        predicted = predicted if isinstance(predicted, dict) else {}
        records_evaluated += 1
        for attribute in ATTRIBUTES:
            bucket = per_attr[attribute]
            truth = attributes.get(attribute)
            value = predicted.get(attribute)
            # Every schema attribute of an evaluated record is an opportunity: a release that omits one
            # is a coverage gap, never 100 % coverage (policy D25).
            pairs_evaluated += 1
            if not isinstance(truth, str):
                bucket["label_missing_field"] += 1
                continue
            if attribute in policy.HALLUCINATION_ATTRIBUTES and truth == policy.ABSENT_VALUE[attribute]:
                bucket["hallucination_opportunities"] += 1
                if policy.is_assertion(attribute, value):
                    bucket["hallucination_hits"] += 1
                    examples.append({"record_id": entry["record_id"], "attribute": attribute,
                                     "label": truth, "model": value, "kind": "hallucination"})
            if truth == "not_visible":
                bucket["not_visible_opportunities"] += 1
                if isinstance(value, str) and not policy.is_abstention(value):
                    bucket["asserted_when_not_visible"] += 1
            if truth == "unknown":
                bucket["label_unknown"] += 1
                continue
            if truth == "not_visible":
                bucket["label_not_visible"] += 1
                continue
            bucket["scorable"] += 1          # label is a usable right answer (includes absent/none)
            if value is None:
                bucket["model_missing_field"] += 1
                continue
            if not isinstance(value, str):
                bucket["model_out_of_schema"] += 1
                continue
            if policy.is_abstention(value):
                bucket["model_abstained"] += 1
                continue
            bucket["asserted"] += 1
            if value == truth:
                bucket["correct"] += 1
                bucket["asserted_correct"] += 1

    def block(bucket):
        return {
            "accuracy_strict": policy.ratio(bucket["correct"], bucket["scorable"],
                                            "no scorable label/record pairs (coverage gap, not 0 % accuracy)"),
            "accuracy_on_asserted": policy.ratio(bucket["asserted_correct"], bucket["asserted"],
                                                 "the model asserted no concrete value for this attribute"),
            "abstention_rate": policy.ratio(bucket["model_abstained"], bucket["scorable"],
                                            "no scorable label/record pairs"),
            "hallucination_rate": policy.ratio(bucket["hallucination_hits"], bucket["hallucination_opportunities"],
                                               "no pair annotated absent/none for this attribute"),
            "asserted_when_not_visible_rate": policy.ratio(bucket["asserted_when_not_visible"],
                                                           bucket["not_visible_opportunities"],
                                                           "no pair annotated not_visible"),
            "counts": dict(bucket),
        }

    aggregate_bucket = blank()
    for attribute in ATTRIBUTES:
        for k, v in per_attr[attribute].items():
            aggregate_bucket[k] += v
    halluc_bucket = blank()
    for attribute in policy.HALLUCINATION_ATTRIBUTES:
        for k, v in per_attr[attribute].items():
            halluc_bucket[k] += v
    coverage = {
        "records_evaluated": records_evaluated, "pairs_evaluated": pairs_evaluated,
        "scorable_pairs": aggregate_bucket["scorable"],
        "coverage": policy.ratio(aggregate_bucket["scorable"], pairs_evaluated,
                                 "no (record, attribute) pair could be evaluated"),
        "coverage_denominator_note": ("every schema attribute of every evaluated record counts as an "
                                      "opportunity, so an incomplete label release lowers coverage "
                                      "instead of reading as perfect (policy D25)"),
        "label_unknown_pairs": aggregate_bucket["label_unknown"],
        "label_not_visible_pairs": aggregate_bucket["label_not_visible"],
        "label_missing_field_pairs": aggregate_bucket["label_missing_field"],
        "model_abstained_pairs": aggregate_bucket["model_abstained"],
        "model_missing_field_pairs": aggregate_bucket["model_missing_field"],
        "model_out_of_schema_pairs": aggregate_bucket["model_out_of_schema"],
        "label_key_resolution": key_resolution,
    }
    return {
        "scope": scope, "scope_note": "attribute accuracy is scored on hit records only (policy D09/OPEN-2)",
        "per_attribute": {a: block(per_attr[a]) for a in ATTRIBUTES},
        "aggregate": block(aggregate_bucket),
        "hallucination_over_absent_annotations": block(halluc_bucket)["hallucination_rate"],
        "hallucination_excluded_attributes": {
            a: "no absent/none value exists for a colour annotation (policy D10)" for a in policy.COLOUR_ATTRIBUTES},
        "coverage": coverage, "excluded_records": excluded, "examples": examples[:20],
    }


# ---- model output validity and run completeness ---------------------------------------------------
def output_validity(run, stream, targets, classified):
    """Parse-status counts, malformed/truncated/invalid output and empty-answer behaviour (kept visible)."""
    counts = {}
    for job in run.jobs:
        status = job.get("parse_status") or "missing_parse_status"
        counts[status] = counts.get(status, 0) + 1
    empty_person, empty_empty, empty_unknown = [], [], []
    for job in run.jobs:
        if job.get("parse_status") not in policy.PARSE_OK + policy.PARSE_SCHEMA_VIOLATION:
            continue
        if (job.get("n_records_posted") or 0) > 0:
            continue
        ts = job.get("source_ts")
        known = stream.annotation_complete and isinstance(ts, (int, float))
        people = frame_context(stream, targets, ts)["capacity"] if known else None
        item = {"job_id": job.get("job_id"), "source_ts": ts, "people_present": people}
        if not known:
            empty_unknown.append(item)      # nobody has stated who was in view: not a correct abstention
        else:
            (empty_person if people else empty_empty).append(item)
    schema_violation_records = sum(1 for r in run.records if r.get("schema_valid") is False)
    violations = sum(len(j.get("schema_violations") or []) for j in run.jobs)
    unrecognised = {s: n for s, n in counts.items()
                    if s != "missing_parse_status" and s not in policy.KNOWN_PARSE_STATUSES}
    return {
        "parse_status_counts": counts,
        "unrecognised_parse_statuses": unrecognised,
        "jobs_with_evidence_write_error": sum(counts.get(s, 0) for s in policy.PARSE_EVIDENCE_FAILURE),
        "jobs_with_valid_json": sum(counts.get(s, 0) for s in policy.PARSE_OK),
        "jobs_with_schema_violations": sum(counts.get(s, 0) for s in policy.PARSE_SCHEMA_VIOLATION),
        "jobs_malformed_or_truncated": sum(counts.get(s, 0) for s in policy.PARSE_MALFORMED),
        "jobs_request_failed": sum(counts.get(s, 0) for s in policy.PARSE_REQUEST_FAILURE),
        "jobs_censored_in_flight": sum(counts.get(s, 0) for s in policy.PARSE_CENSORED),
        "records_with_schema_violations": schema_violation_records,
        "schema_violation_fields": violations,
        "repair_policy": "none: invalid model values are compared as written and counted wrong (policy D08)",
        "empty_answer_on_person_frame": empty_person,
        "empty_answer_on_empty_frame": empty_empty,
        "empty_answer_on_unannotated_frame": empty_unknown,
        "abstention_jobs": {"empty_answer_with_person_present": len(empty_person),
                            "empty_answer_with_no_person": len(empty_empty),
                            "empty_answer_with_unknown_frame_contents": len(empty_unknown)},
    }


def run_completeness(run, classified):
    """Incomplete/censored jobs and drain completion straight from the finalized run (IF-04)."""
    manifest = run.manifest
    acct = manifest.get("job_frame_accounting") or {}
    jobs_without_post = [j.get("job_id") for j in run.jobs if j.get("post_mono") is None]
    censored = [{"job_id": j.get("job_id"), "parse_status": j.get("parse_status"),
                 "source_ts": j.get("source_ts")}
                for j in run.jobs if j.get("parse_status") in policy.PARSE_CENSORED
                or j.get("post_mono") is None]
    drain_reason = manifest.get("drain_end_reason")
    pending = acct.get("pending")
    drain_complete = None
    if drain_reason is not None and pending is not None:
        drain_complete = bool(drain_reason == "queue_empty" and pending == 0)
    reasons = []
    if manifest.get("run_completion_status") not in (None, "completed"):
        reasons.append(f"run_completion_status={manifest.get('run_completion_status')}")
    if manifest.get("termination_reason"):
        reasons.append(f"termination_reason={manifest.get('termination_reason')}")
    if pending:
        reasons.append(f"{pending} pending description job(s)")
    if jobs_without_post:
        reasons.append(f"{len(jobs_without_post)} job(s) without a post time")
    if drain_complete is False:
        reasons.append(f"drain ended by {drain_reason}")
    refs = pending_attribution(run)
    if refs["attribution"] == "unknown":
        reasons.append(refs["reason"])
    return {
        "run_completion_status": manifest.get("run_completion_status"),
        "termination_reason": manifest.get("termination_reason"),
        "stream_end_reason": manifest.get("stream_end_reason"), "drain_end_reason": drain_reason,
        "drain_complete": drain_complete,
        "accounting": acct, "accounting_ok": manifest.get("accounting_ok"),
        "unposted_jobs_declared": manifest.get("unposted_jobs"),
        "jobs_in_file": len(run.jobs), "jobs_without_post_time": jobs_without_post,
        "censored_jobs": censored,
        "observation_window_seconds": manifest.get("observation_window_seconds"),
        "windows_mono": manifest.get("windows_mono"),
        "pending_jobs": refs,
        "report_completeness": "complete" if not reasons else "partial",
        "incompleteness_reasons": reasons,
    }


def pending_attribution(run):
    """Can the pending description jobs of this run be attributed to footage? (policy D22)

    `referenced` - the run published frame-level references, so a captured-but-pending passage is a
    censored miss. `unknown` - jobs stayed pending and the run published no references, so nothing may be
    read as a sampling miss. `none` - no job stayed pending, so there is nothing to attribute.
    """
    pending = getattr(run, "pending", None) or {}
    declared = pending.get("pending_declared_by_accounting")
    jobs = pending.get("jobs") or []
    out = {"contract": pending.get("contract", policy.PENDING_JOBS_CONTRACT),
           "version": pending.get("version"), "reference_status": pending.get("status", "absent"),
           "pending_declared_by_accounting": declared, "references": len(jobs),
           "counts": pending.get("counts"), "reconciles_with_accounting": pending.get(
               "reconciles_with_accounting"),
           "run_reported_problems": pending.get("run_reported_problems") or [],
           "semantics": policy.PENDING_JOBS_SEMANTICS, "attribution": None, "reason": None}
    if pending.get("status") == "referenced":
        out["attribution"] = "referenced"
        out["reason"] = None if not jobs else (f"{len(jobs)} job(s) captured footage they never described; "
                                               "the targets they cover are censored misses, not sampling "
                                               "misses")
    elif declared:
        out["attribution"] = "unknown"
        out["reason"] = (f"{declared} pending description job(s) with no {out['contract']} reference: "
                         "whether an uncredited passage was captured or never sampled is unknown "
                         "(policy D22)")
    else:
        out["attribution"] = "none"
        out["reason"] = "no description job stayed pending in this run"
    return out


def raw_evidence_check(run):
    """Is the raw request/response evidence of every job retained? (policy D21, REVIEW_CF77430 P1)"""
    run_dir = run.provenance.get("run_dir")
    dirs = run.provenance.get("raw_exchange_dirs") or {}
    if not run_dir:
        return {"checked": False, "reason": "no run directory given (explicit file paths): raw request/"
                                            "response evidence could not be checked", "missing": []}
    if not (dirs.get("requests") and dirs.get("responses")):
        return {"checked": True, "present": False,
                "reason": "the run bundle has no requests/ and responses/ directories: the raw model "
                          "exchanges were not retained with this evidence",
                "missing": [j.get("job_id") for j in run.jobs]}
    base = Path(run_dir)
    missing = [j.get("job_id") for j in run.jobs
               if not (base / "requests" / f"{j.get('job_id')}.json").is_file()
               or not (base / "responses" / f"{j.get('job_id')}.json").is_file()]
    return {"checked": True, "present": not missing, "missing": missing,
            "reason": None if not missing else
            f"{len(missing)} job(s) have no saved request/response pair: e.g. {missing[:3]}"}


def official_use(run, stream, labels, completeness, outputs, evidence, delay_reportable):
    """Why this run cannot (yet) support an official claim, independently of its metric values (D21)."""
    blockers = []

    def add(code, detail):
        blockers.append({"code": code, "detail": detail})

    add("candidate_scoring_policy", f"scoring policy {policy.POLICY_VERSION} is {policy.POLICY_STATUS}")
    if labels is None:
        add("attribute_labels_absent", "no attribute label release was supplied")
    elif not labels.provenance.get("status"):
        add("attribute_labels_status_undeclared", "the label release declares no status")
    elif "official" not in str(labels.provenance.get("status")):
        add("attribute_labels_not_official", f"label release status {labels.provenance['status']!r}")
    if not stream.annotation_complete:
        add("stream_not_annotated", stream.annotation_basis)
    if stream.stream_class in ("unclassified", "diagnostic"):
        add("stream_class_not_official", f"stream class {stream.stream_class!r}")
    if completeness["report_completeness"] != "complete":
        add("run_incomplete", "; ".join(completeness["incompleteness_reasons"]))
    if outputs["jobs_with_evidence_write_error"]:
        add("evidence_write_error_jobs",
            f"{outputs['jobs_with_evidence_write_error']} job(s) could not retain their raw evidence")
    refs = completeness.get("pending_jobs") or {}
    if refs.get("attribution") == "unknown":
        add("pending_jobs_attribution_unknown", refs.get("reason"))
    elif refs.get("reconciles_with_accounting") is False:
        add("pending_jobs_unreconciled", f"the run reports that its pending job references do not "
                                         f"reconcile with its accounting: {refs.get('run_reported_problems')}")
    if outputs["unrecognised_parse_statuses"]:
        add("unrecognised_job_status", f"job status(es) not in the agreed set: "
                                       f"{sorted(outputs['unrecognised_parse_statuses'])}")
    if evidence.get("checked") and not evidence.get("present"):
        add("raw_exchange_evidence_missing", evidence.get("reason"))
    elif not evidence.get("checked"):
        add("raw_exchange_evidence_unchecked", evidence.get("reason"))
    if not delay_reportable:
        add("replay_speed_not_1x", f"replay speed {run.replay_speed:g}x")
    scope = run.manifest.get("evidence_scope")
    if scope and scope != "pi_device_evidence":
        add("evidence_scope_not_pi", f"evidence_scope {scope!r}")
    notes = [p for p in run.problems + stream.problems + ((labels.problems if labels else []))
             if p["severity"] != "blocking"]
    if notes:
        add("input_problem_notes", f"{len(notes)} non-blocking input problem(s): "
                                   f"{sorted({p['code'] for p in notes})}")
    return {"blocked": bool(blockers), "blockers": blockers,
            "note": "these are evidence and agreement blockers; they are independent of how good the "
                    "metric values look (policy D21)"}
