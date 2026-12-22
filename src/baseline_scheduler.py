"""B0 fixed-interval scheduler (spec sections 5, 6.2): full frame every `interval_s` of stream time,
unbounded FIFO, one worker, no drops, no gating.

The source loop runs in the caller's thread and never blocks on the model; a single worker thread sends
one job at a time. After the stream ends the queue drains until it is empty or the run wall limit is hit;
jobs still queued or in flight then are reported as `pending`. Accounting must reconcile:
    offered  = accepted + dropped_jobs            (B0: dropped_jobs = 0)
    accepted = processed + failed + pending
    frames   = sampling_skip + offered            (+ busy_source_loss / capture_loss counted by the source)

Two reliability rules (the reliability review notes, FIX-01 and FIX-02):

* Required evidence is written only through `_persist`/`_commit`: the model-input frame (before the model
  call), then the raw request and response (as soon as the call returns), then the records and the job
  line. A failure there is an `EvidenceWriteError` - classified by call site and type, never by matching
  error text - and stops the run with the stage, path, job and original error, before the next model call.
  The scheduler's own queue trace is required evidence too (stage `queue_trace`, see `_trace`).
  An ordinary model/schema failure still only fails its own job and the run continues.

* Shutdown is bounded and has one owner. The worker owns every evidence write and every counter *until*
  `_finalize`, which runs once in the caller's thread and, before `run()` returns:
  seals the real sink (`sink.seal()`, so every evidence stage not yet begun is refused - replacing the
  worker's handle alone would not revoke a method the worker had already entered), replaces the worker's
  handle with `DetachedSink` for anything not yet started, and then takes `lock` to set `finalized`,
  compute `pending` and close the queue trace. After that the worker can neither start a write stage nor
  change accounting or failure state, so the result `run()` returns never changes. The worker also refuses
  to start a new model call once the run is finalized. A request that outlives shutdown is abandoned and
  stays counted as pending; it reports itself only through the log.
  Waiting is bounded at every step: `join_timeout_s` for the worker, then one cancellation attempt that
  itself runs in a daemon thread (`cancel_call_timeout_s`) plus `cancel_grace_s`. Nothing waits for an
  uninterruptible model call. What cannot be revoked is the single I/O operation the operating system has
  already begun: it finishes, so nothing from the call it belonged to is counted or reported.

Pending-job references (`result["pending_jobs"]`, contract IF-04.pending_jobs 1.0.0, additive). `pending`
alone cannot say *which* footage a stopped run still owed a description for, so every accepted job keeps
its immutable source metadata (job id, frame id, source id, source timestamp, capture and enqueue clocks)
in `accepted` until it reaches a committed terminal state. A job is removed only inside the same locked
step that counts it as `processed`/`failed`; a job counted as `stopped_in_flight` stays, because it is
still part of `pending`. `_finalize` snapshots what is left in the very lock section that publishes
`pending`, so the references and the counters describe the same instant, and reports whether the two
reconcile. The snapshot carries source metadata only: never frame bytes, never model output.

That registry is also the authoritative pending *membership*: `pending = len(accepted)`. The worker claims
a dequeued job with `_claim()` under the same lock, and a claim is refused once the run is finalized - so
the gap between `queue.get()` and the job becoming visible as in flight can no longer report a job as
neither queued nor pending, and a job claimed too late is abandoned without any read, request or write.
The queue's own view (queue length + in flight + stopped) is still computed and reported beside it for
diagnosis.
"""
import csv
import hashlib
import queue
import threading
import time
import traceback

from record_parser import parse_and_check
from record_sink import EvidenceWriteError, SinkSealed

QUEUE_TRACE_STAGE = "queue_trace"  # evidence stage of queue_trace.csv, written by the scheduler itself
JOIN_TIMEOUT_S = 5.0          # explicit shutdown wait for the worker (unchanged policy)
CANCEL_CALL_TIMEOUT_S = 1.0   # how long the caller waits for client.cancel() itself to return
CANCEL_GRACE_S = 1.0          # extra wait for the worker after a cancellation was requested

#: additive contract for the pending-job references in the result and the run manifest
PENDING_JOBS_CONTRACT = "IF-04.pending_jobs"
PENDING_JOBS_VERSION = "1.0.0"
#: queued = never left the queue; in_flight = taken by the worker, no committed outcome; stopped = the
#: run was stopped while the request was in flight (counted as stopped_in_flight, so still pending)
PENDING_STATES = ("queued", "in_flight", "stopped")


class InputIntegrityError(Exception):
    """A frame is missing, unreadable or differs from the frozen stream manifest: the run must stop."""


class RunFinalized(Exception):
    """Raised inside the worker when the run has already been finalized: the request must be abandoned."""


class DetachedSink:
    """The worker's sink handle after finalization: the caller owns the real sink again, so every write
    is refused here instead of reaching a file the caller may already have closed."""

    def __init__(self, out):
        self.out = out

    def _refuse(self, stage, job_id):
        raise RunFinalized(f"{stage} evidence for {job_id} arrived after the run was finalized")

    def save_exchange(self, job_id, request, response):
        self._refuse("raw_exchange", job_id)

    def save_input_frame(self, job_id, jpeg):
        self._refuse("input_frame", job_id)

    def post(self, job, parsed):
        self._refuse("results", job["job_id"])


class BaselineScheduler:
    def __init__(self, source, client, sink, interval_s=30.0, wall_limit_s=None, clock=time, log=print,
                 should_stop=None, join_timeout_s=JOIN_TIMEOUT_S, cancel_grace_s=CANCEL_GRACE_S,
                 cancel_call_timeout_s=CANCEL_CALL_TIMEOUT_S):
        self.source, self.client, self.sink = source, client, sink
        self.writer = sink          # the worker's handle on the sink; detached at finalization
        self.interval_s = float(interval_s)
        self.wall_limit_s = wall_limit_s
        self.clock, self.log = clock, log
        self.should_stop = should_stop or (lambda: False)
        self.join_timeout_s = float(join_timeout_s)
        self.cancel_grace_s = float(cancel_grace_s)
        self.cancel_call_timeout_s = float(cancel_call_timeout_s)
        self.jobs = queue.Queue(maxsize=0)          # unbounded (B0)
        self.acct = {"frames_seen": 0, "sampling_skip": 0, "offered": 0, "accepted": 0, "dropped_jobs": 0,
                     "processed": 0, "failed": 0, "pending": 0, "stopped_in_flight": 0}
        self.in_flight = None
        self.accepted = {}            # job_id -> immutable source metadata of every job not yet committed
        self.pending_jobs = None      # the finalized pending-job references (IF-04.pending_jobs)
        self.fatal = None          # set when the run must stop (input integrity, cannot write evidence)
        self.unposted = []
        self.evidence_failures = []   # {job_id, stage, path, error} for every lost piece of required evidence
        self.late_responses = []      # requests abandoned at finalization; diagnostic only, never in the result
        self.source_error = None
        self.result = None            # the finalized result, also when the source raised
        self.stop_worker = threading.Event()
        self.lock = threading.Lock()  # counters, in_flight, finalized and the queue trace
        self.finalized = False        # after this the worker may not write, count or trace
        self.cancel_requested = False
        self.cancel_returned = None
        self.sink_sealed = None       # whether the sink could be sealed at finalization
        self.worker = None
        self.trace_closed = False
        self.trace_lost = None        # the EvidenceWriteError that ended the queue trace, if a write failed
        self.trace_path = sink.out / "queue_trace.csv"
        self.trace_f = open(self.trace_path, "w", newline="")
        self.trace = csv.writer(self.trace_f)
        self.trace.writerow(["mono", "event", "job_id", "queue_len", "in_flight", "processed", "failed"])
        self.t_run0 = clock.monotonic()
        self.t_stream_end = self.t_run0

    def _trace(self, event, job_id=""):
        """Append one queue-trace row. The trace is required evidence (it is the queue-growth record), so a
        failed write is lost evidence like any other stage (`queue_trace`): recorded with job, path and the
        original error, and the run stops before the next model call. A trace with a gap is not evidence,
        so nothing is written after the first failure.

        Never raises (it runs on the source loop, the worker and the sampler). Returns the
        EvidenceWriteError once the trace is lost, so the worker can refuse to start a model call."""
        with self.lock:
            if self.trace_closed:
                return self.trace_lost
            try:
                self.trace.writerow([f"{self.clock.monotonic():.3f}", event, job_id, self.jobs.qsize(),
                                     1 if self.in_flight else 0, self.acct["processed"], self.acct["failed"]])
                self.trace_f.flush()
                return None
            except (OSError, ValueError) as err:  # ValueError: the file object itself was closed
                self.trace_closed = True
                self.trace_lost = EvidenceWriteError(QUEUE_TRACE_STAGE, job_id or None, self.trace_path, err)
                if not self.finalized:
                    self._note_evidence_failure(job_id or None, self.trace_lost)
                    self.fatal = self.fatal or f"evidence not saved: {self.trace_lost}"
                return self.trace_lost

    def _safe_log(self, msg):
        """Log from the worker after finalization: the caller's log may itself be finished, and a logging
        failure must never become an exception in an abandoned thread."""
        try:
            self.log(msg)
        except Exception:
            pass

    # ---- accepted-job references (IF-04.pending_jobs) ---------------------------------------------
    def _accept(self, job, frame):
        """Count one accepted job, keep its source metadata and queue it, as one locked step.

        Counting and registering together is what makes `accepted = processed + failed + pending`
        checkable against the pending references: no job can be queued without a reference, and none can
        be referenced without being counted.
        """
        with self.lock:
            self.acct["offered"] += 1
            self.acct["accepted"] += 1
            self.accepted[job["job_id"]] = {
                "job_id": job["job_id"], "frame_id": job["frame_id"], "source_id": job["source_id"],
                "source_ts": job["source_ts"], "capture_mono": job["capture_mono"],
                "capture_wall": job["capture_wall"], "enqueue_mono": job["enqueue_mono"],
                "state": "queued", "start_mono": None, "jobs_line_written": False}
            self.jobs.put((job, frame))

    def _claim(self, job):
        """Claim a dequeued job for processing, under the lock that publishes the result.

        This closes the window between `queue.get()` and the job becoming visible as in flight: the
        registry - not the queue - is the authoritative pending membership, so a job taken off the queue
        is still pending until it is committed, whichever thread looks. If the run was finalized in that
        window the claim is refused: the worker then does no I/O and no model call at all, and the job
        stays in the published snapshot as the queued job it was.
        """
        with self.lock:
            if self.finalized:
                return False
            self.in_flight = job["job_id"]
            entry = self.accepted.get(job["job_id"])
            if entry is not None:
                entry.update(state="in_flight", start_mono=job["start_mono"])
            return True

    def _pending_snapshot(self, pending_count, queue_view):
        """Frame-level references for the jobs still owed a description (call with `lock` held).

        Everything left in `accepted` is pending by construction: queued, in flight, or stopped in flight.
        `jobs_line_written` says whether that job already has its (censored) `jobs.jsonl` row, so a
        consumer can cross-reference it instead of counting it twice.

        `queue_view` is the same number counted the other way (queue length + in flight + stopped). It is
        reported for diagnosis, not used: a job already taken off the queue but not yet claimed is
        pending, and the queue cannot see it.
        """
        jobs = sorted((dict(entry) for entry in self.accepted.values()), key=lambda e: str(e["job_id"]))
        counts = {state: sum(1 for e in jobs if e["state"] == state) for state in PENDING_STATES}
        problems = []
        if len(jobs) != pending_count:
            problems.append(f"{len(jobs)} pending job reference(s) but the accounting reports "
                            f"{pending_count} pending job(s): references and counters disagree")
        unknown = sorted({e["state"] for e in jobs} - set(PENDING_STATES))
        if unknown:
            problems.append(f"pending job(s) in unexpected state(s): {unknown}")
        return {"contract": PENDING_JOBS_CONTRACT, "version": PENDING_JOBS_VERSION,
                "states": list(PENDING_STATES), "counts": counts, "pending_declared": pending_count,
                "reconciles_with_accounting": not problems, "problems": problems,
                "queue_view_pending": queue_view,
                "queue_view_matches": queue_view == pending_count,
                "queue_view_note": "queue length + in flight + stopped in flight, for diagnosis only: a "
                                   "job dequeued but not yet claimed is pending and invisible to the "
                                   "queue, which is why the accepted-job registry is authoritative",
                "note": "accepted source frames with no committed terminal job line; source metadata "
                        "only, never image bytes and never model output",
                "jobs": jobs}

    # ---- evidence writing -------------------------------------------------------------------------
    def _persist(self, stage, job_id, path, method, *args):
        """Run one evidence write on the worker's sink handle. Any failure of a persistence call becomes
        an EvidenceWriteError (classified by call site, not by error text); after finalization the handle
        refuses the write with RunFinalized, so nothing reaches a file the caller owns again."""
        call = getattr(self.writer, method)
        try:
            return call(*args)
        except (EvidenceWriteError, RunFinalized):
            raise
        except Exception as exc:
            raise EvidenceWriteError(stage, job_id, path, exc) from exc

    def _save_input_frame(self, job, jpeg):
        """Keep the model-input bytes of a camera job, before the model is called. Sinks without
        `save_input_frame` get the original in-scheduler write (adapter for older/duck-typed sinks)."""
        job_id = job["job_id"]
        path = self.writer.out / "frames" / f"{job_id}.jpg"
        if hasattr(self.writer, "save_input_frame"):
            return self._persist("input_frame", job_id, path, "save_input_frame", job_id, jpeg)
        try:
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(jpeg)
        except Exception as exc:
            raise EvidenceWriteError("input_frame", job_id, path, exc) from exc
        return path

    def _note_evidence_failure(self, job_id, exc):
        """Record the stage/path/job of lost evidence and keep the original error."""
        error = getattr(exc, "error", exc)
        self.evidence_failures.append({"job_id": job_id, "stage": getattr(exc, "stage", "results"),
                                       "path": getattr(exc, "path", None) or str(self.sink.out),
                                       "error": f"{type(error).__name__}: {error}"})

    def _stop_run(self, job, reason, exc=None):
        """Record why the run must stop, under the lock that publishes the result.

        Returns False if there is no run left to stop because shutdown already finalized it: the job is
        then abandoned, so a finished run can never gain a fatal reason or an evidence failure afterwards.
        """
        with self.lock:
            stopping = not self.finalized
            if stopping:
                if exc is not None:
                    self._note_evidence_failure(job["job_id"], exc)
                self.fatal = self.fatal or reason
        if not stopping:
            self._abandon(job, f"{reason} (arrived after the run was finalized)")
        return stopping

    # ---- worker -----------------------------------------------------------------------------------
    def _process(self, job, frame):
        """Run one job; returns (outcome, parsed). InputIntegrityError stops the whole run (official inputs)."""
        t_read = self.clock.monotonic()
        try:
            jpeg = frame.read()
        except OSError as exc:
            raise InputIntegrityError(f"cannot read frame {frame.frame_id} ({frame.path}): {exc}") from exc
        job["transport_s"] = self.clock.monotonic() - t_read
        digest = hashlib.sha256(jpeg).hexdigest()
        job["image_sha256"] = digest
        job["image_bytes"] = len(jpeg)
        if frame.sha256_expected and digest != frame.sha256_expected:
            raise InputIntegrityError(f"frame {frame.frame_id} does not match the stream manifest "
                                      f"(manifest {frame.sha256_expected[:12]}, bytes {digest[:12]})")
        if frame.path is None:  # camera frame: keep exactly what the model saw (local only, never in Git)
            self._save_input_frame(job, jpeg)
        if self.finalized:
            # Saving the model input may have outlasted shutdown: never start a fresh model call for a
            # run that is already finalized and can no longer record its answer.
            raise RunFinalized(f"model call for {job['job_id']} was not started: the run was finalized")
        result = self.client.describe(jpeg)
        job.update(preprocess_s=result["preprocess_s"], t_send_mono=result["t_send_mono"],
                   t_recv_mono=result["t_recv_mono"], error=result["error"])
        self._persist("raw_exchange", job["job_id"], self.writer.out, "save_exchange",
                      job["job_id"], result["request"], result["response"] or {"error": result["error"]})
        response = result["response"]
        if not response:
            job.update(parse_status="watchdog_cancelled" if result["error"] == "watchdog_cancelled" else "request_error",
                       n_people=None)
            return "failed", None
        choices = response.get("choices") if isinstance(response, dict) else None
        if not choices or not isinstance(choices[0], dict):
            job.update(parse_status="bad_response", n_people=None, error="server response has no choices")
            return "failed", None
        choice = choices[0]
        content = (choice.get("message") or {}).get("content") or ""
        status, parsed, violations = parse_and_check(content, choice.get("finish_reason"))
        job.update(parse_status=status, schema_violations=violations, finish_reason=choice.get("finish_reason"),
                   has_think_block="<think>" in content or "</think>" in content,
                   n_people=len(parsed["people"]) if status.startswith("ok") else None,
                   timings=response.get("timings") or {}, usage=response.get("usage"))
        return "processed", parsed

    def _commit(self, job, parsed, outcome, stopped):
        """Post one job and count it, as one step. Returns None when the job was committed, or the reason
        why it had to be abandoned because shutdown finalized the run first (nothing is then counted)."""
        try:
            self.writer.post(job, parsed)
            failure = None
        except RunFinalized:
            return "response returned after the run was finalized"
        except SinkSealed as exc:   # refused by the sealed sink: that stage wrote nothing
            return f"{exc.stage} stage of the result refused after the run was finalized"
        except Exception as exc:  # cannot write results: stop the run, never lose a job silently
            failure = exc
        with self.lock:
            if self.finalized:
                # Shutdown finalized the run while this job was being posted: the counters are already
                # published with this job as pending, so nothing here may be counted or reported.
                return "shutdown finalized the run while this job was being posted; counted as pending"
            if failure is not None:
                self.fatal = self.fatal or (f"cannot write results for {job['job_id']}: "
                                            f"{type(failure).__name__}: {failure}")
                self.unposted.append(job["job_id"])
                self._note_evidence_failure(job["job_id"], failure)
                if outcome == "processed":
                    outcome = "failed"
            if stopped:
                # Still pending (stopped_in_flight is part of pending), so the reference stays; the job
                # line this call just wrote is recorded so a consumer does not count the job twice.
                self.acct["stopped_in_flight"] += 1
                entry = self.accepted.get(job["job_id"])
                if entry is not None:
                    entry.update(state="stopped", jobs_line_written=failure is None)
            else:
                self.acct[outcome] += 1
                self.accepted.pop(job["job_id"], None)   # committed terminal outcome: no longer pending
            self.in_flight = None
        return None

    def _abandon(self, job, reason):
        """A request outlived shutdown: report it through the log, the only channel left, and leave every
        finalized resource alone. The job stays counted as pending."""
        self.late_responses.append({"job_id": job["job_id"], "reason": reason,
                                    "parse_status": job.get("parse_status"), "error": job.get("error")})
        self._safe_log(f"[{job['job_id']}] abandoned after run finalization ({reason}): not posted, "
                       f"counted as pending")

    def _worker(self):
        while not self.stop_worker.is_set() and not self.fatal and not self.finalized:
            try:
                job, frame = self.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            job["start_mono"] = self.clock.monotonic()
            job["queue_wait_s"] = job["start_mono"] - job["enqueue_mono"]
            if not self._claim(job):
                # Shutdown finalized the run between taking this job off the queue and claiming it: it
                # stays pending with its frame reference, and nothing is read, sent or written for it.
                job.update(parse_status="abandoned_after_finalization", n_people=None)
                self._abandon(job, "the run was finalized before this job could be claimed")
                return
            lost = self._trace("start", job["job_id"])
            if lost is not None:
                # The queue trace is lost (here or on another thread): no model call may start, and this
                # job is failed with the same status as any other lost-evidence job.
                job.update(error=f"evidence_write_error: {lost}", parse_status="evidence_write_error",
                           n_people=None, end_mono=self.clock.monotonic())
                abandoned = self._commit(job, None, "failed", False)
                if abandoned:
                    self._abandon(job, abandoned)
                return
            outcome, parsed = "failed", None
            try:
                outcome, parsed = self._process(job, frame)
            except RunFinalized as exc:
                job.update(parse_status="abandoned_after_finalization", n_people=None)
                self._abandon(job, str(exc))
                return
            except InputIntegrityError as exc:
                job.update(error=f"input_integrity_error: {exc}", parse_status="input_integrity_error", n_people=None)
                if not self._stop_run(job, f"input integrity: {exc}"):
                    return
            except SinkSealed as exc:  # refused because the run is finalized: nothing was written
                job.update(parse_status="abandoned_after_finalization", n_people=None)
                self._abandon(job, f"{exc.stage} evidence stage refused by the sealed sink")
                return
            except EvidenceWriteError as exc:  # required evidence is lost: stop before any further model call
                job.update(error=f"evidence_write_error: {exc}", parse_status="evidence_write_error", n_people=None)
                if not self._stop_run(job, f"evidence not saved: {exc}", exc):
                    return
            except Exception as exc:  # any other failure is recorded on the job; the worker keeps going
                job.update(error=f"worker_exception: {type(exc).__name__}: {exc}", parse_status="worker_error",
                           n_people=None, traceback=traceback.format_exc(limit=6))
            job["end_mono"] = self.clock.monotonic()
            stopped = (self.stop_worker.is_set() and outcome == "failed"
                       and job.get("parse_status") in ("request_error", "watchdog_cancelled"))
            if stopped:
                # The run was stopped while this request was in flight: pending, not a model failure.
                job["parse_status"] = "stopped_in_flight"
            abandoned = self._commit(job, parsed, outcome, stopped)
            if abandoned:
                self._abandon(job, abandoned)
                return
            self._trace("finish", job["job_id"])
            self.log(f"[{job['job_id']}] {'stopped in flight' if stopped else outcome} parse={job['parse_status']} "
                     f"people={job.get('n_people')} queue={self.jobs.qsize()} wait={job['queue_wait_s']:.0f}s"
                     + (f" ERROR {job['error']}" if job.get("error") and not stopped else ""))

    # ---- shutdown ---------------------------------------------------------------------------------
    def _cancel_in_flight(self):
        """Ask the client to abort the request in flight (IF-03), without ever blocking on it.

        The call runs in a daemon thread and is waited for only `cancel_call_timeout_s`, so a client whose
        cancel() itself blocks cannot extend shutdown. Clients without `cancel()` cannot be interrupted at
        all; that request is abandoned at finalization instead of being waited for.
        """
        cancel = getattr(self.client, "cancel", None)
        if not callable(cancel):
            return False
        done = threading.Event()

        def call_cancel():
            try:
                cancel()
            except Exception as exc:
                self._safe_log(f"client cancel failed: {type(exc).__name__}: {exc}")
            finally:
                done.set()
        threading.Thread(target=call_cancel, daemon=True, name="b0-cancel").start()
        self.cancel_returned = done.wait(self.cancel_call_timeout_s)
        if not self.cancel_returned:
            self.log(f"WARNING: client cancel() did not return within {self.cancel_call_timeout_s:g} s; "
                     "continuing shutdown without it")
        return True

    def _seal_sink(self):
        """Seal the real sink so no further evidence stage can begin, whatever the worker already holds.

        Sinks without `seal()` only get the detached handle below, which cannot stop a call the worker has
        already entered; `RecordSink` implements sealing.
        """
        seal = getattr(self.sink, "seal", None)
        if not callable(seal):
            self.log("WARNING: this sink cannot be sealed; a write already entered may still continue")
            return False
        seal()
        return True

    def _finalize(self):
        """Hand the sink, the queue trace and the counters back to the caller (caller's thread, once)."""
        self.sink_sealed = self._seal_sink()        # refuse every evidence stage that has not begun
        self.writer = DetachedSink(self.sink.out)   # and refuse before the call for anything not started
        self._trace("end")
        with self.lock:
            self.finalized = True
            # The accepted-job registry is the authoritative pending membership: a job is pending from
            # the moment it is accepted until the locked step that counts it as processed or failed. The
            # queue's own view is recorded beside it, because a job between `get()` and its claim is
            # pending but no longer in the queue - the window that used to produce pending 0 with one
            # job still owed.
            queue_view = (self.jobs.qsize() + (1 if self.in_flight else 0)
                          + self.acct["stopped_in_flight"])
            self.acct["pending"] = len(self.accepted)
            # Same lock section as the published pending count: the references cannot describe a
            # different instant, and nothing can be added or removed afterwards.
            self.pending_jobs = self._pending_snapshot(self.acct["pending"], queue_view)
            self.trace_closed = True
            self.trace_f.close()

    def _shutdown(self, worker, sampler_stop, sampler_thread, stream_end_reason, drain_reason):
        """Stop the worker within a bounded time, finalize, and build the result snapshot."""
        self.stop_worker.set()
        worker.join(timeout=self.join_timeout_s)
        if worker.is_alive():   # the request outlived the join: cancel it, then wait only a short grace
            self.cancel_requested = self._cancel_in_flight()
            if self.cancel_requested:
                worker.join(timeout=self.cancel_grace_s)
        abandoned_job = self.in_flight if worker.is_alive() else None
        sampler_stop.set()
        sampler_thread.join(timeout=1.0)
        self._finalize()
        if abandoned_job:
            self.log(f"WARNING: request {abandoned_job} outlived the {self.join_timeout_s:g} s join "
                     f"(cancel requested: {self.cancel_requested}); it is abandoned, counted pending, and "
                     "can no longer write results or change accounting")
        a = self.acct
        pending_jobs = self.pending_jobs or {}
        checks = {
            "offered_eq_accepted_plus_dropped": a["offered"] == a["accepted"] + a["dropped_jobs"],
            "accepted_eq_processed_failed_pending": a["accepted"] == a["processed"] + a["failed"] + a["pending"],
            "frames_eq_skip_plus_offered": a["frames_seen"] == a["sampling_skip"] + a["offered"],
            "b0_no_dropped_jobs": a["dropped_jobs"] == 0,
            # every pending job is referenced by exactly one frame-level reference, and nothing else is
            "pending_jobs_referenced_exactly_once": bool(pending_jobs.get("reconciles_with_accounting")),
        }
        t_end = self.clock.monotonic()
        # Copies only: nothing the worker still holds is shared with the returned result.
        self.result = {"accounting": dict(a), "accounting_checks": checks, "accounting_ok": all(checks.values()),
                       "stream_end_reason": stream_end_reason, "drain_end_reason": drain_reason,
                       "fatal": self.fatal, "unposted_jobs": list(self.unposted),
                       "evidence_failures": [dict(f) for f in self.evidence_failures],
                       "pending_jobs": self.pending_jobs,
                       "in_flight_at_end": self.in_flight, "abandoned_in_flight": abandoned_job,
                       "cancel_requested": self.cancel_requested, "cancel_returned": self.cancel_returned,
                       "sink_sealed": self.sink_sealed, "source_error": self.source_error,
                       "t_run0_mono": self.t_run0, "t_stream_end_mono": self.t_stream_end, "t_end_mono": t_end,
                       "stream_wall_s": self.t_stream_end - self.t_run0, "run_wall_s": t_end - self.t_run0}
        return self.result

    # ---- main loop ----------------------------------------------------------------------------------
    def _stream_and_drain(self):
        """Sample the source, then drain the queue. Returns (stream_end_reason, drain_end_reason)."""
        next_tick, k = 0.0, 0
        stream_end_reason = "stream_end"
        try:
            for frame in self.source:
                if self.should_stop():
                    stream_end_reason = "stopped"
                    break
                if self.fatal:
                    stream_end_reason = "fatal"
                    break
                if not self.worker.is_alive():
                    stream_end_reason = "worker_died"
                    self.fatal = self.fatal or "worker thread died"
                    break
                self.acct["frames_seen"] += 1
                if frame.source_ts + 1e-9 < next_tick:
                    self.acct["sampling_skip"] += 1
                    continue
                job = {"job_id": f"j{k:05d}", "frame_id": frame.frame_id, "source_id": frame.source_id,
                       "source_ts": frame.source_ts, "tick_ts": next_tick,
                       "tick_slip_s": frame.source_ts - next_tick,
                       "capture_mono": frame.capture_mono, "capture_wall": frame.wall_time,
                       "enqueue_mono": self.clock.monotonic()}
                self._accept(job, frame)
                self._trace("enqueue", job["job_id"])
                k += 1
                next_tick = k * self.interval_s
        finally:
            self.t_stream_end = self.clock.monotonic()
        self.log(f"stream finished ({stream_end_reason}): {self.acct['accepted']} jobs accepted, "
                 f"queue={self.jobs.qsize()}; draining")

        drain_reason = "queue_empty"
        while self.jobs.qsize() > 0 or self.in_flight:
            if self.should_stop():
                drain_reason = "stopped"
                break
            if self.fatal:
                drain_reason = "fatal"
                break
            if not self.worker.is_alive():  # detected within 0.5 s, never left to the wall limit
                drain_reason = "worker_died"
                self.fatal = self.fatal or "worker thread died"
                break
            if self.wall_limit_s and self.clock.monotonic() - self.t_run0 >= self.wall_limit_s:
                drain_reason = "wall_limit"
                break
            self.clock.sleep(0.5)
        return stream_end_reason, drain_reason

    def run(self):
        self.t_stream_end = self.t_run0
        worker = threading.Thread(target=self._worker, daemon=True, name="b0-worker")
        self.worker = worker
        worker.start()
        sampler_stop = threading.Event()

        def sampler():
            while not sampler_stop.wait(1.0):
                self._trace("sample")
        sampler_thread = threading.Thread(target=sampler, daemon=True, name="b0-sampler")
        sampler_thread.start()

        try:
            stream_end_reason, drain_reason = self._stream_and_drain()
        except BaseException as exc:
            # A failing source (camera disconnect, unreadable manifest) or Ctrl-C must still shut the
            # worker down and finalize the run; the caller gets the original exception, and the finalized
            # result stays available as `self.result`.
            self.source_error = f"{type(exc).__name__}: {exc}"
            self.fatal = self.fatal or f"source stopped the run: {self.source_error}"
            self.log(f"source stopped the run: {self.source_error}; stopping the worker")
            self._shutdown(worker, sampler_stop, sampler_thread, "source_error", "source_error")
            raise
        return self._shutdown(worker, sampler_stop, sampler_thread, stream_end_reason, drain_reason)
