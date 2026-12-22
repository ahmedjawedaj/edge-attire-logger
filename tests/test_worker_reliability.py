"""Regressions for the two P1 worker findings in the reliability review notes (FIX-01 / #7, FIX-02 / #8).

FIX-01: losing required evidence - the model-input frame, the raw request, the raw response, the person
records or the job line - must stop the run before another model call, with the stage, path, job and the
original error, and with reconciled accounting. An injected *model* error still only fails its own job.

FIX-02: a request that outlives the shutdown join must never afterwards write a file, change accounting or
raise in its thread. Both a late success and a late failure are exercised, the returned result is checked
for immutability, and the cancellation path is checked to produce valid stopped-in-flight accounting.
"""
import copy
import hashlib
import inspect
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from baseline_scheduler import BaselineScheduler  # noqa: E402
from frame_source import Frame, ReplaySource, SourceStats  # noqa: E402
from record_sink import EvidenceWriteError, RecordSink, SinkSealed  # noqa: E402
from vlm_client import CANCELLED, MockVLM  # noqa: E402

FRAME = (REPO / "data" / "smoke" / "synthetic_scene.jpg").read_bytes()
ANSWER = '<think>mock</think>{"people": []}'


def replay_stream(root, n=60, fps=30):
    """n real frame files with recorded hashes, as a stream manifest."""
    (root / "f").mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n):
        (root / "f" / f"{i:04d}.jpg").write_bytes(FRAME)
        frames.append({"t": i / fps, "path": f"f/{i:04d}.jpg", "sha256": hashlib.sha256(FRAME).hexdigest()})
    return {"stream_id": "t", "fps": fps, "width": 800, "height": 600, "frames": frames, "duration_s": n / fps}


def snapshot(run_dir):
    """Every file under a run directory with its bytes, to prove nothing is written later."""
    return {str(p.relative_to(run_dir)): p.read_bytes() for p in sorted(run_dir.rglob("*")) if p.is_file()}


class FakeCameraSource:
    """Camera-like frames: JPEG bytes in memory, no file path, so the scheduler must save the model input."""

    def __init__(self, n=30, fps=30):
        self.n, self.fps = n, fps
        self.stats = SourceStats()
        self.duration_s = n / fps

    def __iter__(self):
        for i in range(self.n):
            self.stats.frames_emitted += 1
            yield Frame(frame_id=f"camera0:{i:06d}", source_id="camera0", source_ts=i / self.fps,
                        capture_mono=time.monotonic(), wall_time="2026-10-23T00:00:00.000+05:00",
                        width=800, height=600, data=FRAME)


class GatedSource:
    """A replay source that does not run ahead until the held request is really in flight, so the wall
    limit always fires with a request inside the model call (no timing race in the test)."""

    def __init__(self, inner, in_flight):
        self.inner, self.in_flight = inner, in_flight
        self.stats = inner.stats

    @property
    def duration_s(self):
        return self.inner.duration_s

    def __iter__(self):
        for i, frame in enumerate(self.inner):
            yield frame
            if i == 0:
                self.in_flight.wait(10)


class FailingFile:
    """An open result file on a device that rejects writes (the real sink keeps its own error handling)."""

    def __init__(self, inner, error):
        self.inner, self.error = inner, error

    def write(self, text):
        raise self.error

    def flush(self):
        self.inner.flush()

    def fileno(self):
        return self.inner.fileno()

    def close(self):
        self.inner.close()

    @property
    def closed(self):
        return self.inner.closed


class FailingSink(RecordSink):
    """A real sink whose filesystem fails for exactly one evidence stage."""

    STAGE_DIRS = {"requests": "request", "responses": "response", "frames": "input_frame"}

    def __init__(self, *a, fail_stage=None, error=None, **kw):
        super().__init__(*a, **kw)
        self.fail_stage = fail_stage
        self.error = error or OSError("disk full")
        if fail_stage == "records":
            self.records_f = FailingFile(self.records_f, self.error)
        elif fail_stage == "jobs":
            self.jobs_f = FailingFile(self.jobs_f, self.error)

    def _write(self, path, payload):
        if self.STAGE_DIRS.get(Path(path).parent.name) == self.fail_stage:
            raise self.error
        return super()._write(path, payload)


class FailingTraceWriter:
    """The scheduler's queue-trace writer on a device that rejects writes, for one chosen trace event."""

    def __init__(self, inner, fail_event, error=None):
        self.inner, self.fail_event = inner, fail_event
        self.error = error or OSError("disk full")

    def writerow(self, row):
        if row[1] == self.fail_event:
            raise self.error
        return self.inner.writerow(row)


class LegacySink:
    """A duck-typed sink from before `save_input_frame`/`EvidenceWriteError` existed: it raises a plain
    OSError. The scheduler must still classify that as lost evidence (adapter path)."""

    def __init__(self, inner, break_exchange=False):
        self.inner = inner
        self.out = inner.out
        self.break_exchange = break_exchange

    def save_exchange(self, job_id, request, response):
        if self.break_exchange:
            raise OSError("legacy sink: read-only filesystem")
        return self.inner.save_exchange(job_id, request, response)

    def post(self, job, parsed):
        return self.inner.post(job, parsed)

    def close(self):
        self.inner.close()


class HeldVLM(MockVLM):
    """A request that blocks until the test releases it, so that it outlives shutdown.

    `interruptible=False` is the real uninterruptible case: cancel() is recorded but the request keeps
    running. `interruptible=True` is a client whose cancel() actually aborts the request.
    """

    def __init__(self, hold_call=1, fail_on_release=False, interruptible=False, **kw):
        super().__init__(**kw)
        self.hold_call, self.fail_on_release, self.interruptible = hold_call, fail_on_release, interruptible
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()

    def cancel(self):
        super().cancel()
        if self.interruptible:
            self.release.set()

    def describe(self, jpeg):
        if self.calls + 1 != self.hold_call:
            return super().describe(jpeg)
        self.calls += 1
        self.entered.set()
        self.release.wait(60)
        t = time.monotonic()
        request = {"mock": True, "bytes": len(jpeg), "cache_prompt": False, "max_tokens": self.max_tokens}
        self.returned.set()
        if self.fail_on_release:
            raise RuntimeError("model failed long after shutdown")
        response = None if self.cancelled else {
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": ANSWER}}],
            "timings": {}, "usage": {}}
        return {"request": request, "response": response, "error": CANCELLED if self.cancelled else None,
                "preprocess_s": 0.0, "t_send_mono": t, "t_recv_mono": t}


class ThreadErrors:
    """Collect uncaught exceptions from any thread (a late worker error must not pass silently)."""

    def __enter__(self):
        self.errors = []
        self._previous = threading.excepthook
        threading.excepthook = self.errors.append
        return self

    def __exit__(self, *exc):
        threading.excepthook = self._previous
        return False

    @property
    def summary(self):
        return [f"{a.thread.name}: {a.exc_type.__name__}: {a.exc_value}" for a in self.errors]


class EvidenceLossStopsTheRun(unittest.TestCase):
    """FIX-01: injected request, response, model-input-frame, records and job-line write failures."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.run_dir = self.root / "run"

    def scheduler(self, source, client, sink):
        return BaselineScheduler(source, client, sink, interval_s=0.5, log=lambda m: None)

    def replay_run(self, client, sink):
        source = ReplaySource(replay_stream(self.root), self.root, speed=10)
        return self.scheduler(source, client, sink).run()

    def jobs_written(self):
        path = self.run_dir / "jobs.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []

    def assert_stopped_on_evidence(self, res, stage, job_id="j00000", original="disk full"):
        self.assertIsNotNone(res["fatal"], res)
        for expected in (stage, job_id, original):
            self.assertIn(expected, res["fatal"], res["fatal"])
        self.assertTrue(res["evidence_failures"], res)
        lost = res["evidence_failures"][0]
        self.assertEqual((lost["job_id"], lost["stage"]), (job_id, stage))
        self.assertTrue(lost["path"].startswith(str(self.run_dir)), lost)
        self.assertIn(original, lost["error"])
        self.assertTrue(res["accounting_ok"], res)
        a = res["accounting"]
        self.assertEqual(a["accepted"], a["processed"] + a["failed"] + a["pending"])

    def test_request_write_failure_stops_before_another_model_call(self):
        sink = FailingSink(self.run_dir, "t", "B0_test", {}, fail_stage="request")
        client = MockVLM(delay_s=0.01)
        res = self.replay_run(client, sink)
        sink.close()
        self.assert_stopped_on_evidence(res, "request")
        self.assertIn(os.path.join("requests", "j00000.json"), res["fatal"])
        self.assertEqual(client.calls, 1, "no further model call may run after evidence is lost")
        self.assertEqual([j["parse_status"] for j in self.jobs_written()], ["evidence_write_error"])

    def test_response_write_failure_stops_the_run(self):
        sink = FailingSink(self.run_dir, "t", "B0_test", {}, fail_stage="response")
        client = MockVLM(delay_s=0.01)
        res = self.replay_run(client, sink)
        sink.close()
        self.assert_stopped_on_evidence(res, "response")
        self.assertIn(os.path.join("responses", "j00000.json"), res["fatal"])
        self.assertEqual(client.calls, 1)
        self.assertTrue((self.run_dir / "requests" / "j00000.json").exists(), "the request was still kept")

    def test_camera_frame_write_failure_stops_before_the_model_call(self):
        sink = FailingSink(self.run_dir, "t", "B0_test", {}, fail_stage="input_frame",
                           error=OSError("no space left on device"))
        client = MockVLM(delay_s=0.01)
        res = self.scheduler(FakeCameraSource(n=30), client, sink).run()
        sink.close()
        self.assert_stopped_on_evidence(res, "input_frame", original="no space left on device")
        self.assertIn(os.path.join("frames", "j00000.jpg"), res["fatal"])
        self.assertEqual(client.calls, 0, "the model input must be saved before the model is called")

    def test_records_and_job_line_failures_stay_fatal(self):
        for stage in ("records", "jobs"):
            with self.subTest(stage=stage):
                self.setUp()
                sink = FailingSink(self.run_dir, "t", "B0_test", {}, fail_stage=stage)
                client = MockVLM(delay_s=0.01)
                res = self.replay_run(client, sink)
                sink.close()
                self.assertIn("cannot write results for j00000", res["fatal"])
                self.assertIn(stage, res["fatal"])
                self.assertIn("disk full", res["fatal"])
                self.assertEqual(res["unposted_jobs"], ["j00000"])
                self.assertEqual([f["stage"] for f in res["evidence_failures"]], [stage])
                self.assertTrue(res["accounting_ok"], res)
                self.assertEqual(client.calls, 1)

    def trace_failure_run(self, fail_event):
        sink = RecordSink(self.run_dir, "t", "B0_test", {})
        client = MockVLM(delay_s=0.01)
        sched = self.scheduler(ReplaySource(replay_stream(self.root), self.root, speed=10), client, sink)
        sched.trace = FailingTraceWriter(sched.trace, fail_event)
        with ThreadErrors() as thread_errors:
            res = sched.run()
        sink.close()
        return res, client, thread_errors

    def test_queue_trace_write_failure_stops_before_the_model_call(self):
        res, client, thread_errors = self.trace_failure_run("start")
        self.assert_stopped_on_evidence(res, "queue_trace")
        self.assertIn("queue_trace.csv", res["fatal"])
        self.assertEqual(client.calls, 0, "no model call may start once the queue trace is lost")
        self.assertEqual([j["parse_status"] for j in self.jobs_written()], ["evidence_write_error"])
        self.assertEqual(thread_errors.summary, [])

    def test_queue_trace_failure_on_the_source_loop_stops_the_run_cleanly(self):
        """Before this fix the OSError escaped run() and killed the worker thread."""
        res, client, thread_errors = self.trace_failure_run("enqueue")
        self.assertIn("queue_trace", res["fatal"])
        self.assertEqual([(f["job_id"], f["stage"]) for f in res["evidence_failures"]], [("j00000", "queue_trace")])
        self.assertEqual(res["stream_end_reason"], "fatal")
        self.assertEqual(client.calls, 0)
        self.assertTrue(res["accounting_ok"], res)
        self.assertEqual(thread_errors.summary, [])

    def test_queue_trace_lost_at_finalization_is_not_a_clean_run(self):
        res, client, thread_errors = self.trace_failure_run("end")
        self.assertGreater(client.calls, 0)
        self.assertIn("queue_trace", res["fatal"] or "", res)
        self.assertEqual([f["stage"] for f in res["evidence_failures"]], ["queue_trace"])
        self.assertTrue(res["accounting_ok"], res)
        self.assertEqual(thread_errors.summary, [])

    def test_legacy_sink_oserror_is_still_lost_evidence(self):
        sink = LegacySink(RecordSink(self.run_dir, "t", "B0_test", {}), break_exchange=True)
        client = MockVLM(delay_s=0.01)
        res = self.replay_run(client, sink)
        sink.close()
        self.assertIn("raw_exchange", res["fatal"])
        self.assertIn("read-only filesystem", res["fatal"])
        self.assertEqual([f["stage"] for f in res["evidence_failures"]], ["raw_exchange"])
        self.assertEqual(client.calls, 1)
        self.assertTrue(res["accounting_ok"], res)

    def test_legacy_sink_without_save_input_frame_still_keeps_camera_frames(self):
        sink = LegacySink(RecordSink(self.run_dir, "t", "B0_test", {}))
        self.assertFalse(hasattr(sink, "save_input_frame"))
        res = self.scheduler(FakeCameraSource(n=30), MockVLM(delay_s=0.01), sink).run()
        sink.close()
        self.assertIsNone(res["fatal"], res)
        self.assertEqual(res["evidence_failures"], [])
        self.assertEqual((self.run_dir / "frames" / "j00000.jpg").read_bytes(), FRAME)

    def test_evidence_is_written_in_the_documented_order_around_the_model_call(self):
        """The model input is persisted before the call; the raw exchange as soon as the call returns and
        before the next one. That ordering is what makes a persistence failure stop the run in time."""
        events = []

        class TracingSink(RecordSink):
            def _save(self, stage, job_id, path, payload):
                events.append(stage)
                return super()._save(stage, job_id, path, payload)

            def _append(self, stage, job_id, path, f, text):
                events.append(stage)
                return super()._append(stage, job_id, path, f, text)

        class TracingVLM(MockVLM):
            def describe(self, jpeg):
                events.append("model_call")
                return super().describe(jpeg)

        sink = TracingSink(self.run_dir, "t", "B0_test", {})
        res = self.scheduler(FakeCameraSource(n=30), TracingVLM(delay_s=0.0), sink).run()
        sink.close()
        self.assertIsNone(res["fatal"], res)
        one_job = ["input_frame", "model_call", "request", "response", "records", "jobs"]
        self.assertEqual(events[:len(one_job)], one_job)
        self.assertEqual(events, one_job * (len(events) // len(one_job)), "every job keeps that order")

    def test_model_error_is_not_an_evidence_failure(self):
        """An injected model/transport error behaves exactly as before: its own job fails, the run goes on."""
        class RaisingVLM(MockVLM):
            def describe(self, jpeg):
                result = super().describe(jpeg)
                if self.calls == 2:
                    raise OSError("model socket died")   # same exception class as a failing disk
                return result
        sink = RecordSink(self.run_dir, "t", "B0_test", {})
        client = RaisingVLM(delay_s=0.01, fail_every=3)
        res = self.replay_run(client, sink)
        sink.close()
        self.assertIsNone(res["fatal"], res)
        self.assertEqual(res["evidence_failures"], [])
        statuses = [j["parse_status"] for j in self.jobs_written()]
        self.assertIn("worker_error", statuses)
        self.assertIn("request_error", statuses)
        self.assertEqual(res["accounting"]["failed"],
                         statuses.count("worker_error") + statuses.count("request_error"))
        self.assertTrue(res["accounting_ok"], res)
        self.assertGreater(client.calls, 2, "the run continued after the model error")


class LateRequestCannotTouchFinalizedState(unittest.TestCase):
    """FIX-02: a request held until after run() returns, then released as success and as failure."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.run_dir = self.root / "run"

    def start_run(self, client, **kw):
        """Run the scheduler with one job held inside the model call; returns (result, sched, sink, elapsed)."""
        sink = RecordSink(self.run_dir, "t", "B0_test", {})
        source = GatedSource(ReplaySource(replay_stream(self.root, n=30), self.root, speed=10), client.entered)
        sched = BaselineScheduler(source, client, sink, interval_s=0.5, wall_limit_s=0.1,
                                  log=lambda m: None, **kw)
        t0 = time.monotonic()
        res = sched.run()
        elapsed = time.monotonic() - t0
        sink.close()   # exactly what run.py does right after the scheduler returns
        return res, sched, sink, elapsed

    def check_late_request(self, fail_on_release, join_timeout_s):
        client = HeldVLM(delay_s=0.0, hold_call=1, fail_on_release=fail_on_release)
        with ThreadErrors() as threads:
            res, sched, sink, elapsed = self.start_run(client, join_timeout_s=join_timeout_s)
            self.assertTrue(client.entered.is_set(), "the request was never in flight")
            self.assertFalse(client.returned.is_set(), "the request must still be running after run() returned")
            self.assertLess(elapsed, join_timeout_s + 6, "shutdown must stay bounded, never wait for the model")

            # Finalized state, recorded before the late response arrives.
            a = res["accounting"]
            self.assertTrue(res["accounting_ok"], res)
            self.assertEqual(a["accepted"], a["processed"] + a["failed"] + a["pending"])
            self.assertEqual(a["pending"], sched.jobs.qsize() + 1, res)
            self.assertEqual(a["processed"], 0)
            self.assertEqual(res["in_flight_at_end"], "j00000")
            self.assertEqual(res["abandoned_in_flight"], "j00000")
            self.assertTrue(sink.closed)
            self.assertTrue(sched.trace_f.closed)
            before_result, before_acct = copy.deepcopy(dict(res)), dict(sched.acct)
            before_files = snapshot(self.run_dir)

            client.release.set()
            self.assertTrue(client.returned.wait(10), "the held request never returned")
            sched.worker.join(10)
            self.assertFalse(sched.worker.is_alive(), "the abandoned worker thread did not finish")

            self.assertEqual(threads.summary, [], "the late request raised in its thread")
            self.assertEqual(snapshot(self.run_dir), before_files, "the late request wrote to finalized files")
            self.assertEqual(dict(res), before_result, "the returned result changed after finalization")
            self.assertEqual(dict(sched.acct), before_acct, "accounting changed after finalization")
            self.assertIn("stopped_in_flight", sched.acct, "the counter must stay valid (never popped)")
            self.assertEqual([late["job_id"] for late in sched.late_responses], ["j00000"])
            self.assertEqual(res["evidence_failures"], [], "abandoning a late response is not lost evidence")
        return res

    def test_late_success_after_the_five_second_join(self):
        """The review's reproduction: the request outlives the documented 5 s join, then succeeds."""
        self.assertEqual(inspect.signature(BaselineScheduler).parameters["join_timeout_s"].default, 5.0,
                         "the explicit five-second join policy stays the default")
        res = self.check_late_request(fail_on_release=False, join_timeout_s=5.0)
        self.assertIsNone(res["fatal"], res)
        self.assertEqual(res["drain_end_reason"], "wall_limit")

    def test_late_failure_is_abandoned_the_same_way(self):
        res = self.check_late_request(fail_on_release=True, join_timeout_s=0.5)
        self.assertIsNone(res["fatal"], res)

    def test_cancelled_request_is_counted_stopped_in_flight(self):
        """A client that honours cancel() finishes inside the grace window: a valid stopped-in-flight job."""
        client = HeldVLM(delay_s=0.0, hold_call=1, interruptible=True)
        with ThreadErrors() as threads:
            res, sched, sink, _ = self.start_run(client, join_timeout_s=0.3, cancel_grace_s=5.0)
        self.assertEqual(threads.summary, [])
        self.assertTrue(res["cancel_requested"])
        self.assertEqual(client.cancel_calls, 1)
        self.assertTrue(client.returned.is_set())
        self.assertIsNone(res["abandoned_in_flight"], res)
        self.assertEqual(sched.late_responses, [])
        self.assertEqual(res["accounting"]["stopped_in_flight"], 1)
        self.assertEqual(res["accounting"]["pending"], sched.jobs.qsize() + 1)
        self.assertTrue(res["accounting_ok"], res)
        self.assertIsNone(res["fatal"], res)
        jobs = [json.loads(x) for x in (self.run_dir / "jobs.jsonl").read_text().splitlines() if x.strip()]
        self.assertEqual([j["parse_status"] for j in jobs], ["stopped_in_flight"])
        self.assertTrue((self.run_dir / "responses" / "j00000.json").exists(), "the cancelled exchange is kept")

    def test_uninterruptible_client_without_cancel_is_reported_not_awaited(self):
        """No cancellation support: the request is never waited for, and the abandonment is logged."""
        class NoCancelVLM(HeldVLM):
            cancel = None
        logs = []
        client = NoCancelVLM(delay_s=0.0, hold_call=1)
        sink = RecordSink(self.run_dir, "t", "B0_test", {})
        source = GatedSource(ReplaySource(replay_stream(self.root, n=30), self.root, speed=10), client.entered)
        sched = BaselineScheduler(source, client, sink, interval_s=0.5, wall_limit_s=0.1,
                                  join_timeout_s=0.5, log=logs.append)
        with ThreadErrors() as threads:
            t0 = time.monotonic()
            res = sched.run()
            elapsed = time.monotonic() - t0
            sink.close()
            self.assertLess(elapsed, 5.0, "an uninterruptible request must not hold shutdown open")
            self.assertFalse(res["cancel_requested"])
            self.assertEqual(res["abandoned_in_flight"], "j00000")
            self.assertTrue(any("outlived" in m and "abandoned" in m for m in logs), logs[-3:])
            client.release.set()
            sched.worker.join(10)
        self.assertEqual(threads.summary, [])
        self.assertTrue(any("abandoned after run finalization" in m for m in logs), logs[-3:])
        self.assertEqual(snapshot(self.run_dir)["jobs.jsonl"], b"", "the abandoned job wrote no result line")

    def blocked_persistence_run(self, sink, blocked, release, **kw):
        """Run with a persistence call blocked inside the sink; release only after run() and close()."""
        client = MockVLM(delay_s=0.0)
        source = GatedSource(ReplaySource(replay_stream(self.root, n=30), self.root, speed=10), blocked)
        sched = BaselineScheduler(source, client, sink, interval_s=0.5,
                                  should_stop=lambda: blocked.is_set(), log=lambda m: None,
                                  join_timeout_s=0.01, cancel_grace_s=0.01, **kw)
        with ThreadErrors() as threads:
            t0 = time.monotonic()
            res = sched.run()
            sink.close()                      # the caller closes the sink, as run.py does
            elapsed = time.monotonic() - t0
            self.assertTrue(blocked.is_set(), "the persistence call was never reached")
            self.assertLess(elapsed, 5.0, "shutdown or close waited for the blocked write")
            self.assertEqual(res["accounting"]["pending"], 1, res)
            self.assertIsNone(res["fatal"], res)
            self.assertEqual(res["evidence_failures"], [])
            before = (copy.deepcopy(res), dict(sched.acct), snapshot(self.run_dir))

            release.set()
            sched.worker.join(10)
            self.assertFalse(sched.worker.is_alive(), "the blocked writer never finished")
        self.assertEqual(threads.summary, [], "the late write raised in its thread")
        self.assertEqual(res, before[0], "the returned result changed after finalization")
        self.assertEqual(dict(sched.acct), before[1], "accounting changed after finalization")
        self.assertIsNone(sched.fatal, "a finished run must not gain a fatal reason afterwards")
        self.assertEqual(sched.evidence_failures, [])
        self.assertEqual([late["job_id"] for late in sched.late_responses], ["j00000"])
        return res, sched, before[2]

    def test_post_blocked_until_after_close_writes_nothing_and_counts_nothing(self):
        """The reviewer's reproduction: post() is blocked before it writes, released after run() returned
        and the sink was closed. Nothing is written, nothing is counted, no closed-file error."""
        blocked, release = threading.Event(), threading.Event()

        class BlockedPost(RecordSink):
            def post(self, job, parsed):
                blocked.set()
                release.wait(30)
                return super().post(job, parsed)

        sink = BlockedPost(self.run_dir, "t", "B0_test", {})
        res, sched, files_before = self.blocked_persistence_run(sink, blocked, release)
        self.assertEqual(snapshot(self.run_dir), files_before, "a late write reached a closed file")
        self.assertEqual((self.run_dir / "jobs.jsonl").read_text(), "")
        self.assertIn("finalized", sched.late_responses[0]["reason"])

    def test_only_the_entered_write_finishes_and_the_next_stage_is_refused(self):
        """The request write had already started, so it finishes; the response stage of the same call must
        not begin after finalization, and no result line follows."""
        blocked, release = threading.Event(), threading.Event()

        class BlockedExchange(RecordSink):
            def _write(self, path, payload):
                if path.parent.name == "requests":
                    blocked.set()
                    release.wait(30)
                return super()._write(path, payload)

        sink = BlockedExchange(self.run_dir, "t", "B0_test", {})
        res, sched, _ = self.blocked_persistence_run(sink, blocked, release)
        self.assertTrue(res["sink_sealed"], "the sink must be sealed by finalization itself")
        self.assertTrue((self.run_dir / "requests" / "j00000.json").exists(),
                        "the write that had already started completed")
        self.assertFalse((self.run_dir / "responses" / "j00000.json").exists(),
                         "a second evidence stage was started after the run was finalized")
        self.assertEqual((self.run_dir / "jobs.jsonl").read_text(), "", "no result line after finalization")
        self.assertIn("response", sched.late_responses[0]["reason"])
        self.assertTrue(sink.closed)
        self.assertTrue(sink.jobs_f.closed, "the writer closed the files when it finished")
        self.assertTrue(sink.records_f.closed)

    def test_no_model_call_starts_after_finalization(self):
        """The input frame was still being persisted when the run was finalized: the model call that would
        have followed must not start at all."""
        blocked, release = threading.Event(), threading.Event()

        class BlockedFrame(RecordSink):
            def _write(self, path, payload):
                if path.parent.name == "frames":
                    blocked.set()
                    release.wait(30)
                return super()._write(path, payload)

        sink = BlockedFrame(self.run_dir, "t", "B0_test", {})
        client = MockVLM(delay_s=0.0)
        sched = BaselineScheduler(FakeCameraSource(n=30), client, sink, interval_s=0.5,
                                  should_stop=lambda: blocked.is_set(), log=lambda m: None,
                                  join_timeout_s=0.01, cancel_grace_s=0.01)
        with ThreadErrors() as threads:
            res = sched.run()
            sink.close()
            self.assertTrue(blocked.is_set(), "the frame write was never reached")
            self.assertEqual(res["accounting"]["pending"], sched.jobs.qsize() + 1, res)
            self.assertEqual(res["in_flight_at_end"], "j00000")
            self.assertIsNone(res["fatal"], res)
            before = (copy.deepcopy(res), dict(sched.acct))

            release.set()
            sched.worker.join(10)
            self.assertFalse(sched.worker.is_alive())
        self.assertEqual(threads.summary, [])
        self.assertEqual(client.calls, 0, "a model call started after the run was finalized")
        self.assertTrue((self.run_dir / "frames" / "j00000.jpg").exists(), "the entered frame write finished")
        self.assertEqual(list((self.run_dir / "requests").iterdir()), [])
        self.assertEqual((self.run_dir / "jobs.jsonl").read_text(), "")
        self.assertEqual(res, before[0])
        self.assertEqual(dict(sched.acct), before[1])
        self.assertIsNone(sched.fatal)
        self.assertEqual(sched.evidence_failures, [])
        self.assertIn("model call", sched.late_responses[0]["reason"])

    def test_source_failure_still_stops_the_worker_and_finalizes(self):
        """A camera disconnect (source exception) must not leave a writing worker behind: the exception
        reaches the caller, but the run is shut down and finalized first."""
        client = HeldVLM(delay_s=0.0, hold_call=1)
        sink = RecordSink(self.run_dir, "t", "B0_test", {})

        class BreakingSource:
            """Yields frames, then fails like a disconnected camera once a request is in flight."""

            def __init__(self, inner, entered):
                self.inner, self.entered = inner, entered
                self.stats = inner.stats

            def __iter__(self):
                for i, frame in enumerate(self.inner):
                    yield frame
                    if i == 0:
                        self.entered.wait(10)
                        raise OSError("camera disconnected")

        source = BreakingSource(ReplaySource(replay_stream(self.root, n=30), self.root, speed=10),
                                client.entered)
        sched = BaselineScheduler(source, client, sink, interval_s=0.5, join_timeout_s=0.2,
                                  cancel_grace_s=0.2, log=lambda m: None)
        with ThreadErrors() as threads:
            with self.assertRaises(OSError) as raised:
                sched.run()
            sink.close()
            self.assertIn("camera disconnected", str(raised.exception))
            res = sched.result
            self.assertIsNotNone(res, "the finalized result must stay available after a source failure")
            self.assertEqual(res["source_error"], "OSError: camera disconnected")
            self.assertIn("camera disconnected", res["fatal"])
            self.assertEqual(res["stream_end_reason"], "source_error")
            self.assertEqual(res["accounting"]["pending"], 1)
            self.assertTrue(res["accounting_ok"], res)
            self.assertTrue(sched.trace_f.closed, "the queue trace was closed")
            before = (copy.deepcopy(res), dict(sched.acct), snapshot(self.run_dir))

            client.release.set()
            sched.worker.join(10)
            self.assertFalse(sched.worker.is_alive())
        self.assertEqual(threads.summary, [])
        self.assertEqual(snapshot(self.run_dir), before[2], "the late request wrote after the source failed")
        self.assertEqual(dict(sched.acct), before[1])
        self.assertEqual(res, before[0])
        self.assertEqual([late["job_id"] for late in sched.late_responses], ["j00000"])

    def test_result_is_a_plain_snapshot_a_consumer_can_extend(self):
        """run.py reads the result and adds its own keys: it must be a plain, serialisable dict whose
        values are copies of the scheduler's live state."""
        sink = RecordSink(self.run_dir, "t", "B0_test", {})
        source = ReplaySource(replay_stream(self.root, n=30), self.root, speed=10)
        sched = BaselineScheduler(source, MockVLM(delay_s=0.0), sink, interval_s=0.5, log=lambda m: None)
        res = sched.run()
        sink.close()
        self.assertIs(type(res), dict)
        self.assertEqual(json.loads(json.dumps(res))["accounting"], res["accounting"])
        res["my_consumer_key"] = 1                    # consumers may extend the result
        res["accounting"]["processed"] = -1           # copies: the scheduler's own state is untouched
        res["unposted_jobs"].append("j99999")
        res["evidence_failures"].append({"job_id": "j99999"})
        self.assertNotEqual(sched.acct["processed"], -1)
        self.assertEqual(sched.unposted, [])
        self.assertEqual(sched.evidence_failures, [])


class SinkLifecycle(unittest.TestCase):
    """The sink refuses late writes with a typed error instead of 'I/O operation on closed file'."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.sink = RecordSink(self.root / "run", "t", "B0_test", {})
        self.job = {"job_id": "j00000", "frame_id": "t:000000", "source_id": "t", "source_ts": 0.0,
                    "capture_wall": "2026-10-23T00:00:00+05:00", "parse_status": "ok", "enqueue_mono": 0.0}

    def tearDown(self):
        self.sink.close()

    def test_writes_after_close_raise_typed_evidence_errors(self):
        self.sink.post(dict(self.job), {"people": []})
        self.sink.close()
        self.sink.close()   # idempotent
        for name, call in (("post", lambda: self.sink.post(dict(self.job), {"people": []})),
                           ("save_exchange", lambda: self.sink.save_exchange("j00001", {"a": 1}, {"b": 2})),
                           ("save_input_frame", lambda: self.sink.save_input_frame("j00001", FRAME))):
            with self.subTest(name):
                with self.assertRaises(SinkSealed) as caught:
                    call()
                self.assertIn("sink already closed", str(caught.exception))
                self.assertEqual(caught.exception.job_id, "j00000" if name == "post" else "j00001")
        self.assertEqual(len((self.root / "run" / "jobs.jsonl").read_text().splitlines()), 1)
        self.assertEqual(list((self.root / "run" / "requests").iterdir()), [])

    def test_sealing_refuses_further_stages_but_leaves_the_files_open(self):
        """seal() is not close(): it only refuses stages that have not begun."""
        self.sink.seal()
        self.assertFalse(self.sink.closed)
        self.assertFalse(self.sink.jobs_f.closed)
        with self.assertRaises(SinkSealed) as caught:
            self.sink.post(dict(self.job), {"people": []})
        self.assertIn("sink sealed", str(caught.exception))
        self.assertEqual(caught.exception.stage, "records")
        self.assertEqual((self.root / "run" / "jobs.jsonl").read_text(), "")
        self.sink.close()

    def held_stage(self, sink, blocked, release, call):
        """Start one sink call in a thread, wait until it is inside its first stage, then seal by closing;
        release afterwards. Returns the exception the call raised, if any."""
        box = {}

        def run_call():
            try:
                call()
            except BaseException as exc:
                box["raised"] = exc
        thread = threading.Thread(target=run_call, name="sink-writer")
        thread.start()
        self.assertTrue(blocked.wait(10), "the first stage was never reached")
        sink.close()                 # the run owner finalizes while the first stage is still running
        release.set()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        return box.get("raised")

    def test_sealing_refuses_the_response_after_an_entered_request_write(self):
        """The reviewer's direct reproduction: both files must not be created when the request write was
        held across the seal."""
        blocked, release = threading.Event(), threading.Event()

        class BlockedRequest(RecordSink):
            def _write(self, path, payload):
                if path.parent.name == "requests":
                    blocked.set()
                    release.wait(30)
                return super()._write(path, payload)

        sink = BlockedRequest(self.root / "held", "t", "B0_test", {})
        raised = self.held_stage(sink, blocked, release,
                                 lambda: sink.save_exchange("j00000", {"a": 1}, {"b": 2}))
        self.assertIsInstance(raised, SinkSealed)
        self.assertEqual(raised.stage, "response")
        self.assertTrue((self.root / "held" / "requests" / "j00000.json").exists(),
                        "the stage already running finished")
        self.assertFalse((self.root / "held" / "responses" / "j00000.json").exists(),
                         "a new file was begun after the sink was sealed")
        self.assertTrue(sink.closed)

    def test_sealing_refuses_the_job_line_after_an_entered_records_append(self):
        blocked, release = threading.Event(), threading.Event()

        class BlockingFile:
            """An open result file whose write blocks inside the authorised stage."""

            def __init__(self, inner):
                self.inner = inner

            def write(self, text):
                blocked.set()
                release.wait(30)
                return self.inner.write(text)

            def flush(self):
                self.inner.flush()

            def fileno(self):
                return self.inner.fileno()

            def close(self):
                self.inner.close()

            @property
            def closed(self):
                return self.inner.closed

        sink = RecordSink(self.root / "held", "t", "B0_test", {})
        sink.records_f = BlockingFile(sink.records_f)
        job = dict(self.job, parse_status="ok")
        person = {"upper_colour": "red", "lower_colour": "black", "outerwear": "none",
                  "bag": "absent", "glasses": "absent"}
        raised = self.held_stage(sink, blocked, release, lambda: sink.post(job, {"people": [person]}))
        self.assertIsInstance(raised, SinkSealed)
        self.assertEqual(raised.stage, "jobs")
        self.assertEqual(len((self.root / "held" / "records.jsonl").read_text().splitlines()), 1,
                         "the records append already running finished")
        self.assertEqual((self.root / "held" / "jobs.jsonl").read_text(), "",
                         "a job line was appended after the sink was sealed")

    def test_evidence_error_carries_stage_path_and_original_error(self):
        boom = OSError("disk full")

        class Broken(RecordSink):
            def _write(self, path, payload):
                raise boom
        sink = Broken(self.root / "broken", "t", "B0_test", {})
        with self.assertRaises(EvidenceWriteError) as caught:
            sink.save_exchange("j00007", {"a": 1}, {"b": 2})
        exc = caught.exception
        self.assertEqual((exc.stage, exc.job_id, exc.error), ("request", "j00007", boom))
        self.assertTrue(exc.path.endswith(os.path.join("requests", "j00007.json")), exc.path)
        self.assertIn("disk full", str(exc))
        sink.close()

    def test_input_frame_round_trip(self):
        self.assertEqual(Path(self.sink.save_input_frame("j00042", FRAME)).read_bytes(), FRAME)
        self.sink.close()


if __name__ == "__main__":
    unittest.main()
