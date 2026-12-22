"""Integration regressions for the glue between the entry point, the scheduler and the evaluator.

Three failure modes are pinned here, each at the level where the defect actually lived:

1. `run.py` lifecycle. A run that ends on a source failure, a Ctrl-C or a failed cleanup must still write a
   terminal `run_manifest.json` carrying the *finalized* scheduler snapshot (accounting, pending jobs,
   evidence failures, cancellation and sealing flags), must close the result files, and must never report
   `completed` with evidence it could not save or resources it could not seal. Cleanup failures are
   recorded without masking the error that ended the run.
2. Pending-job references (`IF-04.pending_jobs`). `pending` alone cannot say which footage a stopped run
   still owed a description for, so every accepted job keeps its source metadata until it is committed.
   The snapshot must reconcile with `accepted = processed + failed + pending`, must keep a stopped job
   that already has its censored `jobs.jsonl` row exactly once, and must not change afterwards.
3. Evaluator attribution (policy D22). A passage captured by a job that never finished is a censored miss,
   not a sampling miss and never posted output; a run without those references is attribution-unknown
   rather than silently read as "never sampled"; contradictory references block scoring.

Deterministic by construction: threading Events, scripted sources and explicit fixtures, no repeat timing
loops, no model, no network, no Pi.  python -m unittest discover -s tests -v
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))

import baseline_scheduler  # noqa: E402
import frame_source  # noqa: E402
import metrics_collector  # noqa: E402
import record_sink  # noqa: E402
import run  # noqa: E402
import run as run_module  # noqa: E402  the same module under the name the metrics tests read it by
import vlm_client  # noqa: E402
from baseline_scheduler import PENDING_JOBS_VERSION, BaselineScheduler  # noqa: E402
from evaluation import evaluate, policy  # noqa: E402
from evaluation.inputs import InputError  # noqa: E402
from frame_source import Frame, SourceStats  # noqa: E402
from record_sink import RecordSink, SinkSealed  # noqa: E402
from vlm_client import CANCELLED, MockVLM  # noqa: E402

ANSWER = '<think>mock</think>{"people": []}'
#: this fixture's stream id; its run folders are written to a private results root, never the shared one
STREAM_ID = "lifecycle_mock"


def synthetic_jpeg(path, size=(800, 600)):
    """A real decodable JPEG of the declared size (the official preflight decodes every frame)."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (90, 110, 130)).save(path, "JPEG", quality=85)
    return path.read_bytes()


# ---- run.py lifecycle -----------------------------------------------------------------------------
class HeldMockVLM(MockVLM):
    """A mock whose first request blocks until `cancel()` releases it, so shutdown has a request in flight."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.entered = threading.Event()
        self.release = threading.Event()
        self.returned = threading.Event()

    def cancel(self):
        super().cancel()
        self.release.set()          # a client that honours cancellation

    def describe(self, jpeg):
        if self.calls:
            return super().describe(jpeg)
        self.calls += 1
        self.entered.set()
        self.release.wait(30)
        self.returned.set()
        request = {"mock": True, "bytes": len(jpeg), "cache_prompt": False, "max_tokens": self.max_tokens}
        return {"request": request, "response": None, "error": CANCELLED,
                "preprocess_s": 0.0, "t_send_mono": 1.0, "t_recv_mono": 2.0}


class ScriptedSource:
    """Yields chosen frames with no wall-clock pacing, then optionally fails (camera disconnect, Ctrl-C).

    `wait_for` lets the script hold the source until the first request is really in flight, so the
    shutdown path is exercised with a known queue state instead of a timing race.
    """

    def __init__(self, frame_path, timestamps, stream_id=STREAM_ID, error=None, wait_for=None):
        self.frame_path = Path(frame_path)
        self.timestamps = list(timestamps)
        self.stream_id = stream_id
        self.error = error
        self.wait_for = wait_for
        self.stats = SourceStats()
        self.sha256 = hashlib.sha256(self.frame_path.read_bytes()).hexdigest()

    @property
    def duration_s(self):
        return (self.timestamps[-1] if self.timestamps else 0.0) + 0.5

    def __iter__(self):
        for i, ts in enumerate(self.timestamps):
            self.stats.frames_emitted += 1
            yield Frame(frame_id=f"{self.stream_id}:{i:06d}", source_id=self.stream_id, source_ts=float(ts),
                        capture_mono=1000.0 + float(ts), wall_time="2026-10-24T00:00:00.000+05:00",
                        width=800, height=600, path=self.frame_path, sha256_expected=self.sha256)
        if self.wait_for is not None:
            self.wait_for.wait(30)
        if self.error is not None:
            raise self.error


class FastShutdownScheduler(BaselineScheduler):
    """The real scheduler with a short join, so an entry-point test does not sit out the 5 s policy join.

    The join/cancel policy itself is covered by tests/test_worker_reliability.py; what matters here is
    what run.py does with the finalized result.
    """

    def __init__(self, *a, **kw):
        kw.setdefault("join_timeout_s", 0.3)
        kw.setdefault("cancel_grace_s", 10.0)
        kw.setdefault("cancel_call_timeout_s", 1.0)
        super().__init__(*a, **kw)


class RecordingSink(RecordSink):
    """The real sink, remembered by the test so it can be inspected after run.py has finished with it."""

    instances = []

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        RecordingSink.instances.append(self)


class UnclosableSink(RecordingSink):
    """A sink whose `close()` fails, e.g. a result device that disappears during shutdown.

    The files themselves are still released (the test must not leak handles); what is exercised is what
    run.py does with a cleanup step that raised.
    """

    def close(self):
        super().close()
        raise OSError("result device disappeared during shutdown")


class BaselineRunCase(unittest.TestCase):
    """Drives `run.py baseline --mock-vlm` end to end over a valid synthetic replay fixture.

    Each instance writes its run folders into its **own** temporary results root (`run.RESULTS` is
    pointed there for the duration of the test), so a fixture never reads, sweeps or deletes anything in
    the repository's shared `results/` folder. That keeps real run evidence and a concurrently running
    benchmark safe, and makes `run_dir()` unambiguous: exactly one run folder exists, this test's own.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 lifecycle ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.results = self.root / "results"
        self.results.mkdir()
        results_patcher = patch.object(run, "RESULTS", self.results)
        results_patcher.start()
        self.addCleanup(results_patcher.stop)
        self.data_root = self.root / "data"
        self.jpeg = synthetic_jpeg(self.data_root / "frames" / "f0000.jpg")
        digest = hashlib.sha256(self.jpeg).hexdigest()
        self.stream_path = self.root / "stream.json"
        self.stream_path.write_text(json.dumps({
            "stream_id": STREAM_ID, "fps": 2, "width": 800, "height": 600, "duration_s": 2.0,
            "purpose": "synthetic mock-harness fixture (no model, no dataset frame)",
            "frames": [{"t": round(i * 0.5, 4), "path": "frames/f0000.jpg", "sha256": digest}
                       for i in range(4)]}))
        self.server_bin = self.root / "build" / "llama-server"
        self.server_bin.parent.mkdir(parents=True)
        self.server_bin.write_bytes(b"not launched: the mock path loads nothing")
        self.models = self.root / "gguf"
        self.models.mkdir()
        RecordingSink.instances = []
        patcher = patch.dict("os.environ", {"EDGELOG_DATA_ROOT": str(self.data_root)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def args(self, **overrides):
        base = dict(config=str(REPO / "configs/b0_teacher.yaml"), stream=str(self.stream_path), camera=False,
                    duration=None, device="/dev/video0", consent_confirmed=False, speed=1.0,
                    platform=None, backend=None, server_bin=self.server_bin, model_dir=self.models,
                    port=None, threads=None, wall_limit=None, ready_timeout=5, mock_vlm=0.0,
                    note="integration lifecycle regression")
        base.update(overrides)
        return argparse.Namespace(**base)

    def run_dir(self):
        """This fixture's one run folder, from its private results root (never the shared one)."""
        created = sorted(path for path in self.results.iterdir() if path.is_dir())
        self.assertEqual(len(created), 1, created)
        return created[0]

    def manifest(self):
        return json.loads((self.run_dir() / "run_manifest.json").read_text())

    def jobs_written(self):
        path = self.run_dir() / "jobs.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []

    def run_baseline(self, source=None, client=None, sink_class=RecordingSink, **overrides):
        """Run cmd_baseline with an optional scripted source/client, the real sink and real scheduler."""
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(record_sink, "RecordSink", sink_class))
            stack.enter_context(patch.object(baseline_scheduler, "BaselineScheduler", FastShutdownScheduler))
            if source is not None:
                stack.enter_context(patch.object(frame_source, "ReplaySource", lambda *a, **kw: source))
            if client is not None:
                stack.enter_context(patch.object(vlm_client, "MockVLM", lambda *a, **kw: client))
            return run.cmd_baseline(self.args(**overrides))


class TestFixtureIsolation(unittest.TestCase):
    """Two fixture instances must not see, sweep or delete each other's runs - or real evidence.

    The combined suite failed with `run_dir()` finding two `lifecycle_mock` folders in the shared
    `results/` directory, because every instance diffed that one global folder and deleted whatever was
    new to it. Each instance now writes into its own temporary results root, so the shared folder - where
    accepted gate evidence and a concurrently running benchmark live - is neither read nor written.
    """

    def instance(self):
        """A started BaselineRunCase, driven directly so two can be alive at the same time."""
        case = BaselineRunCase("run_dir")
        case.setUp()
        self.addCleanup(case.doCleanups)
        return case

    def test_a_second_instance_is_unaffected_by_the_first_ones_leftover_run(self):
        """The suite failure's shape: the previous test's run folder is still on disk.

        Runs are driven in the order unittest uses - one instance's run completes before the next starts -
        but the first instance is deliberately left un-torn-down, so its folder exists while the second
        runs. With private roots the second still sees exactly one run folder: its own.
        """
        first = self.instance()
        self.assertEqual(first.run_baseline(), 0)
        first_run = first.run_dir()

        second = self.instance()
        self.assertNotEqual(first.results, second.results)
        self.assertEqual(second.run_baseline(), 0)
        second_run = second.run_dir()

        self.assertNotEqual(first_run, second_run)
        self.assertTrue(first_run.is_dir(), "the first instance's evidence was deleted by the second")
        for case, own in ((first, first_run), (second, second_run)):
            self.assertEqual([p.name for p in case.results.iterdir()], [own.name])
            self.assertTrue((own / "run_manifest.json").is_file())

    def test_a_run_folder_is_written_to_the_private_root_not_the_shared_one(self):
        case = self.instance()
        before = {path.name for path in (REPO / "results").iterdir()}
        self.assertEqual(case.run_baseline(), 0)
        self.assertEqual(case.run_dir().parent, case.results)
        self.assertEqual({path.name for path in (REPO / "results").iterdir()}, before,
                         "the shared results/ folder must be untouched by a harness test")

    def test_an_unrelated_sentinel_in_the_shared_results_folder_survives(self):
        sentinel = REPO / "results" / "sentinel_concurrent_benchmark_do_not_delete"
        sentinel.mkdir()
        self.addCleanup(lambda: sentinel.exists() and sentinel.rmdir())
        case = self.instance()
        self.assertEqual(case.run_baseline(), 0)
        case.doCleanups()                      # teardown must not reach outside its own root either
        self.assertTrue(sentinel.is_dir(), "a concurrent run's folder was deleted by a test fixture")

    def test_production_still_defaults_to_the_shared_results_folder(self):
        self.assertIsNone(run.RESULTS)                      # no override outside a harness test
        self.assertEqual(run.results_root(), REPO / "results")


class TestRunEndsWithTerminalEvidence(BaselineRunCase):
    def held_run(self, error):
        """A run whose four jobs are accepted, one held in flight, and whose source then fails."""
        client = HeldMockVLM(delay_s=0.0)
        source = ScriptedSource(self.data_root / "frames" / "f0000.jpg", [0.0, 30.0, 60.0, 90.0],
                                error=error, wait_for=client.entered)
        code = self.run_baseline(source=source, client=client)
        self.assertTrue(client.entered.is_set(), "no request was ever in flight")
        return code, self.manifest()

    def test_a_source_failure_still_saves_the_finalized_pending_evidence(self):
        code, manifest = self.held_run(RuntimeError("camera disconnected"))
        self.assertEqual(code, 1)
        self.assertEqual(manifest["run_completion_status"], "terminated")
        self.assertIn("camera disconnected", manifest["termination_reason"])
        # The snapshot the scheduler kept after run() raised is in the manifest, not lost.
        self.assertEqual(manifest["run_lifecycle"]["result_source"],
                         "recovered from scheduler.result after run() raised")
        self.assertIn("camera disconnected", manifest["source_error"])
        accounting = manifest["job_frame_accounting"]
        self.assertEqual(accounting["accepted"], 4)
        self.assertEqual(accounting["accepted"],
                         accounting["processed"] + accounting["failed"] + accounting["pending"])
        self.assertTrue(manifest["accounting_checks"]["pending_jobs_referenced_exactly_once"])
        pending = manifest["pending_jobs"]
        self.assertEqual(pending["version"], PENDING_JOBS_VERSION)
        self.assertEqual(len(pending["jobs"]), accounting["pending"])
        self.assertTrue(pending["reconciles_with_accounting"], pending)
        # Every undrained job names the footage it owes a description for.
        self.assertEqual([j["source_ts"] for j in pending["jobs"]], [0.0, 30.0, 60.0, 90.0])
        self.assertEqual({j["source_id"] for j in pending["jobs"]}, {STREAM_ID})
        self.assertTrue(all(j["frame_id"].startswith(f"{STREAM_ID}:") for j in pending["jobs"]))
        self.assertIn(pending["jobs"][0]["state"], ("stopped", "in_flight"))
        self.assertEqual({j["state"] for j in pending["jobs"][1:]}, {"queued"})
        # Resources and evidence are accounted for; nothing was lost.
        self.assertTrue(manifest["sink_sealed"])
        self.assertTrue(manifest["run_lifecycle"]["sink_closed"])
        self.assertEqual(manifest["run_lifecycle"]["problems"], [])
        self.assertEqual(manifest["evidence_failures"], [])
        self.assertEqual(manifest["unposted_jobs"], [])

    def test_keyboard_interrupt_is_a_terminal_manifest_with_the_same_evidence(self):
        code, manifest = self.held_run(KeyboardInterrupt())
        self.assertEqual(code, 1)
        self.assertEqual(manifest["run_completion_status"], "terminated")
        self.assertEqual(manifest["termination_reason"].split(";")[0], "interrupted by user")
        self.assertEqual(len(manifest["pending_jobs"]["jobs"]), manifest["job_frame_accounting"]["pending"])
        self.assertTrue(manifest["sink_sealed"])
        self.assertIsNotNone(manifest["ended_at"])

    def test_a_failed_cleanup_is_recorded_and_never_masks_the_original_error(self):
        client = HeldMockVLM(delay_s=0.0)
        source = ScriptedSource(self.data_root / "frames" / "f0000.jpg", [0.0, 30.0],
                                error=RuntimeError("camera disconnected"), wait_for=client.entered)
        code = self.run_baseline(source=source, client=client, sink_class=UnclosableSink)
        manifest = self.manifest()
        self.assertEqual(code, 1)
        reason = manifest["termination_reason"]
        self.assertTrue(reason.startswith("RuntimeError: camera disconnected"), reason)
        self.assertIn("result device disappeared", reason)
        self.assertFalse(manifest["run_lifecycle"]["sink_closed"])
        self.assertEqual(len(manifest["run_lifecycle"]["problems"]), 1)
        self.assertEqual(manifest["run_completion_status"], "terminated")

    def test_a_clean_mock_replay_completes_with_no_pending_references(self):
        """The 2 s synthetic replay through the real ReplaySource: completed, nothing left owed."""
        code = self.run_baseline()
        manifest = self.manifest()
        self.assertEqual(manifest["run_completion_status"], "completed", manifest["termination_reason"])
        self.assertEqual(code, 0)
        self.assertEqual(manifest["job_frame_accounting"]["pending"], 0)
        self.assertEqual(manifest["pending_jobs"]["jobs"], [])
        self.assertEqual(manifest["pending_jobs"]["counts"], {"queued": 0, "in_flight": 0, "stopped": 0})
        self.assertTrue(manifest["accounting_checks"]["pending_jobs_referenced_exactly_once"])
        self.assertTrue(manifest["accounting_ok"])
        self.assertTrue(manifest["sink_sealed"])
        self.assertEqual(len(self.jobs_written()), manifest["job_frame_accounting"]["processed"])

    def test_nothing_can_be_appended_to_the_result_files_after_the_run_returns(self):
        self.run_baseline()
        sink = RecordingSink.instances[-1]
        self.assertTrue(sink.sealed)
        self.assertTrue(sink.closed)
        before = (self.run_dir() / "jobs.jsonl").read_bytes()
        job = {"job_id": "j09999", "frame_id": "late:000000", "source_id": STREAM_ID,
               "source_ts": 1.0, "capture_wall": "2026-10-24T00:00:00.000+05:00", "parse_status": "ok"}
        with self.assertRaises(SinkSealed):
            sink.post(job, {"people": [{"upper_colour": "red"}]})
        with self.assertRaises(SinkSealed):
            sink.save_exchange("j09999", {"late": True}, {"late": True})
        self.assertEqual((self.run_dir() / "jobs.jsonl").read_bytes(), before)
        self.assertFalse((self.run_dir() / "requests" / "j09999.json").exists())


class TestSchedulerEvidenceIsNeverAssumed(unittest.TestCase):
    """run.scheduler_evidence: honest handling of a scheduler that reports less than this one."""

    @staticmethod
    def manifest(**kw):
        base = {"run_completion_status": "completed", "termination_reason": None}
        base.update(kw)
        return base

    def test_shutdown_fields_are_recorded_verbatim(self):
        manifest = self.manifest()
        run.scheduler_evidence(manifest, {"evidence_failures": [], "unposted_jobs": [],
                                          "abandoned_in_flight": None, "cancel_requested": True,
                                          "cancel_returned": False, "sink_sealed": True,
                                          "source_error": None, "in_flight_at_end": "j00003",
                                          "pending_jobs": {"version": "1.0.0", "jobs": [],
                                                           "reconciles_with_accounting": True}})
        self.assertTrue(manifest["cancel_requested"])
        self.assertFalse(manifest["cancel_returned"])
        self.assertEqual(manifest["in_flight_at_end"], "j00003")
        self.assertEqual(manifest["run_completion_status"], "completed")

    def test_an_unsealed_sink_cannot_stay_completed(self):
        manifest = self.manifest()
        run.scheduler_evidence(manifest, {"sink_sealed": False})
        self.assertEqual(manifest["run_completion_status"], "terminated")
        self.assertIn("could not be sealed", manifest["termination_reason"])

    def test_unreconciled_pending_references_cannot_stay_completed(self):
        manifest = self.manifest()
        run.scheduler_evidence(manifest, {"sink_sealed": True, "pending_jobs": {
            "reconciles_with_accounting": False, "problems": ["2 reference(s) for 3 pending job(s)"]}})
        self.assertEqual(manifest["run_completion_status"], "terminated")
        self.assertIn("do not reconcile", manifest["termination_reason"])
        self.assertIn("2 reference(s) for 3 pending job(s)", manifest["termination_reason"])

    def test_an_older_scheduler_is_reported_as_unreported_not_as_zero(self):
        manifest = self.manifest()
        run.scheduler_evidence(manifest, {"accounting": {}})
        for name in run.SCHEDULER_EVIDENCE_FIELDS + run.SCHEDULER_SHUTDOWN_FIELDS:
            self.assertEqual(manifest[name], run.NOT_REPORTED)
        self.assertEqual(manifest["run_completion_status"], "completed")

    def test_the_first_reason_is_kept_when_shutdown_adds_another(self):
        manifest = self.manifest(run_completion_status="terminated", termination_reason="interrupted by user")
        run.scheduler_evidence(manifest, {"evidence_failures": [{"job_id": "j1", "stage": "records"}],
                                          "sink_sealed": False})
        self.assertTrue(manifest["termination_reason"].startswith("interrupted by user"))
        self.assertIn("required evidence could not be saved", manifest["termination_reason"])
        self.assertIn("could not be sealed", manifest["termination_reason"])


# ---- pending-job references at the scheduler boundary ---------------------------------------------
class TestPendingJobReferences(unittest.TestCase):
    """IF-04.pending_jobs: who is still owed a description, with no double counting and no late change."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 pending ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.frame = self.root / "frames" / "f0000.jpg"
        synthetic_jpeg(self.frame)

    def source(self, timestamps, **kw):
        return ScriptedSource(self.frame, timestamps, **kw)

    def scheduler(self, source, client, sink=None, **kw):
        sink = sink or RecordSink(self.run_dir, "t", "B0_test", {})
        kw.setdefault("join_timeout_s", 0.3)
        kw.setdefault("cancel_grace_s", 10.0)
        return sink, BaselineScheduler(source, client, sink, interval_s=10.0, log=lambda m: None, **kw)

    def jobs_written(self):
        path = self.run_dir / "jobs.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []

    def test_a_queued_and_an_in_flight_job_are_both_referenced(self):
        """A source failure with one request in flight: queued and in-flight jobs keep their frames."""
        client = HeldMockVLM(delay_s=0.0)
        client.release.clear()
        source = self.source([0.0, 10.0, 20.0], error=OSError("source died"), wait_for=client.entered)
        sink, sched = self.scheduler(source, client, cancel_grace_s=10.0)
        with self.assertRaises(OSError):
            sched.run()
        sink.close()
        result = sched.result
        self.assertIsNotNone(result, "the finalized snapshot must survive a source failure")
        pending = result["pending_jobs"]
        self.assertEqual(pending["contract"], baseline_scheduler.PENDING_JOBS_CONTRACT)
        self.assertEqual([j["job_id"] for j in pending["jobs"]], ["j00000", "j00001", "j00002"])
        self.assertEqual([j["source_ts"] for j in pending["jobs"]], [0.0, 10.0, 20.0])
        self.assertEqual([j["capture_mono"] for j in pending["jobs"]], [1000.0, 1010.0, 1020.0])
        self.assertTrue(all(isinstance(j["enqueue_mono"], float) for j in pending["jobs"]))
        self.assertTrue(all(j["capture_wall"] for j in pending["jobs"]))
        self.assertNotIn("image_sha256", pending["jobs"][0])     # no frame data in the metadata
        self.assertIsNotNone(pending["jobs"][0]["start_mono"])   # the worker had taken this one
        self.assertIsNone(pending["jobs"][2]["start_mono"])      # this one never left the queue
        self.assertEqual(pending["counts"]["queued"], 2)
        accounting = result["accounting"]
        self.assertEqual(accounting["accepted"],
                         accounting["processed"] + accounting["failed"] + accounting["pending"])
        self.assertEqual(len(pending["jobs"]), accounting["pending"])
        self.assertTrue(result["accounting_ok"], result)

    def test_a_stopped_job_is_referenced_once_beside_its_censored_job_line(self):
        client = HeldMockVLM(delay_s=0.0)
        source = self.source([0.0, 10.0], error=OSError("source died"), wait_for=client.entered)
        sink, sched = self.scheduler(source, client)
        with self.assertRaises(OSError):
            sched.run()
        self.assertTrue(client.returned.wait(10), "the cancelled request never returned")
        sched.worker.join(10)
        sink.close()
        result = sched.result
        pending = result["pending_jobs"]
        stopped = [j for j in pending["jobs"] if j["state"] == "stopped"]
        self.assertEqual([j["job_id"] for j in stopped], ["j00000"])
        self.assertTrue(stopped[0]["jobs_line_written"], "the censored job line was written")
        # The censored row exists exactly once, and the job is counted once in the accounting.
        lines = self.jobs_written()
        self.assertEqual([j["job_id"] for j in lines], ["j00000"])
        self.assertEqual([j["parse_status"] for j in lines], ["stopped_in_flight"])
        self.assertEqual(result["accounting"]["stopped_in_flight"], 1)
        self.assertEqual(result["accounting"]["processed"], 0)
        self.assertEqual(len(pending["jobs"]), result["accounting"]["pending"])
        self.assertTrue(result["accounting_ok"], result)

    def test_a_late_callback_changes_neither_the_references_nor_the_counters(self):
        """A request released after finalization: abandoned, still referenced exactly as published."""
        class UncancellableVLM(HeldMockVLM):
            def cancel(self):
                MockVLM.cancel(self)     # recorded, but the request keeps running

        client = UncancellableVLM(delay_s=0.0)
        source = self.source([0.0, 10.0], error=OSError("source died"), wait_for=client.entered)
        sink, sched = self.scheduler(source, client, cancel_grace_s=0.2)
        with self.assertRaises(OSError):
            sched.run()
        sink.close()
        before = json.dumps(sched.result, sort_keys=True)
        self.assertEqual(sched.result["abandoned_in_flight"], "j00000")
        client.release.set()
        self.assertTrue(client.returned.wait(10))
        sched.worker.join(10)
        self.assertFalse(sched.worker.is_alive())
        self.assertEqual(json.dumps(sched.result, sort_keys=True), before,
                         "the published snapshot changed after finalization")
        self.assertEqual(len(sched.result["pending_jobs"]["jobs"]),
                         sched.result["accounting"]["pending"])
        self.assertEqual([j["job_id"] for j in self.jobs_written()], [],
                         "an abandoned job must not append a job line")
        self.assertEqual(client.calls, 1, "no model call may start after the seal")

    def test_a_completed_run_owes_nothing(self):
        source = self.source([0.0, 10.0, 20.0])
        sink, sched = self.scheduler(source, MockVLM(delay_s=0.0))
        result = sched.run()
        sink.close()
        self.assertEqual(result["pending_jobs"]["jobs"], [])
        self.assertEqual(result["accounting"]["processed"], 3)
        self.assertEqual(result["accounting"]["pending"], 0)
        self.assertTrue(result["accounting_checks"]["pending_jobs_referenced_exactly_once"])
        self.assertEqual(sched.accepted, {}, "a committed job must not stay referenced as pending")


# ---- evaluator attribution (policy D22) -----------------------------------------------------------
def pending_reference(job_id, source_ts, state="queued", start_mono=None, jobs_line_written=False):
    return {"job_id": job_id, "frame_id": f"fx:{job_id}", "source_id": "fx_pending",
            "source_ts": source_ts, "capture_mono": 1000.0 + source_ts,
            "capture_wall": "2026-10-24T00:00:00.000+05:00", "enqueue_mono": 1000.01 + source_ts,
            "state": state, "start_mono": start_mono, "jobs_line_written": jobs_line_written}


class PendingAttributionCase(unittest.TestCase):
    """One realistic bundle: subject A described, subject B captured but pending, subject C never sampled."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 attribution ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    @staticmethod
    def fixture():
        stream = {
            "stream_id": "fx_pending", "fps": 30, "duration_s": 200.0, "stream_class": "ordinary",
            "annotation_complete": True, "labels_version": "fixture_v1",
            "segments": [{"kind": "passage", "t_start": 0.0, "t_end": 200.0}],
            "events": [
                {"event_id": "e1", "subject_id": "0001", "entry_t": 10.0, "exit_t": 20.0,
                 "recording_day": "2026-10-16", "view": "P1E_C1", "pattern": "single",
                 "window_source": "inspected"},
                {"event_id": "e2", "subject_id": "0002", "entry_t": 100.0, "exit_t": 110.0,
                 "recording_day": "2026-10-16", "view": "P1E_C1", "pattern": "single",
                 "window_source": "inspected"},
                {"event_id": "e3", "subject_id": "0003", "entry_t": 150.0, "exit_t": 160.0,
                 "recording_day": "2026-10-16", "view": "P1E_C1", "pattern": "single",
                 "window_source": "inspected"},
            ],
        }
        manifest = {
            "run_id": "fx_pending_run", "config_id": "B0_teacher_v1", "stream_id": "fx_pending",
            "evidence_scope": "pi_device_evidence", "platform": "pi", "replay_speed": 1.0,
            "code_commit": "0" * 40, "description_interval_seconds": 30.0,
            "run_completion_status": "incomplete",
            "termination_reason": "drain ended by wall_limit with 2 pending job(s)",
            "stream_end_reason": "stream_end", "drain_end_reason": "wall_limit",
            "observation_window_seconds": 200.0,
            "job_frame_accounting": {"frames_seen": 6000, "sampling_skip": 5997, "offered": 3,
                                     "accepted": 3, "dropped_jobs": 0, "processed": 1, "failed": 0,
                                     "pending": 2, "stopped_in_flight": 0},
            "accounting_ok": True,
            "windows_mono": {"t_run0_mono": 1000.0, "t_stream_end_mono": 1200.0, "t_end_mono": 1260.0},
            "pending_jobs": {
                "contract": "IF-04.pending_jobs", "version": "1.0.0",
                "states": ["queued", "in_flight", "stopped"],
                "counts": {"queued": 2, "in_flight": 0, "stopped": 0},
                "pending_declared": 2, "reconciles_with_accounting": True, "problems": [],
                "jobs": [pending_reference("j00001", 105.0), pending_reference("j00002", 180.0)],
            },
        }
        jobs = [{"job_id": "j00000", "source_id": "fx_pending", "source_ts": 15.0,
                 "capture_mono": 1015.0, "enqueue_mono": 1015.01, "start_mono": 1015.02,
                 "end_mono": 1020.0, "post_mono": 1020.01, "queue_wait_s": 0.01,
                 "parse_status": "ok", "finish_reason": "stop", "schema_violations": [],
                 "n_people": 1, "n_records_posted": 1}]
        records = [{"record_id": "fx_pending_run/j00000/0", "run_id": "fx_pending_run",
                    "config_id": "B0_teacher_v1", "job_id": "j00000", "frame_id": "fx:j00000",
                    "source_id": "fx_pending", "source_ts": 15.0,
                    "capture_wall": "2026-10-24T00:00:00.000+05:00", "parse_status": "ok",
                    "schema_valid": True, "person_index": 0,
                    "attributes": {"upper_colour": "blue", "lower_colour": "black", "outerwear": "none",
                                   "bag": "absent", "glasses": "absent"}}]
        return {"stream": stream, "manifest": manifest, "jobs": jobs, "records": records}

    def score(self, fixture):
        run_dir = self.root / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "requests").mkdir(exist_ok=True)
        (run_dir / "responses").mkdir(exist_ok=True)
        for job in fixture["jobs"]:
            (run_dir / "requests" / f"{job['job_id']}.json").write_text("{}")
            (run_dir / "responses" / f"{job['job_id']}.json").write_text("{}")
        (run_dir / "run_manifest.json").write_text(json.dumps(fixture["manifest"], indent=2))
        (run_dir / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in fixture["jobs"]))
        (run_dir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fixture["records"]))
        stream_path = self.root / "stream.json"
        stream_path.write_text(json.dumps(fixture["stream"], indent=2))
        return evaluate(run_dir=run_dir, stream=stream_path)


class TestPendingAttribution(PendingAttributionCase):
    def test_a_captured_pending_passage_is_a_censored_miss_not_a_sampling_miss(self):
        report = self.score(self.fixture())
        self.assertEqual(report["recall"]["miss_reasons"],
                         {"job_pending_or_unposted": 1, "not_sampled": 1})
        targets = {t["subject_id"]: t for t in report["targets"]["detail"]}
        self.assertEqual(targets["0002"]["pending_job_ids"], ["j00001"])
        self.assertEqual(targets["0002"]["miss_reason"], "job_pending_or_unposted")
        self.assertEqual(targets["0003"]["pending_job_ids"], [])
        self.assertEqual(targets["0003"]["miss_reason"], "not_sampled")
        # The pending job is not posted output: no record, no hit, no attribute sample.
        self.assertEqual(report["records"]["records_total"], 1)
        self.assertEqual(report["records"]["hits"], 1)
        self.assertEqual(report["recall"]["novelty_target_recall"]["value"], round(1 / 3, 6))
        self.assertEqual([e["job_id"] for e in report["records"]["detail"]], ["j00000"])
        # A censored target never counts as a model failure in the sampled denominator.
        self.assertEqual(report["recall"]["novelty_target_recall_sampled"]["denominator"], 1)
        self.assertEqual(report["recall"]["pending_jobs"]["targets_captured_only_by_pending_jobs"], 1)
        self.assertEqual(report["run_completeness"]["pending_jobs"]["attribution"], "referenced")
        self.assertEqual(report["run_completeness"]["pending_jobs"]["version"], "1.0.0")
        self.assertNotIn("pending_jobs_attribution_unknown",
                         [b["code"] for b in report["official_use"]["blockers"]])

    def test_a_stopped_job_with_a_censored_row_is_censored_and_counted_once(self):
        fixture = self.fixture()
        fixture["manifest"]["pending_jobs"]["jobs"][0] = pending_reference(
            "j00001", 105.0, state="stopped", start_mono=1105.02, jobs_line_written=True)
        fixture["manifest"]["pending_jobs"]["counts"] = {"queued": 1, "in_flight": 0, "stopped": 1}
        fixture["manifest"]["job_frame_accounting"]["stopped_in_flight"] = 1
        fixture["jobs"].append({"job_id": "j00001", "source_id": "fx_pending", "source_ts": 105.0,
                                "capture_mono": 1105.0, "enqueue_mono": 1105.01, "start_mono": 1105.02,
                                "end_mono": 1110.0, "post_mono": 1110.01, "queue_wait_s": 0.01,
                                "parse_status": "stopped_in_flight", "n_people": None,
                                "n_records_posted": 0})
        report = self.score(fixture)
        self.assertEqual(report["recall"]["miss_reasons"],
                         {"censored_stopped_in_flight": 1, "not_sampled": 1})
        self.assertEqual(report["records"]["records_total"], 1)
        self.assertEqual(report["records"]["hits"], 1)
        self.assertEqual(report["run_completeness"]["jobs_in_file"], 2)
        self.assertEqual(report["outputs"]["jobs_censored_in_flight"], 1)
        self.assertEqual(report["outputs"]["abstention_jobs"]["empty_answer_with_person_present"], 0,
                         "a censored job is not a model that answered with an empty list")

    def test_a_run_without_references_is_attribution_unknown_not_a_sampling_miss(self):
        fixture = self.fixture()
        del fixture["manifest"]["pending_jobs"]            # an older run, before the contract existed
        report = self.score(fixture)
        self.assertEqual(report["recall"]["miss_reasons"], {"pending_attribution_unknown": 2})
        completeness = report["run_completeness"]["pending_jobs"]
        self.assertEqual(completeness["attribution"], "unknown")
        self.assertEqual(completeness["reference_status"], "absent")
        self.assertIn("pending_jobs_attribution_unknown",
                      [b["code"] for b in report["official_use"]["blockers"]])
        self.assertTrue(any("unknown" in reason for reason
                            in report["run_completeness"]["incompleteness_reasons"]))
        self.assertEqual(report["records"]["hits"], 1, "attribution does not change the posted records")

    def test_an_unreported_field_is_treated_as_an_older_run(self):
        fixture = self.fixture()
        fixture["manifest"]["pending_jobs"] = run.NOT_REPORTED
        report = self.score(fixture)
        self.assertEqual(report["run_completeness"]["pending_jobs"]["reference_status"], "unreported")
        self.assertEqual(report["recall"]["miss_reasons"], {"pending_attribution_unknown": 2})

    def test_a_completed_run_with_no_pending_job_needs_no_references(self):
        fixture = self.fixture()
        fixture["manifest"]["run_completion_status"] = "completed"
        fixture["manifest"]["termination_reason"] = None
        fixture["manifest"]["drain_end_reason"] = "queue_empty"
        fixture["manifest"]["job_frame_accounting"].update(accepted=1, offered=1, processed=1, pending=0)
        del fixture["manifest"]["pending_jobs"]
        report = self.score(fixture)
        self.assertEqual(report["run_completeness"]["pending_jobs"]["attribution"], "none")
        self.assertEqual(report["recall"]["miss_reasons"], {"not_sampled": 2})
        self.assertEqual(report["run_completeness"]["report_completeness"], "complete")


class TestContradictoryReferencesBlockScoring(PendingAttributionCase):
    def assert_blocked(self, mutate, code):
        fixture = self.fixture()
        mutate(fixture)
        with self.assertRaises(InputError) as caught:
            self.score(fixture)
        codes = [p["code"] for p in caught.exception.problems if p["severity"] == "blocking"]
        self.assertIn(code, codes)

    def test_a_pending_reference_for_a_job_that_posted_a_record_blocks(self):
        self.assert_blocked(
            lambda f: f["manifest"]["pending_jobs"]["jobs"].append(pending_reference("j00000", 15.0)),
            "pending_job_contradicts_record")

    def test_a_duplicate_pending_job_id_blocks(self):
        self.assert_blocked(
            lambda f: f["manifest"]["pending_jobs"]["jobs"].append(pending_reference("j00001", 105.0)),
            "duplicate_id")

    def test_a_non_finite_timestamp_blocks(self):
        def mutate(fixture):
            fixture["manifest"]["pending_jobs"]["jobs"][0]["source_ts"] = math.inf
        self.assert_blocked(mutate, "field_not_finite_number")

    def test_an_unknown_state_blocks(self):
        def mutate(fixture):
            fixture["manifest"]["pending_jobs"]["jobs"][0]["state"] = "almost_done"
        self.assert_blocked(mutate, "pending_job_state_unknown")

    def test_an_unsupported_contract_version_blocks(self):
        def mutate(fixture):
            fixture["manifest"]["pending_jobs"]["version"] = "9.9.9"
        self.assert_blocked(mutate, "pending_jobs_version_unsupported")

    def test_the_producer_and_the_consumer_agree_on_the_contract(self):
        self.assertIn(baseline_scheduler.PENDING_JOBS_VERSION, policy.SUPPORTED_PENDING_JOBS_VERSIONS)
        self.assertEqual(baseline_scheduler.PENDING_JOBS_CONTRACT, policy.PENDING_JOBS_CONTRACT)
        self.assertEqual(list(baseline_scheduler.PENDING_STATES), list(policy.PENDING_JOB_STATES))
        for reason in ("pending_attribution_unknown", "job_pending_or_unposted",
                       "censored_stopped_in_flight"):
            self.assertIn(reason, policy.MISS_REASON_PRIORITY)


class PausedClaimScheduler(BaselineScheduler):
    """A scheduler whose worker is frozen between taking a job off the queue and claiming it.

    That window used to make a job invisible to both counters: it was no longer in the queue and not yet
    in flight, so `pending` could be 0 while a description was still owed.
    """

    def __init__(self, *a, **kw):
        self.dequeued = threading.Event()
        self.may_claim = threading.Event()
        super().__init__(*a, **kw)

    def _claim(self, job):
        self.dequeued.set()
        self.may_claim.wait(30)
        return super()._claim(job)


class TestDequeuedJobStaysPending(unittest.TestCase):
    """The accepted-job registry is the authoritative pending membership (reviewer request)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 claim race ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "run"
        self.frame = self.root / "frames" / "f0000.jpg"
        synthetic_jpeg(self.frame)

    def test_a_job_dequeued_but_not_yet_claimed_is_still_pending_with_its_frame(self):
        client = MockVLM(delay_s=0.0)
        sink = RecordSink(self.run_dir, "t", "B0_test", {})
        source = ScriptedSource(self.frame, [0.0], stream_id="race")
        sched = PausedClaimScheduler(source, client, sink, interval_s=10.0, log=lambda m: None,
                                     join_timeout_s=0.3, cancel_grace_s=0.3)
        source.wait_for = sched.dequeued          # end the stream only once the worker holds the job
        result = sched.run()
        sink.close()
        self.assertTrue(sched.dequeued.is_set(), "the worker never took the job off the queue")
        self.assertEqual(sched.jobs.qsize(), 0, "the job is no longer in the queue")
        self.assertIsNone(result["in_flight_at_end"], "and it was never claimed as in flight")

        accounting, pending = result["accounting"], result["pending_jobs"]
        self.assertEqual(accounting["accepted"], 1)
        self.assertEqual(accounting["pending"], 1, "a dequeued but unclaimed job is still pending")
        self.assertEqual(accounting["accepted"],
                         accounting["processed"] + accounting["failed"] + accounting["pending"])
        self.assertTrue(result["accounting_ok"], result)
        self.assertEqual([j["job_id"] for j in pending["jobs"]], ["j00000"])
        self.assertEqual(pending["jobs"][0]["state"], "queued")
        self.assertEqual(pending["jobs"][0]["source_ts"], 0.0)
        self.assertEqual(pending["jobs"][0]["frame_id"], "race:000000")
        self.assertTrue(pending["reconciles_with_accounting"], pending)
        # The queue's own view is the one that cannot see this job; it is reported, never used.
        self.assertEqual(pending["queue_view_pending"], 0)
        self.assertFalse(pending["queue_view_matches"])

        sched.may_claim.set()                     # release the worker into a finalized run
        sched.worker.join(10)
        self.assertFalse(sched.worker.is_alive())
        self.assertEqual(client.calls, 0, "no model call may start after the seal")
        self.assertFalse((self.run_dir / "jobs.jsonl").read_text().strip(),
                         "an unclaimed job must not append a job line")
        self.assertEqual([late["job_id"] for late in sched.late_responses], ["j00000"])
        self.assertEqual(dict(sched.acct), accounting, "the published accounting changed afterwards")

    def test_a_claimed_job_is_in_flight_and_a_committed_job_is_not_pending(self):
        client = MockVLM(delay_s=0.0)
        sink = RecordSink(self.run_dir, "t", "B0_test", {})
        sched = BaselineScheduler(ScriptedSource(self.frame, [0.0, 10.0], stream_id="race"), client, sink,
                                  interval_s=10.0, log=lambda m: None)
        result = sched.run()
        sink.close()
        self.assertEqual(result["accounting"]["processed"], 2)
        self.assertEqual(result["accounting"]["pending"], 0)
        self.assertEqual(result["pending_jobs"]["jobs"], [])
        self.assertEqual(result["pending_jobs"]["queue_view_pending"], 0)
        self.assertTrue(result["pending_jobs"]["queue_view_matches"])
        self.assertEqual(sched.accepted, {})


class TestObservedFootageAndUnknownMemory(BaselineRunCase):
    """metrics_summary.csv must divide per-footage-hour counts by footage, and never invent a 0 RSS."""

    def telemetry(self, path, rss_kb=0, pids="", rows=6):
        """A real-schema telemetry.csv with genuine temperature/power samples."""
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["wall_time", "monotonic_s", "temp_c", "throttled_hex", "arm_clock_hz",
                             "fan_rpm", "pmic_power_w", "pmic_rails_used", "ext5v_v", "mem_available_kb",
                             "swap_used_kb", "watched_pids", "watched_rss_kb", "watched_hwm_kb"])
            for i in range(rows):
                writer.writerow(["2026-10-24T01:00:00+0500", 1000.0 + i * 10, 58.0 + i, "0x0", 2400000000,
                                 2000, 6.2, 12, 5.05, 500000, 0, pids, rss_kb, rss_kb])
        return path

    def test_the_run_records_the_source_progress_it_actually_observed(self):
        self.run_baseline()
        manifest = self.manifest()
        stats = manifest["source_stats"]
        self.assertEqual(stats["frames_declared"], 4)
        self.assertEqual(stats["declared_duration_s"], 2.0)
        self.assertEqual(stats["first_source_ts"], 0.0)
        self.assertEqual(stats["last_source_ts"], 1.5)
        row, detail = metrics_collector.summarize(self.run_dir())
        self.assertEqual(row["footage_seconds"], 2.0)
        self.assertIn("declared source duration", detail["footage"]["basis"])
        self.assertEqual(detail["footage"]["wall_observation_window_seconds"], 2.0)

    def test_footage_seconds_is_source_footage_not_the_wall_window(self):
        """A 600 s stream replayed at 2x observes 600 s of footage in 300 s of wall clock."""
        run = self.root / "fx"
        run.mkdir()
        (run / "run_manifest.json").write_text(json.dumps({
            "run_id": "fx", "config_id": "B0", "run_completion_status": "completed",
            "stream_end_reason": "stream_end", "replay_speed": 2.0,
            "observation_window_seconds": 300.0,
            "source_stats": {"frames_emitted": 18000, "busy_source_loss": 0, "capture_loss": 0,
                             "frames_declared": 18000, "declared_duration_s": 600.0,
                             "first_source_ts": 0.0, "last_source_ts": 599.967},
            "job_frame_accounting": {"pending": 0, "dropped_jobs": 0},
            "windows_mono": {"t_run0_mono": 1000.0, "t_stream_end_mono": 1300.0, "t_end_mono": 1305.0}}))
        (run / "jobs.jsonl").write_text("")
        (run / "records.jsonl").write_text("")
        row, detail = metrics_collector.summarize(run)
        self.assertEqual(row["footage_seconds"], 600.0)
        self.assertEqual(detail["footage"]["wall_observation_window_seconds"], 300.0)
        self.assertEqual(detail["footage"]["replay_speed"], 2.0)

    def test_an_early_ended_run_reports_observed_footage_not_its_requested_duration(self):
        run = self.root / "fx_partial"
        run.mkdir()
        (run / "run_manifest.json").write_text(json.dumps({
            "run_id": "fx_partial", "config_id": "B0", "run_completion_status": "terminated",
            "stream_end_reason": "stopped", "replay_speed": 1.0, "observation_window_seconds": 600.0,
            "source_stats": {"frames_emitted": 900, "busy_source_loss": 0, "capture_loss": 0,
                             "frames_declared": 18000, "declared_duration_s": 600.0,
                             "first_source_ts": 0.0, "last_source_ts": 29.967},
            "job_frame_accounting": {"pending": 1, "dropped_jobs": 0}}))
        (run / "jobs.jsonl").write_text("")
        (run / "records.jsonl").write_text("")
        row, detail = metrics_collector.summarize(run)
        self.assertEqual(row["footage_seconds"], 29.967)
        self.assertTrue(detail["footage"]["partial"])
        self.assertIn("actually presented", detail["footage"]["basis"])

    def test_a_run_that_ended_early_without_source_progress_reports_no_footage(self):
        run = self.root / "fx_unknown"
        run.mkdir()
        (run / "run_manifest.json").write_text(json.dumps({
            "run_id": "fx_unknown", "config_id": "B0", "run_completion_status": "terminated",
            "stream_end_reason": "stopped", "replay_speed": 1.0, "observation_window_seconds": 600.0,
            "job_frame_accounting": {"pending": 1, "dropped_jobs": 0}}))
        (run / "jobs.jsonl").write_text("")
        (run / "records.jsonl").write_text("")
        row, detail = metrics_collector.summarize(run)
        self.assertEqual(row["footage_seconds"], "")
        self.assertIn("not footage this run observed", detail["empty_columns"]["footage_seconds"])

    def test_a_never_observed_process_is_unknown_memory_not_zero(self):
        run = self.root / "fx_rss"
        run.mkdir()
        (run / "run_manifest.json").write_text(json.dumps({
            "run_id": "fx_rss", "config_id": "B0", "run_completion_status": "completed",
            "stream_end_reason": "stream_end", "replay_speed": 1.0, "observation_window_seconds": 60.0,
            "job_frame_accounting": {"pending": 0, "dropped_jobs": 0},
            "windows_mono": {"t_run0_mono": 1000.0, "t_stream_end_mono": 1050.0, "t_end_mono": 1060.0}}))
        (run / "jobs.jsonl").write_text("")
        (run / "records.jsonl").write_text("")
        self.telemetry(run / "telemetry.csv")
        row, detail = metrics_collector.summarize(run)
        self.assertEqual(row["peak_memory_bytes"], "")
        self.assertIn("never saw the watched process", detail["empty_columns"]["peak_memory_bytes"])
        self.assertEqual(detail["memory"]["rss_samples_with_watched_process"], 0)
        self.assertEqual(detail["memory"]["rss_samples_total"], 6)
        self.assertEqual(row["temperature_peak_c"], 63.0, "genuine measurements stay measured")
        self.assertEqual(row["average_pi_rail_power_w"], 6.2)
        summary = run_module.telemetry_summary(run / "telemetry.csv")
        self.assertIsNone(summary["peak_server_rss_kb"])
        self.assertEqual(summary["rss_samples_with_watched_process"], 0)
        self.assertEqual(summary["rss_samples_total"], 6)
        self.assertIn("never seen", summary["peak_server_rss_unavailable_reason"])
        self.assertEqual(summary["max_temp_c"], 63.0)

    def test_an_observed_process_still_reports_its_peak(self):
        run = self.root / "fx_rss_ok"
        run.mkdir()
        (run / "run_manifest.json").write_text(json.dumps({
            "run_id": "fx_rss_ok", "config_id": "B0", "run_completion_status": "completed",
            "stream_end_reason": "stream_end", "replay_speed": 1.0, "observation_window_seconds": 60.0,
            "job_frame_accounting": {"pending": 0, "dropped_jobs": 0}}))
        (run / "jobs.jsonl").write_text("")
        (run / "records.jsonl").write_text("")
        self.telemetry(run / "telemetry.csv", rss_kb=4096, pids="1234")
        row, detail = metrics_collector.summarize(run)
        self.assertEqual(row["peak_memory_bytes"], 4096 * 1024)
        self.assertEqual(detail["memory"]["rss_samples_with_watched_process"], 6)
        summary = run_module.telemetry_summary(run / "telemetry.csv")
        self.assertEqual(summary["peak_server_rss_kb"], 4096)
        self.assertIsNone(summary["peak_server_rss_unavailable_reason"])


if __name__ == "__main__":
    unittest.main()
