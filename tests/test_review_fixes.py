"""Acceptance tests for the review findings (2026-10-20):
- invalid annotations cannot enter official evaluation streams;
- malformed model output, request/file/processing errors and a dead worker are reported, never silent,
  with no stranded jobs and reconciled accounting;
- missing or corrupt input frames block an official run with a clear error.
"""
import hashlib
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from baseline_scheduler import BaselineScheduler  # noqa: E402
from data.compose import CompositionError, audit_inspection, frames_of, inspection_problems  # noqa: E402
from data.verify_stream import verify_stream  # noqa: E402
from frame_source import ReplaySource  # noqa: E402
from record_parser import parse_and_check  # noqa: E402
from record_sink import RecordSink  # noqa: E402
from vlm_client import MockVLM  # noqa: E402

FRAME = (REPO / "data" / "smoke" / "synthetic_scene.jpg").read_bytes()
CAND = {"passage_id": "P1E_S1_C1#000", "recording_first_frame": "0", "recording_last_frame": "100"}


def make_stream(root, n=60, fps=30, corrupt=None, delete=None):
    """n real frame files with recorded hashes; optionally corrupt or delete one frame afterwards."""
    (root / "f").mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(n):
        (root / "f" / f"{i:04d}.jpg").write_bytes(FRAME)
        frames.append({"t": i / fps, "path": f"f/{i:04d}.jpg", "sha256": hashlib.sha256(FRAME).hexdigest()})
    for i in ([corrupt] if isinstance(corrupt, int) else corrupt or []):
        (root / "f" / f"{i:04d}.jpg").write_bytes(FRAME[:-10] + b"tampered!!")
    for i in ([delete] if isinstance(delete, int) else delete or []):
        (root / "f" / f"{i:04d}.jpg").unlink()
    return {"stream_id": "t", "fps": fps, "width": 800, "height": 600, "frames": frames, "duration_s": n / fps}


def run(stream, root, client, interval=0.5, speed=10, wall=None, sched_cls=BaselineScheduler, sink_cls=RecordSink):
    sink = sink_cls(root / "run", "t", "B0_test", {})
    src = ReplaySource(stream, root, speed=speed)
    res = sched_cls(src, client, sink, interval_s=interval, wall_limit_s=wall, log=lambda m: None).run()
    sink.close()
    jobs = [json.loads(x) for x in (root / "run" / "jobs.jsonl").read_text().splitlines() if x.strip()]
    return res, jobs


class TestAnnotationValidation(unittest.TestCase):
    def test_usable_needs_valid_ordered_boundaries(self):
        ok = {"usable": "yes", "second_person": "no", "first_visible_frame": "10", "last_visible_frame": "50"}
        self.assertEqual(inspection_problems(ok, CAND), [])
        cases = {
            "first missing": {**ok, "first_visible_frame": ""},
            "last missing": {**ok, "last_visible_frame": ""},
            "reversed": {**ok, "first_visible_frame": "60", "last_visible_frame": "50"},
            "outside recording": {**ok, "last_visible_frame": "500"},
            "not a number": {**ok, "first_visible_frame": "ten"},
            "bad usable": {**ok, "usable": "maybe"},
        }
        for name, row in cases.items():
            with self.subTest(name):
                self.assertTrue(inspection_problems(row, CAND))

    def test_unusable_rows_need_no_boundaries(self):
        self.assertEqual(inspection_problems({"usable": "no", "second_person": "no"}, CAND), [])

    def test_audit_flags_the_original_011_case(self):
        bad = audit_inspection({"P1E_S1_C1#000": {"usable": "yes", "second_person": "no",
                                                  "first_visible_frame": "", "last_visible_frame": "90"}}, [CAND])
        self.assertIn("first_visible_frame missing", bad["P1E_S1_C1#000"])

    def test_saved_inspection_file_is_valid(self):
        import csv
        path = REPO / "data" / "manifests" / "passages_inspection_v1.csv"
        if not path.exists():
            self.skipTest("no inspection file yet")
        with open(path, newline="", encoding="utf-8") as f:
            rows = {r["passage_id"]: r for r in csv.DictReader(f)}
        with open(REPO / "data" / "manifests" / "passages_candidates_v1.csv", newline="", encoding="utf-8") as f:
            cands = list(csv.DictReader(f))
        self.assertEqual(audit_inspection(rows, cands), {})


class TestCompositionIntegrity(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        for n in range(10):
            (self.root / f"{n:08d}.jpg").write_bytes(FRAME)

    def test_missing_frame_is_an_error_not_a_shorter_passage(self):
        self.assertEqual(len(frames_of(self.root, 0, 9)), 10)
        (self.root / "00000005.jpg").unlink()
        with self.assertRaises(CompositionError):
            frames_of(self.root, 0, 9)

    def test_empty_passage_is_an_error(self):
        with self.assertRaises(CompositionError):
            frames_of(self.root, 9, 0)


class TestParserMalformedValues(unittest.TestCase):
    def test_non_string_values_are_violations_kept_verbatim(self):
        for value in (["red"], {"c": "red"}, None, 3, True):
            person = {"upper_colour": value, "lower_colour": "black", "outerwear": "none", "bag": "absent",
                      "glasses": "absent"}
            status, parsed, violations = parse_and_check("</think>" + json.dumps({"people": [person]}), "stop")
            with self.subTest(value=value):
                self.assertEqual(status, "ok_schema_violation")
                self.assertEqual(parsed["people"][0]["upper_colour"], value)
                self.assertEqual(violations[0]["problem"], "wrong_type")


class FlakyVLM(MockVLM):
    """Raises an exception on chosen calls, returns a malformed response on others."""

    def __init__(self, raise_on=(), bad_on=(), **kw):
        super().__init__(**kw)
        self.raise_on, self.bad_on = set(raise_on), set(bad_on)

    def describe(self, jpeg):
        result = super().describe(jpeg)
        if self.calls in self.raise_on:
            raise RuntimeError("simulated processing failure")
        if self.calls in self.bad_on:
            result["response"] = {"unexpected": "shape"}
        return result


class TestWorkerReliability(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_processing_errors_are_recorded_and_the_run_continues(self):
        res, jobs = run(make_stream(self.root), self.root, FlakyVLM(raise_on={2}, bad_on={3}, delay_s=0.01))
        self.assertTrue(res["accounting_ok"], res)
        self.assertIsNone(res["fatal"])
        statuses = [j["parse_status"] for j in jobs]
        self.assertIn("worker_error", statuses)
        self.assertIn("bad_response", statuses)
        self.assertEqual(res["accounting"]["failed"], 2)
        self.assertEqual(res["accounting"]["processed"], len(jobs) - 2)
        self.assertTrue(all("traceback" in j for j in jobs if j["parse_status"] == "worker_error"))

    def test_dead_worker_is_detected_quickly(self):
        class DeadWorker(BaselineScheduler):
            def _worker(self):
                raise RuntimeError("worker crashed")
        t0 = time.monotonic()
        res, _ = run(make_stream(self.root, n=120), self.root, MockVLM(delay_s=0.01), sched_cls=DeadWorker, wall=3600)
        self.assertLess(time.monotonic() - t0, 10, "must not wait for the wall limit")
        self.assertIn(res["drain_end_reason"], ("worker_died",)) if res["stream_end_reason"] != "worker_died" else None
        self.assertEqual(res["fatal"], "worker thread died")
        self.assertTrue(res["accounting_ok"], res)
        self.assertEqual(res["accounting"]["pending"], res["accounting"]["accepted"])  # nothing stranded unreported

    def test_cannot_write_results_stops_the_run(self):
        class BrokenSink(RecordSink):
            def post(self, job, parsed):
                raise OSError("disk full")
        res, _ = run(make_stream(self.root), self.root, MockVLM(delay_s=0.01), sink_cls=BrokenSink)
        self.assertIn("cannot write results", res["fatal"])
        self.assertTrue(res["unposted_jobs"])
        self.assertTrue(res["accounting_ok"], res)


class TestInputIntegrity(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_preflight_blocks_missing_corrupt_and_mistimed_frames(self):
        self.assertEqual(verify_stream(make_stream(self.root), self.root)[0], [])
        for kw, word in (({"delete": 7}, "missing"), ({"corrupt": 8}, "SHA-256")):
            shutil.rmtree(self.root / "f")
            problems, _ = verify_stream(make_stream(self.root, **kw), self.root)
            with self.subTest(kw):
                self.assertTrue(any(word in p for p in problems), problems)
        stream = make_stream(self.root)
        stream["frames"][5]["t"] = stream["frames"][4]["t"]
        self.assertTrue(any("timestamp" in p for p in verify_stream(stream, self.root)[0]))
        self.assertTrue(verify_stream({"stream_id": "e", "frames": []}, self.root)[0])

    def test_hash_mismatch_during_run_stops_it(self):
        # every frame around the 1.0 s tick is corrupt, so the sampled frame is corrupt even if the
        # fast replay drops a few frames (counted as busy_source_loss) on a coarse OS timer
        stream = make_stream(self.root, n=90, corrupt=range(28, 45))
        res, jobs = run(stream, self.root, MockVLM(delay_s=0.01))
        self.assertIn("does not match the stream manifest", res["fatal"])
        self.assertIn("input_integrity_error", [j["parse_status"] for j in jobs])
        self.assertTrue(res["accounting_ok"], res)

    def test_frame_deleted_after_preflight_stops_the_run(self):
        stream = make_stream(self.root, n=90, delete=range(28, 45))
        res, jobs = run(stream, self.root, MockVLM(delay_s=0.01))
        self.assertIn("cannot read frame", res["fatal"])
        self.assertTrue(res["accounting_ok"], res)


if __name__ == "__main__":
    unittest.main()
