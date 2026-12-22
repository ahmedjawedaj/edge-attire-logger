"""Meaningful checks for the B0 harness (spec section 12): config rejects optimizations, replay never waits
for a slow model, parsing is honest, accounting reconciles, fault stop fires only on faults, metrics keep
measured zeros. Standard library unittest; runs on the PC and the Pi:  python -m unittest discover -s tests -v
"""
import csv
import glob
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import config  # noqa: E402
from baseline_scheduler import BaselineScheduler  # noqa: E402
from fault_stop import first_fault  # noqa: E402
from frame_source import FakeClock, ReplaySource, mock_manifest  # noqa: E402
from metrics_collector import HEADER, blank, energy_j, pct, summarize, union_length  # noqa: E402
from record_parser import parse_and_check  # noqa: E402
from record_sink import RecordSink  # noqa: E402
from vlm_client import MockVLM  # noqa: E402


class TestB0Config(unittest.TestCase):
    def test_reference_config_is_valid_b0(self):
        cfg = config.load_config(REPO / "configs" / "b0_teacher.yaml")
        self.assertEqual(config.validate_b0(cfg), [])

    def test_every_invalid_fixture_is_rejected(self):
        fixtures = sorted(glob.glob(str(REPO / "configs" / "invalid" / "*.yaml")))
        self.assertGreaterEqual(len(fixtures), 19)
        for path in fixtures:
            with self.subTest(fixture=Path(path).name):
                try:
                    reasons = config.validate_b0(config.load_config(path))
                except config.ConfigError as exc:
                    reasons = [str(exc)]
                self.assertTrue(reasons, f"{path} was accepted as B0")



class TestRecordParser(unittest.TestCase):
    def test_statuses_and_no_repair(self):
        cases = {
            "ok": ('</think>{"people":[{"upper_colour":"red","lower_colour":"black","outerwear":"none",'
                   '"bag":"absent","glasses":"present"}]}', "stop"),
            "ok_schema_violation": ('</think>{"people":[{"upper_colour":"gray","lower_colour":"black, white",'
                                    '"outerwear":"none","bag":"absent","glasses":"absent"}]}', "stop"),
            "truncated": ("<think>looping", "length"),
            "no_json": ("</think>a door", "stop"),
        }
        for expected, (content, finish) in cases.items():
            with self.subTest(expected=expected):
                status, parsed, violations = parse_and_check(content, finish)
                self.assertEqual(status, expected)
        _, parsed, violations = parse_and_check(cases["ok_schema_violation"][0], "stop")
        self.assertEqual(parsed["people"][0]["lower_colour"], "black, white")  # kept verbatim
        self.assertEqual(len(violations), 2)

    def test_empty_list_is_valid(self):
        self.assertEqual(parse_and_check('</think>```json\n{"people": []}\n```', "stop")[0], "ok")

    def test_golden_gate_a_responses(self):
        for f in sorted(glob.glob(str(REPO / "results" / "s0_20261019_181355" / "responses" / "0[12]_*.json"))):
            resp = json.loads(Path(f).read_text())
            choice = resp["choices"][0]
            status, parsed, _ = parse_and_check(choice["message"]["content"], choice["finish_reason"])
            self.assertIn(status, ("ok", "ok_schema_violation"))


class TestReplayClock(unittest.TestCase):
    def test_on_schedule_with_fast_consumer(self):
        clock = FakeClock()
        src = ReplaySource(mock_manifest(300), ".", clock=clock)
        frames = list(src)
        self.assertEqual(len(frames), 300)
        self.assertEqual(src.stats.busy_source_loss, 0)
        self.assertTrue(all(abs(f.capture_mono - f.source_ts) < 1e-9 for f in frames))

    def test_never_waits_for_a_blocking_consumer(self):
        clock = FakeClock()
        src = ReplaySource(mock_manifest(300), ".", clock=clock)
        for i, _ in enumerate(src):
            if i == 29:
                clock.sleep(2.0)  # the consumer blocks for 2 s
        self.assertGreater(src.stats.busy_source_loss, 50)
        self.assertLess(clock.monotonic(), src.duration_s + 0.1)  # the stream still ends on time


class TestSchedulerAccounting(unittest.TestCase):
    def run_sched(self, delay, interval, fail_every=0, wall_limit=None, speed=20):
        tmp = Path(tempfile.mkdtemp())
        (tmp / "mock.jpg").write_bytes((REPO / "data" / "smoke" / "synthetic_scene.jpg").read_bytes())
        sink = RecordSink(tmp / "run", "t", "B0_test", {})
        src = ReplaySource(mock_manifest(600), tmp, speed=speed)
        res = BaselineScheduler(src, MockVLM(delay_s=delay, fail_every=fail_every), sink, interval_s=interval,
                                wall_limit_s=wall_limit, log=lambda m: None).run()
        sink.close()
        return res, tmp / "run"

    def test_backlog_drains_and_reconciles(self):
        res, run = self.run_sched(delay=0.2, interval=2.0)
        self.assertTrue(res["accounting_ok"], res)
        self.assertEqual(res["accounting"]["processed"], res["accounting"]["accepted"])
        self.assertEqual(res["accounting"]["dropped_jobs"], 0)
        waits = [json.loads(line)["queue_wait_s"] for line in (run / "jobs.jsonl").read_text().splitlines()]
        self.assertGreater(waits[-1], waits[0])  # the unbounded queue grew

    def test_failures_are_counted_not_hidden(self):
        res, _ = self.run_sched(delay=0.02, interval=2.0, fail_every=3)
        self.assertTrue(res["accounting_ok"])
        self.assertEqual(res["accounting"]["failed"], 3)

    def test_wall_limit_leaves_pending(self):
        res, _ = self.run_sched(delay=0.5, interval=2.0, wall_limit=2.0)
        self.assertTrue(res["accounting_ok"])
        self.assertGreater(res["accounting"]["pending"], 0)
        self.assertEqual(res["drain_end_reason"], "wall_limit")


class TestFaultStop(unittest.TestCase):
    @staticmethod
    def trace(n, temp, fan=5000, thr="0x0"):
        return [{"monotonic_s": i * 0.5, "temp_c": temp, "throttled_hex": thr(i) if callable(thr) else thr,
                 "fan_rpm": fan} for i in range(n)]

    def test_healthy_trace_never_fires(self):
        self.assertIsNone(first_fault(self.trace(2000, 74.7)))
        self.assertIsNone(first_fault(self.trace(20, 50, thr="0x50000")))  # sticky past bits only
        self.assertIsNone(first_fault(self.trace(200, 40, fan=0)))         # fan off while cool

    def test_faults(self):
        self.assertEqual(first_fault(self.trace(140, 86))["reason"], "thermal_fault")
        self.assertEqual(first_fault(self.trace(10, 50, thr=lambda i: "0x50005" if i == 5 else "0x0"))["reason"],
                         "power_fault")
        self.assertEqual(first_fault(self.trace(40, 65, fan=0))["reason"], "fan_fault")



class TestMetrics(unittest.TestCase):
    def test_helpers(self):
        self.assertEqual(blank(0.0), 0.0)
        self.assertEqual(blank(None), "")
        self.assertEqual(pct([], 50), None)
        self.assertAlmostEqual(union_length([(0, 2), (1, 3), (5, 6)], 0, 10), 4.0)
        e, _ = energy_j([(0, 2.0), (1, 2.0), (2, 4.0)], 0, 2)
        self.assertAlmostEqual(e, 5.0)

    def test_summary_csv_has_exact_template_header(self):
        res, run = TestSchedulerAccounting().run_sched(delay=0.01, interval=2.0)
        manifest = {"run_id": "t", "config_id": "B0_test", "run_completion_status": "completed", "replay_speed": 20,
                    "observation_window_seconds": 1.0, "job_frame_accounting": res["accounting"],
                    "windows_mono": {k: res[k] for k in ("t_run0_mono", "t_stream_end_mono", "t_end_mono")}}
        (run / "run_manifest.json").write_text(json.dumps(manifest))
        summarize(run)
        with open(run / "metrics_summary.csv", newline="") as f:
            header = next(csv.reader(f))
        self.assertEqual(header, HEADER)
        detail = json.loads((run / "metrics_detail.json").read_text())
        self.assertIn("entry_recall", detail["empty_columns"])  # quality stays empty until annotated


class TestSplit(unittest.TestCase):
    def test_split_is_disjoint_and_deterministic(self):
        sys.path.insert(0, str(REPO / "src"))
        from data.split import make_split
        subjects = {f"{i:04d}": {"P1", "P2"} if i < 25 else {"P2"} for i in range(29)}
        a = make_split(subjects, 20261020, 0.4)
        b = make_split(subjects, 20261020, 0.4)
        self.assertEqual(a, b)
        self.assertFalse(set(a[0]) & set(a[1]))
        frozen = json.loads((REPO / "data" / "manifests" / "split_v1.json").read_text())
        self.assertFalse(set(frozen["dev_subjects"]) & set(frozen["test_subjects"]))


if __name__ == "__main__":
    unittest.main()
