"""EVAL-04 / EVAL-05 laptop half: memory accounting, stage catalogue, energy audit, percentile rule.

Pi measurements are a later handoff. These tests use synthetic telemetry and hand-calculated energy
answers so the formulas are pinned without a board.
"""
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import metrics_collector  # noqa: E402
from characterize_pipeline import pct as pipeline_pct  # noqa: E402
from evaluation import scoring  # noqa: E402


def write_run(root, *, windows, jobs=None, records=None, telemetry_rows=None):
    run = Path(root)
    run.mkdir(parents=True, exist_ok=True)
    (run / "run_manifest.json").write_text(json.dumps({
        "run_id": "fx_eval04", "config_id": "B0", "run_completion_status": "completed",
        "stream_end_reason": "stream_end", "replay_speed": 1.0, "observation_window_seconds": 60.0,
        "evidence_scope": "diagnostic", "job_frame_accounting": {"pending": 0, "dropped_jobs": 0},
        "windows_mono": windows,
    }))
    (run / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in (jobs or [])))
    (run / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in (records or [])))
    if telemetry_rows is not None:
        fields = ["wall_time", "monotonic_s", "temp_c", "throttled_hex", "arm_clock_hz",
                  "fan_rpm", "pmic_power_w", "pmic_rails_used", "ext5v_v", "mem_available_kb",
                  "swap_used_kb", "watched_pids", "watched_rss_kb", "watched_hwm_kb"]
        with open(run / "telemetry.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in telemetry_rows:
                writer.writerow(row)
    return run


def tel(mono, power, *, temp=60.0, mem=400000, swap=0, pids="1", rss=2048):
    return {
        "wall_time": "2026-11-02T12:00:00+0000", "monotonic_s": f"{mono:.3f}", "temp_c": temp,
        "throttled_hex": "0x0", "arm_clock_hz": 2400000000, "fan_rpm": 2000,
        "pmic_power_w": f"{power:.4f}", "pmic_rails_used": 12, "ext5v_v": 5.05,
        "mem_available_kb": mem, "swap_used_kb": swap, "watched_pids": pids,
        "watched_rss_kb": rss, "watched_hwm_kb": rss,
    }


class TestNearestRankPercentile(unittest.TestCase):
    def test_metrics_collector_matches_scoring_and_characterize(self):
        values = [1.0, 5.0]
        self.assertEqual(metrics_collector.pct(values, 50), 1.0)
        self.assertEqual(pipeline_pct(values, 50), 1.0)
        self.assertEqual(scoring.distribution(values)["p50"], 1.0)

    def test_example_two_sample_delay_p50_is_the_lower_one(self):
        self.assertEqual(scoring.distribution([125.0, 15.0])["p50"], 15.0)
        self.assertEqual(scoring.distribution([125.0, 15.0])["p95"], 125.0)


class TestEnergyKnownAnswers(unittest.TestCase):
    """EVAL-05: synthetic traces with answers computed by hand."""

    def test_constant_2w_for_two_seconds_is_4j(self):
        # samples at t=0,1,2 with P=2 → two trapezoids of 2 J each → 4 J
        samples = [(0.0, 2.0), (1.0, 2.0), (2.0, 2.0)]
        energy, pts = metrics_collector.energy_j(samples, 0.0, 2.0)
        self.assertEqual(len(pts), 3)
        self.assertAlmostEqual(energy, 4.0)

    def test_ramp_2_to_4_over_two_seconds_is_5j(self):
        # existing harness example: (0,2),(1,2),(2,4) over [0,2] → 2 + 3 = 5
        samples = [(0.0, 2.0), (1.0, 2.0), (2.0, 4.0)]
        energy, _ = metrics_collector.energy_j(samples, 0.0, 2.0)
        self.assertAlmostEqual(energy, 5.0)

    def test_window_drops_samples_outside_bounds(self):
        samples = [(0.0, 10.0), (1.0, 10.0), (2.0, 10.0), (3.0, 10.0)]
        energy, pts = metrics_collector.energy_j(samples, 1.0, 2.0)
        self.assertEqual([t for t, _ in pts], [1.0, 2.0])
        self.assertAlmostEqual(energy, 10.0)

    def test_single_sample_inside_window_is_not_integrable(self):
        samples = [(0.0, 5.0), (5.0, 5.0)]
        self.assertIsNone(metrics_collector.energy_window_audit(samples, 1.0, 2.0))

    def test_audit_reports_duration_and_variability(self):
        samples = [(0.0, 2.0), (1.0, 4.0), (2.0, 6.0)]
        audit = metrics_collector.energy_window_audit(samples, 0.0, 2.0)
        self.assertIsNotNone(audit)
        self.assertEqual(audit["samples"], 3)
        self.assertAlmostEqual(audit["duration_s"], 2.0)
        # trapezoid: 1*(2+4)/2 + 1*(4+6)/2 = 3 + 5 = 8
        self.assertAlmostEqual(audit["energy_j"], 8.0)
        self.assertAlmostEqual(audit["avg_power_w"], 4.0)
        self.assertAlmostEqual(audit["power_mean_w"], 4.0)
        self.assertAlmostEqual(audit["power_stdev_w"], math.sqrt(8.0 / 3.0), places=3)


class TestSummarizeMemoryAndEnergy(unittest.TestCase):
    def test_whole_pipeline_memory_fields_and_stage_catalogue(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(
                Path(tmp) / "run",
                windows={"t_run0_mono": 100.0, "t_stream_end_mono": 110.0, "t_end_mono": 120.0},
                jobs=[{
                    "job_id": "j0", "parse_status": "ok",
                    "capture_mono": 100.0, "enqueue_mono": 100.05, "start_mono": 100.1,
                    "end_mono": 105.0, "post_mono": 105.02,
                    "t_send_mono": 100.2, "t_recv_mono": 104.9,
                    "transport_s": 0.01, "preprocess_s": 0.02, "queue_wait_s": 0.05,
                    "timings": {"t_img_encode_ms": 100.0, "t_img_decode_ms": 200.0,
                                "prompt_ms": 500.0, "predicted_ms": 4000.0, "predicted_n": 16,
                                "n_img_tokens": 80},
                }],
                records=[{"record_id": "r0", "schema_valid": True}],
                telemetry_rows=[
                    tel(100.0, 5.0, mem=500000, swap=0, rss=1000),
                    tel(105.0, 5.0, mem=450000, swap=100, rss=3000),
                    tel(110.0, 5.0, mem=480000, swap=50, rss=2000),
                    tel(115.0, 5.0, mem=470000, swap=200, rss=2500),
                    tel(120.0, 5.0, mem=460000, swap=150, rss=2200),
                ],
            )
            row, detail = metrics_collector.summarize(run)

            self.assertEqual(row["peak_memory_bytes"], 3000 * 1024)
            mem = detail["memory"]
            self.assertEqual(mem["peak_watched_rss_kb"], 3000)
            self.assertEqual(mem["min_mem_available_kb"], 450000)
            self.assertEqual(mem["peak_swap_used_kb"], 200)
            self.assertIn("double-count", mem["shared_pages"])
            self.assertEqual(mem["processes_default_watched"], ["llama-server", "llama-mtmd-cli"])
            self.assertIn("python harness", mem["processes_not_in_default_watch"])
            self.assertEqual(mem["pss_status"], "not collected (smaps PSS planned; not in this revision)")

            self.assertIn("timing_stages", detail)
            self.assertEqual(detail["timing_stages"]["transport_ms"]["origin"], "direct")
            self.assertEqual(detail["timing_stages"]["text_prefill_ms"]["origin"], "derived")
            self.assertEqual(detail["timing_stages"]["post_ms"]["origin"], "derived")
            self.assertEqual(detail["distributions"]["capture_to_enqueue_ms"]["origin"], "direct")
            self.assertEqual(detail["distributions"]["text_prefill_ms"]["p50"], 200.0)  # 500-100-200
            # server wall 4.7 s = 4700 ms; prompt+predicted = 4500 → overhead 200 ms
            self.assertEqual(detail["distributions"]["server_overhead_ms"]["p50"], 200.0)
            self.assertIn("BASE-05", detail["instrumentation"]["pipeline_overhead_tool"])

            energy = detail["energy"]
            self.assertIsNone(energy["unavailable"])
            self.assertIn("stream_window", energy["windows"])
            self.assertIn("full_run", energy["windows"])
            self.assertIn("drain_window", energy["windows"])
            # constant 5 W over 10 s stream → 50 J; over 20 s full → 100 J; drain 10 s → 50 J
            self.assertAlmostEqual(energy["windows"]["stream_window"]["energy_j"], 50.0)
            self.assertAlmostEqual(energy["windows"]["full_run"]["energy_j"], 100.0)
            self.assertAlmostEqual(energy["windows"]["drain_window"]["energy_j"], 50.0)
            self.assertEqual(row["energy_per_record_j"], 100.0)
            self.assertIn("schema-valid", row["energy_record_denominator"])
            self.assertEqual(
                energy["record_denominators"]["energy_per_schema_valid_record_j"], 100.0)
            self.assertEqual(
                energy["record_denominators"]["stream_window_energy_per_schema_valid_record_j"], 50.0)

    def test_host_run_without_telemetry_marks_energy_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(
                Path(tmp) / "run",
                windows={"t_run0_mono": 1.0, "t_stream_end_mono": 2.0, "t_end_mono": 3.0},
            )
            row, detail = metrics_collector.summarize(run)
            self.assertEqual(row["peak_memory_bytes"], "")
            self.assertEqual(row["total_pi_rail_energy_j"], "")
            self.assertIn("no Pi telemetry", detail["energy"]["unavailable"])
            self.assertEqual(detail["energy"]["windows"], {})

    def test_sparse_samples_outside_window_do_not_invent_energy(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(
                Path(tmp) / "run",
                windows={"t_run0_mono": 10.0, "t_stream_end_mono": 11.0, "t_end_mono": 12.0},
                telemetry_rows=[
                    tel(0.0, 5.0, pids="", rss=0),
                    tel(20.0, 5.0, pids="", rss=0),
                ],
            )
            _, detail = metrics_collector.summarize(run)
            self.assertEqual(detail["energy"]["windows"], {})
            self.assertIn("fewer than two", detail["energy"]["unavailable"])

    def test_smoke_without_windows_mono_uses_telemetry_span_for_energy(self):
        """Smoke / Ctrl+C runs often omit windows_mono; energy still integrates over telemetry times."""
        with tempfile.TemporaryDirectory() as tmp:
            run = write_run(
                Path(tmp) / "run",
                windows={},  # absent / incomplete, as in S0 smoke
                telemetry_rows=[
                    tel(100.0, 4.0, mem=500000, swap=0, rss=2000),
                    tel(101.0, 4.0, mem=490000, swap=0, rss=2100),
                    tel(102.0, 4.0, mem=480000, swap=0, rss=2200),
                ],
            )
            # overwrite manifest to drop windows_mono entirely
            manifest = json.loads((run / "run_manifest.json").read_text())
            del manifest["windows_mono"]
            (run / "run_manifest.json").write_text(json.dumps(manifest))
            row, detail = metrics_collector.summarize(run)
            self.assertEqual(detail["energy"]["window_basis"], "telemetry_observation")
            self.assertIsNone(detail["energy"]["unavailable"])
            self.assertIn("full_run", detail["energy"]["windows"])
            self.assertNotIn("stream_window", detail["energy"]["windows"])
            self.assertAlmostEqual(detail["energy"]["windows"]["full_run"]["energy_j"], 8.0)
            self.assertEqual(row["total_pi_rail_energy_j"], 8.0)
            self.assertEqual(detail["memory"]["peak_watched_rss_kb"], 2200)


if __name__ == "__main__":
    unittest.main()
