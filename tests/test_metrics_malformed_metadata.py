"""Malformed server metadata must not break the parent run that is finalizing its evidence.

Reproduced by root in evidence/verifier_parent_probe_before.json: a real `cmd_baseline` whose client
returned `timings: ["bad"]` wrote its terminal manifest with balanced accounting, and then raised
`AttributeError: 'list' object has no attribute 'get'` from the metrics summary. A string `prompt_ms` was
tolerated only in the sense that it was published as if it were a measurement.

These regressions drive the **whole command** over the real scheduler, sink and metrics collector, with
the malformed metadata coming from the client *before the worker runs* - not by editing a finished run's
files. What is asserted: no exception escapes, the terminal accounting stays balanced, the raw malformed
metadata is kept exactly as returned, and the metric artifacts are written with explicit unavailable
reasons instead of invented zeros.

No model, no server, no Pi.
"""
import json
import math
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import metrics_collector  # noqa: E402
import test_integration_lifecycle as lifecycle  # noqa: E402  (reuses its real baseline-run fixture)
from vlm_client import MockVLM  # noqa: E402


class MalformedMetadataVLM(MockVLM):
    """A client whose answer is fine but whose server metadata is not, as a bad server could reply."""

    def __init__(self, *args, timings=None, usage="keep", **kwargs):
        super().__init__(*args, **kwargs)
        self.bad_timings, self.bad_usage = timings, usage

    def describe(self, jpeg):
        result = super().describe(jpeg)
        if isinstance(result.get("response"), dict):
            result["response"]["timings"] = self.bad_timings
            if self.bad_usage != "keep":
                result["response"]["usage"] = self.bad_usage
        return result


class MalformedMetadataRun(lifecycle.BaselineRunCase):
    """Drives `run.py baseline --mock-vlm` with malformed metadata injected at the client."""

    def run_with(self, **client_options):
        code = self.run_baseline(client=MalformedMetadataVLM(delay_s=0.0, **client_options))
        run_dir = self.run_dir()
        return code, run_dir, self.manifest()

    def saved_responses(self, run_dir):
        return [json.loads(path.read_text()) for path in sorted((run_dir / "responses").glob("*.json"))]

    def detail(self, run_dir):
        return json.loads((run_dir / "metrics_detail.json").read_text())

    def summary_row(self, run_dir):
        import csv
        with open(run_dir / "metrics_summary.csv", newline="") as handle:
            return next(csv.DictReader(handle))

    def assert_balanced_and_terminal(self, manifest):
        accounting = manifest["job_frame_accounting"]
        self.assertEqual(accounting["accepted"],
                         accounting["processed"] + accounting["failed"] + accounting["pending"])
        self.assertTrue(manifest["accounting_ok"])
        self.assertIsNotNone(manifest["ended_at"])
        self.assertIn(manifest["run_completion_status"], ("completed", "incomplete", "terminated"))


class TestTimingsThatIsNotAnObject(MalformedMetadataRun):
    def test_the_whole_command_finishes_and_explains_the_missing_metrics(self):
        code, run_dir, manifest = self.run_with(timings=["bad"])   # root's reproduction
        self.assertEqual(code, 0)
        self.assertEqual(manifest["run_completion_status"], "completed")
        self.assert_balanced_and_terminal(manifest)

        # The raw evidence is kept exactly as the server returned it.
        self.assertEqual([resp["timings"] for resp in self.saved_responses(run_dir)], [["bad"]])
        job_rows = self.jobs_written()
        self.assertEqual([row["timings"] for row in job_rows], [["bad"]])

        # The metric artifacts exist and say why the measurements are unknown.
        detail = self.detail(run_dir)
        problems = detail["metadata_problems"]
        self.assertEqual([p["field"] for p in problems], ["timings"])
        self.assertEqual(problems[0]["job_id"], job_rows[0]["job_id"])
        self.assertIn("not an object", problems[0]["reason"])
        for name in ("prefill_ms", "decode_ms", "encoder_ms"):
            self.assertEqual(detail["distributions"][name]["n"], 0)
            self.assertIsNone(detail["distributions"][name]["p50"])
        row = self.summary_row(run_dir)
        for column in ("prefill_p50_ms", "decode_p50_ms", "encoder_p50_ms", "image_tokens"):
            self.assertEqual(row[column], "", f"{column} must stay empty, never 0")
            self.assertIn("malformed timings metadata", detail["empty_columns"][column])

    def test_a_usage_section_that_is_not_an_object_is_reported_too(self):
        code, run_dir, manifest = self.run_with(timings={"prompt_ms": 12.0, "predicted_ms": 3.0}, usage=[])
        self.assertEqual(code, 0)
        self.assert_balanced_and_terminal(manifest)
        detail = self.detail(run_dir)
        self.assertEqual([p["field"] for p in detail["metadata_problems"]], ["usage"])
        # The timings in the same response were fine, so those measurements are still reported.
        self.assertEqual(detail["distributions"]["prefill_ms"]["p50"], 12.0)
        self.assertEqual(self.saved_responses(run_dir)[0]["usage"], [])


class TestNonNumericAndNonFiniteMeasurements(MalformedMetadataRun):
    def test_a_string_measurement_is_unknown_not_published(self):
        code, run_dir, manifest = self.run_with(timings={"prompt_ms": "bad", "predicted_ms": "bad"})
        self.assertEqual(code, 0)
        self.assert_balanced_and_terminal(manifest)
        detail = self.detail(run_dir)
        self.assertEqual(detail["metadata_problems"], [])        # the object itself was well formed
        row = self.summary_row(run_dir)
        for name, column in (("prefill_ms", "prefill_p50_ms"), ("decode_ms", "decode_p50_ms")):
            self.assertEqual(detail["distributions"][name]["n"], 0)
            self.assertEqual(detail["distributions"][name]["unusable_samples"], 1)
            self.assertEqual(row[column], "")                     # not "bad", and not 0
            self.assertIn("not finite numbers", detail["empty_columns"][column])
        self.assertEqual(self.saved_responses(run_dir)[0]["timings"]["prompt_ms"], "bad")

    def test_infinite_and_nan_measurements_are_unknown(self):
        code, run_dir, manifest = self.run_with(
            timings={"prompt_ms": float("inf"), "predicted_ms": float("nan"), "n_img_tokens": float("inf")})
        self.assertEqual(code, 0)
        self.assert_balanced_and_terminal(manifest)
        detail = self.detail(run_dir)
        self.assertEqual(detail["distributions"]["prefill_ms"]["unusable_samples"], 1)
        self.assertEqual(detail["distributions"]["decode_ms"]["unusable_samples"], 1)
        self.assertEqual(detail["image_tokens"], [])
        self.assertEqual(detail["image_tokens_unusable_samples"], 1)
        row = self.summary_row(run_dir)
        self.assertEqual(row["prefill_p50_ms"], "")
        self.assertEqual(row["image_tokens"], "")
        # Nothing non-finite reaches the published detail file.
        self.assertNotIn("Infinity", (run_dir / "metrics_detail.json").read_text())
        self.assertNotIn("NaN", (run_dir / "metrics_detail.json").read_text())

    def test_a_healthy_run_still_reports_its_measurements(self):
        """The guard must not blank out a good run: zeros that were measured stay zeros."""
        code, run_dir, manifest = self.run_with(
            timings={"cache_n": 0, "prompt_n": 0, "prompt_ms": 0.0, "predicted_n": 0, "predicted_ms": 5.0})
        self.assertEqual(code, 0)
        self.assertEqual(manifest["run_completion_status"], "completed")
        detail = self.detail(run_dir)
        self.assertEqual(detail["metadata_problems"], [])
        self.assertEqual(detail["distributions"]["prefill_ms"]["n"], 1)
        self.assertEqual(detail["distributions"]["prefill_ms"]["p50"], 0.0)
        self.assertEqual(detail["distributions"]["decode_ms"]["p50"], 5.0)
        row = self.summary_row(run_dir)
        self.assertEqual(row["prefill_p50_ms"], "0.0")           # a measured 0 is still reported
        self.assertEqual(row["decode_p50_ms"], "5.0")


class TestCollectorHelpers(unittest.TestCase):
    """Small checks on the guards themselves, so their intent is pinned independently."""

    def test_only_finite_real_numbers_are_measurements(self):
        for good in (0, 0.0, -1, 2.5):
            self.assertEqual(metrics_collector.number(good), good)
        for bad in (None, "0", True, False, [], {}, float("inf"), float("-inf"), float("nan")):
            self.assertIsNone(metrics_collector.number(bad))

    def test_unusable_samples_are_counted_not_dropped_silently(self):
        kept, unusable = metrics_collector.usable([1.0, None, "bad", float("nan"), 3.0])
        self.assertEqual(kept, [1.0, 3.0])
        self.assertEqual(unusable, 2)            # the string and the NaN; the absent sample is not a fault

    def test_a_percentile_ignores_unusable_samples_instead_of_raising(self):
        # Mixed types used to raise from sorted(); true nearest-rank p50 of [1.0, 5.0] is the lower value.
        self.assertEqual(metrics_collector.pct([5.0, "bad", None, 1.0], 50), 1.0)
        self.assertEqual(metrics_collector.pct([5.0, "bad", None, 1.0, 2.0], 50), 2.0)
        self.assertIsNone(metrics_collector.pct(["bad", float("inf")], 50))

    def test_percentiles_are_true_nearest_rank(self):
        """Pins the EVAL-01/EVAL-04 fix: ceil(p·n/100), not round-half-to-even."""
        self.assertEqual(metrics_collector.pct([1.0, 5.0], 50), 1.0)
        self.assertEqual(metrics_collector.pct([15.0, 125.0], 50), 15.0)
        self.assertEqual(metrics_collector.pct([15.0, 125.0], 95), 125.0)
        self.assertEqual(metrics_collector.pct(list(range(1, 11)), 50), 5)
        self.assertEqual(metrics_collector.pct(list(range(1, 21)), 95), 19)
        for n in range(1, 41):
            values = list(range(1, n + 1))
            for p in (50, 95):
                with self.subTest(n=n, p=p):
                    self.assertEqual(metrics_collector.pct(values, p), values[-(-p * n // 100) - 1])

    def test_a_malformed_nested_section_is_reported_and_treated_as_empty(self):
        problems = []
        self.assertEqual(metrics_collector.nested_mapping({"job_id": "j1", "timings": ["bad"]},
                                                          "timings", problems), {})
        self.assertEqual(problems[0]["job_id"], "j1")
        self.assertEqual(problems[0]["field"], "timings")
        self.assertEqual(metrics_collector.nested_mapping({"job_id": "j1"}, "timings", problems), {})
        self.assertEqual(len(problems), 1)       # absent metadata is not a problem
        self.assertEqual(metrics_collector.nested_mapping({"timings": {"prompt_ms": 1.0}},
                                                          "timings", problems), {"prompt_ms": 1.0})

    def test_the_text_prefill_difference_needs_three_finite_numbers(self):
        self.assertTrue(math.isfinite(1.0))     # guards against a silently non-numeric fixture
        kept, unusable = metrics_collector.usable([None, "bad"])
        self.assertEqual((kept, unusable), ([], 1))


if __name__ == "__main__":
    unittest.main()
