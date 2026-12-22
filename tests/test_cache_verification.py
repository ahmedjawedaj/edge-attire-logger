"""Cache-off verification after the worker is gone: untrusted evidence, and two honest proof scopes.

Two defects are pinned here.

1. `scripts/verify_run.py` runs during parent finalization, after worker teardown, on whatever the worker
   managed to save - and it called `.get()` on the raw HTTP JSON. A response saved as `[]` or `null` raised
   AttributeError and `{"timings": {"prompt_ms": "bad"}}` raised TypeError, which defeated the worker's
   malformed-response handling and the terminal manifest it was supposed to finalize. Every file and field
   is now treated as untrusted: unusable evidence becomes a structured problem, no number is invented, and
   an invalid response never counts towards a passing control.
2. `cache_off_verified` used to be `all(v for v in checks.values() if v is not None)`, so a run whose
   repeat control was never executed still claimed the complete proof. It is now strictly all six controls;
   the first five over requests with usable evidence are reported separately as
   `cache_off_observed_requests_verified`, with coverage and reasons.

No model, no server, no Pi: the fixtures are saved evidence folders, plus one real mock replay run whose
saved exchanges are then damaged the way a malformed HTTP response would damage them.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

import run  # noqa: E402
import test_integration_lifecycle as lifecycle  # noqa: E402  (reuses its real baseline-run fixture)
import verify_run  # noqa: E402

LAUNCH = ("llama-server -m d.gguf --mmproj m.gguf --host 127.0.0.1 --port 8080 -t 4 -c 8192 -np 1 "
          "--no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 --reasoning-format none --metrics\n")


def good_response(prompt_n=325, predicted_n=120):
    """A healthy llama-server response object, like the 2B sweep keeps producing."""
    return {"choices": [{"finish_reason": "stop", "message": {"content": "<think>x</think>{}"}}],
            "timings": {"prompt_n": prompt_n, "cache_n": 0, "prompt_ms": 1072.44, "predicted_ms": 10930.68,
                        "predicted_n": predicted_n, "prompt_per_second": 303.05,
                        "predicted_per_second": 49.77},
            "usage": {"prompt_tokens": prompt_n, "completion_tokens": predicted_n,
                      "prompt_tokens_details": {"cached_tokens": 0}}}


class RunFolder:
    """A saved run folder: requests/, responses/ and launch_command.txt, written by the test."""

    def __init__(self, root, launch=LAUNCH):
        self.path = Path(root)
        (self.path / "requests").mkdir(parents=True)
        (self.path / "responses").mkdir(parents=True)
        if launch is not None:
            (self.path / "launch_command.txt").write_text(launch)

    def exchange(self, tag, response, cache_prompt=False, raw_response=None):
        (self.path / "requests" / f"{tag}.json").write_text(json.dumps({"cache_prompt": cache_prompt,
                                                                       "max_tokens": 4096}))
        target = self.path / "responses" / f"{tag}.json"
        if raw_response is not None:
            target.write_text(raw_response)
        elif response is not None or raw_response is None:
            target.write_text(json.dumps(response))
        return self

    def gate_a(self):
        """The Gate A request set: two answers plus the two repeat controls, all healthy."""
        for tag in ("01_describe_moon", "02_b0_people_skier", "03_cache_check_1_moon",
                    "04_cache_check_2_moon"):
            self.exchange(tag, good_response())
        return self

    def raw_bytes(self):
        return {path.relative_to(self.path).as_posix(): path.read_bytes()
                for path in sorted(self.path.rglob("*")) if path.is_file()
                and path.name != "verification.json"}


class VerifierCase(unittest.TestCase):
    def folder(self, **kwargs):
        tmp = tempfile.TemporaryDirectory(prefix="a2 verify with spaces ")
        self.addCleanup(tmp.cleanup)
        return RunFolder(Path(tmp.name) / "run_id", **kwargs)

    def verify(self, folder):
        before = folder.raw_bytes()
        report = verify_run.verify(folder.path)
        self.assertEqual(folder.raw_bytes(), before, "verification modified the raw evidence")
        return report

    def problem_fields(self, report, tag=None):
        return [p["field"] for p in report["evidence_problems"] if tag is None or p["tag"] == tag]


class TestUntrustedResponses(VerifierCase):
    """The exact shapes root reproduced in cache-verifier-review-probes.json."""

    def check_unusable(self, response=None, raw=None, expect_field=None):
        folder = self.folder()
        folder.exchange("01_x", response, raw_response=raw)
        report = self.verify(folder)                        # must not raise
        self.assertFalse(report["cache_off_verified"])
        self.assertFalse(report["cache_off_observed_requests_verified"])
        self.assertEqual(report["requests_completed"], 0)
        self.assertEqual(report["cache_evidence_coverage"]["requests_without_usable_evidence"], ["01_x"])
        if expect_field:
            self.assertIn(expect_field, self.problem_fields(report, "01_x"))
        row = report["latency"][0]
        self.assertTrue(row["evidence_problems"])
        return report, row

    def test_a_response_saved_as_a_list_is_unusable_not_a_crash(self):
        _, row = self.check_unusable(response=[], expect_field="response")
        self.assertIsNone(row["prompt_n_processed"])

    def test_a_response_saved_as_null_is_unusable_not_a_crash(self):
        report, _ = self.check_unusable(response=None, expect_field="response")
        self.assertIn("not an object", report["evidence_problems"][0]["reason"])

    def test_timings_saved_as_a_list_is_reported_not_silently_empty(self):
        _, row = self.check_unusable(response={"timings": []}, expect_field="timings")
        self.assertIsNone(row["prefill_incl_image_encode_s"])

    def test_a_non_numeric_prompt_ms_is_reported_and_derives_nothing(self):
        _, row = self.check_unusable(response={"timings": {"prompt_ms": "bad"}, "usage": {}},
                                     expect_field="prompt_ms")
        self.assertIsNone(row["prefill_incl_image_encode_s"])
        self.assertIsNone(row["server_total_s"])

    def test_a_truncated_response_file_is_reported_as_invalid_json(self):
        report, _ = self.check_unusable(raw='{"timings": {"prompt_ms": 12', expect_field="response")
        self.assertIn("not valid JSON", report["evidence_problems"][0]["reason"])

    def test_a_missing_response_file_is_reported_as_missing(self):
        folder = self.folder()
        (folder.path / "requests" / "01_x.json").write_text(json.dumps({"cache_prompt": False}))
        report = self.verify(folder)
        self.assertIn("is missing", report["evidence_problems"][0]["reason"])
        self.assertFalse(report["cache_off_verified"])

    def test_non_finite_numbers_are_not_accepted_as_metrics(self):
        folder = self.folder()
        folder.exchange("01_x", None, raw_response=json.dumps(
            {"timings": {"prompt_ms": float("inf"), "predicted_ms": float("nan"), "prompt_n": 10},
             "usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": 0}}}))
        report = self.verify(folder)
        row = report["latency"][0]
        self.assertIsNone(row["prefill_incl_image_encode_s"])
        self.assertIsNone(row["decode_s"])
        self.assertIsNone(row["server_total_s"])
        self.assertEqual(sorted(self.problem_fields(report, "01_x")), ["predicted_ms", "prompt_ms"])
        self.assertFalse(report["cache_off_observed_requests_verified"])

    def test_malformed_choices_and_usage_sections_are_reported(self):
        folder = self.folder()
        folder.exchange("01_x", {"choices": {"finish_reason": "stop"},
                                 "timings": {"prompt_n": 5},
                                 "usage": {"prompt_tokens": 5, "prompt_tokens_details": []}})
        report = self.verify(folder)
        row = report["latency"][0]
        self.assertIsNone(row["finish_reason"])
        self.assertIsNone(row["cached_tokens"])
        fields = self.problem_fields(report, "01_x")
        self.assertIn("choices", fields)
        self.assertIn("prompt_tokens_details", fields)

    def test_a_scalar_choice_entry_is_reported(self):
        folder = self.folder()
        folder.exchange("01_x", {"choices": [3], "timings": {"prompt_n": 5}, "usage": {"prompt_tokens": 5}})
        report = self.verify(folder)
        self.assertIn("choices[0]", self.problem_fields(report, "01_x"))

    def test_no_total_is_invented_when_one_half_is_missing(self):
        folder = self.folder()
        folder.exchange("01_x", {"timings": {"prompt_ms": 1000.0, "prompt_n": 5, "cache_n": 0},
                                 "usage": {"prompt_tokens": 5, "prompt_tokens_details": {"cached_tokens": 0}}})
        report = self.verify(folder)
        row = report["latency"][0]
        self.assertEqual(row["prefill_incl_image_encode_s"], 1.0)
        self.assertIsNone(row["decode_s"])
        self.assertIsNone(row["server_total_s"])      # not 1.0, and not 0
        self.assertEqual(row["evidence_problems"], [])  # absent is not invalid


class TestMissingRunArtifacts(VerifierCase):
    def test_a_run_without_a_requests_folder_is_reported_not_a_crash(self):
        tmp = tempfile.TemporaryDirectory(prefix="a2 verify empty ")
        self.addCleanup(tmp.cleanup)
        run_dir = Path(tmp.name) / "run_id"
        run_dir.mkdir()
        (run_dir / "launch_command.txt").write_text(LAUNCH)
        report = verify_run.verify(run_dir)
        self.assertFalse(report["cache_off_verified"])
        self.assertFalse(report["cache_off_observed_requests_verified"])
        self.assertEqual(report["evidence_problems"][0]["field"], "requests")
        self.assertEqual(report["latency"], [])

    def test_a_missing_launch_command_fails_that_control_without_crashing(self):
        folder = self.folder(launch=None)
        folder.gate_a()
        report = self.verify(folder)
        self.assertIs(report["cache_checks"]["launch_flags_cache_off"], False)
        self.assertFalse(report["cache_off_verified"])
        self.assertEqual(report["evidence_problems"][0]["field"], "launch_command.txt")

    def test_a_launch_command_without_the_cache_flags_fails_that_control(self):
        folder = self.folder(launch="llama-server -m d.gguf --port 8080\n")
        folder.gate_a()
        report = self.verify(folder)
        self.assertIs(report["cache_checks"]["launch_flags_cache_off"], False)
        self.assertFalse(report["cache_off_verified"])
        self.assertIn("failed controls: launch_flags_cache_off", report["cache_proof_reasons"])


class TestProofScope(VerifierCase):
    """`cache_off_verified` means all six controls; the first five are a separate, smaller claim."""

    def test_the_full_gate_a_control_set_still_passes(self):
        report = self.verify(self.folder().gate_a())
        self.assertIs(report["cache_off_verified"], True)
        self.assertIs(report["cache_off_observed_requests_verified"], True)
        self.assertIs(report["cache_repeat_check_run"], True)
        self.assertEqual(report["cache_proof_reasons"], [])
        self.assertTrue(all(report["cache_checks"][name] is True for name in verify_run.CHECK_ORDER))

    def test_a_run_without_the_repeat_control_is_not_the_full_proof(self):
        folder = self.folder()
        folder.exchange("01_describe_moon", good_response())
        folder.exchange("02_b0_people_skier", good_response())
        report = self.verify(folder)
        self.assertIs(report["cache_off_verified"], False)          # was True before this fix
        self.assertIs(report["cache_off_observed_requests_verified"], True)
        self.assertIs(report["cache_repeat_check_run"], False)
        self.assertIsNone(report["cache_checks"]["identical_repeats_same_prompt_n"])
        self.assertIn("--no-cache-check", report["cache_proof_reasons"][0])

    def test_repeats_that_reprocess_different_counts_fail_the_full_proof_only(self):
        folder = self.folder()
        folder.exchange("01_describe_moon", good_response(prompt_n=325))
        folder.exchange("03_cache_check_1_moon", good_response(prompt_n=325))
        folder.exchange("04_cache_check_2_moon", good_response(prompt_n=12))  # reuse would look like this
        report = self.verify(folder)
        self.assertIs(report["cache_off_verified"], False)
        self.assertIs(report["cache_checks"]["identical_repeats_same_prompt_n"], False)
        self.assertIs(report["cache_off_observed_requests_verified"], True)
        self.assertIn("failed controls: identical_repeats_same_prompt_n", report["cache_proof_reasons"])

    def test_reused_cache_fails_the_observed_request_controls(self):
        folder = self.folder()
        reused = good_response()
        reused["timings"]["cache_n"] = 300
        reused["usage"]["prompt_tokens_details"]["cached_tokens"] = 300
        folder.exchange("01_describe_moon", reused)
        report = self.verify(folder)
        self.assertIs(report["cache_off_observed_requests_verified"], False)
        self.assertIs(report["cache_checks"]["cache_n_zero_all"], False)
        self.assertIs(report["cache_checks"]["cached_tokens_zero_all"], False)

    def test_one_malformed_response_breaks_coverage_for_the_observed_claim(self):
        folder = self.folder().gate_a()
        folder.exchange("02_b0_people_skier", [])      # the worker saved a malformed HTTP response
        report = self.verify(folder)
        coverage = report["cache_evidence_coverage"]
        self.assertEqual(coverage["requests_with_usable_evidence"], 3)
        self.assertEqual(coverage["requests_without_usable_evidence"], ["02_b0_people_skier"])
        self.assertFalse(coverage["complete"])
        self.assertIs(report["cache_off_observed_requests_verified"], False)
        self.assertIs(report["cache_off_verified"], False)
        self.assertTrue(any("02_b0_people_skier" in reason for reason in report["cache_proof_reasons"]))

    def test_a_recorded_transport_error_is_separated_from_malformed_evidence(self):
        folder = self.folder().gate_a()
        folder.exchange("02_b0_people_skier", {"error": "HTTPConnectionPool read timed out"})
        report = self.verify(folder)
        coverage = report["cache_evidence_coverage"]
        self.assertEqual(coverage["requests_with_recorded_errors"], ["02_b0_people_skier"])
        self.assertEqual(coverage["requests_without_usable_evidence"], [])
        self.assertFalse(coverage["complete"])
        self.assertIs(report["cache_off_observed_requests_verified"], False)

    def test_a_request_that_asked_for_caching_fails_immediately(self):
        folder = self.folder()
        folder.exchange("01_describe_moon", good_response(), cache_prompt=True)
        report = self.verify(folder)
        self.assertIs(report["cache_checks"]["every_request_cache_prompt_false"], False)
        self.assertIs(report["cache_off_observed_requests_verified"], False)

    def test_an_empty_run_claims_nothing(self):
        report = self.verify(self.folder())
        self.assertFalse(report["cache_off_verified"])
        self.assertFalse(report["cache_off_observed_requests_verified"])
        self.assertIs(report["cache_checks"]["cache_n_zero_all"], False)


class TestCacheFinalizationHelper(lifecycle.BaselineRunCase):
    """`run.cache_evidence()` called directly, on a real run folder, after the worker is gone.

    Scope, stated precisely: the run is a real `run.py baseline --mock-vlm` replay through the real
    scheduler and sink, so the saved exchanges are the ones the worker actually wrote, and one of them is
    then replaced with the payload a malformed HTTP response would have left behind. The helper is then
    **invoked by this test**, because `cmd_baseline` only calls it when `--mock-vlm` is absent - these
    cases therefore do *not* exercise the real-model branch of the command. What they pin is the helper's
    own behaviour on damaged worker-written evidence; `verify()` has its own direct coverage above, and
    `tests/test_metrics_malformed_metadata.py` drives the whole command with metadata that is malformed
    before the worker runs.
    """

    def finished_run(self):
        code = self.run_baseline()
        self.assertEqual(code, 0)
        run_dir = self.run_dir()
        self.assertTrue(sorted((run_dir / "responses").glob("*.json")), "the worker saved no responses")
        return run_dir

    @staticmethod
    def finalize(run_dir):
        manifest = {"run_completion_status": "completed", "termination_reason": None}
        lines = []
        verification = run.cache_evidence(manifest, run_dir, lines.append)
        return manifest, verification, lines

    def damage(self, run_dir, raw):
        target = sorted((run_dir / "responses").glob("*.json"))[0]
        target.write_text(raw)
        return target

    def test_a_malformed_saved_response_still_lets_the_helper_finalize(self):
        run_dir = self.finished_run()
        for raw in ("[]", "null", '{"timings": []}', '{"timings": {"prompt_ms": "bad"}, "usage": {}}',
                    '{"timings": {"prompt_ms": 12'):
            with self.subTest(raw=raw):
                target = self.damage(run_dir, raw)
                manifest, verification, lines = self.finalize(run_dir)   # must not raise
                self.assertIs(manifest["baseline_cache_disabled_verified"], False)
                self.assertIs(manifest["baseline_cache_observed_requests_verified"], False)
                self.assertIn("cache_repeat_check_run", manifest)
                self.assertTrue(verification["evidence_problems"])
                self.assertEqual(target.read_text(), raw, "the raw response file was rewritten")
                self.assertTrue(any("saved evidence problem" in line for line in lines))

    def test_the_helper_separates_the_two_cache_claims_in_the_manifest(self):
        run_dir = self.finished_run()
        manifest, verification, lines = self.finalize(run_dir)
        self.assertIn("baseline_cache_disabled_verified", manifest)
        self.assertIn("baseline_cache_observed_requests_verified", manifest)
        self.assertEqual(manifest["cache_repeat_check_run"],
                         verification["cache_repeat_check_run"])
        self.assertEqual(manifest["cache_evidence_coverage"], verification["cache_evidence_coverage"])
        # A mock replay has no repeat control, so it can never be the full six-control proof.
        self.assertIs(manifest["baseline_cache_disabled_verified"], False)
        self.assertIs(manifest["cache_repeat_check_run"], False)
        self.assertTrue(any("complete six-control proof" in line for line in lines))
        self.assertTrue(any("cache proof scope" in line for line in lines))

    def test_the_verification_report_is_written_next_to_the_run(self):
        run_dir = self.finished_run()
        self.finalize(run_dir)
        report = json.loads((run_dir / "verification.json").read_text())
        self.assertEqual(report["run"], run_dir.name)
        self.assertIn("cache_off_observed_requests_verified", report)


if __name__ == "__main__":
    unittest.main()
