"""Regressions for the quality evaluator (EVAL-03) against the worked examples of docs/SCORING_POLICY.md.

Every fixture in tests/fixtures/evaluation/ carries the manually agreed answers; this file materialises its
run bundle, scores it and compares each agreed number. The real failure modes being pinned are:

  * A-A is one target (second record is a consecutive duplicate); A-B-A is three targets
  * a missed B still leaves the emitted A-A pair a consecutive duplicate
  * a record belongs to the people in its captured frame, never to whoever is in view at post time
  * empty output with opportunities scores 0 recall, and an undefined denominator scores null, never 0/perfect
  * false / duplicate / hit precedence counts each record exactly once
  * malformed, truncated and schema-violating output stays visible and unrepaired
  * unknown / not_visible / absent labels change the denominator, not the score
  * incomplete and censored jobs, unfinished drains and crowded streams stay separately reported
  * metrics_summary.csv quality columns are filled only from a real report for the same run
  * corrupted or missing evidence blocks scoring instead of producing a plausible-looking number
  * the attribute label key is exact: no fallback across view, recording day or subject
  * multi-person frames are ambiguous, not per-subject hits, and crowded streams get counts only
  * passage entry recall and novelty target recall are separate metrics with separate denominators
  * short exposure cannot certify the hourly limits, and the bound is computed, not assumed

Standard library unittest:  python -m unittest discover -s tests -v
"""
import csv
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import evaluation as evaluation_module  # noqa: E402
import evaluator  # noqa: E402  the documented src/evaluator.py adapter
import metrics_collector  # noqa: E402
from evaluation import POLICY_VERSION, aggregate_reports, evaluate, policy  # noqa: E402
from evaluation import scoring  # noqa: E402
from evaluation.cli import main as cli_main  # noqa: E402
from evaluation.inputs import InputError, OtherPerson, load_run, load_stream, merge_intervals  # noqa: E402

FIXTURES = sorted((REPO / "tests" / "fixtures" / "evaluation").glob("*.json"))
EXACT_DICT_KEYS = ("miss_reasons",)


def load_fixture(path):
    return json.loads(Path(path).read_text())


def materialise(fixture, root):
    """Write the fixture's stream/labels/run files as the evaluator would find them on disk."""
    root = Path(root)
    run_dir = root / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_manifest.json").write_text(json.dumps(fixture["run"]["manifest"], indent=2))
    (run_dir / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in fixture["run"]["jobs"]))
    (run_dir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in fixture["run"]["records"]))
    stream_path = root / "stream.json"
    stream_path.write_text(json.dumps(fixture["stream"], indent=2))
    labels_path = None
    if fixture.get("labels") is not None:
        labels_path = root / "labels.json"
        labels_path.write_text(json.dumps(fixture["labels"], indent=2))
    return run_dir, stream_path, labels_path


def pick(block):
    return {"value": block["value"], "numerator": block["numerator"], "denominator": block["denominator"]}


def observed(report):
    """The report flattened into the shape the fixtures declare in their `expected` block."""
    recall, rates, delay = report["recall"], report["error_rates"], report["delay"]
    attrs = report["attributes"]
    aggregate, coverage = attrs["aggregate"], attrs["coverage"]
    detail = report["records"]["detail"]
    components = delay["components"]
    completeness = report["run_completeness"]
    return {
        "stream_class": report["stream_class"]["value"],
        "targets": {k: report["targets"][k] for k in
                    ("targets_total", "targets_eligible", "targets_ineligible",
                     "targets_definitely_scorable", "targets_ambiguous_excluded",
                     "consecutive_repeat_targets", "single_event_targets", "eligible_passages")},
        "recall": {"all": pick(recall["novelty_target_recall"]),
                   "sampled": pick(recall["novelty_target_recall_sampled"]),
                   "passage": pick(recall["passage_entry_recall"]),
                   "passage_sampled": pick(recall["passage_entry_recall_sampled"]),
                   "ambiguous_targets": recall["ambiguity"]["targets_excluded"],
                   "ambiguous_records": recall["ambiguity"]["ambiguous_records"],
                   "miss_reasons": recall["miss_reasons"]},
        "records": {k: report["records"][k] for k in
                    ("records_total", "hits", "duplicates", "false_records",
                     "unscored_unidentified_person", "unscored_ambiguous_multi_person",
                     "unscored_ineligible_target", "unscored_unannotated_stream", "orphan")},
        "record_classes": {e["record_id"]: e["class"] for e in detail},
        "record_reasons": {e["record_id"]: e["reason"] for e in detail},
        "record_subjects": {e["record_id"]: e["subject_id"] for e in detail},
        "record_parse_status": {e["record_id"]: e["parse_status"] for e in detail},
        "record_people_present": {e["record_id"]: (e.get("frame") or {}).get("people_present")
                                  for e in detail},
        "error_rates": {
            "footage_seconds_observed": rates["footage_seconds_observed"],
            "footage_partial": rates["footage_partial"],
            "duplicate_per_hour": rates["duplicate_records_per_footage_hour"]["value"],
            "false_per_hour": rates["false_records_per_footage_hour"]["value"],
            "low_duration": rates["low_duration"],
            "false_and_duplicate_scorable": rates["false_and_duplicate_scorable"],
        },
        "delay": {"n": delay["entry_to_post"]["n"], "p50": delay["entry_to_post"]["p50"],
                  "min": delay["entry_to_post"]["min"], "max": delay["entry_to_post"]["max"],
                  "queue_wait_p50": components["queue_wait_s"]["p50"],
                  "censored": len(delay["censored"]), "reportable_at_1x": delay["reportable_at_1x"]},
        "delay_components": {"queue_wait_s_p50": components["queue_wait_s"]["p50"],
                             "service_s_max": components["service_s"]["max"],
                             "entry_to_capture_s_p50": components["entry_to_capture_s"]["p50"]},
        "attributes": {
            "accuracy_strict": pick(aggregate["accuracy_strict"]),
            "accuracy_on_asserted": pick(aggregate["accuracy_on_asserted"]),
            "abstention_rate": pick(aggregate["abstention_rate"]),
            "hallucination": pick(attrs["hallucination_over_absent_annotations"]),
            "coverage": pick(coverage["coverage"]),
            "asserted_when_not_visible": pick(aggregate["asserted_when_not_visible_rate"]),
            "label_unknown_pairs": coverage["label_unknown_pairs"],
            "label_not_visible_pairs": coverage["label_not_visible_pairs"],
            "excluded_multi_person_frame": attrs["excluded_records"]["multi_person_frame"],
            "excluded_no_label_file": attrs["excluded_records"]["no_label_file"],
            "excluded_not_a_hit": attrs["excluded_records"]["not_a_hit"],
        },
        "crowded_diagnostic": {k: report["crowded_diagnostic"][k] for k in
                               ("multi_person_frames", "frames_with_fewer_records_than_people",
                                "frames_with_more_records_than_people", "frames_with_matching_count")},
        "thresholds": {"certified": report["thresholds"]["acceptance"]["certified"]},
        "outputs": {k: report["outputs"][k] for k in
                    ("jobs_with_valid_json", "jobs_with_schema_violations", "jobs_malformed_or_truncated",
                     "jobs_request_failed", "jobs_censored_in_flight", "records_with_schema_violations",
                     "schema_violation_fields")}
        | {"empty_answer_on_person_frame": report["outputs"]["abstention_jobs"][
               "empty_answer_with_person_present"],
           "empty_answer_on_empty_frame": report["outputs"]["abstention_jobs"][
               "empty_answer_with_no_person"],
           "empty_answer_on_unannotated_frame": report["outputs"]["abstention_jobs"][
               "empty_answer_with_unknown_frame_contents"]},
        "summary_fields": report["quality_summary_fields"],
        "run_completeness": {"report_completeness": completeness["report_completeness"],
                             "drain_complete": completeness["drain_complete"],
                             "jobs_without_post_time": len(completeness["jobs_without_post_time"]),
                             "censored_jobs": len(completeness["censored_jobs"])},
    }


class FixtureCase(unittest.TestCase):
    """Shared helpers: score a fixture bundle and compare it with the agreed answers."""

    def score(self, fixture):
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        report = evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path)
        return report, tmp

    def assert_matches(self, expected, actual, path=""):
        for key, want in expected.items():
            self.assertIn(key, actual, f"{path}{key} is not reported")
            got = actual[key]
            if isinstance(want, dict) and key not in EXACT_DICT_KEYS:
                self.assert_matches(want, got, f"{path}{key}.")
            else:
                self.assertEqual(got, want, f"{path}{key}")


class TestWorkedExamples(FixtureCase):
    def test_every_fixture_matches_its_agreed_answers(self):
        self.assertGreaterEqual(len(FIXTURES), 12)
        for path in FIXTURES:
            fixture = load_fixture(path)
            with self.subTest(scenario=fixture["scenario"]):
                report, _ = self.score(fixture)
                self.assert_matches(fixture["expected"], observed(report))

    def test_every_record_is_counted_exactly_once(self):
        for path in FIXTURES:
            fixture = load_fixture(path)
            with self.subTest(scenario=fixture["scenario"]):
                report, _ = self.score(fixture)
                counted = sum(report["records"][k] for k in
                              ("hits", "duplicates", "false_records", "unscored_unidentified_person",
                               "unscored_ambiguous_multi_person", "unscored_ineligible_target",
                               "unscored_unannotated_stream", "orphan"))
                self.assertEqual(counted, report["records"]["records_total"])
                classes = [e["class"] for e in report["records"]["detail"]]
                self.assertEqual(len(classes), len(set(e["record_id"] for e in report["records"]["detail"])))
                for cls in classes:
                    self.assertIn(cls, policy.RECORD_CLASSES)

    def test_fixtures_reference_existing_policy_sections(self):
        doc = (REPO / "docs" / "SCORING_POLICY.md").read_text()
        self.assertIn(POLICY_VERSION, doc)
        for path in FIXTURES:
            fixture = load_fixture(path)
            with self.subTest(scenario=fixture["scenario"]):
                anchor = fixture["worked_example"].split(":")[-1].strip()
                self.assertIn(anchor, doc, f"{anchor} is not written up in docs/SCORING_POLICY.md")


class TestNoveltyAndDuplicates(FixtureCase):
    def test_aa_is_one_target_and_the_second_record_is_a_duplicate(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json"))
        self.assertEqual(report["targets"]["targets_total"], 1)
        self.assertEqual(report["records"]["duplicates"], 1)
        self.assertEqual(report["recall"]["novelty_target_recall"]["value"], 1.0)

    def test_aba_is_three_targets_and_three_hits(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/02_aba_three_targets.json"))
        self.assertEqual([len(t["event_ids"]) for t in report["targets"]["detail"]], [1, 1, 1])
        self.assertEqual(report["records"]["hits"], 3)
        self.assertEqual(report["records"]["duplicates"], 0)

    def test_missed_b_leaves_the_second_a_a_consecutive_duplicate(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/03_aba_missed_b.json"))
        second_a = [e for e in report["records"]["detail"] if e["job_id"] == "j00002"][0]
        self.assertEqual(second_a["class"], "duplicate")
        self.assertEqual(second_a["reason"], "consecutive_duplicate_subject")
        self.assertEqual(report["recall"]["miss_reasons"],
                         {"not_sampled": 1, "logged_only_as_duplicate": 1})
        # the sampling miss and the duplicate-only target are separable, not merged into one number
        self.assertEqual(report["recall"]["novelty_target_recall_sampled"]["denominator"], 2)

    def test_duplicate_adjacency_follows_the_posted_log_not_the_source_order(self):
        """Two subjects whose descriptions post out of order: the log order decides adjacency."""
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/02_aba_three_targets.json")
        jobs = fixture["run"]["jobs"]
        # B's record posts after the second A's record (B was slower), so the log reads A, A, B.
        jobs[1]["post_mono"] = 1300.0
        fixture["run"]["jobs"] = jobs
        report, _ = self.score(fixture)
        classes = {e["job_id"]: (e["class"], e["reason"]) for e in report["records"]["detail"]}
        self.assertEqual(classes["j00000"][0], "hit")
        self.assertEqual(classes["j00002"], ("duplicate", "consecutive_duplicate_subject"))
        self.assertEqual(classes["j00001"][0], "hit")
        self.assertEqual(report["records"]["duplicates"], 1)


class TestCapturedFrameMatching(FixtureCase):
    def test_delayed_record_matches_its_captured_frame_not_the_post_time_scene(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/04_delayed_posting.json")
        report, tmp = self.score(fixture)
        stream = load_stream(tmp / "stream.json")
        delayed = [e for e in report["records"]["detail"] if e["job_id"] == "j00000"][0]
        # at post time (mono 1155 -> stream 155 s) subject 0021 is the one in view
        in_view_at_post = [e.subject_id for e in stream.events if e.visible_at(155.0)]
        self.assertEqual(in_view_at_post, ["0021"])
        self.assertEqual(delayed["subject_id"], "0015")
        self.assertEqual(delayed["source_ts"], 35.0)
        self.assertEqual(report["records"]["hits"], 2)
        self.assertEqual(report["records"]["duplicates"], 0)

    def test_entry_to_post_includes_the_queue_wait_and_keeps_the_clocks_apart(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/04_delayed_posting.json")
        fixture["run"]["jobs"][0]["enqueue_mono"] = 1035.01
        fixture["run"]["jobs"][0]["start_mono"] = 1100.0  # 65 s of queue wait before the model starts
        report, _ = self.score(fixture)
        row = [m for m in report["delay"]["measured"] if m["job_id"] == "j00000"][0]
        self.assertAlmostEqual(row["queue_wait_s"], 64.99, places=3)
        self.assertAlmostEqual(row["entry_to_capture_s"], 5.0, places=6)
        self.assertAlmostEqual(row["entry_to_post_s"],
                               row["entry_to_capture_s"] + row["capture_to_enqueue_s"]
                               + row["queue_wait_s"] + row["service_s"] + row["post_write_s"], places=3)
        self.assertEqual(row["entry_t_stream_s"], 30.0)
        self.assertEqual(row["captured_source_ts"], 35.0)

    def test_non_1x_replay_is_not_reported_as_a_1x_latency(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["run"]["manifest"]["replay_speed"] = 4.0
        fixture["run"]["manifest"]["replay_speed_label"] = "non_1x (latency/drops not reportable)"
        report, _ = self.score(fixture)
        self.assertFalse(report["delay"]["reportable_at_1x"])
        self.assertIsNone(report["quality_summary_fields"]["time_to_post_p50_ms"])
        self.assertIn("not reportable at 1x", report["quality_summary_reasons"]["time_to_post_p50_ms"])
        self.assertEqual(report["delay"]["entry_to_post"]["n"], 1)  # still measured and visible
        # the entry mapping uses stream seconds divided by the replay speed
        self.assertAlmostEqual(report["delay"]["measured"][0]["entry_to_capture_s"], 1.25, places=6)


class TestZeroAndNullSemantics(FixtureCase):
    def test_empty_output_with_opportunities_is_zero_recall_not_perfect(self):
        for name in ("05_false_records_and_empty_output.json", "11_no_records_at_all.json"):
            with self.subTest(fixture=name):
                report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation" / name))
                recall = report["recall"]["novelty_target_recall"]
                self.assertEqual(recall["value"], 0.0)
                self.assertIsNotNone(recall["value"])
                self.assertGreater(recall["denominator"], 0)
                self.assertEqual(report["quality_summary_fields"]["entry_recall"], 0.0)

    def test_undefined_denominators_are_null_with_a_reason(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/11_no_records_at_all.json")
        fixture["stream"]["events"] = []
        report, _ = self.score(fixture)
        recall = report["recall"]["novelty_target_recall"]
        self.assertIsNone(recall["value"])
        self.assertEqual(recall["denominator"], 0)
        self.assertIn("undefined", recall["reason"])
        self.assertIsNone(report["quality_summary_fields"]["entry_recall"])
        self.assertIn("undefined", report["quality_summary_reasons"]["entry_recall"])

    def test_unknown_footage_duration_gives_null_rates_and_keeps_raw_counts(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/05_false_records_and_empty_output.json")
        del fixture["stream"]["duration_s"]
        fixture["run"]["manifest"]["run_completion_status"] = "terminated"
        fixture["run"]["jobs"] = []            # nothing captured: the observed footage is unknown
        fixture["run"]["records"] = []
        report, _ = self.score(fixture)
        rates = report["error_rates"]
        self.assertIsNone(rates["footage_seconds_observed"])
        self.assertIsNone(rates["false_records_per_footage_hour"]["value"])
        self.assertIn("undefined", rates["false_records_per_footage_hour"]["reason"])
        self.assertEqual(rates["false_records"], 0)

    def test_unannotated_stream_cannot_produce_false_records(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/12_unannotated_stream.json"))
        self.assertFalse(report["error_rates"]["false_and_duplicate_scorable"])
        self.assertEqual(report["records"]["unscored_unannotated_stream"], 1)
        self.assertEqual(report["records"]["false_records"], 0)
        for column in ("false_records", "duplicate_records", "false_records_per_hour"):
            self.assertIsNone(report["quality_summary_fields"][column])
        self.assertIn("not annotated", report["quality_summary_reasons"]["false_records"])
        # an empty answer is not credited as a correct abstention when nobody stated who was in view
        self.assertEqual(report["outputs"]["abstention_jobs"]["empty_answer_with_no_person"], 0)
        self.assertEqual(report["outputs"]["abstention_jobs"]["empty_answer_with_unknown_frame_contents"], 1)

    def test_declared_person_free_stream_can_still_score_false_records(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/12_unannotated_stream.json")
        fixture["stream"]["annotation_complete"] = True   # a genuinely empty background stream
        fixture["stream"]["stream_class"] = "ordinary"
        report, _ = self.score(fixture)
        self.assertTrue(report["error_rates"]["false_and_duplicate_scorable"])
        self.assertEqual(report["records"]["false_records"], 1)
        self.assertEqual(report["quality_summary_fields"]["false_records"], 1)
        self.assertEqual(report["error_rates"]["false_records_per_footage_hour"]["value"], 30.0)
        self.assertIsNone(report["quality_summary_fields"]["entry_recall"])  # still no target to recall

    def test_supplied_diagnostic_run_is_scored_without_inventing_ground_truth(self):
        """The imported campus dry-run has real records but no annotated events (docs/SOURCE_IMPORT.md)."""
        run_dir = REPO / "results" / "b0_campus_dryrun_20261016_20261019_192434"
        stream = REPO / "data" / "manifests" / "streams" / "campus_dryrun_20261016.json"
        if not run_dir.is_dir() or not stream.is_file():
            self.skipTest("supplied diagnostic run/stream not present in this checkout")
        report = evaluate(run_dir=run_dir, stream=stream)
        self.assertEqual(report["stream_class"]["value"], "diagnostic")
        self.assertIsNone(report["recall"]["novelty_target_recall"]["value"])
        self.assertEqual(report["records"]["false_records"], 0)
        self.assertEqual(report["records"]["unscored_unannotated_stream"],
                         report["records"]["records_total"])
        self.assertFalse((run_dir / "quality_report.json").exists())  # scoring writes nothing by itself

    def test_attribute_metrics_stay_absent_without_labels(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["labels"] = None
        report, _ = self.score(fixture)
        aggregate = report["attributes"]["aggregate"]["accuracy_strict"]
        self.assertIsNone(aggregate["value"])
        self.assertEqual(report["attributes"]["excluded_records"]["no_label_file"], 1)
        self.assertIn("no attribute label file supplied", " ".join(report["limitations"]))

    def test_missing_label_key_is_a_coverage_gap_not_an_error(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["labels"]["keys"][0]["subject_id"] = "9999"
        report, _ = self.score(fixture)
        self.assertEqual(report["attributes"]["excluded_records"]["label_key_missing"], 1)
        self.assertIsNone(report["attributes"]["aggregate"]["accuracy_strict"]["value"])
        self.assertEqual(report["records"]["hits"], 1)  # recall is unaffected by a missing label


class TestStrictInputValidation(FixtureCase):
    """Review finding 1: corrupted or missing evidence must stop scoring, not be repaired or reinterpreted."""

    FIXTURE = "01_aa_consecutive_duplicate.json"

    def blocked(self, mutate, labels=True):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation" / self.FIXTURE)
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        mutate(fixture, run_dir, stream_path, labels_path)
        with self.assertRaises(InputError) as caught:
            evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path if labels else None)
        return caught.exception, {"run": run_dir, "stream": stream_path, "labels": labels_path}

    def codes(self, error):
        return {p["code"] for p in error.problems if p["severity"] == "blocking"}

    def test_missing_evidence_file_is_not_a_zero_output_run(self):
        def mutate(fixture, run_dir, stream_path, labels_path):
            (run_dir / "records.jsonl").unlink()

        error, _ = self.blocked(mutate)
        self.assertIn("evidence_file_missing", self.codes(error))
        self.assertIn("not an empty result", str(error))

    def test_present_but_empty_evidence_file_is_a_real_zero_output_run(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation" / self.FIXTURE)
        fixture["run"]["records"] = []
        for job in fixture["run"]["jobs"]:
            job["n_records_posted"] = 0
        report, _ = self.score(fixture)
        self.assertEqual(report["records"]["records_total"], 0)
        self.assertEqual(report["recall"]["novelty_target_recall"]["value"], 0.0)
        self.assertTrue(report["inputs"]["run"]["records_file_present"])
        self.assertEqual(report["inputs"]["run"]["records_lines"], 0)
        self.assertIn("a real zero-output result", " ".join(report["inputs"]["notes"]))

    def test_non_object_jsonl_line_is_rejected(self):
        def mutate(fixture, run_dir, stream_path, labels_path):
            (run_dir / "records.jsonl").write_text('["not", "an", "object"]\n')

        error, _ = self.blocked(mutate)
        self.assertIn("json_not_object", self.codes(error))

    def test_broken_jsonl_line_is_rejected(self):
        def mutate(fixture, run_dir, stream_path, labels_path):
            (run_dir / "jobs.jsonl").write_text('{"job_id": "j00000"\n')

        error, _ = self.blocked(mutate)
        self.assertIn("json_decode_error", self.codes(error))

    def test_bool_nan_inf_and_negative_timestamps_are_rejected(self):
        for value, code in ((True, "field_bool"), (float("nan"), "field_not_finite_number"),
                            (float("inf"), "field_not_finite_number"), (-1.0, "field_out_of_range")):
            with self.subTest(value=value):
                def mutate(fixture, run_dir, stream_path, labels_path, value=value):
                    jobs = fixture["run"]["jobs"]
                    jobs[0]["source_ts"] = value
                    (run_dir / "jobs.jsonl").write_text(
                        "".join(json.dumps(j) + "\n" for j in jobs).replace("NaN", "NaN"))

                error, _ = self.blocked(mutate)
                self.assertIn(code, self.codes(error))

    def test_out_of_order_job_timestamps_are_rejected(self):
        def mutate(fixture, run_dir, stream_path, labels_path):
            jobs = fixture["run"]["jobs"]
            jobs[0]["post_mono"] = jobs[0]["capture_mono"] - 5.0   # posted before it was captured
            (run_dir / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs))

        error, _ = self.blocked(mutate)
        self.assertIn("timestamps_inconsistent", self.codes(error))

    def test_duplicate_job_record_and_event_ids_are_rejected(self):
        def duplicate_job(fixture, run_dir, stream_path, labels_path):
            jobs = fixture["run"]["jobs"]
            (run_dir / "jobs.jsonl").write_text("".join(json.dumps(j) + "\n" for j in jobs + [jobs[0]]))

        def duplicate_record(fixture, run_dir, stream_path, labels_path):
            records = fixture["run"]["records"]
            (run_dir / "records.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records + [records[0]]))

        def duplicate_event(fixture, run_dir, stream_path, labels_path):
            fixture["stream"]["events"][1]["event_id"] = fixture["stream"]["events"][0]["event_id"]
            stream_path.write_text(json.dumps(fixture["stream"]))

        for mutate in (duplicate_job, duplicate_record, duplicate_event):
            with self.subTest(case=mutate.__name__):
                error, _ = self.blocked(mutate)
                self.assertIn("duplicate_id", self.codes(error))

    def test_invalid_fps_and_duration_are_rejected(self):
        for field, value, code in (("fps", 0, "field_out_of_range"), ("fps", None, "field_missing"),
                                   ("fps", "30", "field_not_finite_number"),
                                   ("duration_s", -5, "field_out_of_range")):
            with self.subTest(field=field, value=value):
                def mutate(fixture, run_dir, stream_path, labels_path, field=field, value=value):
                    fixture["stream"][field] = value
                    stream_path.write_text(json.dumps(fixture["stream"]))

                error, _ = self.blocked(mutate)
                self.assertIn(code, self.codes(error))

    def test_reversed_and_out_of_duration_event_windows_are_rejected(self):
        def reversed_window(fixture, run_dir, stream_path, labels_path):
            fixture["stream"]["events"][0].update(entry_t=40.0, exit_t=30.0)
            stream_path.write_text(json.dumps(fixture["stream"]))

        def past_the_end(fixture, run_dir, stream_path, labels_path):
            fixture["stream"]["events"][0]["exit_t"] = fixture["stream"]["duration_s"] + 10
            stream_path.write_text(json.dumps(fixture["stream"]))

        def interval_outside_event(fixture, run_dir, stream_path, labels_path):
            fixture["stream"]["events"][0]["visible_intervals"] = [[10.0, 35.0]]
            stream_path.write_text(json.dumps(fixture["stream"]))

        for mutate, code in ((reversed_window, "interval_reversed"),
                             (past_the_end, "interval_outside_bounds"),
                             (interval_outside_event, "interval_outside_bounds")):
            with self.subTest(case=mutate.__name__):
                error, _ = self.blocked(mutate)
                self.assertIn(code, self.codes(error))
        # an invalid event is never silently skipped, which used to leave a smaller denominator
        error, _ = self.blocked(reversed_window)
        self.assertTrue(all("not scored" not in p["message"] for p in error.problems))

    def test_missing_subject_or_event_id_is_rejected(self):
        for field in ("subject_id", "event_id"):
            with self.subTest(field=field):
                def mutate(fixture, run_dir, stream_path, labels_path, field=field):
                    del fixture["stream"]["events"][0][field]
                    stream_path.write_text(json.dumps(fixture["stream"]))

                error, _ = self.blocked(mutate)
                self.assertIn("field_not_string", self.codes(error))

    def test_invalid_replay_speed_and_person_index_are_rejected(self):
        def speed(fixture, run_dir, stream_path, labels_path):
            fixture["run"]["manifest"]["replay_speed"] = 0
            (run_dir / "run_manifest.json").write_text(json.dumps(fixture["run"]["manifest"]))

        def person_index(fixture, run_dir, stream_path, labels_path):
            records = fixture["run"]["records"]
            records[0]["person_index"] = -1
            (run_dir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

        error, _ = self.blocked(speed)
        self.assertIn("field_out_of_range", self.codes(error))
        error, _ = self.blocked(person_index)
        self.assertIn("person_index_invalid", self.codes(error))

    def test_blocked_evidence_produces_a_blocked_report_without_metrics(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation" / self.FIXTURE)
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        (run_dir / "jobs.jsonl").unlink()
        out = tmp / "report.json"
        code = cli_main(["score", "--run", str(run_dir), "--stream", str(stream_path),
                         "--labels", str(labels_path), "--out", str(out), "--quiet"])
        self.assertEqual(code, 2)
        report = json.loads(out.read_text())
        self.assertEqual(report["report_status"], "blocked")
        self.assertIn("evidence_file_missing", report["blocked"]["blocking_codes"])
        self.assertTrue(all(v is None for v in report["quality_summary_fields"].values()))
        self.assertTrue(report["official_use"]["blocked"])
        self.assertNotIn("recall", report)

    def test_metrics_collector_never_merges_a_blocked_report(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation" / self.FIXTURE)
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        report = evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path)
        blocked = {"report_status": "blocked", "report_type": report["report_type"],
                   "blocked": {"blocking_codes": ["evidence_file_missing"], "message": "x", "problems": []},
                   "quality_summary_fields": {k: None for k in metrics_collector.QUALITY_COLUMNS}}
        (run_dir / "quality_report.json").write_text(json.dumps(blocked))
        row, detail = metrics_collector.summarize(run_dir)
        self.assertEqual(row["entry_recall"], "")
        self.assertIn("blocked", detail["quality"]["ignored"])


class TestAttributeLabelKeys(FixtureCase):
    """Review finding 2: the composite label key is exact, and a bad release blocks instead of guessing."""

    def labels_of(self, fixture):
        return fixture["labels"]

    def test_wrong_view_or_day_is_a_coverage_gap_not_a_nearby_key(self):
        for field, value in (("view", "P2L_C1"), ("recording_day", "2026-11-13")):
            with self.subTest(field=field):
                fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
                fixture["labels"]["keys"][0][field] = value   # label exists, but for another view/day
                report, _ = self.score(fixture)
                self.assertEqual(report["attributes"]["excluded_records"]["label_key_missing"], 1)
                self.assertIsNone(report["attributes"]["aggregate"]["accuracy_strict"]["value"])
                self.assertEqual(report["attributes"]["coverage"]["label_key_resolution"], {"missing": 1})
                self.assertEqual(report["records"]["hits"], 1)   # recall is unaffected

    def test_another_subject_key_is_never_inherited(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["labels"]["keys"][0]["subject_id"] = "9999"
        report, _ = self.score(fixture)
        self.assertEqual(report["attributes"]["excluded_records"]["label_key_missing"], 1)
        self.assertIsNone(report["attributes"]["aggregate"]["accuracy_strict"]["value"])

    def test_event_without_the_declared_key_fields_is_reported_not_guessed(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        for event in fixture["stream"]["events"]:
            del event["recording_day"]
        report, _ = self.score(fixture)
        self.assertEqual(report["attributes"]["coverage"]["label_key_resolution"],
                         {"key_fields_missing_on_event": 1})
        self.assertIsNone(report["attributes"]["aggregate"]["accuracy_strict"]["value"])

    def test_a_declared_shorter_key_is_honoured(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["labels"]["key_fields"] = ["subject_id"]
        fixture["labels"]["keys"] = [{"subject_id": "0015",
                                      "attributes": fixture["labels"]["keys"][0]["attributes"]}]
        report, _ = self.score(fixture)
        self.assertEqual(report["attributes"]["coverage"]["label_key_resolution"], {"exact": 1})
        self.assertEqual(report["attributes"]["aggregate"]["accuracy_strict"]["value"], 1.0)
        self.assertIn("shorter label key", " ".join(report["inputs"]["notes"]))

    def test_a_broken_label_release_blocks_scoring(self):
        cases = {
            "duplicate_key": lambda labels: labels["keys"].append(dict(labels["keys"][0])),
            "contradictory_key": lambda labels: labels["keys"].append(
                {**labels["keys"][0], "attributes": {**labels["keys"][0]["attributes"],
                                                     "upper_colour": "red"}}),
            "value_outside_schema": lambda labels: labels["keys"][0]["attributes"].update(
                upper_colour="gray"),
            "unknown_attribute": lambda labels: labels["keys"][0]["attributes"].update(hat="present"),
            "missing_version": lambda labels: labels.pop("labels_version"),
            "unsupported_key_field": lambda labels: labels.update(key_fields=["subject_id", "camera_angle"]),
            "key_fields_without_subject": lambda labels: labels.update(key_fields=["recording_day"]),
            "key_field_missing_in_row": lambda labels: labels["keys"][0].pop("view"),
        }
        expected = {"duplicate_key": "label_key_duplicate", "contradictory_key": "label_key_duplicate",
                    "value_outside_schema": "label_value_not_in_schema",
                    "unknown_attribute": "label_attribute_unknown", "missing_version": "field_not_string",
                    "unsupported_key_field": "label_key_fields_invalid",
                    "key_fields_without_subject": "label_key_fields_invalid",
                    "key_field_missing_in_row": "field_not_string"}
        for name, mutate in cases.items():
            with self.subTest(case=name):
                fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
                mutate(fixture["labels"])
                tmp = Path(tempfile.mkdtemp())
                run_dir, stream_path, labels_path = materialise(fixture, tmp)
                with self.assertRaises(InputError) as caught:
                    evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path)
                codes = {p["code"] for p in caught.exception.problems if p["severity"] == "blocking"}
                self.assertIn(expected[name], codes)

    def test_label_vocabulary_matches_the_parser_schema(self):
        import record_parser

        self.assertEqual(policy.label_vocabulary(), record_parser.ALLOWED)

    def test_undeclared_release_status_is_reported_not_assumed(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        del fixture["labels"]["status"]
        report, _ = self.score(fixture)
        self.assertIsNone(report["inputs"]["attribute_labels"]["status"])
        self.assertFalse(report["inputs"]["attribute_labels"]["status_declared"])
        self.assertIn("attribute_labels_status_undeclared",
                      [b["code"] for b in report["official_use"]["blockers"]])

    def test_label_key_comes_from_the_passage_in_the_captured_frame(self):
        """An A-A target can span two recording days, so the hit uses that day's clothing label."""
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["stream"]["events"][1]["recording_day"] = "2026-11-13"   # second passage, other day
        fixture["labels"]["keys"].append(
            {"subject_id": "0015", "view": "P1E_C1", "recording_day": "2026-11-13",
             "attributes": {"upper_colour": "red", "lower_colour": "grey", "outerwear": "jacket",
                            "bag": "present", "glasses": "absent"}})
        # only the second passage is sampled, so the hit is the 105 s record wearing the day-2 clothes
        fixture["run"]["jobs"] = [j for j in fixture["run"]["jobs"] if j["job_id"] != "j00000"]
        fixture["run"]["records"] = [r for r in fixture["run"]["records"] if r["job_id"] == "j00001"]
        fixture["run"]["records"][0]["attributes"] = {"upper_colour": "red", "lower_colour": "grey",
                                                      "outerwear": "jacket", "bag": "present",
                                                      "glasses": "absent"}
        report, _ = self.score(fixture)
        self.assertEqual(report["records"]["hits"], 1)
        self.assertEqual(report["attributes"]["coverage"]["label_key_resolution"], {"exact": 1})
        self.assertEqual(report["attributes"]["aggregate"]["accuracy_strict"]["value"], 1.0)
        self.assertEqual(report["attributes"]["aggregate"]["accuracy_strict"]["denominator"], 5)


class TestOutputValidityAndCompleteness(FixtureCase):
    def test_malformed_output_is_visible_and_never_repaired(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/07_malformed_and_incomplete_jobs.json"))
        self.assertEqual(report["outputs"]["parse_status_counts"],
                         {"truncated": 1, "no_json": 1, "request_error": 1, "stopped_in_flight": 1})
        self.assertEqual(report["recall"]["miss_reasons"],
                         {"malformed_output": 2, "request_failure": 1, "job_pending_or_unposted": 1})
        self.assertEqual(report["records"]["records_total"], 0)
        self.assertEqual(len(report["delay"]["censored"]), 4)
        self.assertIn("none", report["outputs"]["repair_policy"])

    def test_schema_violating_values_are_compared_as_written(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/08_schema_violation_record.json"))
        upper = report["attributes"]["per_attribute"]["upper_colour"]
        self.assertEqual(upper["counts"]["scorable"], 1)
        self.assertEqual(upper["counts"]["correct"], 0)       # "gray" is not repaired into "grey"
        self.assertEqual(report["records"]["hits"], 1)
        self.assertEqual(report["outputs"]["records_with_schema_violations"], 1)

    def test_incomplete_run_and_unfinished_drain_are_reported(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/07_malformed_and_incomplete_jobs.json"))
        completeness = report["run_completeness"]
        self.assertEqual(completeness["report_completeness"], "partial")
        self.assertFalse(completeness["drain_complete"])
        self.assertEqual(completeness["drain_end_reason"], "wall_limit")
        self.assertEqual(completeness["jobs_without_post_time"], ["j00003"])
        self.assertTrue(any("pending" in r for r in completeness["incompleteness_reasons"]))
        self.assertTrue(any("incomplete" in line for line in report["limitations"]))

    def test_orphan_record_keeps_its_evidence_without_guessing_a_post_time(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/05_false_records_and_empty_output.json"))
        self.assertEqual(report["records"]["orphan"], 1)
        orphan = report["records"]["orphan_detail"][0]
        self.assertEqual(orphan["job_id"], "j09999")
        self.assertIn("post time unknown", orphan["reason"])

    def test_stream_manifest_mismatch_is_reported(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["run"]["manifest"]["stream_id"] = "some_other_stream"
        fixture["run"]["manifest"]["stream_manifest_sha256"] = "0" * 64
        report, _ = self.score(fixture)
        problems = report["inputs"]["stream_manifest_matches_run"]["problems"]
        self.assertEqual(len(problems), 2)
        self.assertTrue(any("different stream manifest revision" in p for p in problems))


class TestAmbiguousMultiPersonFrames(FixtureCase):
    """Review finding 4: records carry no identity, so a shared frame proves nothing per subject."""

    def test_multi_person_records_are_unscored_not_hits(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/10_crowded_stress.json"))
        classes = {e["record_id"]: e["class"] for e in report["records"]["detail"]}
        self.assertEqual(set(classes.values()), {"unscored_ambiguous_multi_person"})
        self.assertEqual(report["records"]["hits"], 0)
        self.assertEqual(report["records"]["duplicates"], 0)
        self.assertIsNone(report["recall"]["novelty_target_recall"]["value"])
        self.assertEqual(report["recall"]["ambiguity"]["targets_excluded"], 2)
        self.assertEqual(report["targets"]["targets_definitely_scorable"], 0)
        self.assertIn("no identity in the record schema",
                      report["records"]["detail"][0]["reason"])

    def test_crowded_result_is_a_frame_count_diagnostic(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/10_crowded_stress.json"))
        crowded = report["crowded_diagnostic"]
        self.assertEqual(crowded["multi_person_frames"], 1)
        self.assertEqual(crowded["frames_with_matching_count"], 1)
        self.assertEqual(crowded["detail"][0]["people_present"], 2)
        self.assertEqual(crowded["detail"][0]["records_posted"], 2)
        self.assertIn("never claims which record belongs to which person", crowded["semantics"])

    def test_multi_person_frame_with_no_record_is_still_a_definite_miss(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/10_crowded_stress.json")
        fixture["run"]["jobs"][0].update(n_people=0, n_records_posted=0)
        fixture["run"]["records"] = []
        report, _ = self.score(fixture)
        self.assertEqual(report["recall"]["ambiguity"]["targets_excluded"], 0)
        self.assertEqual(report["recall"]["novelty_target_recall"]["value"], 0.0)
        self.assertEqual(report["recall"]["miss_reasons"], {"empty_output_on_person_frame": 2})

    def test_over_reporting_in_a_crowded_frame_is_still_a_false_record(self):
        report, _ = self.score(load_fixture(
            REPO / "tests/fixtures/evaluation/06_second_person_and_ineligible.json"))
        extras = [e for e in report["records"]["detail"] if e["class"] == "false"]
        self.assertEqual(len(extras), 1)
        self.assertEqual(extras[0]["reason"], "extra_record_beyond_people_present_in_captured_frame")
        self.assertEqual(report["crowded_diagnostic"]["frames_with_more_records_than_people"], 1)

    def test_ambiguity_is_reported_as_a_limitation_and_blocks_certification(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/10_crowded_stress.json"))
        self.assertTrue(any("lower bound" in line for line in report["limitations"]))
        self.assertFalse(report["thresholds"]["acceptance"]["certified"])
        self.assertTrue(any("unscored" in r for r in report["thresholds"]["acceptance"]["reasons"]))


class TestPassageVersusNoveltyRecall(FixtureCase):
    """Review finding 3: the physical passage metric and the novelty metric are different numbers."""

    def test_aa_gives_full_passage_recall_and_one_novelty_target(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json"))
        passage = report["recall"]["passage_entry_recall"]
        novelty = report["recall"]["novelty_target_recall"]
        self.assertEqual((passage["numerator"], passage["denominator"]), (2, 2))
        self.assertEqual((novelty["numerator"], novelty["denominator"]), (1, 1))
        self.assertEqual(report["records"]["duplicates"], 1)
        self.assertEqual(report["targets"]["eligible_passages"], 2)
        self.assertIn("two passages", report["targets"]["passage_definition"])

    def test_missed_b_separates_the_two_denominators(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/03_aba_missed_b.json"))
        self.assertEqual(report["recall"]["passage_entry_recall"]["value"], 0.666667)
        self.assertEqual(report["recall"]["novelty_target_recall"]["value"], 0.333333)
        undetected = report["recall"]["undetected_passages"]
        self.assertEqual([p["subject_id"] for p in undetected], ["0021"])
        self.assertFalse(undetected[0]["sampled"])

    def test_summary_column_uses_the_novelty_definition_and_detail_keeps_both(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        report = evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path)
        (run_dir / "quality_report.json").write_text(json.dumps(report, indent=2))
        row, detail = metrics_collector.summarize(run_dir)
        self.assertEqual(row["entry_recall"], report["recall"]["novelty_target_recall"]["value"])
        self.assertEqual(detail["quality"]["passage_entry_recall"]["value"], 1.0)
        self.assertEqual(detail["quality"]["novelty_target_recall"]["value"], 1.0)


class TestExposureAndThresholds(FixtureCase):
    """Review finding 6: short, partial or censored exposure cannot certify the hourly limits."""

    def test_zero_errors_in_short_footage_do_not_certify_the_limit(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/02_aba_three_targets.json"))
        block = report["thresholds"]["false_records"]
        hours = report["exposure"]["source_coverage_seconds"] / 3600.0
        self.assertEqual(block["observed_count"], 0)
        self.assertEqual(block["observed_rate_per_hour"], 0.0)
        # exact one-sided 95 % upper limit for zero events is -ln(0.05)/hours
        self.assertAlmostEqual(block["poisson95_upper_per_hour"], -math.log(0.05) / hours, places=4)
        self.assertFalse(block["upper_bound_below_threshold"])
        self.assertFalse(report["thresholds"]["acceptance"]["certified"])
        self.assertIn("policy", report["thresholds"]["acceptance"]["reasons"][0])

    def test_poisson_bound_matches_the_chi_square_relation(self):
        # 0.5 * chi2_{0.95}(2k+2) / hours, with tabulated chi2 quantiles
        chi2_95 = {0: 5.991464547107979, 1: 9.487729036781154, 3: 15.50731305586545}
        for count, chi2 in chi2_95.items():
            with self.subTest(count=count):
                self.assertAlmostEqual(evaluation_module.poisson_upper_rate(count, 2.0),
                                       0.5 * chi2 / 2.0, places=4)
        self.assertIsNone(evaluation_module.poisson_upper_rate(0, 0))
        self.assertIsNone(evaluation_module.poisson_upper_rate(0, None))

    def test_exposure_is_source_coverage_not_wall_or_drain_time(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/04_delayed_posting.json")
        # the drain keeps running long after the stream ends; exposure must not grow with it
        fixture["run"]["manifest"]["windows_mono"]["t_end_mono"] = 9999.0
        report, _ = self.score(fixture)
        exposure = report["exposure"]
        self.assertEqual(exposure["source_coverage_seconds"], 300.0)
        self.assertEqual(exposure["bounds"]["stream_duration_s"], 300.0)
        self.assertEqual(exposure["bounds"]["last_captured_source_ts"], 155.0)
        self.assertIn("not wall-clock or drain time", exposure["note"])

    def test_partial_run_reports_its_coverage_bound_and_refuses_certification(self):
        report, _ = self.score(load_fixture(
            REPO / "tests/fixtures/evaluation/07_malformed_and_incomplete_jobs.json"))
        exposure = report["exposure"]
        self.assertTrue(exposure["partial"])
        self.assertEqual(exposure["source_coverage_seconds"], 245.0)
        self.assertIn("never observed", exposure["reason"])
        reasons = " ".join(report["thresholds"]["acceptance"]["reasons"])
        self.assertIn("exposure is partial", reasons)
        self.assertIn("incomplete", reasons)
        self.assertFalse(report["thresholds"]["acceptance"]["certified"])

    def test_unannotated_stream_has_no_rate_and_no_bound(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/12_unannotated_stream.json"))
        for name in ("duplicate_records", "false_records"):
            block = report["thresholds"][name]
            self.assertIsNone(block["observed_count"])
            self.assertIsNone(block["poisson95_upper_per_hour"])
            self.assertIn("not estimated", block["uncertainty"])


class TestDeliveredRunShape(FixtureCase):
    """Review finding 5 and 7: the real run shape, commit field names and new reliability statuses."""

    RUN = REPO / "results" / "b0_campus_dryrun_20261016_20261019_192434"
    STREAM = REPO / "data" / "manifests" / "streams" / "campus_dryrun_20261016.json"

    def real_run(self):
        if not self.RUN.is_dir() or not self.STREAM.is_file():
            self.skipTest("supplied diagnostic run/stream not present in this checkout")
        return evaluate(run_dir=self.RUN, stream=self.STREAM)

    def test_supplied_run_passes_strict_validation_and_keeps_its_provenance(self):
        report = self.real_run()
        provenance = report["inputs"]["run"]
        self.assertEqual(provenance["code_commit_field"], "code_commit")
        self.assertEqual(provenance["code_commit"],
                         json.loads((self.RUN / "run_manifest.json").read_text())["code_commit"])
        self.assertEqual(provenance["replay_speed"], 1.0)
        self.assertTrue(provenance["jobs_file_present"] and provenance["records_file_present"])
        self.assertEqual(provenance["jobs_lines"], 4)
        self.assertEqual(provenance["raw_exchange_dirs"], {"requests": True, "responses": True})
        self.assertTrue(report["raw_evidence"]["present"])

    def test_git_commit_field_is_accepted_from_another_producer(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["run"]["manifest"]["git_commit"] = "a" * 40
        report, _ = self.score(fixture)
        self.assertEqual(report["inputs"]["run"]["code_commit_field"], "git_commit")
        self.assertEqual(report["inputs"]["run"]["code_commit"], "a" * 40)

    def test_delay_decomposition_agrees_with_the_recorded_queue_wait(self):
        """The real jobs.jsonl records queue_wait_s; the evaluator's own arithmetic must match it."""
        if not self.RUN.is_dir():
            self.skipTest("supplied diagnostic run not present in this checkout")
        jobs = [json.loads(line) for line in (self.RUN / "jobs.jsonl").read_text().splitlines()
                if line.strip()]
        self.assertTrue(jobs)
        for job in jobs:
            with self.subTest(job=job["job_id"]):
                self.assertAlmostEqual(job["start_mono"] - job["enqueue_mono"], job["queue_wait_s"],
                                       places=6)
                self.assertGreaterEqual(job["post_mono"], job["end_mono"])
                self.assertGreaterEqual(job["capture_mono"], 0.0)

    def test_stream_hash_mismatch_against_the_real_declared_hash_is_reported(self):
        if not self.RUN.is_dir():
            self.skipTest("supplied diagnostic run not present in this checkout")
        manifest = json.loads((self.RUN / "run_manifest.json").read_text())
        self.assertTrue(manifest.get("stream_manifest_sha256"))
        tmp = Path(tempfile.mkdtemp())
        stream = json.loads(self.STREAM.read_text())
        stream["events_note"] = "modified copy: the hash no longer matches the run"
        stream_path = tmp / "stream.json"
        stream_path.write_text(json.dumps(stream))
        report = evaluate(run_dir=self.RUN, stream=stream_path)
        checks = report["inputs"]["stream_manifest_matches_run"]
        self.assertFalse(checks["stream_sha256_matches"])
        self.assertTrue(any("different stream manifest revision" in p for p in checks["problems"]))

    def test_evidence_write_error_is_a_censored_miss_and_blocks_official_use(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["run"]["jobs"][0].update(parse_status="evidence_write_error", n_records_posted=0,
                                         n_people=None)
        fixture["run"]["records"] = [r for r in fixture["run"]["records"] if r["job_id"] != "j00000"]
        report, _ = self.score(fixture)
        self.assertEqual(report["outputs"]["jobs_with_evidence_write_error"], 1)
        self.assertEqual(report["recall"]["novelty_target_recall"]["value"], 1.0)   # the A-A target is still logged
        self.assertIn("evidence_write_error_jobs",
                      [b["code"] for b in report["official_use"]["blockers"]])

    def test_unknown_job_status_is_counted_reported_and_blocks_official_use(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/11_no_records_at_all.json")
        fixture["run"]["jobs"][0]["parse_status"] = "source_stopped_unexpectedly"
        report, _ = self.score(fixture)
        self.assertEqual(report["outputs"]["unrecognised_parse_statuses"],
                         {"source_stopped_unexpectedly": 1})
        self.assertEqual(report["recall"]["miss_reasons"],
                         {"unrecognised_job_status": 1, "empty_output_on_person_frame": 1})
        self.assertIn("unrecognised_job_status",
                      [b["code"] for b in report["official_use"]["blockers"]])
        self.assertTrue(any(p["code"] == "unrecognised_parse_status" for p in report["inputs"]["problems"]))

    def test_missing_raw_exchange_evidence_blocks_official_use(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        for name in ("requests", "responses"):
            (run_dir / name).mkdir()
        (run_dir / "requests" / "j00000.json").write_text("{}")
        (run_dir / "responses" / "j00000.json").write_text("{}")
        report = evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path)
        self.assertFalse(report["raw_evidence"]["present"])
        self.assertEqual(report["raw_evidence"]["missing"], ["j00001", "j00002"])
        self.assertIn("raw_exchange_evidence_missing",
                      [b["code"] for b in report["official_use"]["blockers"]])

    def test_official_use_is_blocked_while_the_policy_is_candidate(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json"))
        codes = [b["code"] for b in report["official_use"]["blockers"]]
        self.assertIn("candidate_scoring_policy", codes)
        self.assertTrue(report["official_use"]["blocked"])
        self.assertIn("unofficial", report["official_status"])


class TestOrdinaryAndCrowdedStaySeparate(FixtureCase):
    def test_crowded_stream_keeps_its_class_and_is_not_pooled(self):
        ordinary, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json"))
        crowded, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/10_crowded_stress.json"))
        bundle = aggregate_reports([ordinary, crowded])
        self.assertEqual(sorted(bundle["by_stream_class"]), ["crowded_stress", "ordinary"])
        self.assertIsNone(bundle["pooled"])
        self.assertEqual(bundle["by_stream_class"]["ordinary"]["duplicate_records"], 1)
        self.assertEqual(bundle["by_stream_class"]["ordinary"]["novelty_target_recall"]["denominator"], 1)
        crowded_class = bundle["by_stream_class"]["crowded_stress"]
        self.assertEqual(crowded_class["duplicate_records"], 0)
        # the crowded class has no definitely scorable target, so its novelty recall stays undefined
        self.assertIsNone(crowded_class["novelty_target_recall"]["value"])
        self.assertEqual(crowded_class["targets_ambiguous_excluded"], 2)
        self.assertEqual(crowded_class["ambiguous_records"], 2)
        self.assertEqual(crowded_class["passage_entry_recall"]["denominator"], 2)
        self.assertEqual(crowded_class["official_use_blocked_runs"], ["fx_crowded_run"])

    def test_undeclared_stream_class_is_not_assumed_to_be_ordinary(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        del fixture["stream"]["stream_class"]
        report, _ = self.score(fixture)
        self.assertEqual(report["stream_class"]["value"], "unclassified")
        self.assertTrue(any("unclassified" in line for line in report["limitations"]))


class TestCliAndAdapters(FixtureCase):
    def test_cli_scores_a_run_directory_and_writes_the_report(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        code = cli_main(["score", "--run", str(run_dir), "--stream", str(stream_path),
                         "--labels", str(labels_path), "--quiet"])
        self.assertEqual(code, 0)
        report = json.loads((run_dir / "quality_report.json").read_text())
        self.assertEqual(report["quality_summary_fields"]["entry_recall"], 1.0)
        self.assertEqual(report["policy"]["policy_version"], POLICY_VERSION)

    def test_cli_accepts_explicit_file_paths_and_a_declared_stream_class(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        del fixture["stream"]["stream_class"]
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        out = tmp / "report.json"
        code = cli_main(["score", "--run-manifest", str(run_dir / "run_manifest.json"),
                         "--jobs", str(run_dir / "jobs.jsonl"), "--records", str(run_dir / "records.jsonl"),
                         "--stream", str(stream_path), "--stream-class", "crowded_stress",
                         "--out", str(out), "--quiet"])
        self.assertEqual(code, 0)
        report = json.loads(out.read_text())
        self.assertEqual(report["stream_class"], {"value": "crowded_stress", "source": "cli_override",
                                                  "pooling": report["stream_class"]["pooling"]})
        self.assertIsNone(report["inputs"]["attribute_labels"]["labels_path"])

    def test_cli_merges_reports_per_class(self):
        tmp = Path(tempfile.mkdtemp())
        paths = []
        for name in ("01_aa_consecutive_duplicate.json", "10_crowded_stress.json"):
            fixture = load_fixture(REPO / "tests/fixtures/evaluation" / name)
            run_dir, stream_path, labels_path = materialise(fixture, tmp / name)
            out = tmp / f"{name}.report.json"
            cli_main(["score", "--run", str(run_dir), "--stream", str(stream_path),
                      "--labels", str(labels_path), "--out", str(out), "--quiet"])
            paths += ["--report", str(out)]
        bundle_path = tmp / "bundle.json"
        self.assertEqual(cli_main(["merge", *paths, "--out", str(bundle_path)]), 0)
        bundle = json.loads(bundle_path.read_text())
        self.assertEqual(sorted(bundle["by_stream_class"]), ["crowded_stress", "ordinary"])

    def test_cli_reports_a_missing_input_instead_of_scoring_nothing(self):
        tmp = Path(tempfile.mkdtemp())
        code = cli_main(["score", "--run", str(tmp / "absent_run"), "--stream", str(tmp / "absent.json"),
                         "--quiet"])
        self.assertEqual(code, 2)
        with self.assertRaises(InputError):
            evaluate(run_dir=tmp / "absent_run", stream=tmp / "absent.json")

    def test_broken_input_file_is_an_error_not_a_silent_skip(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, _ = materialise(fixture, tmp)
        (run_dir / "records.jsonl").write_text('{"record_id": "broken"\n')
        with self.assertRaises(InputError):
            evaluate(run_dir=run_dir, stream=stream_path)

    def test_documented_evaluator_module_is_the_same_entry_point(self):
        self.assertIs(evaluator.evaluate, evaluate)
        self.assertEqual(evaluator.POLICY_VERSION, POLICY_VERSION)


class TestMetricsCollectorIntegration(FixtureCase):
    def summarize_fixture(self, name, write_report=True, run_id_override=None):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation" / name)
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        report = evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path)
        if run_id_override:
            report["inputs"]["run"]["run_id"] = run_id_override
        if write_report:
            (run_dir / "quality_report.json").write_text(json.dumps(report, indent=2))
        row, detail = metrics_collector.summarize(run_dir)
        return report, row, detail

    def test_quality_columns_are_filled_from_the_report_for_this_run(self):
        report, row, detail = self.summarize_fixture("01_aa_consecutive_duplicate.json")
        with open(Path(detail["quality"]["report_path"]).parent / "metrics_summary.csv", newline="") as f:
            header = next(csv.reader(f))
        self.assertEqual(header, metrics_collector.HEADER)       # the summary interface is unchanged
        self.assertEqual(row["entry_recall"], 1.0)
        self.assertEqual(row["entry_hits"], 1)
        self.assertEqual(row["entry_targets"], 1)
        self.assertEqual(row["duplicate_records"], 1)
        self.assertEqual(row["duplicate_records_per_hour"], 15.0)
        self.assertEqual(row["false_records"], 0)
        self.assertEqual(row["attribute_accuracy"], 1.0)
        self.assertEqual(row["hallucination_rate"], 0.0)
        self.assertNotIn("entry_recall", detail["empty_columns"])
        self.assertEqual(detail["quality"]["stream_class"], "ordinary")
        self.assertEqual(detail["quality"]["policy"], POLICY_VERSION)

    def test_null_quality_metrics_stay_empty_cells_with_the_evaluator_reason(self):
        report, row, detail = self.summarize_fixture("05_false_records_and_empty_output.json")
        self.assertEqual(row["entry_recall"], 0.0)               # a measured zero stays zero
        self.assertEqual(row["false_records_per_hour"], 30.0)
        self.assertEqual(row["attribute_accuracy"], "")
        self.assertIn("attribute_accuracy", detail["empty_columns"])
        self.assertIn("scorable", detail["empty_columns"]["attribute_accuracy"])

    def test_without_a_report_the_existing_behaviour_is_unchanged(self):
        report, row, detail = self.summarize_fixture("01_aa_consecutive_duplicate.json", write_report=False)
        self.assertEqual(row["entry_recall"], "")
        self.assertIn("needs ground-truth annotation", detail["empty_columns"]["entry_recall"])
        self.assertIsNone(detail["quality"])

    def test_a_report_for_another_run_is_never_merged(self):
        report, row, detail = self.summarize_fixture("01_aa_consecutive_duplicate.json",
                                                     run_id_override="some_other_run")
        self.assertEqual(row["entry_recall"], "")
        self.assertIn("ignored", detail["quality"])
        self.assertIn("needs ground-truth annotation", detail["empty_columns"]["entry_recall"])


class TestPolicyDocumentation(unittest.TestCase):
    def test_policy_is_declared_candidate_until_the_team_agrees(self):
        self.assertIn("candidate", policy.POLICY_STATUS)
        doc = (REPO / "docs" / "SCORING_POLICY.md").read_text()
        for item in policy.OPEN_QUESTIONS:
            self.assertIn(item["id"], doc)
        for decision in policy.DECISIONS:
            self.assertIn(decision["id"], doc)

    def test_report_carries_the_policy_and_its_open_questions(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        report = evaluate(run_dir=run_dir, stream=stream_path, labels=labels_path)
        self.assertEqual(len(report["policy"]["open_questions"]), len(policy.OPEN_QUESTIONS))
        self.assertIn("unofficial", report["official_status"])
        self.assertIn("synthetic_fixture_not_official",
                      report["inputs"]["attribute_labels"]["status"])


class TestAdversarialReviewFindings(FixtureCase):
    """Policy 0.3.0: the metric bugs an independent adversarial review reproduced through this API.

    Each test states the ground truth of its fixture and the number that must come out of it. The
    fixtures are the committed worked examples, mutated exactly as the review's probes did, so a
    regression here means the finding came back - not that a style changed.
    """

    def mutate(self, name, **manifest):
        fixture = load_fixture(REPO / f"tests/fixtures/evaluation/{name}")
        fixture["run"]["manifest"].update(manifest)
        return fixture

    def assert_blocked(self, fixture, code):
        with self.assertRaises(InputError) as caught:
            self.score(fixture)
        codes = [p["code"] for p in caught.exception.problems if p["severity"] == "blocking"]
        self.assertIn(code, codes)
        return caught.exception

    # ---- P1-1: an ambiguous record must not hide a clean missed opportunity ----------------------
    def test_a_clean_single_person_opportunity_keeps_the_target_in_the_denominator(self):
        """0015 is captured twice: once beside a second person, once alone with no record posted.

        The crowded frame cannot be attributed to anybody, but the single-person frame proves nothing
        was logged for them, so the target stays scorable and the miss stays visible.
        """
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/06_second_person_and_ineligible.json")
        stream, run = fixture["stream"], fixture["run"]
        stream["events"][0]["exit_t"] = 60.0                  # the passage lasts until 60 s
        stream["segments"][1]["t_end"] = 60.0
        stream["segments"][2]["t_start"] = 60.0
        run["jobs"] = [run["jobs"][0], dict(run["jobs"][0], job_id="j00009", source_ts=50.0,
                                            capture_mono=1050.0, enqueue_mono=1050.01,
                                            start_mono=1050.02, end_mono=1055.0, post_mono=1055.01,
                                            n_people=0, n_records_posted=0)]
        run["records"] = [r for r in run["records"] if r["job_id"] == "j00000"]
        run["jobs"][0]["n_records_posted"] = len(run["records"])
        report, _ = self.score(fixture)
        targets = {t["subject_id"]: t for t in report["targets"]["detail"]}
        self.assertEqual(targets["0015"]["definite_sampled_job_ids"], ["j00009"])
        self.assertTrue(targets["0015"]["definitely_scorable"])
        self.assertEqual(targets["0015"]["miss_reason"], "empty_output_on_person_frame")
        self.assertEqual(report["recall"]["novelty_target_recall"]["value"], 0.0)
        self.assertEqual(report["recall"]["novelty_target_recall"]["denominator"], 1)
        self.assertEqual(report["recall"]["ambiguity"]["targets_excluded"], 0)
        self.assertEqual(report["recall"]["ambiguity"]["targets_with_ambiguous_and_definite_evidence"], 1)
        self.assertEqual(report["quality_summary_fields"]["entry_recall"], 0.0)
        self.assertTrue(any("stay in the recall denominator" in line for line in report["limitations"]))

    def test_a_target_seen_only_in_a_crowded_frame_still_leaves_the_denominator(self):
        """The D19 rule is unchanged where it applies: no single-person frame, no definite claim."""
        report, _ = self.score(load_fixture(
            REPO / "tests/fixtures/evaluation/06_second_person_and_ineligible.json"))
        targets = {t["subject_id"]: t for t in report["targets"]["detail"]}
        self.assertEqual(targets["0015"]["definite_sampled_job_ids"], [])
        self.assertFalse(targets["0015"]["definitely_scorable"])
        self.assertEqual(report["recall"]["ambiguity"]["targets_excluded"], 1)

    # ---- P1-2: a frame that cannot come from this stream ------------------------------------------
    def test_a_captured_frame_outside_the_stream_blocks_scoring(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["run"]["jobs"][1]["source_ts"] = 9999.0       # 240 s stream
        self.assert_blocked(fixture, "job_source_ts_outside_stream")

    def test_exposure_can_never_exceed_the_declared_footage(self):
        """Even reached directly, the footage-hour denominator stays inside the real footage (D20)."""
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        tmp = Path(tempfile.mkdtemp())
        run_dir, stream_path, labels_path = materialise(fixture, tmp)
        run = load_run(run_dir=run_dir)
        stream = load_stream(stream_path)
        run.manifest.update(run_completion_status="incomplete", stream_end_reason="wall_limit")
        run.jobs[1]["source_ts"] = 9999.0
        footage = scoring.footage_seconds(run, stream)
        self.assertEqual(footage["seconds"], stream.duration_s)
        self.assertIn("capped", footage["basis"])
        self.assertIn("beyond the declared stream duration", footage["reason"])

    # ---- P2-3: the persisted evidence must agree with itself --------------------------------------
    def test_a_lost_record_line_blocks_instead_of_removing_a_duplicate(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        self.assertEqual(len(fixture["run"]["records"]), 2)   # A-A: a hit and a duplicate
        fixture["run"]["records"] = fixture["run"]["records"][:1]
        error = self.assert_blocked(fixture, "record_count_mismatch")
        self.assertIn("n_records_posted", str(error))

    def test_a_record_from_another_run_or_frame_blocks(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["run"]["records"][0].update(run_id="a_different_run", source_ts=211.0)
        error = self.assert_blocked(fixture, "record_run_id_mismatch")
        self.assertIn("record_job_field_mismatch",
                      [p["code"] for p in error.problems if p["severity"] == "blocking"])

    def test_a_job_from_another_source_blocks(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        fixture["run"]["jobs"][0]["source_id"] = "SOME_OTHER_STREAM"
        self.assert_blocked(fixture, "source_identity_mismatch")




    # ---- P2-4 / P2-5: counts that are not exact must not become definite errors -------------------
    def test_an_over_count_on_an_excluded_passage_is_never_a_false_record(self):
        """0027's passage is excluded by the human check; two records on its frame stay unscored."""
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/06_second_person_and_ineligible.json")
        run = fixture["run"]
        extra = dict(run["records"][-1], record_id="fx_second_person_run/j00001/1", person_index=1)
        run["records"].append(extra)
        run["jobs"][1]["n_records_posted"] = 2
        report, _ = self.score(fixture)
        ineligible = [e for e in report["records"]["detail"] if e["job_id"] == "j00001"]
        self.assertEqual({e["class"] for e in ineligible}, {"unscored_ineligible_target"})
        self.assertEqual(report["records"]["false_records"], 1)   # only the declared-exact over-count
        self.assertEqual(report["records"]["unscored_ineligible_target"], 2)

    def test_an_over_count_is_unscored_unless_the_people_count_is_declared_exact(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/06_second_person_and_ineligible.json")
        del fixture["stream"]["people_count_exact"]
        report, _ = self.score(fixture)
        self.assertEqual(report["records"]["false_records"], 0)
        self.assertEqual(report["records"]["unscored_overcount_unknown_people_count"], 1)
        self.assertFalse(report["recall"]["overcount_unknown_people_count"]["people_count_exact"])
        self.assertIn("lower bound", report["recall"]["overcount_unknown_people_count"]["reason"])
        self.assertTrue(any("not counted as false records" in line for line in report["limitations"]))

    def test_the_people_count_does_not_depend_on_interval_chunking(self):
        """One second person recorded as two overlapping intervals is still one person."""
        counts = {}
        for name, intervals in (("one", [[33.0, 38.0]]), ("split", [[33.0, 36.0], [35.0, 38.0]])):
            fixture = load_fixture(REPO / "tests/fixtures/evaluation/06_second_person_and_ineligible.json")
            fixture["stream"]["events"][0]["second_person_intervals"] = intervals
            report, _ = self.score(fixture)
            counts[name] = {e["record_id"]: (e.get("frame") or {}).get("people_present")
                            for e in report["records"]["detail"] if e["job_id"] == "j00000"}
            if name == "split":
                self.assertIn("second_person_intervals_overlap",
                              [p["code"] for p in report["inputs"]["problems"]])
        self.assertEqual(counts["one"], counts["split"])
        self.assertEqual(set(counts["one"].values()), {2})

    # ---- P2-6: identity and clock are never defaulted --------------------------------------------
    def test_a_missing_replay_speed_blocks_instead_of_becoming_1x(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/04_delayed_posting.json")
        del fixture["run"]["manifest"]["replay_speed"]
        self.assert_blocked(fixture, "replay_speed_undeclared")

    def test_a_missing_stream_id_blocks(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/04_delayed_posting.json")
        del fixture["run"]["manifest"]["stream_id"]
        self.assert_blocked(fixture, "stream_identity_undeclared")

    # ---- P3-11 / P3-12 ---------------------------------------------------------------------------
    def test_an_incomplete_label_release_lowers_coverage_instead_of_reading_as_perfect(self):
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        del fixture["labels"]["keys"][0]["attributes"]["bag"]
        report, _ = self.score(fixture)
        coverage = report["attributes"]["coverage"]
        self.assertEqual(coverage["pairs_evaluated"], 5)
        self.assertEqual(coverage["scorable_pairs"], 4)
        self.assertEqual(coverage["coverage"]["value"], 0.8)
        self.assertIn("label_attributes_incomplete", [p["code"] for p in report["inputs"]["problems"]])

    def test_merge_counts_a_repeated_run_once(self):
        report, _ = self.score(load_fixture(
            REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json"))
        bundle = aggregate_reports([report, json.loads(json.dumps(report))])
        block = bundle["by_stream_class"]["ordinary"]
        self.assertEqual(block["runs"], [report["inputs"]["run"]["run_id"]])
        self.assertEqual(block["duplicate_records"], 1)
        self.assertEqual(block["footage_seconds_observed"], report["exposure"]["source_coverage_seconds"])
        self.assertEqual(len(bundle["duplicate_reports_ignored"]), 1)
        self.assertEqual(bundle["reports_given"], 2)
        self.assertEqual(bundle["reports_aggregated"], 1)

    def test_the_policy_version_and_its_changelog_stay_traceable(self):
        self.assertEqual(policy.POLICY_VERSION, "0.3.0-candidate")
        self.assertIn("candidate", policy.POLICY_STATUS)
        self.assertEqual(policy.POLICY_CHANGELOG[-1]["version"], policy.POLICY_VERSION)
        doc = (REPO / "docs" / "SCORING_POLICY.md").read_text()
        for decision in ("D23", "D24", "D25"):
            self.assertIn(decision, doc)


class TestEval01Corrections(FixtureCase):
    """EVAL-01 follow-up: scorer bugs pinned so they cannot come back.

    * percentiles are true nearest rank (sorted value at rank ceil(p * n / 100)); rounding p * n / 100 + 0.5
      with round-half-to-even made the p50 of two samples the larger one (also shared with EVAL-04/05)
    * annotated windows are half-open, [entry_t, exit_t): the composer writes exit_t as the time of the first
      frame after the passage, so that frame shows nobody (one rule for events, segments, other people)
    """

    def test_percentiles_are_true_nearest_rank(self):
        self.assertEqual(scoring.distribution([125.0, 15.0])["p50"], 15.0)
        self.assertEqual(scoring.distribution(list(range(1, 11)))["p50"], 5)
        self.assertEqual(scoring.distribution(list(range(1, 21)))["p95"], 19)
        for n in range(1, 41):
            values = list(range(1, n + 1))
            dist = scoring.distribution(values)
            for p in (50, 95):
                with self.subTest(n=n, p=p):
                    self.assertEqual(dist[f"p{p}"], values[-(-p * n // 100) - 1])

    def test_example_4_p50_over_two_samples_is_the_lower_one(self):
        report, _ = self.score(load_fixture(REPO / "tests/fixtures/evaluation/04_delayed_posting.json"))
        self.assertEqual(report["delay"]["entry_to_post"]["p50"], 10.03)
        self.assertEqual(report["delay"]["entry_to_post"]["p95"], 125.0)
        self.assertEqual(report["quality_summary_fields"]["time_to_post_p50_ms"], 10030.0)

    def test_the_frame_at_exit_t_shows_nobody(self):
        """A-A fixture with the second job moved onto t = exit_t, the first gap frame after passage 2."""
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/01_aa_consecutive_duplicate.json")
        exit_t = fixture["stream"]["events"][1]["exit_t"]
        shift = exit_t - fixture["run"]["jobs"][1]["source_ts"]
        job = fixture["run"]["jobs"][1]
        for key in ("source_ts", "capture_mono", "enqueue_mono", "start_mono", "end_mono", "post_mono"):
            job[key] = round(job[key] + shift, 6)
        job["frame_id"] = f"fx_aa:{int(round(exit_t * 30)):06d}"
        fixture["run"]["records"][1].update(source_ts=job["source_ts"], frame_id=job["frame_id"])
        report, _ = self.score(fixture)
        row = [e for e in report["records"]["detail"] if e["job_id"] == "j00001"][0]
        self.assertEqual(row["source_ts"], exit_t)
        self.assertEqual(row["frame"]["people_present"], 0)
        self.assertEqual(row["frame"]["segment"], "gap_background")
        self.assertEqual((row["class"], row["reason"]), ("false", "no_annotated_person_in_captured_frame"))
        self.assertEqual(report["recall"]["passage_entry_recall"]["numerator"], 1)

    def test_composed_windows_are_half_open_despite_rounding(self):
        """compose.py writes frame times rounded to 4 decimals and event/segment bounds to 3 decimals."""
        def frame_t(k):
            return round(k / 30, 4)

        def bound(k):
            return round(k / 30, 3)

        manifest = {"stream_id": "fx_rounding", "fps": 30, "duration_s": bound(10),
                    "events": [{"event_id": "e000", "subject_id": "0015", "entry_t": bound(2),
                                "exit_t": bound(5), "window_source": "inspected"}],
                    "segments": [{"kind": "gap_background", "t_start": 0.0, "t_end": bound(2)},
                                 {"kind": "passage", "t_start": bound(2), "t_end": bound(5)},
                                 {"kind": "gap_background", "t_start": bound(5), "t_end": bound(10)}]}
        path = Path(tempfile.mkdtemp()) / "stream.json"
        path.write_text(json.dumps(manifest))
        stream = load_stream(path)
        event = stream.events[0]
        self.assertEqual([k for k in range(10) if event.visible_at(frame_t(k))], [2, 3, 4])
        self.assertEqual([stream.segment_at(frame_t(k)) for k in (1, 2, 4, 5)],
                         ["gap_background", "passage", "passage", "gap_background"])

    def test_second_person_intervals_follow_the_same_rule(self):
        other = OtherPerson(label="unidentified", intervals=[(33.0, 38.0)])
        self.assertTrue(other.visible_at(33.0))
        self.assertTrue(other.visible_at(37.9))
        self.assertFalse(other.visible_at(38.0))
        # touching half-open spans are one continuous presence; a real gap keeps them apart
        self.assertEqual(merge_intervals([(33.0, 36.0), (36.0, 38.0)]), [(33.0, 38.0)])
        self.assertEqual(merge_intervals([(33.0, 36.0), (36.5, 38.0)]), [(33.0, 36.0), (36.5, 38.0)])

    def test_an_empty_interval_is_rejected_not_silently_dropped(self):
        """[t, t] used to cover the instant t; half-open it covers nothing, so it must not pass unnoticed."""
        fixture = load_fixture(REPO / "tests/fixtures/evaluation/06_second_person_and_ineligible.json")
        fixture["stream"]["events"][0]["second_person_intervals"] = [[35.0, 35.0]]
        with self.assertRaises(InputError) as caught:
            self.score(fixture)
        self.assertIn("interval_reversed", [p["code"] for p in caught.exception.problems])


if __name__ == "__main__":
    unittest.main()
