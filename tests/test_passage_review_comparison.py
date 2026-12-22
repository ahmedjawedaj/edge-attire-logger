"""DATA-11: the independent-review comparison (src/data/compare_passage_reviews.py).

Everything here is synthetic: two small reviewer CSVs built in a temporary folder, shaped like the real
ones but with made-up frame numbers. One test then runs the command over the two review files that are
actually on this branch, to check that the known disagreements - two second-person conflicts and two
12-frame boundary gaps - are the ones it reports. No label is decided here or by the tool.

    python -m unittest tests.test_passage_review_comparison -v
"""
import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from data import compare_passage_reviews as cmp_reviews  # noqa: E402

FIELDS = ["passage_id", "usable", "second_person", "first_visible_frame", "last_visible_frame",
          "note", "inspector", "inspected_at"]


def review_row(passage_id, usable="yes", second="no", first=100, last=200, note="",
               inspector="annotator1"):
    return {"passage_id": passage_id, "usable": usable, "second_person": second,
            "first_visible_frame": "" if first is None else str(first),
            "last_visible_frame": "" if last is None else str(last),
            "note": note, "inspector": inspector, "inspected_at": "2026-11-04T12:00:00"}


def candidate_row(passage_id, recording="P1E_S1_C1", bounds=(0, 4409)):
    return {"passage_id": passage_id, "recording": recording, "sequence": recording[:-3],
            "portal": "P1", "direction": "E", "session": "1", "camera": "1", "part": "",
            "recording_day": "2010-04-16", "subject_id": "0015", "gt_first_frame": "110",
            "gt_last_frame": "190", "gt_labelled_frames": "81", "gt_span_s": "2.7",
            "gap_from_previous_s": "", "overlapping_subjects": "",
            "recording_first_frame": str(bounds[0]), "recording_last_frame": str(bounds[1])}


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


class TestPairComparison(unittest.TestCase):
    """One passage at a time: what the two answers are, and which flag that earns."""

    def flags(self, primary, blind, **kw):
        row = cmp_reviews.compare_pair("P1E_S1_C1#003", primary, blind, **kw)
        return row["all_flags"].split(";"), row

    def test_identical_answers_agree(self):
        flags, row = self.flags(review_row("P1E_S1_C1#003"),
                                review_row("P1E_S1_C1#003", inspector="reviewer_b"))
        self.assertEqual(flags, ["agree"])
        self.assertEqual(row["status"], "agree")
        self.assertEqual((row["first_delta_frames"], row["last_delta_frames"]), ("0", "0"))
        self.assertEqual(row["max_boundary_delta_frames"], "0")
        self.assertEqual((row["primary_inspector"], row["blind_inspector"]),
                         ("annotator1", "reviewer_b"))

    def test_a_second_person_disagreement_is_flagged_and_both_answers_kept(self):
        flags, row = self.flags(review_row("P1E_S1_C1#003", second="no"),
                                review_row("P1E_S1_C1#003", second="yes",
                                           note="2nd person 150-170, during"))
        self.assertEqual(flags, ["second_person_conflict"])
        self.assertEqual((row["primary_second_person"], row["blind_second_person"]), ("no", "yes"))
        self.assertEqual(row["blind_note"], "2nd person 150-170, during")

    def test_a_usability_disagreement_is_flagged(self):
        flags, row = self.flags(review_row("P1E_S1_C1#003", usable="yes"),
                                review_row("P1E_S1_C1#003", usable="no", first=None, last=None))
        self.assertEqual(row["status"], "usable_conflict")
        self.assertIn("usable_conflict", flags)
        self.assertEqual(row["blind_first_visible_frame"], "")
        self.assertEqual(row["first_delta_frames"], "",
                         "no delta is invented for a boundary one reviewer did not give")

    def test_a_boundary_difference_inside_the_tolerance_is_a_reading_difference(self):
        flags, row = self.flags(review_row("P1E_S1_C1#003", first=100, last=200),
                                review_row("P1E_S1_C1#003", first=94, last=206))
        self.assertEqual(flags, ["boundary_delta"])
        self.assertEqual((row["first_delta_frames"], row["last_delta_frames"]), ("-6", "6"))
        self.assertEqual(row["max_boundary_delta_frames"], "6")
        self.assertEqual(row["max_boundary_delta_s"], "0.200")
        self.assertEqual(row["span_delta_frames"], "12")

    def test_a_boundary_difference_wider_than_the_tolerance_is_a_gap(self):
        flags, row = self.flags(review_row("P1E_S1_C1#003", first=100, last=200),
                                review_row("P1E_S1_C1#003", first=88, last=200))
        self.assertEqual(flags, ["boundary_gap"])
        self.assertEqual(row["max_boundary_delta_frames"], "12")

    def test_the_tolerance_is_a_declared_threshold_not_a_fixed_rule(self):
        pair = (review_row("P1E_S1_C1#003", first=100), review_row("P1E_S1_C1#003", first=94))
        self.assertEqual(self.flags(*pair, boundary_tolerance=0)[0], ["boundary_gap"])
        self.assertEqual(self.flags(*pair, boundary_tolerance=6)[0], ["boundary_delta"])

    def test_a_missing_side_is_reported_not_dropped(self):
        flags, row = self.flags(None, review_row("P1E_S1_C1#003"))
        self.assertEqual(flags, ["missing_in_primary"])
        self.assertEqual(row["primary_usable"], "")
        self.assertEqual(row["blind_usable"], "yes")
        flags, _ = self.flags(review_row("P1E_S1_C1#003"), None)
        self.assertEqual(flags, ["missing_in_blind"])

    def test_a_malformed_row_is_reported_against_the_shared_validator(self):
        candidates = {"P1E_S1_C1#003": candidate_row("P1E_S1_C1#003")}
        flags, row = self.flags(review_row("P1E_S1_C1#003", last=9999),
                                review_row("P1E_S1_C1#003", first="ten"),
                                candidates=candidates)
        self.assertEqual(flags, ["row_invalid"])
        self.assertIn("primary:", row["problems"])
        self.assertIn("blind first_visible_frame is not an integer", row["problems"])
        self.assertEqual(row["blind_first_visible_frame"], "",
                         "a non-integer boundary is reported, never guessed")
        self.assertEqual(row["last_delta_frames"], "-9799",
                         "the boundary that both sides did give is still differenced")
        self.assertEqual(row["max_boundary_delta_frames"], "",
                         "no 'widest difference' is claimed while a boundary is unreadable")

    def test_the_adjudication_columns_are_always_empty(self):
        for primary, blind in ((review_row("P1E_S1_C1#003"), review_row("P1E_S1_C1#003")),
                               (review_row("P1E_S1_C1#003", second="no"),
                                review_row("P1E_S1_C1#003", second="yes"))):
            _, row = self.flags(primary, blind)
            for field in cmp_reviews.ADJUDICATION_FIELDS:
                self.assertEqual(row[field], "", f"{field} must be left for a person to fill in")


class TestWholeSampleComparison(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.primary = write_csv(self.tmp / "primary.csv", FIELDS, [
            review_row("P1E_S1_C1#001"),                                   # agree
            review_row("P1E_S1_C1#002", second="no"),                      # second-person conflict
            review_row("P1E_S1_C1#003", first=100, last=200),              # 12-frame gap
            review_row("P1E_S1_C1#004", first=100, last=200),              # inside tolerance
            review_row("P1E_S1_C1#009"),                                   # outside the sample
        ])
        self.blind = write_csv(self.tmp / "blind.csv", FIELDS, [
            review_row("P1E_S1_C1#001", inspector="reviewer_b"),
            review_row("P1E_S1_C1#002", second="yes", inspector="reviewer_b"),
            review_row("P1E_S1_C1#003", first=100, last=212, inspector="reviewer_b"),
            review_row("P1E_S1_C1#004", first=94, last=200, inspector="reviewer_b"),
            review_row("P1E_S1_C1#008", inspector="reviewer_b"),           # not asked for
        ])
        self.ids = self.tmp / "ids.txt"
        self.ids.write_text("# the declared sample\nP1E_S1_C1#001\nP1E_S1_C1#002\nP1E_S1_C1#003\n"
                            "P1E_S1_C1#004\nP1E_S1_C1#002\n", encoding="utf-8")
        self.out = self.tmp / "worksheet.csv"

    def run_cli(self, *extra):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cmp_reviews.main(["--primary", str(self.primary), "--blind", str(self.blind),
                                     "--ids", str(self.ids), "--out", str(self.out),
                                     "--candidates", "none", *extra])
        return code, buf.getvalue()

    def test_every_sampled_passage_appears_once_with_its_flag(self):
        code, output = self.run_cli()
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(self.out.read_text(encoding="utf-8").splitlines()))
        self.assertEqual([r["passage_id"] for r in rows],
                         ["P1E_S1_C1#001", "P1E_S1_C1#002", "P1E_S1_C1#003", "P1E_S1_C1#004"],
                         "the duplicated sample id is paired once, in sorted order")
        self.assertEqual({r["passage_id"]: r["status"] for r in rows},
                         {"P1E_S1_C1#001": "agree", "P1E_S1_C1#002": "second_person_conflict",
                          "P1E_S1_C1#003": "boundary_gap", "P1E_S1_C1#004": "boundary_delta"})
        self.assertEqual(list(rows[0]), cmp_reviews.WORKSHEET_FIELDS)
        for row in rows:
            self.assertEqual([row[f] for f in cmp_reviews.ADJUDICATION_FIELDS],
                             [""] * len(cmp_reviews.ADJUDICATION_FIELDS))
        self.assertIn("2 of 4 passage(s) need a decision: P1E_S1_C1#002, P1E_S1_C1#003", output)
        self.assertIn("1 differ only within the 6-frame tolerance", output)
        self.assertIn("P1E_S1_C1#008", output)
        self.assertIn("1 primary row(s) are outside", output)

    def test_neither_input_is_touched_and_the_output_is_byte_identical_each_time(self):
        before = (self.primary.read_bytes(), self.blind.read_bytes())
        self.run_cli()
        first = self.out.read_bytes()
        self.run_cli("--force")
        self.assertEqual(self.out.read_bytes(), first, "same inputs, same worksheet bytes")
        self.assertEqual((self.primary.read_bytes(), self.blind.read_bytes()), before)

    def test_an_input_is_never_a_valid_output(self):
        for target in (self.primary, self.blind):
            with self.subTest(target=target.name):
                with self.assertRaises(SystemExit) as caught:
                    cmp_reviews.main(["--primary", str(self.primary), "--blind", str(self.blind),
                                      "--ids", str(self.ids), "--out", str(target),
                                      "--candidates", "none", "--force"])
                self.assertIn("would overwrite", str(caught.exception.code))

    def test_an_existing_worksheet_needs_force(self):
        self.run_cli()
        with self.assertRaises(SystemExit) as caught:
            self.run_cli()
        self.assertIn("already exists", str(caught.exception.code))

    def test_fail_on_conflict_is_the_only_non_zero_exit_for_a_good_comparison(self):
        self.assertEqual(self.run_cli("--fail-on-conflict")[0], 1)
        write_csv(self.blind, FIELDS, [review_row("P1E_S1_C1#001", inspector="reviewer_b")])
        self.ids.write_text("P1E_S1_C1#001\n", encoding="utf-8")
        self.assertEqual(self.run_cli("--force", "--fail-on-conflict")[0], 0)

    def test_without_a_sample_list_every_saved_row_is_paired(self):
        code, _ = self.run_cli("--ids", "none")
        self.assertEqual(code, 0)
        rows = {r["passage_id"]: r["status"]
                for r in csv.DictReader(self.out.read_text(encoding="utf-8").splitlines())}
        self.assertEqual(rows["P1E_S1_C1#008"], "missing_in_primary")
        self.assertEqual(rows["P1E_S1_C1#009"], "missing_in_blind")

    def test_a_duplicated_or_unnamed_passage_stops_the_comparison(self):
        write_csv(self.blind, FIELDS, [review_row("P1E_S1_C1#001", inspector="reviewer_b"),
                                       review_row("P1E_S1_C1#001", inspector="reviewer_b")])
        with self.assertRaises(SystemExit) as caught:
            self.run_cli("--force")
        self.assertIn("twice", str(caught.exception.code))
        self.assertFalse(self.out.exists())
        write_csv(self.blind, FIELDS, [review_row("", inspector="reviewer_b")])
        with self.assertRaises(SystemExit) as caught:
            self.run_cli("--force")
        self.assertIn("without a passage_id", str(caught.exception.code))

    def test_a_negative_tolerance_is_refused(self):
        with self.assertRaises(SystemExit) as caught:
            self.run_cli("--boundary-tolerance", "-1")
        self.assertIn("must not be negative", str(caught.exception.code))


class TestTheDisagreementsActuallyOnThisBranch(unittest.TestCase):
    """The real DATA-11 files: the comparison must surface the four known open questions."""

    PRIMARY = REPO / "data" / "manifests" / "passages_inspection_v1.csv"
    BLIND = REPO / "data" / "manifests" / "data11_blind_review" / "passages_reviewer_b.csv"
    IDS = REPO / "data" / "manifests" / "data11_blind_review" / "data11_passage_ids.txt"

    def setUp(self):
        for path in (self.PRIMARY, self.BLIND, self.IDS):
            if not path.exists():
                self.skipTest(f"{path.name} is not on this branch yet")

    def test_the_sample_is_fully_paired_and_structurally_valid(self):
        rows, summary = cmp_reviews.compare_reviews(
            cmp_reviews.read_rows(self.PRIMARY, "primary"),
            cmp_reviews.read_rows(self.BLIND, "blind"),
            cmp_reviews.read_sample_ids(self.IDS),
            candidates={row["passage_id"]: row for row in csv.DictReader(
                (REPO / "data" / "manifests" / "passages_candidates_v1.csv")
                .read_text(encoding="utf-8").splitlines())})
        self.assertEqual(summary["compared"], 35, "DATA-11 sampled 35 passages (~20 %)")
        self.assertEqual(summary["paired"], 35, "every sampled passage has both answers")
        self.assertEqual(summary["flag_counts"]["row_invalid"], 0)
        self.assertEqual(summary["flag_counts"]["missing_in_primary"], 0)
        self.assertEqual(summary["flag_counts"]["missing_in_blind"], 0)
        self.assertEqual(summary["blind_outside_sample"], [])
        self.assertEqual(len(rows), 35)

    def test_the_two_second_person_conflicts_and_two_12_frame_gaps_are_visible(self):
        rows, summary = cmp_reviews.compare_reviews(
            cmp_reviews.read_rows(self.PRIMARY, "primary"),
            cmp_reviews.read_rows(self.BLIND, "blind"),
            cmp_reviews.read_sample_ids(self.IDS))
        by_flag = {}
        for row in rows:
            for flag in row["all_flags"].split(";"):
                by_flag.setdefault(flag, []).append(row["passage_id"])
        self.assertEqual(by_flag.get("second_person_conflict"),
                         ["P1E_S4_C1#004", "P1L_S2_C1#000"])
        self.assertEqual(by_flag.get("boundary_gap"), ["P1E_S1_C1#015", "P1L_S1_C1#001"])
        self.assertEqual(summary["flag_counts"]["usable_conflict"], 0)
        self.assertEqual(summary["widest_boundary_delta_frames"], 12)
        self.assertEqual(summary["needs_decision"],
                         ["P1E_S1_C1#015", "P1E_S4_C1#004", "P1L_S1_C1#001", "P1L_S2_C1#000"])
        # The primary file says "no" on both disputed passages; the comparison keeps both answers and
        # decides neither, so nothing here marks a label as settled.
        gaps = {row["passage_id"]: row for row in rows
                if "boundary_gap" in row["all_flags"].split(";")}
        self.assertEqual(gaps["P1E_S1_C1#015"]["last_delta_frames"], "12")
        self.assertEqual(gaps["P1L_S1_C1#001"]["first_delta_frames"], "-12")
        for row in rows:
            for field in cmp_reviews.ADJUDICATION_FIELDS:
                self.assertEqual(row[field], "")

    def test_the_report_names_both_kinds_of_disagreement(self):
        primary = cmp_reviews.read_rows(self.PRIMARY, "primary")
        blind = cmp_reviews.read_rows(self.BLIND, "blind")
        rows, summary = cmp_reviews.compare_reviews(primary, blind,
                                                    cmp_reviews.read_sample_ids(self.IDS))
        report = cmp_reviews.format_report(rows, summary, self.PRIMARY, self.BLIND, "a" * 64, "b" * 64)
        self.assertIn("Second-person disagreements (2)", report)
        self.assertIn("Boundary gaps wider than the tolerance (2)", report)
        self.assertIn("4 of 35 passage(s) need a decision", report)
        self.assertIn("does not resolve a disagreement", report)
        for passage_id in ("P1E_S4_C1#004", "P1L_S2_C1#000", "P1E_S1_C1#015", "P1L_S1_C1#001"):
            self.assertIn(passage_id, report)


if __name__ == "__main__":
    unittest.main()
