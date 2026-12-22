"""DATA-07 clothing draft comparison (src/data/compare_clothing_reviews.py)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from data import compare_clothing_reviews as cmp  # noqa: E402
from data.clothing_labels import ATTRIBUTES  # noqa: E402


def draft_key(subject="0015", view="P1E_C1", day="2010-04-16", annotator="a",
              attrs=None, note=""):
    attributes = {field: "unknown" for field in ATTRIBUTES}
    if attrs:
        attributes.update(attrs)
    return {
        "subject_id": subject, "view": view, "recording_day": day,
        "attributes": attributes, "annotator": annotator, "note": note,
        "evidence_by_field": {field: [] for field in ATTRIBUTES},
    }


def write_draft(path, keys, annotator="a"):
    doc = {"status": "draft", "guide_version": "v1.1", "annotators": [annotator], "keys": keys}
    Path(path).write_text(json.dumps(doc), encoding="utf-8")
    return path


class TestClothingPair(unittest.TestCase):
    def test_identical_agree(self):
        row = cmp.compare_pair(("0015", "P1E_C1", "2010-04-16"),
                               draft_key(annotator="annotator_a"),
                               draft_key(annotator="annotator_b"))
        self.assertEqual(row["status"], "agree")
        self.assertEqual(row["adjudicated_upper_colour"], "")

    def test_attribute_conflict(self):
        row = cmp.compare_pair(("0015", "P1E_C1", "2010-04-16"),
                               draft_key(attrs={"upper_colour": "black"}),
                               draft_key(attrs={"upper_colour": "white"}))
        self.assertEqual(row["status"], "attribute_conflict")
        self.assertEqual(row["conflict_fields"], "upper_colour")

    def test_empty_answers_do_not_agree(self):
        # Both sides empty on a field used to count as agree — that was wrong.
        empty = {field: "" for field in ATTRIBUTES}
        row = cmp.compare_pair(
            ("0015", "P1E_C1", "2010-04-16"),
            draft_key(attrs=empty),
            draft_key(attrs=empty),
        )
        self.assertEqual(row["status"], "attribute_conflict")
        self.assertIn("upper_colour", row["conflict_fields"])

    def test_missing_blind(self):
        row = cmp.compare_pair(("0015", "P1E_C1", "2010-04-16"),
                               draft_key(), None)
        self.assertEqual(row["status"], "missing_in_blind")


class TestClothingRepoDrafts(unittest.TestCase):
    def test_current_p1_drafts_agree(self):
        primary = REPO / "data/manifests/clothing/attributes_annotator_a.draft.json"
        blind = REPO / "data/manifests/clothing/attributes_annotator_b.draft.json"
        if not primary.exists() or not blind.exists():
            self.skipTest("clothing drafts not on branch")
        _, p = cmp.read_draft(primary, "primary")
        _, b = cmp.read_draft(blind, "blind")
        rows, summary = cmp.compare_reviews(p, b)
        self.assertEqual(summary["compared"], 20)
        self.assertEqual(summary["needs_decision"], [])
        self.assertTrue(all(r["status"] == "agree" for r in rows))


class TestClothingCli(unittest.TestCase):
    def test_cli_writes_empty_adjudication(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            a = write_draft(tmp / "a.json", [draft_key(attrs={"bag": "present"})], "annotator_a")
            b = write_draft(tmp / "b.json", [draft_key(attrs={"bag": "absent"})], "annotator_b")
            out = tmp / "sheet.csv"
            rc = cmp.main(["--primary", str(a), "--blind", str(b), "--out", str(out)])
            self.assertEqual(rc, 0)
            import csv
            with out.open(encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["status"], "attribute_conflict")
            self.assertEqual(rows[0]["adjudicated_bag"], "")
            self.assertEqual(rows[0]["adjudicator"], "")


if __name__ == "__main__":
    unittest.main()
