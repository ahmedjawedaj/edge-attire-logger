"""P1.3 schema validation tests."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from clothing_schema import validate_people_list, validate_person  # noqa: E402


class TestClothingSchema(unittest.TestCase):
    def test_valid_person(self):
        p = {
            "upper_colour": "red",
            "lower_colour": "black",
            "outerwear": "jacket",
            "bag": "absent",
            "glasses": "absent",
        }
        r = validate_person(p)
        self.assertTrue(r.ok)
        self.assertEqual(r.person["upper_colour"], "red")

    def test_rejects_question_mark(self):
        p = {
            "upper_colour": "?",
            "lower_colour": "black",
            "outerwear": "none",
            "bag": "absent",
            "glasses": "absent",
        }
        r = validate_person(p)
        self.assertFalse(r.ok)
        self.assertTrue(any("?" in v or "placeholder" in v for v in r.violations))

    def test_rejects_unknown_enum(self):
        p = {
            "upper_colour": "turquoise",
            "lower_colour": "black",
            "outerwear": "none",
            "bag": "absent",
            "glasses": "absent",
        }
        r = validate_person(p)
        self.assertFalse(r.ok)

    def test_rejects_wrong_type(self):
        p = {
            "upper_colour": 1,
            "lower_colour": "black",
            "outerwear": "none",
            "bag": "absent",
            "glasses": "absent",
        }
        r = validate_person(p)
        self.assertFalse(r.ok)

    def test_list_keeps_only_valid(self):
        good = {
            "upper_colour": "Grey",
            "lower_colour": "black",
            "outerwear": "none",
            "bag": "absent",
            "glasses": "absent",
        }
        bad = {"upper_colour": "?", "lower_colour": "x"}
        v = validate_people_list([good, bad])
        self.assertEqual(len(v.ok_people), 1)
        self.assertEqual(v.ok_people[0]["upper_colour"], "grey")
        self.assertEqual(len(v.violations), 1)


if __name__ == "__main__":
    unittest.main()
