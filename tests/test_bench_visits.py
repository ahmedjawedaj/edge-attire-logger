import json
import unittest

import numpy as np

from scripts import bench_visits as b


class BenchVisits(unittest.TestCase):
    def setUp(self):
        self.label = {"upper_colour": "gray", "lower_colour": "black", "outerwear": "none", "bag": "absent", "glasses": "present"}
        self.right = dict(self.label, upper_colour="grey")

    def test_grey_spelling_is_the_same_colour(self):
        self.assertTrue(b.correct("upper_colour", "gray", "grey"))
        self.assertFalse(b.correct("upper_colour", "grey", "white"))

    def test_unknown_outerwear_counts_only_in_the_lenient_score(self):
        self.assertTrue(b.correct("outerwear", "jacket", "unknown"))
        self.assertFalse(b.correct("outerwear", "jacket", "unknown", strict=True))
        self.assertTrue(b.correct("outerwear", "jacket", "coat", strict=True))
        self.assertFalse(b.correct("outerwear", "none", "unknown"))

    def test_every_labelled_view_has_passages_and_no_training_person(self):
        labels = b.load_labels()
        split = json.loads((b.ROOT / "data/manifests/split_v1.json").read_text())
        allowed = set(split["test_subjects"]) | b.VIDEO_PEOPLE
        self.assertEqual(len(labels), 45)
        self.assertLessEqual({p for p, _ in labels}, allowed)

    def test_missing_crop_and_unknown_label_are_not_scored(self):
        labels = {("0010", "P2E_C2"): dict(self.label, upper_colour="unknown")}
        visits = [dict(person="0010", view="P2E_C2", crops=["a", None])]
        rows = b.score_visits(visits, {"a": dict(self.right, glasses="absent")}, labels)["P2E_C2"]
        got = rows[0][1]
        self.assertTrue(np.isnan(got[0, 0, 0]))
        self.assertTrue(np.isnan(got[1]).all())
        self.assertEqual(b.summarise(rows, draws=10)["overall"], 75.0)

    def test_interval_resamples_outfits(self):
        good, bad = np.ones((1, 2, 5)), np.zeros((1, 2, 5))
        s = b.summarise([("x", good)] * 3 + [("y", bad)])
        self.assertEqual((s["overall"], s["outfits"], s["low"], s["high"]), (75.0, 2, 0.0, 100.0))

    def test_constant_answer_gets_the_commonest_score_but_not_a_balanced_one(self):
        labels = {("1", "V"): dict(self.label, glasses="absent"), ("2", "V"): self.label, ("3", "V"): self.label}
        visits = [dict(person=p, view="V", crops=[p]) for p in "123"]
        s = b.sanity(b.per_value(visits, {p: self.right for p in "123"}, labels))
        self.assertEqual(s["recall"]["glasses"], {"absent": 0, "present": 100})
        self.assertEqual((s["commonest"], s["balanced"]), (93.3, 90.0))

    def test_corrections_change_two_glasses_labels_and_nothing_else(self):
        team, fixed = b.load_labels(), b.load_labels(corrected=True)
        changed = {(k, f) for k in team for f in team[k] if team[k][f] != fixed[k][f]}
        self.assertEqual(changed, {(("0019", "P2E_C2"), "glasses"), (("0028", "P2L_C1"), "glasses")})


if __name__ == "__main__":
    unittest.main()
