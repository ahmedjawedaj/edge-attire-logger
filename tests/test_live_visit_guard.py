"""Visit-once / same-clothing suppress."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_visit_guard import VisitGuard  # noqa: E402


def _person(**kwargs):
    base = {
        "upper_colour": "grey",
        "lower_colour": "black",
        "outerwear": "none",
        "bag": "absent",
        "glasses": "absent",
    }
    base.update(kwargs)
    return [base]


class TestVisitGuard(unittest.TestCase):
    def test_cooldown_blocks_burst(self):
        g = VisitGuard(revisit_cooldown_s=60.0)
        self.assertTrue(g.allow_new_burst(0.0)[0])
        g.note_describe_started(10.0)
        ok, why = g.allow_new_burst(20.0)
        self.assertFalse(ok)
        self.assertIn("revisit_cooldown", why)
        self.assertTrue(g.allow_new_burst(80.0)[0])

    def test_same_clothing_suppressed(self):
        g = VisitGuard(revisit_cooldown_s=60.0)
        g.note_describe_started(0.0)
        action, sig = g.classify_result(_person(), mono=1.0)
        self.assertEqual(action, "post")
        self.assertIsNotNone(sig)
        g.note_describe_started(5.0)
        action2, _ = g.classify_result(_person(), mono=6.0)
        self.assertEqual(action2, "suppress")
        self.assertEqual(g.suppressed_count, 1)

    def test_changed_clothing_posts(self):
        g = VisitGuard(revisit_cooldown_s=60.0)
        g.note_describe_started(0.0)
        g.classify_result(_person(), mono=1.0)
        g.note_describe_started(5.0)
        action, _ = g.classify_result(_person(upper_colour="red"), mono=6.0)
        self.assertEqual(action, "post")


if __name__ == "__main__":
    unittest.main()
