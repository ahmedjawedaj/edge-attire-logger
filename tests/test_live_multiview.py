"""Sequential 1-image VLM follow-ups + view builders."""
import sys
import unittest
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_multiview import (  # noqa: E402
    build_views,
    merge_people_lists,
    needs_upper_followup,
    run_sequential_describe,
    unclear_fields,
)


def _jpeg(box=None):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (200, 160), (50, 60, 70))
    d = ImageDraw.Draw(img)
    for x in range(0, 200, 6):
        d.line([(x, 0), (x, 160)], fill=(180, 180, 180))
    if box:
        d.rectangle(box, fill=(220, 220, 220))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestLiveMultiview(unittest.TestCase):
    def test_build_views(self):
        views = build_views([_jpeg(box=(20, 10, 80, 140))])
        self.assertGreater(len(views.full), 100)
        self.assertGreater(len(views.upper), 100)
        self.assertGreater(len(views.lower), 100)

    def test_unclear_triggers_upper(self):
        p = {
            "upper_colour": "brown",
            "lower_colour": "black",
            "outerwear": "none",
            "bag": "absent",
            "glasses": "not_visible",
        }
        self.assertTrue(needs_upper_followup(p))
        self.assertEqual(unclear_fields(p), ["glasses"])

    def test_merge_prefers_clear(self):
        base = [{"upper_colour": "brown", "lower_colour": "not_visible",
                 "outerwear": "none", "bag": "absent", "glasses": "not_visible"}]
        patch = [{"upper_colour": "brown", "lower_colour": "black",
                  "outerwear": "none", "bag": "absent", "glasses": "present"}]
        ev = {k: [] for k in ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")}
        out = merge_people_lists(
            base, patch, role="upper", evidence=ev, frame_rel_by_role={"upper": "U"}
        )
        self.assertEqual(out[0]["glasses"], "present")
        self.assertEqual(out[0]["lower_colour"], "black")
        self.assertEqual(ev["glasses"], ["U"])

    def test_sequential_stops_after_clear_full(self):
        views = build_views([_jpeg(box=(20, 10, 90, 140))])
        calls = {"n": 0}

        def describe_one(jpeg, *, role, timeout_s):
            del jpeg, timeout_s
            calls["n"] += 1
            self.assertEqual(role, "full")
            people = [{
                "upper_colour": "brown",
                "lower_colour": "black",
                "outerwear": "none",
                "bag": "absent",
                "glasses": "absent",
            }]
            return people, '{"people":[...]}'

        pipe = run_sequential_describe(
            views,
            describe_one=describe_one,
            budget_s=40.0,
            frame_rel_by_role={"full": "F", "upper": "U", "lower": "L"},
        )
        self.assertEqual(pipe.calls, 1)
        self.assertEqual(pipe.people[0]["glasses"], "absent")
        self.assertEqual(pipe.evidence_by_field["glasses"], ["F"])

    def test_sequential_followup_for_glasses(self):
        views = build_views([_jpeg(box=(20, 10, 90, 140))])
        roles = []

        def describe_one(jpeg, *, role, timeout_s):
            del jpeg, timeout_s
            roles.append(role)
            if role == "full":
                return([{
                    "upper_colour": "brown",
                    "lower_colour": "black",
                    "outerwear": "none",
                    "bag": "absent",
                    "glasses": "not_visible",
                }], "full")
            return([{
                "upper_colour": "brown",
                "lower_colour": "black",
                "outerwear": "none",
                "bag": "absent",
                "glasses": "present",
            }], "upper")

        pipe = run_sequential_describe(
            views,
            describe_one=describe_one,
            budget_s=40.0,
            min_followup_s=0.0,
            frame_rel_by_role={"full": "F", "upper": "U", "lower": "L"},
        )
        self.assertEqual(roles, ["full", "upper"])
        self.assertEqual(pipe.people[0]["glasses"], "present")
        self.assertEqual(pipe.evidence_by_field["glasses"], ["U"])


if __name__ == "__main__":
    unittest.main()
