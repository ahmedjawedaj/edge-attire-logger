"""Task 6 live clothing bridge unit tests."""
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_clothing_bridge import (  # noqa: E402
    assign_person_and_save_frame,
    format_people,
    handle_frame,
    list_people_cards,
    mock_describe,
    parse_people_json,
)
from live_motion_gate import MotionGate  # noqa: E402


def _jpeg(color=(10, 10, 10), box=None):
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (160, 120), color)
    if box:
        ImageDraw.Draw(img).rectangle(box, fill=(220, 220, 220))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class TestLiveClothingBridge(unittest.TestCase):
    def test_parse_people_json(self):
        people = parse_people_json('{"people":[{"upper_colour":"white","lower_colour":"grey","outerwear":"none","bag":"absent","glasses":"present"}]}')
        self.assertEqual(len(people), 1)
        self.assertIn("white", format_people(people))

    def test_parse_people_json_strips_think_block(self):
        wrapped = (
            '<think>\nlooking at colours\n</think>\n'
            '{"people":[{"upper_colour":"blue","lower_colour":"black","outerwear":"jacket","bag":"absent","glasses":"absent"}]}'
        )
        people = parse_people_json(wrapped)
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["upper_colour"], "blue")

    def test_parse_people_json_incomplete_think_is_empty(self):
        self.assertEqual(parse_people_json('<think>\nSo, let\'s look at the image...'), [])

    def test_motion_then_describe(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            gate = MotionGate(threshold=5.0, cooldown_s=0.0, streak=1)
            # first frame arms gate
            self.assertIsNone(handle_frame(_jpeg(), gate=gate, describe=mock_describe, out_dir=out, mono=1.0))
            # moved box should fire
            event = handle_frame(
                _jpeg(box=(20, 20, 60, 90)),
                gate=gate,
                describe=mock_describe,
                out_dir=out,
                mono=2.0,
            )
            self.assertIsNotNone(event)
            self.assertEqual(event.status, "posted")
            self.assertTrue((out / "events.jsonl").is_file())
            self.assertTrue((out / "frame.jpg").is_file())
            self.assertEqual(event.person_id, "P1")
            self.assertTrue(event.frame_rel)

    def test_same_clothing_reuses_person_and_keeps_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            people, _ = mock_describe(b"x")
            detail = format_people(people)
            p1, f1, _e1 = assign_person_and_save_frame(_jpeg(), people=people, detail=detail, out_dir=out, when="2026-01-01T10:00:00")
            p2, f2, _e2 = assign_person_and_save_frame(
                _jpeg(box=(10, 10, 40, 40)), people=people, detail=detail, out_dir=out, when="2026-01-01T10:01:00"
            )
            self.assertEqual(p1, "P1")
            self.assertEqual(p2, "P1")
            self.assertNotEqual(f1, f2)
            cards = list_people_cards(out)
            self.assertEqual(len(cards), 1)
            self.assertEqual(cards[0]["n_frames"], 2)


if __name__ == "__main__":
    unittest.main()
