"""SQLite dual-write with people.json."""
import json
import sys
import tempfile
import unittest
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_clothing_bridge import assign_person_and_save_frame, mock_describe, format_people  # noqa: E402
from people_store import (  # noqa: E402
    db_path,
    import_people_json,
    list_observations,
    list_people,
)


def _jpeg():
    from PIL import Image

    buf = BytesIO()
    Image.new("RGB", (80, 60), (40, 40, 40)).save(buf, format="JPEG")
    return buf.getvalue()


class TestPeopleStore(unittest.TestCase):
    def test_dual_write_json_and_sqlite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            people, _ = mock_describe(b"x")
            detail = format_people(people)
            pid, rel, _ = assign_person_and_save_frame(
                _jpeg(), people=people, detail=detail, out_dir=out, when="2026-12-01T10:00:00"
            )
            self.assertEqual(pid, "P1")
            self.assertTrue((out / "people.json").is_file())
            self.assertTrue(db_path(out).is_file())
            rows = list_people(out)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["person_id"], "P1")
            self.assertIn("upper", rows[0]["description"].lower() or detail.lower() or "p1")
            obs = list_observations(out, "P1")
            self.assertGreaterEqual(len(obs), 1)
            self.assertEqual(obs[0]["frame_rel"], rel)

    def test_second_frame_same_person(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            people, _ = mock_describe(b"x")
            detail = format_people(people)
            assign_person_and_save_frame(
                _jpeg(), people=people, detail=detail, out_dir=out, when="2026-12-01T10:00:00"
            )
            assign_person_and_save_frame(
                _jpeg(), people=people, detail=detail, out_dir=out, when="2026-12-01T10:01:00"
            )
            self.assertEqual(len(list_people(out)), 1)
            self.assertEqual(len(list_observations(out, "P1")), 2)
            index = json.loads((out / "people.json").read_text())
            self.assertEqual(len(index["people"]["P1"]["frames"]), 2)

    def test_import_people_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "people.json").write_text(
                json.dumps(
                    {
                        "next_id": 2,
                        "people": {
                            "P1": {
                                "person_id": "P1",
                                "description": "P1: upper red",
                                "signature": ["red", "blue", "none", "absent", "absent"],
                                "frames": ["frames/P1/a.jpg"],
                                "vlm_frames": ["frames/P1/a.jpg"],
                                "first_seen": "t0",
                                "last_seen": "t1",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            n = import_people_json(out)
            self.assertEqual(n, 1)
            self.assertEqual(list_people(out)[0]["person_id"], "P1")


if __name__ == "__main__":
    unittest.main()
