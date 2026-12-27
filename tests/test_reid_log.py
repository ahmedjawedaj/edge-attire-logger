"""What the replay writes down about people who come back after being lost for a moment."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.group_live import GroupDashboard
from src.group_replay import run
from src.looks_gate import LooksGate
from src.person_gate import Detection
from test_second_look import FakeClient, Source


def person(x, jpeg, height=100):
    return Detection((x, 0, x + 30, height), .95, jpeg)


def play(frames):
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out"
        gate = LooksGate(lambda crop: np.array([1., 0.]), max_wait=1e12)
        n = run(Source(len(frames)), lambda jpeg: frames[int(jpeg)], gate, FakeClient(joint=True), out, {}, serial=True)
        events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
        return events, n, {p.name: p.read_bytes() for p in (out / "frames").iterdir()}


class ReidLog(unittest.TestCase):
    BACK = [[person(0, b"far")]] * 2 + [[]] * 6 + [[person(10, b"near")]] * 2

    def test_a_join_is_logged_with_its_picture_and_makes_no_record(self):
        events, n, pictures = play(self.BACK)
        (join,) = [e for e in events if e["kind"] == "reid"]
        self.assertEqual((n, sum(e["kind"] == "dispatch" for e in events)), (1, 1))
        self.assertEqual((join["job_id"], join["new_id"], join["likeness"]), ("track-000001", 2, 1.))
        self.assertAlmostEqual(join["gap_s"], 1.75)
        self.assertEqual(pictures[Path(join["crop_path"]).name], b"near")

    def test_dashboard_shows_the_join(self):
        with tempfile.TemporaryDirectory() as td:
            board = GroupDashboard(Path(td), 4, "test")
            board.notify("reid", dict(job_id="track-000001", new_id=2, likeness=.87, gap_s=1.75))
            log = "".join(p.read_text() for p in Path(td).rglob("*.jsonl"))
        self.assertIn("likeness 0.87", log)
        self.assertIn("no new model call", log)


if __name__ == "__main__":
    unittest.main()
