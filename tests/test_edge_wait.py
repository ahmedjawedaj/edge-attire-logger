"""Somebody who is cut off at an edge of the picture waits a moment for a better picture."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.group_replay import cut_edges
from src.looks_gate import LooksGate
from src.person_gate import Detection
from src.record_sink import RecordSink


def person(x, name="a", cut=(), width=80):
    return Detection((x, 100, x + width, 300), .9, name, cut)


def gate(wait=2.):
    looks = {"a": (1, 0, 0), "b": (0, 1, 0)}
    return LooksGate(lambda crop: np.array(looks[crop[0]], float), capacity=8, max_wait=9., threshold=.5, hits=2, best_crop=True, max_blind=3., edge_wait=wait)


class EdgeWaitTest(unittest.TestCase):
    def feed(self, g, frames):
        return [(now, e) for now, detections in frames for e in g.update(now, detections)[0]]

    def test_edges(self):
        self.assertEqual(cut_edges((0, 2, 137, 465), 800, 600), ("left", "top"))
        self.assertEqual(cut_edges((656, 242, 799, 506), 800, 600), ("right",))
        self.assertEqual(cut_edges((300, 100, 400, 600), 800, 600), ())  # only the feet are out of view

    def test_waits_for_the_whole_picture(self):
        got = self.feed(gate(), [(1., [person(0, "a cut", ("left",), 70)]), (1.25, [person(10, "a cut", ("left",), 75)]), (1.5, [person(30, "a whole")])])
        self.assertEqual([(now, e.detection.crop, e.first_seen) for now, e in got], [(1.5, "a whole", 1.)])

    def test_whole_picture_wins_over_a_larger_cut_one(self):
        got = self.feed(gate(), [(1., [person(100, "a whole")]), (1.25, [person(60, "a cut", ("left",), 150)])])
        self.assertEqual([e.detection.crop for _, e in got], ["a whole"])

    def test_gives_up_after_the_wait_and_says_so(self):
        got = self.feed(gate(), [(1 + i / 4, [person(0, "a cut", ("left",))]) for i in range(14)])
        self.assertEqual([(now, e.detection.cut) for now, e in got], [(3.25, ("left",))])

    def test_somebody_who_leaves_is_logged_and_not_lost(self):
        got = self.feed(gate(), [(1., [person(0, "a", ("left",))]), (1.25, [person(0, "a", ("left",))]), (1.5, []), (1.75, []), (2., [])])
        self.assertEqual([(now, e.track_id) for now, e in got], [(2., 1)])

    def test_end_of_the_source(self):
        g = gate()
        self.assertEqual(self.feed(g, [(1., [person(0, "a", ("left",))]), (1.25, [person(0, "a", ("left",))])]), [])
        self.assertEqual([e.track_id for e in g.release(1.3)], [1])
        self.assertIsNotNone(g.take(1.4)[0])
        self.assertEqual(g.release(1.5), [])

    def test_another_person_does_not_wait(self):
        frames = [(1., [person(0, "a", ("left",)), person(400, "b")]), (1.25, [person(0, "a", ("left",)), person(400, "b")])]
        self.assertEqual([e.detection.crop for _, e in self.feed(gate(), frames)], ["b"])

    def test_off_by_default(self):
        got = self.feed(gate(0.), [(1., [person(0, "a", ("left",))]), (1.25, [person(0, "a", ("left",))])])
        self.assertEqual(len(got), 1)

    def test_the_record_says_that_the_person_was_cut_off(self):
        with tempfile.TemporaryDirectory() as folder:
            sink = RecordSink(Path(folder) / "run", "run", "c", {})
            job = dict(job_id="track-000001", frame_id="f", source_id="s", source_ts=1., capture_wall="", parse_status="ok", cut_off=["left"])
            sink.post(job, {"people": [{"upper_colour": "grey"}]})
            sink.close()
            self.assertEqual(json.loads((Path(folder) / "run/records.jsonl").read_text())["cut_off"], ["left"])


if __name__ == "__main__":
    unittest.main()
