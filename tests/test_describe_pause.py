"""Detection pauses while a model call runs on shared cores. Nobody may be logged twice because of that pause."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.frame_source import Frame
from src.group_replay import run
from src.person_gate import Detection, PersonGate
from src.track_merge import MergingGate
from src.vlm_client import MockVLM

PERSON = dict(upper_colour="red", lower_colour="blue", outerwear="none", bag="absent", glasses="absent")


def crop(top, bottom):
    img = np.zeros((128, 64, 3), np.uint8)
    img[:64], img[64:] = top, bottom
    return cv2.imencode(".jpg", img)[1].tobytes()


def person(x, jpeg=b"x"):
    return Detection((x, 0, x + 30, 100), .95, jpeg)


class PauseTests(unittest.TestCase):
    def test_visible_person_keeps_the_track_through_a_pause(self):
        for max_blind, repeats in ((0., 1), (3., 0)):
            gate = PersonGate(max_wait=9, max_blind=max_blind)
            gate.update(0, [person(5)])
            self.assertEqual(len(gate.update(.25, [person(5)])[0]), 1)
            events = gate.update(2.5, [person(5)])[0] + gate.update(2.75, [person(5)])[0]
            self.assertEqual(len(events), repeats)

    def test_person_who_was_already_gone_is_not_kept(self):
        gate = PersonGate(max_wait=9, max_blind=3.)
        gate.update(0, [person(5)])
        gate.update(.25, [person(5)])
        gate.update(.5, [])  # looked, and the person was not there
        gate.update(2.5, [person(5)])
        self.assertEqual(len(gate.update(2.75, [person(5)])[0]), 1)

    def test_pause_longer_than_the_limit_starts_a_new_visit(self):
        gate = PersonGate(max_wait=9, max_blind=3.)
        gate.update(0, [person(5)])
        gate.update(.25, [person(5)])
        gate.update(4, [person(5)])
        self.assertEqual(len(gate.update(4.25, [person(5)])[0]), 1)

    def test_serial_run_looks_at_a_frame_between_people(self):
        class Source:
            stats = type("S", (), {"busy_source_loss": 0})()

            def __iter__(self):
                for i in range(6):
                    yield Frame(frame_id=f"f{i}", source_id="s", source_ts=i / 4, capture_mono=i / 4, wall_time="",
                                width=200, height=100, data=b"frame")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            client = MockVLM(answer=json.dumps({"people": [PERSON]}))
            # the gate reads the real clock in take(), so max_wait must not expire events stamped near zero
            gate = PersonGate(max_wait=1e12)
            self.assertEqual(run(Source(), lambda jpeg: [person(0), person(60), person(120)], gate, client, out, {}, serial=True), 3)
            kinds = [json.loads(line)["kind"] for line in (out / "events.jsonl").read_text().splitlines()]
            kinds = [k for k in kinds if k in ("frame", "dispatch", "result")]
            self.assertEqual(kinds, ["frame", "frame", "dispatch", "result", "frame", "dispatch", "result", "frame", "dispatch", "result", "frame", "frame"])

    def test_latest_look_is_used_to_recognise_a_person(self):
        first, later = crop((200, 200, 200), (90, 90, 90)), crop((0, 0, 200), (200, 60, 0))
        gate = MergingGate(max_wait=99, ttl=.5)
        gate.update(0, [person(5, first)])
        self.assertEqual(len(gate.update(.25, [person(5, first)])[0]), 1)
        gate.update(.5, [person(5, later)])
        gate.update(1.5, [])
        gate.update(1.75, [person(20, later)])
        self.assertEqual(gate.update(2., [person(20, later)])[0], [])
        self.assertEqual(gate.merged, 1)

    def test_a_merged_id_on_screen_cannot_absorb_someone_else(self):
        same = crop((0, 0, 200), (200, 60, 0))
        gate = MergingGate(max_wait=99, ttl=.5)
        gate.update(0, [person(5, same)])
        gate.update(.25, [person(5, same)])
        gate.update(1.5, [])
        gate.update(1.75, [person(20, same)])
        gate.update(2., [person(20, same)])
        self.assertEqual(gate.merged, 1)
        gate.update(2.25, [person(20, same), person(90, same)])
        self.assertEqual(len(gate.update(2.5, [person(20, same), person(90, same)])[0]), 1)


if __name__ == "__main__":
    unittest.main()
