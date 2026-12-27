"""People who come back get their old answer. The looks here are simple 2D vectors made from the crop bytes."""
import json
import math
import tempfile
import unittest
from pathlib import Path

from src.frame_source import ReplaySource
from src.group_replay import run
from src.person_gate import Detection, PersonGate
from src.returning import Returning
from src.vlm_client import MockVLM

ATTRS = dict(upper_colour="red", lower_colour="black", outerwear="none", bag="absent", glasses="absent")


class Angle:
    """One byte is an angle in degrees, so two crops are alike when their bytes are close."""

    def __call__(self, crop):
        import numpy as np
        a = math.radians(crop[0])
        return np.array([math.cos(a), math.sin(a)])


# fps=.05 in the replays below: a frame is dropped only when it is more than 20 seconds late, so a slow machine loses none.
class ReturningTest(unittest.TestCase):
    def test_limit_and_best_match(self):
        r = Returning(Angle(), same=.8)
        for key, angle in (("a", 0), ("b", 90)):
            r.add(key, r.find(bytes([angle]))[2], ATTRS)
        self.assertEqual(r.find(bytes([10]))[0], "a")
        self.assertEqual(r.find(bytes([80]))[0], "b")
        self.assertIsNone(r.find(bytes([45]))[0])

    def test_two_people_who_look_nearly_the_same_are_not_guessed(self):
        r = Returning(Angle(), same=.8)
        for key, angle in (("a", 0), ("b", 60)):  # cos 60 = 0.5, so two different people
            r.add(key, r.find(bytes([angle]))[2], ATTRS)
        self.assertIsNone(r.find(bytes([31]))[0])  # 0.857 like a and 0.875 like b
        r.margin = 0.
        self.assertEqual(r.find(bytes([31]))[0], "b")

    def test_a_person_who_was_stored_twice_is_still_found(self):
        r = Returning(Angle(), same=.8)
        for key, angle in (("a", 0), ("a again", 20)):  # alike, so not another person
            r.add(key, r.find(bytes([angle]))[2], ATTRS)
        self.assertIsNotNone(r.find(bytes([10]))[0])

    def test_the_latest_person_needs_a_closer_match(self):
        r = Returning(Angle())
        r.add("a", r.find(bytes([0]))[2], ATTRS)
        self.assertIsNone(r.find(bytes([35]))[0])  # 0.82, and a wrong match would lose a person
        self.assertEqual(r.find(bytes([30]))[0], "a")  # 0.87
        r.add("b", r.find(bytes([120]))[2], ATTRS)
        self.assertEqual(r.find(bytes([35]))[0], "a")  # somebody else was logged since, a match keeps the record

    def test_same_visit_needs_no_second_record(self):
        r = Returning(Angle())
        v = r.find(bytes([0]))[2]
        r.add("a", v, ATTRS)
        self.assertFalse(r.seen_again("a", v))
        r.add("b", r.find(bytes([90]))[2], ATTRS)
        self.assertTrue(r.seen_again("a", v))
        self.assertFalse(r.seen_again("a", v))

    def test_better_answer_is_used_later(self):
        r = Returning(Angle())
        r.add("a", r.find(bytes([0]))[2], ATTRS)
        r.improve("a", dict(ATTRS, glasses="present"))
        self.assertEqual(r.people["a"]["answer"]["glasses"], "present")
        r.improve("unknown", ATTRS)

    def play(self, angles, returning):
        """One person after the other, each at another place, so that every one is a new track."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"frame").write_bytes(b"x")
            source = ReplaySource(dict(stream_id="s", fps=.05, frames=[dict(t=i*.05, path="frame") for i in range(len(angles))]), root)
            n = iter(range(len(angles)))

            def detector(_):
                i = next(n)
                return [Detection((i*200, 0, i*200+50, 100), .9, bytes([angles[i]]))]

            client = MockVLM(answer=json.dumps(dict(people=[ATTRS])))
            count = run(source, detector, PersonGate(hits=1), client, root/"out", {}, serial=True, returning=returning)
            lines = [json.loads(x) for x in (root/"out/records.jsonl").read_text().splitlines()]
            return count, client.calls, lines

    def test_pipeline_reuses_the_answer(self):
        count, calls, lines = self.play([0, 90, 5, 92, 93], Returning(Angle()))
        self.assertEqual((count, calls), (4, 2))  # the last one is the same visit
        self.assertEqual([x.get("returned_from") for x in lines], [None, None, "track-000001", "track-000002"])
        self.assertEqual(lines[2]["attributes"], ATTRS)

    def test_dashboard_shows_people_who_come_back(self):
        import io

        from PIL import Image

        from src.group_live import GroupDashboard
        buffer = io.BytesIO()
        Image.new("RGB", (40, 80), "red").save(buffer, "JPEG")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"frame").write_bytes(buffer.getvalue())
            source = ReplaySource(dict(stream_id="s", fps=.05, frames=[dict(t=i*.05, path="frame") for i in range(4)]), root)
            n, looks = iter(range(4)), iter([0, 90, 5, 6])
            board = GroupDashboard(root, 20, "detector.onnx")
            run(source, lambda _: [Detection(((i := next(n))*50, 0, i*50+40, 80), .9, buffer.getvalue())], PersonGate(hits=1),
                MockVLM(answer=json.dumps(dict(people=[ATTRS]))), board.run_dir, {}, board, serial=True,
                returning=Returning(lambda _: Angle()(bytes([next(looks)]))))
            stats = json.loads((root/"pipeline_stats.json").read_text())
            self.assertEqual((stats["posted"], stats["returned"], stats["failures"]), (3, 2, 0))
            self.assertIn("back again", (root/"events.jsonl").read_text())

    def test_the_check_model_corrects_the_answer_that_is_reused(self):
        better = dict(ATTRS, upper_colour="blue")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"frame").write_bytes(b"image")
            source = ReplaySource(dict(stream_id="s", fps=.05, frames=[dict(t=i*.25, path="frame") for i in range(12)]), root)
            n, looks = iter(range(12)), iter([0, 90, 5])
            # somebody in frame 0, somebody else in frame 1, then nobody, and the first person again in frame 11
            boxes = {0: 0, 1: 300, 11: 600}

            def detector(_):
                i = next(n)
                return [Detection((boxes[i], 0, boxes[i]+40, 80), .9, b"crop")] if i in boxes else []

            check = MockVLM(answer=json.dumps(dict(people=[better])))
            run(source, detector, PersonGate(hits=1), MockVLM(answer=json.dumps(dict(people=[ATTRS]))), root/"out", {}, serial=True,
                returning=Returning(lambda _: Angle()(bytes([next(looks)]))), check=check)
            events = [json.loads(x) for x in (root/"out"/"events.jsonl").read_text().splitlines()]
            self.assertEqual(check.calls, 2)
            back = [e for e in events if e.get("status") == "returned"]
            self.assertEqual([e["people"][0]["upper_colour"] for e in back], ["blue"])
            self.assertEqual([e["source"] for e in events if e["kind"] == "refined"], ["check", "check"])

    def test_the_check_model_can_use_both_pictures(self):
        class Two(MockVLM):
            """Remembers the pictures it was asked about. Two answers become one with the colour of the first."""
            def __init__(self, colour):
                super().__init__(answer=json.dumps(dict(people=[dict(ATTRS, upper_colour=colour)])))
                self.pictures, self.pairs = [], 0

            def describe(self, jpeg):
                self.pictures.append(jpeg)
                return super().describe(jpeg)

            def combine(self, first, second):
                self.pairs += 1
                return first

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root/"frame").write_bytes(b"image")
            source = ReplaySource(dict(stream_id="s", fps=.05, frames=[dict(t=i*.25, path="frame") for i in range(12)]), root)
            n = iter(range(12))

            def detector(_):
                i = next(n)
                return [Detection((0, 0, 40, 80), .9, b"crop%d" % i)] if i < 4 else []

            fast, check = Two("red"), Two("blue")
            run(source, detector, PersonGate(hits=1), fast, root/"out", {}, serial=True, second_look=.5, check=check, check_two=True)
            events = [json.loads(x) for x in (root/"out"/"events.jsonl").read_text().splitlines()]
            self.assertEqual(len(check.pictures), 2)
            self.assertEqual(check.pictures, fast.pictures)
            last = [e for e in events if e["kind"] == "refined"][-1]
            self.assertEqual((last["source"], last["pictures"], check.pairs), ("check", 2, 1))
            self.assertEqual(last["people"][0]["upper_colour"], "blue")

    def test_off_by_default(self):
        self.assertEqual(self.play([0, 90, 5], None)[:2], (3, 3))


if __name__ == "__main__":
    unittest.main()
