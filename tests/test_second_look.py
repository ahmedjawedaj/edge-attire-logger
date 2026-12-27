"""A second look may improve an answer, but it must never delay or lose a person's first answer."""
import json
import tempfile
import unittest
from pathlib import Path

from src.frame_source import Frame
from src.group_replay import run
from src.person_gate import Detection, PersonGate
from src.short_vlm_client import ShortVLMClient, decide_joint


def person(x, jpeg):
    return Detection((x, 0, x + 30, 100), .95, jpeg)


class FakeClient(ShortVLMClient):
    """Answers from the crop bytes, so the test can see which crop was sent."""
    LETTERS = {b"far": {"A": 1.0}, b"near": {"C": 1.0}}

    def describe(self, jpeg):
        letters, words = self.LETTERS[jpeg], ["grey", "blue"] if jpeg == b"far" else ["white", "black"]
        p, extra = decide_joint(words, letters, self.thr)
        return self._out(jpeg, 0, {"choices": [{"message": {"content": json.dumps({"people": [p]})}, "finish_reason": "stop"}],
                                   "extra": extra, "joint": {"words": words, "letters": letters, "tall": True}}, None)


class Source:
    stats = type("S", (), {"busy_source_loss": 0})()

    def __init__(self, n):
        self.n = n

    def __iter__(self):
        for i in range(self.n):
            yield Frame(frame_id=f"f{i}", source_id="s", source_ts=i / 4, capture_mono=i / 4, wall_time="",
                        width=200, height=100, data=str(i).encode())


def play(frames, second_look=.5, **options):
    """frames: the people in each frame. Returns the events of the run and the number of records."""
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out"
        client = FakeClient(joint=True, thresholds={"glasses": .2})
        n = run(Source(len(frames)), lambda jpeg: frames[int(jpeg)], PersonGate(max_wait=1e12), client, out, {},
                serial=True, second_look=second_look, **options)
        return [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()], n


class SecondLook(unittest.TestCase):
    def test_glasses_seen_closer_are_added_and_colours_stay(self):
        events, n = play([[person(0, b"far")]] * 2 + [[person(0, b"near")]] * 4)
        refined = [e for e in events if e["kind"] == "refined"]
        self.assertEqual((n, len(refined)), (1, 1))  # one record, one second look, not one per frame
        self.assertEqual(next(e for e in events if e["kind"] == "result")["people"][0]["glasses"], "absent")
        p = refined[0]["people"][0]
        self.assertEqual((p["glasses"], p["upper_colour"], p["lower_colour"]), ("present", "grey", "blue"))
        self.assertGreaterEqual(refined[0]["look_gap_s"], .5)

    def test_new_person_goes_first(self):
        a, b = person(0, b"near"), person(100, b"far")
        events, _ = play([[a], [a], [a], [a, b], [a, b], [a, b], [a, b], [a, b]])
        kinds = [(e["kind"], e["job_id"][-1]) for e in events if e["kind"] in ("result", "refined")]
        self.assertEqual(kinds, [("result", "1"), ("result", "2"), ("refined", "1"), ("refined", "2")])

    def test_no_second_look_in_a_crowd(self):
        crowd = [person(x, b"near") for x in (0, 60, 120)]
        events, n = play([crowd] * 9)
        self.assertEqual((n, [e for e in events if e["kind"] == "refined"]), (3, []))

    def test_crowd_mode_logs_everybody_once(self):
        crowd = [person(x, b"near") for x in (0, 60, 120)]
        with tempfile.TemporaryDirectory() as td:
            client = FakeClient(joint=True, thresholds={"glasses": .2})
            n = run(Source(9), lambda jpeg: crowd, PersonGate(max_wait=1e12), client, Path(td) / "out", {}, serial=True, second_look=.5, crowd=3)
            self.assertEqual(n, 3)

    def test_no_second_look_when_it_is_too_late(self):
        crowd = [person(x, b"near") for x in (0, 60, 120)]
        self.assertFalse([e for e in play([crowd] * 18 + [crowd[:1]] * 4)[0] if e["kind"] == "refined"])
        self.assertTrue([e for e in play([crowd] * 6 + [crowd[:1]] * 4)[0] if e["kind"] == "refined"])

    def test_person_who_left_keeps_the_first_answer(self):
        events, n = play([[person(0, b"far")]] * 2 + [[]] * 4)
        self.assertEqual((n, [e for e in events if e["kind"] == "refined"]), (1, []))

    def test_three_looks_keep_their_distance_and_end(self):
        events, n = play([[person(0, b"far")]] * 2 + [[person(0, b"near")]] * 12, max_looks=3)
        refined = [e for e in events if e["kind"] == "refined"]
        self.assertEqual((n, len(refined)), (1, 2))  # one record, the second and the third look, then no more
        self.assertGreaterEqual(refined[1]["look_gap_s"] - refined[0]["look_gap_s"], .5)

    def test_all_looks_count_the_same(self):
        client = FakeClient(joint=True, thresholds={"glasses": .5}, mean_colours=True)
        look = lambda p: {"joint": {"words": ["black" if p > .5 else "blue", "grey"], "letters": {"A": 1 - p, "C": p}, "tall": True,
                                    "colours": {"upper": {"black": p, "blue": 1 - p}, "lower": {"grey": 1.}}}}
        three = client.combine(client.combine(look(.9), look(.3)), look(.0))
        self.assertAlmostEqual(three["joint"]["letters"]["C"], .4)
        self.assertAlmostEqual(three["joint"]["colours"]["upper"]["black"], .4)
        self.assertEqual(json.loads(three["choices"][0]["message"]["content"])["people"][0]["upper_colour"], "blue")
        client.mean_colours = False
        first = client.combine(look(.9), look(.0))
        self.assertEqual(json.loads(first["choices"][0]["message"]["content"])["people"][0]["upper_colour"], "black")

    def test_off_by_default(self):
        events, _ = play([[person(0, b"near")]] * 6, second_look=0.)
        self.assertFalse([e for e in events if e["kind"] == "refined"])

    def test_mean_of_both_looks_can_also_remove_a_false_alarm(self):
        client = FakeClient(joint=True, thresholds={"glasses": .2})
        look = lambda p: {"joint": {"words": ["grey", "blue"], "letters": {"A": 1 - p, "C": p}, "tall": True}}
        read = lambda r: json.loads(r["choices"][0]["message"]["content"])["people"][0]["glasses"]
        self.assertEqual(read(client.combine(look(.3), look(.02))), "absent")
        self.assertEqual(read(client.combine(look(.3), look(.2))), "present")


if __name__ == "__main__":
    unittest.main()
