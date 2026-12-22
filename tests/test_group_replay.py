import json
import tempfile
import unittest
from pathlib import Path

from src.frame_source import ReplaySource
from src.group_replay import run
from src.person_gate import Detection, PersonGate
from src.vlm_client import MockVLM


def person(x, score=.95):
    return Detection((x, 0, x+30, 100), score, bytes([x]))


class GateTests(unittest.TestCase):
    def test_crossing_and_gap(self):
        gate = PersonGate()
        gate.update(0, [person(0), person(45)])
        events, _, _ = gate.update(.2, [person(35), person(10)])
        self.assertEqual([(e.track_id, e.detection.box[0]) for e in events], [(2,35), (1,10)])
        gate.update(.4, [])
        self.assertFalse(gate.update(.6, [person(15), person(30)])[0])
        self.assertFalse(gate.update(.8, [person(5), person(40)])[0])
        gate.update(2, [person(5)])
        self.assertEqual(gate.update(2.2, [person(5)])[0][0].track_id, 3)

    def test_low_score_and_deadline(self):
        gate = PersonGate(capacity=1, hits=1)
        events, drops, depth = gate.update(0, [person(0), person(55), person(100, .4)])
        self.assertEqual((len(events), depth), (2, 1))
        self.assertEqual(drops, [("overflow", events[0])])
        self.assertEqual(gate.take(1), (None, [("expired", events[1])], 0))

    def test_replay(self):
        attrs = dict(upper_colour="red", lower_colour="unknown", outerwear="none",
                     bag="present", glasses="not_visible")
        for people, expected in [([attrs], 2), ([attrs, attrs], 0), ([{}], 0), ([], 0)]:
            with self.subTest(people=people), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root/"frame").write_bytes(b"fixture")
                source = ReplaySource(dict(stream_id="demo", fps=1,
                    frames=[dict(t=t, path="frame") for t in (0, .01)]), root)
                client = MockVLM(answer=json.dumps(dict(people=people)))
                count = run(source, lambda jpeg: [person(1), person(52)], PersonGate(),
                            client, root/"out", {})
                self.assertEqual((client.calls, count), (2, expected))
                jobs = list(map(json.loads, (root/"out/jobs.jsonl").read_text().splitlines()))
                self.assertEqual([j["track_id"] for j in jobs], [1, 2])
                self.assertEqual([(root/"out"/j["crop_path"]).read_bytes() for j in jobs],
                                 [bytes([1]), bytes([52])])


class AuditTests(unittest.TestCase):
    def test_one_detection_cannot_cover_two_overlapping_people(self):
        from scripts.group_stress import audit
        data = ([(0, {"a": (0, 0, 30, 100), "b": (2, 0, 32, 100)}, [person(0)])], 1, 25)
        result = audit(Path("demo.mpg"), 1, data, .35)
        self.assertEqual((result["precision"], result["recall"]), (1., .5))
        self.assertEqual(result["all_matched"], 0)
        self.assertEqual(result["missed_overlapping"], 1)
        empty = audit(Path("demo.mpg"), 1, data, .99)
        self.assertIsNone(empty["precision"])
        self.assertEqual(empty["recall"], 0.)

    def test_cached_prompt_elides_images(self):
        from src.vlm_client import VLMClient
        client = VLMClient("http://127.0.0.1:8080", "JSON", 128, 1,
                           cache_prompt=True, system_prompt="schema")
        client.cancel()
        request = client.describe([b"abc", b"def"])["request"]
        self.assertNotIn("base64", json.dumps(request))
        self.assertEqual(request["messages"][0]["content"], "schema")
