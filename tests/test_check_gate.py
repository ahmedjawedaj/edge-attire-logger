"""The check model must be asked only for doubtful answers, the most doubtful first, and must not overrule a sure answer."""
import json
import random
import tempfile
import unittest
from pathlib import Path

from src.check_gate import FIELDS, CheckGate, tables
from src.frame_source import Frame
from src.group_replay import run
from src.person_gate import Detection, PersonGate
from src.short_vlm_client import ShortVLMClient, colour_probs, decide_joint
from training.fit_check_gate import fit, fitting_half, rising_steps


class Source:
    stats = type("S", (), {"busy_source_loss": 0})()

    def __init__(self, n):
        self.n = n

    def __iter__(self):
        for i in range(self.n):
            yield Frame(frame_id=f"f{i}", source_id="s", source_ts=i / 4, capture_mono=i / 4, wall_time="", width=200, height=100, data=b"0")


def gate(cut=.1, weight=.5):
    step = dict(edges=[.2, 1.], gain=[0., 1.], weight=weight)
    return CheckGate({f: dict(step) for f in FIELDS}, cut)


def answer(client, jpeg, colours, letters):
    words = [max(colours[k], key=colours[k].get) for k in ("upper", "lower")]
    p, extra = decide_joint(words, letters, None)
    return client._out(jpeg, 0, {"choices": [{"message": {"content": json.dumps({"people": [p]})}, "finish_reason": "stop"}],
                                 "extra": extra, "joint": {"words": words, "letters": letters, "colours": colours, "tall": True}}, None)


class Fake(ShortVLMClient):
    """The crop bytes name the answer. Every call is remembered."""
    def __init__(self, book):
        super().__init__(joint=True)
        self.book, self.calls = book, []

    def describe(self, jpeg):
        self.calls.append(jpeg)
        return answer(self, jpeg, *self.book[jpeg])


SURE = {"upper": {"red": .99, "blue": .01}, "lower": {"black": .97, "blue": .03}}
HALF = {"upper": {"red": .55, "blue": .45}, "lower": {"black": .97, "blue": .03}}
LOST = {"upper": {"red": .4, "blue": .35, "grey": .25}, "lower": {"black": .5, "blue": .5}}
BLUE = {"upper": {"blue": .9, "red": .1}, "lower": {"black": .97, "blue": .03}}


class Worth(unittest.TestCase):
    def test_only_doubtful_fields_add_worth(self):
        c, g = Fake({}), gate()
        worth = [g.worth(answer(c, b"", col, {"A": .99, "C": .01})["response"]) for col in (SURE, HALF, LOST)]
        self.assertEqual(worth, [0., 1., 2.])

    def test_answer_without_probabilities_is_checked(self):
        self.assertEqual(gate().worth({"choices": []}), float("inf"))
        self.assertEqual(gate().worth(None), float("inf"))

    def test_bad_file_is_refused(self):
        with self.assertRaises(ValueError):
            CheckGate({"upper": dict(edges=[1.], gain=[0.], weight=.5)}, 0)
        with self.assertRaises(ValueError):
            CheckGate({f: dict(edges=[1., .5], gain=[0., 0.], weight=.5) for f in FIELDS}, 0)


class Mix(unittest.TestCase):
    def test_sure_small_answer_survives_an_unsure_large_one(self):
        c = Fake({})
        small = answer(c, b"", SURE, {"C": .95, "A": .05})["response"]
        large = answer(c, b"", {"upper": {"blue": .6, "red": .4}, "lower": {"blue": .95, "black": .05}}, {"A": .6, "C": .4})["response"]
        p = json.loads(gate().mix(small, large)["choices"][0]["message"]["content"])["people"][0]
        self.assertEqual((p["upper_colour"], p["lower_colour"], p["glasses"]), ("red", "black", "present"))
        p = json.loads(gate(weight=1.).mix(small, large)["choices"][0]["message"]["content"])["people"][0]
        self.assertEqual((p["upper_colour"], p["lower_colour"], p["glasses"]), ("blue", "blue", "absent"))

    def test_colour_probabilities_keep_only_colour_words(self):
        token = lambda *t: {"top_logprobs": [{"token": k, "logprob": v} for k, v in t]}
        choice = {"logprobs": {"content": [token((" red", 0.), ("The", 0.)), token(("blue", 0.), (" grey", 0.)), token((" A", 0.))]}}
        self.assertEqual(colour_probs(choice), {"upper": {"red": 1.}, "lower": {"blue": .5, "grey": .5}})
        self.assertEqual(colour_probs({}), {})

    def test_tables_add_up(self):
        t = tables({"colours": SURE, "letters": {"A": .5, "B": .2, "C": .1, "I": .2}})
        for name in ("bag", "glasses", "outerwear"):
            self.assertAlmostEqual(sum(t[name].values()), 1.)
        self.assertAlmostEqual(t["outerwear"]["yes"], .2)


class Live(unittest.TestCase):
    def play(self, book, large, use):
        people = {k: Detection((60 * i, 0, 60 * i + 30, 100), .95, k) for i, k in enumerate(book)}
        fast, slow = Fake(book), Fake(large)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            run(Source(4), lambda jpeg: list(people.values()), PersonGate(max_wait=1e12), fast, out, {}, serial=True, check=slow, check_gate=use)
            return [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()], slow

    def test_sure_answers_are_skipped_and_the_worst_goes_first(self):
        book = {b"sure": (SURE, {"A": 1.}), b"half": (HALF, {"A": 1.}), b"lost": (LOST, {"A": 1.})}
        events, slow = self.play(book, {k: (BLUE, {"A": 1.}) for k in book}, gate())
        self.assertEqual(slow.calls, [b"lost", b"half"])
        self.assertEqual(len([e for e in events if e["kind"] == "check_skipped"]), 1)
        done = [e for e in events if e["kind"] == "refined"]
        self.assertEqual([e["worth"] for e in done], [2., 1.])
        self.assertEqual({e["people"][0]["upper_colour"] for e in done}, {"blue"})

    def test_without_a_gate_everybody_is_checked_in_order(self):
        book = {b"sure": (SURE, {"A": 1.}), b"lost": (LOST, {"A": 1.})}
        events, slow = self.play(book, {k: (BLUE, {"A": 1.}) for k in book}, None)
        self.assertEqual(slow.calls, [b"sure", b"lost"])
        self.assertFalse([e for e in events if e["kind"] == "check_skipped"])


class Fit(unittest.TestCase):
    def test_steps_never_fall(self):
        r = random.Random(0)
        d = [r.random() for _ in range(2000)]
        edges, gain = rising_steps(d, [float(r.random() < x) for x in d])
        self.assertEqual((edges, gain), (sorted(edges), sorted(gain)))
        self.assertLess(gain[0], .15)
        self.assertGreater(gain[-1], .85)

    def test_gate_learns_where_a_check_helps(self):
        r, small, large, labels = random.Random(1), {}, {}, []
        for i in range(1500):
            f, sure = f"{i}.jpg", r.random() < .6
            word = "red" if sure or r.random() < .4 else "blue"   # unsure small answers are often wrong, the large model is right
            table = lambda w, p: {w: p, "blue" if w == "red" else "red": 1 - p}
            rest = {k: {"yes": .01, "no": .99} for k in ("bag", "glasses", "outerwear")}
            small[f] = dict(upper=table(word, .98 if sure else .6), lower={"black": 1.}, **rest)
            large[f] = dict(upper=table("red", .9), lower={"black": 1.}, **rest)
            labels.append(dict(file=f, person=str(i), upper=["red"], lower=["black"], bag=0, glasses=0))
        g = fit(small, large, labels, .3)
        up = g["fields"]["upper"]
        self.assertAlmostEqual(up["gain"][0], 0., places=2)
        self.assertGreater(up["gain"][-1], .5)
        self.assertGreaterEqual(up["weight"], .2)
        self.assertEqual(g["pictures"], sum(fitting_half(str(i)) for i in range(1500)))
        CheckGate(g["fields"], g["cut"])


if __name__ == "__main__":
    unittest.main()
