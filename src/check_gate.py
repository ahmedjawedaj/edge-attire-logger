"""Decides which answers of the small model are worth a check by the large one, and mixes the two answers.

A check covers the whole picture and costs several seconds and many joules, but most answers of the small model are right.
For every field the gate knows how much a check has helped at that level of doubt (fitted on labelled public pictures, see
training/fit_check_gate.py). The worth of a check is the sum over the fields. Below `cut` the picture is not checked at all,
and waiting pictures are checked in the order of their worth. When a check was made, both probability tables are averaged
with one weight per field, so a sure answer of the small model is not thrown away for an unsure one of the large model.
"""
import json
from bisect import bisect_left
from pathlib import Path

from .short_vlm_client import JOINT, decide_joint

FIELDS = ("upper", "lower", "bag", "glasses", "outerwear")


def tables(joint):
    """One probability table per field from the three answer positions."""
    letters = joint["letters"]
    yes = {name: sum(p for c, p in letters.items() if JOINT[c][i]) for i, name in ((1, "bag"), (2, "glasses"))}
    coat = sum(p for c, p in letters.items() if JOINT[c][0] != "none")
    pair = {**yes, "outerwear": coat}
    return {**joint["colours"], **{k: {"yes": v, "no": 1 - v} for k, v in pair.items()}}


class CheckGate:
    def __init__(self, fields, cut):
        """fields: per field `edges` (upper ends of the doubt steps), `gain` (one per step) and `weight` of the large model."""
        missing = set(FIELDS) - set(fields)
        if missing:
            raise ValueError(f"the gate file has no values for {sorted(missing)}")
        for name, f in fields.items():
            if len(f["edges"]) != len(f["gain"]) or list(f["edges"]) != sorted(f["edges"]) or not 0 <= f["weight"] <= 1:
                raise ValueError(f"bad gate values for {name}")
        self.fields, self.cut = fields, cut

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(d["fields"], d["cut"])

    def worth(self, response):
        """Expected number of corrected fields if this answer is checked. An answer without probabilities is always checked."""
        joint = (response or {}).get("joint") or {}
        if not joint.get("colours"):
            return float("inf")
        total = 0.0
        for name, table in tables(joint).items():
            f = self.fields[name]
            doubt = 1 - max(table.values(), default=0.0)
            total += f["gain"][min(bisect_left(f["edges"], doubt), len(f["gain"]) - 1)]
        return total

    def mix(self, small, large, thr=None):
        """The large model's response with the averaged answer of both."""
        a, b = small["joint"], large["joint"]
        if not (a.get("colours") and b.get("colours")):
            return large
        words, colours = [], {}
        for name in ("upper", "lower"):
            w, x, y = self.fields[name]["weight"], a["colours"][name], b["colours"][name]
            colours[name] = {c: (1 - w) * x.get(c, 0.0) + w * y.get(c, 0.0) for c in {*x, *y}}
            words.append(max(colours[name], key=colours[name].get))
        # bag, glasses, hat and outerwear share one answer position, each is read with its own weight
        person, extra = None, None
        for name in ("bag", "glasses", "outerwear"):
            w = self.fields[name]["weight"]
            letters = {c: (1 - w) * a["letters"].get(c, 0.0) + w * b["letters"].get(c, 0.0) for c in {*a["letters"], *b["letters"]}}
            one, more = decide_joint(words, letters, thr)
            if person is None:
                person, extra = one, more
            person[name] = one[name]
        joint = {**b, "words": words, "colours": colours}
        return {**large, "choices": [{"message": {"content": json.dumps({"people": [person]})}, "finish_reason": "stop"}],
                "extra": extra, "joint": joint}

