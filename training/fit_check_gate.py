"""python training/fit_check_gate.py SMALL.jsonl LARGE.jsonl LABELS.json OUT.json --share .4

Fits src/check_gate.py on labelled pictures that both models have answered. An answer line is
{"file": name, "p": [{colour word: probability}, {colour word: probability}, {letter: probability}]}, a label is
{"file": name, "person": id, "upper": [words], "lower": [words], "bag": 0 or 1, "glasses": 0 or 1}.
Only half of the people are used, chosen by a hash of the id, so that the other half can test the result.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.check_gate import FIELDS, tables  # noqa: E402

LABELLED = FIELDS[:4]  # the public labels have no outerwear, it gets the mean of the others


def fitting_half(person):
    return int(hashlib.md5(("cal" + person).encode()).hexdigest(), 16) % 2 == 0


def rising_steps(doubt, value, bins=20):
    """Step function that never falls, fitted on groups of equal size (pool adjacent violators)."""
    order = np.argsort(doubt)
    steps = []
    for v, d in zip(np.array_split(np.asarray(value, float)[order], bins), np.array_split(np.asarray(doubt)[order], bins)):
        if len(v) == 0:
            continue
        steps.append([v.mean(), len(v), d[-1]])
        while len(steps) > 1 and steps[-2][0] > steps[-1][0]:
            (a, n, _), (b, m, edge) = steps[-2], steps.pop()
            steps[-1] = [(a * n + b * m) / (n + m), n + m, edge]
    return [float(s[2]) for s in steps], [float(s[0]) for s in steps]


def read(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        d = json.loads(line)
        upper, lower, letters = d["p"]
        total = sum(letters.values()) or 1
        norm = lambda t: {k: v / (sum(t.values()) or 1) for k, v in t.items()}
        out[d["file"]] = tables({"colours": {"upper": norm(upper), "lower": norm(lower)}, "letters": {k: v / total for k, v in letters.items()}})
    return out


def right(word, label, field):
    return word in label[field] if field in ("upper", "lower") else (word == "yes") == bool(label[field])


def fit(small, large, labels, share):
    labels = [g for g in labels if g["file"] in small and g["file"] in large and fitting_half(g["person"])]
    if len(labels) < 200:
        raise ValueError(f"only {len(labels)} labelled pictures to fit on")
    best = lambda t: max(t, key=t.get)
    fields, worth = {}, np.zeros(len(labels))
    for f in LABELLED:
        a, b = [small[g["file"]][f] for g in labels], [large[g["file"]][f] for g in labels]
        x, y = np.array([right(best(t), g, f) for t, g in zip(a, labels)]), np.array([right(best(t), g, f) for t, g in zip(b, labels)])
        doubt = np.array([1 - max(t.values()) for t in a])
        edges, gain = rising_steps(doubt, y.astype(float) - x)
        weights = np.linspace(0, 1, 21)
        score = [np.mean([right(best({k: (1 - w) * p.get(k, 0) + w * q.get(k, 0) for k in {*p, *q}}), g, f)
                          for p, q, g in zip(a, b, labels)]) for w in weights]
        fields[f] = dict(edges=edges, gain=gain, weight=float(weights[int(np.argmax(score))]))
        worth += np.array(gain)[np.minimum(np.searchsorted(edges, doubt), len(gain) - 1)]
    grid = np.linspace(0, 1, 41)[1:]
    mean = np.mean([[fields[f]["gain"][min(int(np.searchsorted(fields[f]["edges"], d)), len(fields[f]["gain"]) - 1)] for d in grid]
                    for f in LABELLED], 0)
    fields["outerwear"] = dict(edges=grid.tolist(), gain=mean.tolist(), weight=float(np.mean([fields[f]["weight"] for f in LABELLED])))
    return dict(fields=fields, cut=float(np.quantile(worth, 1 - share)), pictures=len(labels), share=share)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("small", "large", "labels", "out"):
        ap.add_argument(name)
    ap.add_argument("--share", type=float, default=.4, help="share of the fitting pictures that gets a check")
    args = ap.parse_args()
    result = fit(read(args.small), read(args.large), json.loads(Path(args.labels).read_text()), args.share)
    Path(args.out).write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k != "fields"}, {f: v["weight"] for f, v in result["fields"].items()})
