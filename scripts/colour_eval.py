"""Accuracy of the pixel colour reader on the hand-labelled crops in data/colour_eval.

Each label lists every colour name that is an acceptable answer (a dark navy top may be called blue or
black). lower is a list, "nv" (must be not_visible) or null (not scored)."""
import argparse
import json
from pathlib import Path

import cv2

from src.fast_colour import clothing_colours

ROOT = Path(__file__).resolve().parents[1] / "data" / "colour_eval"


def evaluate(verbose=False, attrs=None):
    reader = None
    if attrs:
        from src.fast_describe import make_fast_client
        client = make_fast_client(attrs)

        def reader(img):
            ok, jpg = cv2.imencode(".jpg", img)
            content = client.describe(jpg.tobytes())["response"]["choices"][0]["message"]["content"]
            return json.loads(content)["people"][0]
    labels = json.loads((ROOT / "labels.json").read_text())
    score = {"upper": [0, 0], "lower": [0, 0]}
    for item in labels:
        img = cv2.imread(str(ROOT / "crops" / item["file"]))
        h, w = img.shape[:2]
        got = reader(img) if reader else clothing_colours(img, (0, 0, w, h))
        for part, key in (("upper", "upper_colour"), ("lower", "lower_colour")):
            want = item[part]
            if want is None:
                continue
            ok = got[key] == "not_visible" if want == "nv" else got[key] in want
            score[part][0] += ok
            score[part][1] += 1
            if verbose and not ok:
                print(f"  {item['file']:20s} {part}: got {got[key]}, wanted {want}")
    return {k: round(v[0] / v[1], 3) for k, v in score.items()} | {"n": {k: v[1] for k, v in score.items()}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--attrs", help="score the full fast client with the student in this folder")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    print(json.dumps(evaluate(verbose=not a.quiet, attrs=a.attrs)))
