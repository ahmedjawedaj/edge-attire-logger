"""Turn the v1 VLM label blob (5 words) into v2 (6 words: upper lower outerwear bag glasses hat).

v1 had almost no outerwear labels and no accessory field. v2 changes two things.
Outerwear: short sleeves only (Market up==1, PA ShortSleeve and not LongSleeve) means none, PA LongCoat means coat,
everything else stays unk. Hat: Market hat==2 and PA Hat are yes, otherwise no.

  python training/build_vlm_labels_v2.py --v1 /tmp/vlm_labels.b64 --attr /tmp/mk/market_attr.json \
      --pa /tmp/pa/train.parquet --out /tmp/vlm_labels_v2.b64
"""
import argparse, base64, json, zlib
from collections import Counter
from pathlib import Path

import numpy as np

OUTV = ["none", "coat", "hoodie", "jacket", "other", "unk", "nv"]
YN = ["no", "yes", "unk"]


def ch(i):
    return chr(ord("a") + i)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v1", required=True)
    ap.add_argument("--attr", required=True)
    ap.add_argument("--pa", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v1 = json.loads(zlib.decompress(base64.b64decode(Path(a.v1).read_text())))
    attr = json.loads(Path(a.attr).read_text())["train"]
    cols = {n: [int(c) for c in v] if isinstance(v, str) else v for n, v in attr["cols"].items()}
    ids = {i: k for k, i in enumerate(attr["ids"])}
    none, coat, unk = (ch(OUTV.index(x)) for x in ("none", "coat", "unk"))
    market = []
    for name, row in zip(v1["market_names"], v1["market"]):
        k = ids[name.split("_")[0]]
        outer = none if cols["up"][k] == 1 else unk
        hat = ch(1 if cols["hat"][k] == 2 else 0)
        market.append(row[0] + row[1] + outer + row[3] + row[4] + hat)
    import pandas as pd
    df = pd.read_parquet(a.pa).iloc[v1["pa_idx"]]
    lc, sh, lg, ht = (df[c].to_numpy().astype(float) for c in ("LongCoat", "ShortSleeve", "LongSleeve", "Hat"))
    pa = []
    for row, c, s, l, h in zip(v1["pa"], lc, sh, lg, ht):
        outer = coat if c > .5 else none if s > .5 and l < .5 else unk
        pa.append(row[0] + row[1] + outer + row[3] + row[4] + ch(int(h > .5)))
    out = {"market": market, "pa_idx": v1["pa_idx"], "pa": pa}
    Path(a.out).write_text(base64.b64encode(zlib.compress(json.dumps(out, separators=(",", ":")).encode(), 9)).decode())
    for k, name in enumerate(["upper", "lower", "outerwear", "bag", "glasses", "hat"]):
        print(name, Counter(r[k] for r in market + pa).most_common(6))


if __name__ == "__main__":
    main()
