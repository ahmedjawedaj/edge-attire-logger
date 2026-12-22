"""Build the compact label table for the VLM fine-tune (training/kaggle_vlm_lora.py).

Targets are 5 short words, upper lower outerwear bag glasses, for example "red blue unk no yes".
Ground truth is used where a dataset has it (Market-1501 colours and bag, PA-100K glasses, bag and long coat).
Everything else comes from the shipped attribute ensemble (models/attrs2), which acts as the teacher.

  PYTHONPATH=. python training/build_vlm_labels.py --root /tmp/mk/Market-1501-v15.09.15 --attr /tmp/mk/market_attr.json \
      --pa /tmp/pa --models models/attrs2 --out /tmp/vlm_labels.json --pa-n 20000
"""
import argparse, base64, json, sys, zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import kaggle_kd as kd  # noqa: E402
from src.attr_model import AttrModel  # noqa: E402

COLV = ["black", "white", "grey", "brown", "red", "orange", "yellow", "green", "blue", "purple", "pink", "multi", "other", "unk", "nv"]
OUTV = ["none", "coat", "hoodie", "jacket", "other", "unk", "nv"]
YN = ["no", "yes", "unk"]
KD2V = {c: COLV.index(c) for c in kd.COL if c != "not_visible"} | {"not_visible": COLV.index("nv")}


def ch(i):
    return chr(ord("a") + i)


def label_rows(X, up, dn, bag, glasses, coat, model, th):
    rows = []
    for i in range(len(X)):
        pu, pd_, pb = model.run(np.ascontiguousarray(X[i][..., ::-1]))
        def colour(gt, p):
            if gt >= 0:
                return KD2V[kd.COL[gt]]
            t = int(p.argmax())
            if p[t] < .4:
                return COLV.index("unk")
            return KD2V[kd.COL[t]]
        def yn(gt, p, name):
            if gt >= 0:
                return int(gt > .5)
            hi, lo = th[name]["hi"], th[name]["lo"]
            return 1 if p >= hi else 0 if p <= lo else 2
        g = yn(glasses[i], pb[0], "glasses")
        b = yn(bag[i], pb[1], "bag")
        o = OUTV.index("coat") if coat[i] > .5 else OUTV.index("unk")
        rows.append(ch(colour(up[i], pu)) + ch(colour(dn[i], pd_)) + ch(o) + ch(b) + ch(g))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--attr", required=True)
    ap.add_argument("--pa", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pa-n", type=int, default=20000)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    attr = json.loads(Path(a.attr).read_text())
    for sp in attr.values():
        sp["cols"] = {n: [int(c) for c in v] if isinstance(v, str) else v for n, v in sp["cols"].items()}
    meta = json.loads((Path(a.models) / "meta.json").read_text())
    model = AttrModel(Path(a.models) / "attrs2_fp32.onnx", Path(a.models) / "meta.json")
    th = meta["thresholds"]
    root = Path(a.root)
    X, up, dn, bi = kd.market(root, attr, "train", limit=a.limit or None)
    files = sorted((root / "bounding_box_train").glob("*.jpg"))
    # market() drops files without attributes or that fail to load, so rebuild the kept list the same way
    ids = {i: k for k, i in enumerate(attr["train"]["ids"])}
    kept = [f.name for f in files if ids.get(f.name.split("_")[0]) is not None]
    if a.limit:
        kept = None
    assert kept is None or len(kept) == len(X), (len(kept), len(X))
    rows = label_rows(X, up, dn, bi[:, 1], np.full(len(X), -1.0), np.zeros(len(X)), model, th)
    out = {"market_names": kept, "market": rows}
    import pandas as pd
    df = pd.read_parquet(Path(a.pa) / "train.parquet")
    idx = np.random.default_rng(0).choice(len(df), min(a.pa_n, len(df)), replace=False)
    sub = df.iloc[idx]
    import io, cv2
    from PIL import Image
    PX = np.stack([cv2.resize(np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB")), (kd.W, kd.H)) for c in sub["image"]])
    bag = sub[["HandBag", "ShoulderBag", "Backpack"]].to_numpy().max(1).astype(float)
    glasses = sub["Glasses"].to_numpy().astype(float)
    coat = sub["LongCoat"].to_numpy().astype(float)
    n = len(PX)
    prow = label_rows(PX, np.full(n, -1), np.full(n, -1), bag, glasses, coat, model, th)
    out["pa_idx"] = [int(i) for i in idx]
    out["pa"] = prow
    blob = base64.b64encode(zlib.compress(json.dumps(out, separators=(",", ":")).encode(), 9)).decode()
    Path(a.out).write_text(blob)
    print("market", len(rows), "pa", len(prow), "blob bytes", len(blob))
    from collections import Counter
    for k in range(5):
        print(k, Counter(r[k] for r in rows + prow).most_common(6))


if __name__ == "__main__":
    main()
