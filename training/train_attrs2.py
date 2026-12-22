"""Multi-task attribute student: upper and lower colour (Market-1501 labels), glasses, bag, long coat, hat.

Colour labels come from Market-1501 attributes (hand annotated per identity). Glasses, bag and coat come from
PA-100K. Each sample only has labels for the heads its dataset covers, the rest are masked out of the loss.

  python training/train_attrs2.py --market /tmp/mk/Market-1501-v15.09.15 --attr /tmp/mk/market_attr.json \
      --pa /tmp/pa --out /tmp/attr2 --pa-n 30000 --epochs 6
"""
import argparse, io, json, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from PIL import Image

COL = ["black", "white", "grey", "brown", "red", "orange", "yellow", "green", "blue", "purple", "pink", "not_visible"]
NV = COL.index("not_visible")
UP = {"upblack": "black", "upwhite": "white", "upgray": "grey", "upred": "red", "upyellow": "yellow",
      "upgreen": "green", "upblue": "blue", "uppurple": "purple"}
DOWN = {"downblack": "black", "downwhite": "white", "downgray": "grey", "downpink": "pink", "downyellow": "yellow",
        "downgreen": "green", "downblue": "blue", "downpurple": "purple", "downbrown": "brown"}
BIN = ["glasses", "bag", "long_coat", "hat"]
H, W = 128, 64
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def market(root, attr_path, split, limit=None, seed=0):
    attr = json.loads(Path(attr_path).read_text())[split]
    ids = {i: k for k, i in enumerate(attr["ids"])}
    cols = attr["cols"]
    folder = root / ("bounding_box_train" if split == "train" else "bounding_box_test")
    files = sorted(folder.glob("*.jpg"))
    rng = np.random.default_rng(seed)
    if limit and limit < len(files):
        files = [files[i] for i in rng.choice(len(files), limit, replace=False)]
    X, up, dn, bi, bm = [], [], [], [], []
    for f in files:
        pid = f.name.split("_")[0]
        if pid not in ids:
            continue
        k = ids[pid]
        u = [c for a, c in UP.items() if cols[a][k] == 2]
        d = [c for a, c in DOWN.items() if cols[a][k] == 2]
        img = cv2.imread(str(f))
        if img is None:
            continue
        X.append(cv2.resize(img, (W, H)))
        up.append(COL.index(u[0]) if len(u) == 1 else -1)
        dn.append(COL.index(d[0]) if len(d) == 1 else -1)
        bag = max(cols["bag"][k], cols["backpack"][k], cols["handbag"][k]) == 2
        bi.append([-1, float(bag), -1, float(cols["hat"][k] == 2)])
    return np.stack(X), np.array(up), np.array(dn), np.array(bi, np.float32)


def pa100k(path, n, seed):
    df = pd.read_parquet(path)
    df = df.sample(min(n, len(df)), random_state=seed)
    X = np.stack([cv2.resize(cv2.cvtColor(np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB")), cv2.COLOR_RGB2BGR), (W, H))
                  for c in df["image"]])
    bag = df[["HandBag", "ShoulderBag", "Backpack"]].to_numpy().max(1)
    bi = np.stack([df["Glasses"], bag, df["LongCoat"], df["Hat"]], 1).astype(np.float32)
    return X, np.full(len(df), -1), np.full(len(df), -1), bi


def augment(x, up, dn, rng, allow_bust):
    """x: HxWx3 uint8 BGR. Returns augmented x and the (possibly changed) lower label."""
    if rng.random() < 0.5:
        x = x[:, ::-1]
    if allow_bust and rng.random() < 0.25:                       # head and shoulders box, no legs
        r = rng.uniform(0.40, 0.60)
        x = cv2.resize(np.ascontiguousarray(x[:int(H * r)]), (W, H))
        dn = NV
    elif rng.random() < 0.3:                                      # random crop, keep most of the body
        t, b = int(rng.integers(0, 10)), int(rng.integers(0, 10))
        l, r_ = int(rng.integers(0, 6)), int(rng.integers(0, 6))
        x = cv2.resize(np.ascontiguousarray(x[t:H - b, l:W - r_]), (W, H))
    if rng.random() < 0.5:                                        # low resolution
        s = rng.uniform(0.3, 0.8)
        x = cv2.resize(cv2.resize(np.ascontiguousarray(x), (max(8, int(W * s)), max(16, int(H * s))), interpolation=cv2.INTER_AREA),
                       (W, H), interpolation=cv2.INTER_LINEAR)
    x = x.astype(np.float32)
    x = (x - 128) * rng.uniform(0.7, 1.3) + 128 + rng.uniform(-30, 30)   # brightness and contrast, no hue change
    return np.clip(x, 0, 255).astype(np.uint8), dn


def to_tensor(x):
    x = cv2.cvtColor if False else x[..., ::-1]
    return torch.from_numpy(((x.astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2).copy())


class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        m = torchvision.models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
        self.features, self.pool = m.features, m.avgpool
        self.trunk = nn.Sequential(nn.Linear(576, 256), nn.Hardswish(), nn.Dropout(0.2))
        self.up, self.down, self.bin = nn.Linear(256, len(COL)), nn.Linear(256, len(COL)), nn.Linear(256, len(BIN))

    def forward(self, x):
        z = self.trunk(self.pool(self.features(x)).flatten(1))
        return self.up(z), self.down(z), self.bin(z)


def evaluate(net, X, up, dn, bi, bs=256):
    net.eval()
    outs = [[], [], []]
    with torch.no_grad():
        for i in range(0, len(X), bs):
            for o, t in zip(outs, net(to_tensor(X[i:i + bs]))):
                o.append(t)
    pu, pd_, pb = [torch.cat(o) for o in outs]
    res = {}
    for name, p, y in (("upper", pu, up), ("lower", pd_, dn)):
        m = y >= 0
        res[name] = round(float((p.argmax(1).numpy()[m] == y[m]).mean()), 4) if m.any() else None
    for k, n in enumerate(BIN):
        m = bi[:, k] >= 0
        if m.any():
            pr = torch.sigmoid(pb[:, k]).numpy()[m]
            res[n] = round(float(((pr >= .5) == (bi[m, k] > .5)).mean()), 4)
    return res, (pu.softmax(1).numpy(), pd_.softmax(1).numpy(), torch.sigmoid(pb).numpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", type=Path, default=Path("/tmp/mk/Market-1501-v15.09.15"))
    ap.add_argument("--attr", type=Path, default=Path("/tmp/mk/market_attr.json"))
    ap.add_argument("--pa", type=Path, default=Path("/tmp/pa"))
    ap.add_argument("--out", type=Path, default=Path("/tmp/attr2"))
    ap.add_argument("--pa-n", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads); torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    mx, mu, md, mb = market(args.market, args.attr, "train")
    tx, tu, td, tb = market(args.market, args.attr, "test", limit=4000, seed=1)
    px, pu, pd_, pb = pa100k(args.pa / "train.parquet", args.pa_n, 0)
    vx, vu, vd, vb = pa100k(args.pa / "val.parquet", 3000, 1)
    X = np.concatenate([mx, px]); U = np.concatenate([mu, pu]); D = np.concatenate([md, pd_]); B = np.concatenate([mb, pb])
    is_market = np.arange(len(X)) < len(mx)
    print(f"data market {len(mx)} pa {len(px)} test {len(tx)} in {time.time() - t0:.0f}s", flush=True)
    pos = np.array([(B[B[:, k] >= 0, k] == 0).sum() / max((B[B[:, k] >= 0, k] == 1).sum(), 1) for k in range(len(BIN))])
    pw = torch.tensor(np.clip(pos, 1, 6), dtype=torch.float32)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * (len(X) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    rng = np.random.default_rng(0)
    for ep in range(args.epochs):
        net.train()
        order = rng.permutation(len(X))
        for b in range(len(X) // args.bs):
            idx = order[b * args.bs:(b + 1) * args.bs]
            xs, ds = [], []
            for i in idx:
                x, d = augment(X[i], U[i], D[i], rng, bool(is_market[i]) and D[i] >= 0)
                xs.append(x); ds.append(d if is_market[i] else -1)
            xb = to_tensor(np.stack(xs))
            ub, db, bb = torch.from_numpy(U[idx]), torch.tensor(ds), torch.from_numpy(B[idx])
            lu, ld, lb = net(xb)
            loss = torch.zeros(())
            for lg, y in ((lu, ub), (ld, db)):
                if (y >= 0).any():
                    loss = loss + nn.functional.cross_entropy(lg[y >= 0], y[y >= 0], label_smoothing=0.05)
            for k in range(len(BIN)):
                m = bb[:, k] >= 0
                if m.any():
                    loss = loss + 0.5 * nn.functional.binary_cross_entropy_with_logits(lb[m, k], bb[m, k], pos_weight=pw[k])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            if b % 100 == 0:
                print(f"ep {ep} step {b}/{len(X) // args.bs} loss {loss.item():.3f} t {time.time() - t0:.0f}s", flush=True)
        r1, _ = evaluate(net, tx, tu, td, tb)
        r2, _ = evaluate(net, vx, vu, vd, vb)
        print("market_test", json.dumps(r1), "pa_val", json.dumps(r2), flush=True)
        torch.save(net.state_dict(), args.out / "attrs2.pt")
    json.dump(dict(cols=COL, bin=BIN, size=[H, W], market_test=r1, pa_val=r2, pa_n=len(px), epochs=args.epochs),
              open(args.out / "meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
