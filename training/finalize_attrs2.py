"""Export the student to ONNX, pick present/absent thresholds on PA-100K val, report precision on PA-100K test.

  PYTHONPATH=. python training/finalize_attrs2.py --ckpt /tmp/attr2 --out models/attrs2
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_attrs2 import BIN, COL, H, W, Net, evaluate, pa100k

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", type=Path, default=Path("/tmp/attr2"))
ap.add_argument("--out", type=Path, default=Path("models/attrs2"))
ap.add_argument("--pa", type=Path, default=Path("/tmp/pa"))
ap.add_argument("--ens", type=Path, default=None, help="second checkpoint dir: average the two students into one ONNX")
args = ap.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
net = Net(pretrained=False); net.load_state_dict(torch.load(args.ckpt / "attrs2.pt", map_location="cpu")); net.eval()


class Ens(torch.nn.Module):
    """Mean of the probabilities of two students. Colours come out as log-probabilities (softmax gives the mean back),
    the binary heads as the logit of the mean probability, so the runtime code does not change."""
    def __init__(self, a, b):
        super().__init__(); self.a, self.b = a, b

    def forward(self, x):
        oa, ob = self.a(x), self.b(x)
        lp = lambda u, v: torch.log((u.softmax(1) + v.softmax(1)) / 2 + 1e-9)
        pb = (oa[2].sigmoid() + ob[2].sigmoid()) / 2
        return lp(oa[0], ob[0]), lp(oa[1], ob[1]), torch.log(pb + 1e-9) - torch.log(1 - pb + 1e-9)


if args.ens:
    net2 = Net(pretrained=False); net2.load_state_dict(torch.load(args.ens / "attrs2.pt", map_location="cpu")); net2.eval()
    net = Ens(net, net2).eval()
torch.onnx.export(net, torch.zeros(1, 3, H, W), str(args.out / "attrs2_fp32.onnx"), input_names=["x"],
                  output_names=["up", "down", "bin"], opset_version=13, dynamo=False)
vx, vu, vd, vb = pa100k(args.pa / "val.parquet", 6000, 11)
tx, tu, td, tb = pa100k(args.pa / "test.parquet", 6000, 12)
_, (_, _, pv) = evaluate(net, vx, vu, vd, vb); _, (_, _, pt) = evaluate(net, tx, tu, td, tb)
th, report = {}, {}
for k, name in enumerate(BIN):
    yv, yt = vb[:, k] > .5, tb[:, k] > .5
    hi = lo = None
    need_hi = 0.7 if name == "glasses" else 0.85
    for t in np.arange(0.3, 0.97, 0.025):
        sel = pv[:, k] >= t
        if sel.sum() >= 25 and yv[sel].mean() >= need_hi:
            hi = round(float(t), 3); break
    for t in np.arange(0.6, 0.03, -0.025):
        sel = pv[:, k] <= t
        if sel.sum() >= 25 and (~yv[sel]).mean() >= 0.92:
            lo = round(float(t), 3); break
    row = dict(base_rate=round(float(yt.mean()), 3), hi=hi, lo=lo)
    if hi is not None:
        s = pt[:, k] >= hi; row["present"] = dict(share=round(float(s.mean()), 3), precision=round(float(yt[s].mean()), 3) if s.any() else None)
    if lo is not None:
        s = pt[:, k] <= lo; row["absent"] = dict(share=round(float(s.mean()), 3), precision=round(float((~yt[s]).mean()), 3) if s.any() else None)
    th[name], report[name] = dict(hi=hi, lo=lo), row
meta = dict(cols=COL, bin=BIN, size=[H, W], thresholds=th, pa100k_test=report, conf_min=0.5,
            market_test=json.loads((args.ckpt / "meta.json").read_text())["market_test"])
(args.out / "meta.json").write_text(json.dumps(meta, indent=1))
print(json.dumps(report, indent=1)); print({p.name: p.stat().st_size for p in args.out.iterdir()})
