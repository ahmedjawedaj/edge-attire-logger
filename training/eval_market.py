"""Large-sample colour check on Market-1501 test crops: pixel reader vs student vs hybrid.

Market labels one colour per body half, from a fixed list (upper has no brown, orange or pink, lower has no red or
orange). A prediction of a colour the dataset cannot label counts as wrong, so these numbers are a floor.
"""
import sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_attrs2 import COL, NV, Net, market, to_tensor, H, W
from src.fast_colour import clothing_colours

root = Path("/tmp/mk/Market-1501-v15.09.15")
X, up, dn, _ = market(root, "/tmp/mk/market_attr.json", "test", limit=int(sys.argv[2]) if len(sys.argv) > 2 else 1500, seed=7)
net = Net(pretrained=False); net.load_state_dict(torch.load(sys.argv[1], map_location="cpu")); net.eval()
with torch.no_grad():
    outs = [net(to_tensor(X[i:i + 256])) for i in range(0, len(X), 256)]
pu = torch.cat([o[0] for o in outs]).softmax(1).numpy(); pd_ = torch.cat([o[1] for o in outs]).softmax(1).numpy()
pix = [clothing_colours(x, (0, 0, W, H)) for x in X]
name = lambda p: COL[int(p.argmax())]
def acc(pred, y):
    m = y >= 0
    return round(float(np.mean([(COL.index(p) if p in COL else -9) == t for p, t in zip(np.array(pred, dtype=object)[m], y[m])])), 3)
print("n", len(X), "labelled up", int((up >= 0).sum()), "down", int((dn >= 0).sum()))
print("pixel   upper", acc([p["upper_colour"] for p in pix], up), "lower", acc([p["lower_colour"] for p in pix], dn))
print("student upper", acc([name(p) for p in pu], up), "lower", acc([name(p[:NV]) for p in pd_], dn))
for tau in (0.5, 0.6, 0.7, 0.8):
    hu = [name(p) if p.max() >= tau else x["upper_colour"] for p, x in zip(pu, pix)]
    hd = [name(p[:NV]) if p[:NV].max() >= tau else x["lower_colour"] for p, x in zip(pd_, pix)]
    print(f"hybrid {tau} upper", acc(hu, up), "lower", acc(hd, dn))
