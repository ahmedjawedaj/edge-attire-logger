"""Compare the student, the pixel reader and a hybrid on the hand-labelled crops (data/colour_eval)."""
import json, sys
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_attrs2 import COL, NV, Net, to_tensor, H, W
from src.fast_colour import clothing_colours

root = Path("data/colour_eval")
labels = json.loads((root / "labels.json").read_text())
net = Net(pretrained=False); net.load_state_dict(torch.load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/attr2/attrs2.pt", map_location="cpu")); net.eval()
rows = []
for it in labels:
    img = cv2.imread(str(root / "crops" / it["file"]))
    h, w = img.shape[:2]
    with torch.no_grad():
        up, dn, _ = net(to_tensor(cv2.resize(img, (W, H))[None]))
    pu, pd_ = up.softmax(1)[0].numpy(), dn.softmax(1)[0].numpy()
    pix = clothing_colours(img, (0, 0, w, h))
    rows.append((it, pu, pd_, pix, h / w))

def ok(want, got):
    return got == "not_visible" if want == "nv" else got in want

def score(pick_up, pick_dn):
    s = {"upper": [0, 0], "lower": [0, 0]}
    for it, pu, pd_, pix, ratio in rows:
        for part, pick in (("upper", pick_up), ("lower", pick_dn)):
            if it[part] is None: continue
            s[part][0] += ok(it[part], pick(pu if part == "upper" else pd_, pix, ratio)); s[part][1] += 1
    return {k: round(v[0] / v[1], 3) for k, v in s.items()}

name = lambda p: COL[int(p.argmax())]
print("pixel     ", score(lambda p, x, r: x["upper_colour"], lambda p, x, r: x["lower_colour"]))
print("student   ", score(lambda p, x, r: name(p), lambda p, x, r: "not_visible" if r < 1.25 else name(p[:NV])))
for tau in (0.4, 0.5, 0.6, 0.7, 0.8):
    up = lambda p, x, r, t=tau: name(p) if p.max() >= t and name(p) != "not_visible" else x["upper_colour"]
    dn = lambda p, x, r, t=tau: "not_visible" if r < 1.25 else (name(p[:NV]) if p[:NV].max() >= t else x["lower_colour"])
    print(f"hybrid {tau}", score(up, dn))
