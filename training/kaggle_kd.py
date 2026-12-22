"""Knowledge distillation for the EdgeLog attribute student, written to run in one go on a Kaggle or Colab GPU.

Teacher: ResNet-50, ImageNet weights, trained on Market-1501 (colours, bag, hat) and PA-100K (glasses, bag, coat, hat).
Student: the same MobileNetV3-small `Net` as training/train_attrs2.py, trained on the hard labels plus the specification's soft
predictions. The teacher also labels the PA-100K images with colours, which have no colour labels of their own.

  python kaggle_kd.py --out /kaggle/working        (needs internet for Hugging Face, GitHub and download.pytorch.org)
  python kaggle_kd.py --smoke                      (tiny CPU run to check the code)
Writes student_kd.pt, teacher.pt and results.json to --out.
"""
import argparse, io, json, tarfile, time, urllib.request
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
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
ATTR_BLOB = ""  # filled by training/build_kaggle_script.py so the script is a single paste
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


# ---------------------------------------------------------------- data
def fetch(work):
    from huggingface_hub import hf_hub_download
    mk = Path(hf_hub_download("Lekim89/market1501", "Market-1501-v15.09.15.tar.gz", repo_type="dataset", local_dir=work))
    root = work / "Market-1501-v15.09.15"
    if not root.exists():
        with tarfile.open(mk) as t:
            t.extractall(work)
    attr_path = work / "market_attr.json"
    if not attr_path.exists():
        import base64, zlib
        attr_path.write_bytes(zlib.decompress(base64.b64decode(ATTR_BLOB)))
    attr = json.loads(attr_path.read_text())
    for sp in attr.values():  # compact form: each column is a string of digits
        sp["cols"] = {n: [int(c) for c in v] if isinstance(v, str) else v for n, v in sp["cols"].items()}
    pa = {s: hf_hub_download("tuandunghcmut/PA-100K", f"data/{s}-00000-of-00001.parquet", repo_type="dataset", local_dir=work)
          for s in ("train", "val", "test")}
    return root, attr, pa


def market(root, attr, split, limit=None, seed=0):
    a = attr[split]
    ids = {i: k for k, i in enumerate(a["ids"])}
    cols = a["cols"]
    files = sorted((root / ("bounding_box_train" if split == "train" else "bounding_box_test")).glob("*.jpg"))
    if limit and limit < len(files):
        files = [files[i] for i in np.random.default_rng(seed).choice(len(files), limit, replace=False)]
    X, up, dn, bi = [], [], [], []
    for f in files:
        k = ids.get(f.name.split("_")[0])
        img = cv2.imread(str(f))
        if k is None or img is None:
            continue
        u = [c for n, c in UP.items() if cols[n][k] == 2]
        d = [c for n, c in DOWN.items() if cols[n][k] == 2]
        X.append(cv2.resize(img, (W, H))[..., ::-1])
        up.append(COL.index(u[0]) if len(u) == 1 else -1)
        dn.append(COL.index(d[0]) if len(d) == 1 else -1)
        bag = max(cols["bag"][k], cols["backpack"][k], cols["handbag"][k]) == 2
        bi.append([-1, float(bag), -1, float(cols["hat"][k] == 2)])
    return np.stack(X), np.array(up), np.array(dn), np.array(bi, np.float32)


def pa100k(path, n, seed):
    df = pd.read_parquet(path)
    df = df.sample(min(n, len(df)), random_state=seed)
    X = np.stack([cv2.resize(np.asarray(Image.open(io.BytesIO(c["bytes"])).convert("RGB")), (W, H)) for c in df["image"]])
    bag = df[["HandBag", "ShoulderBag", "Backpack"]].to_numpy().max(1)
    bi = np.stack([df["Glasses"], bag, df["LongCoat"], df["Hat"]], 1).astype(np.float32)
    return X, np.full(len(df), -1), np.full(len(df), -1), bi


# ---------------------------------------------------------------- augmentation on the GPU
def prep(x):  # uint8 BHWC RGB tensor -> normalised float BCHW
    return ((x.permute(0, 3, 1, 2).float() / 255) - MEAN) / STD


def augment(xb, dn, is_market, gen):
    """xb uint8 BHWC RGB on device. Returns float BCHW in 0..255 range (not normalised) and updated lower labels."""
    x = xb.permute(0, 3, 1, 2).float()
    B = x.shape[0]
    flip = torch.rand(B, device=dev, generator=gen) < .5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    dn = dn.clone()
    out = []
    rnd = torch.rand(B, 4, device="cpu").numpy()
    for i in range(B):
        xi = x[i:i + 1]
        if is_market[i] and dn[i] >= 0 and rnd[i, 0] < .25:
            r = .4 + .2 * rnd[i, 1]
            xi = F.interpolate(xi[:, :, :int(H * r)], size=(H, W), mode="bilinear", align_corners=False)
            dn[i] = NV
        elif rnd[i, 0] < .55:
            t, b, l, rr = (int(v * 10) for v in (rnd[i, 1], rnd[i, 2], rnd[i, 3] * .6, rnd[i, 1] * .6))
            xi = F.interpolate(xi[:, :, t:H - b, l:W - rr], size=(H, W), mode="bilinear", align_corners=False)
        if rnd[i, 3] < .5:
            s = .3 + .5 * rnd[i, 2]
            xi = F.interpolate(F.interpolate(xi, size=(max(16, int(H * s)), max(8, int(W * s))), mode="area"), size=(H, W), mode="bilinear", align_corners=False)
        out.append(xi)
    x = torch.cat(out)
    c = (.7 + .6 * torch.rand(B, 1, 1, 1, device=dev, generator=gen))
    x = (x - 128) * c + 128 + (torch.rand(B, 1, 1, 1, device=dev, generator=gen) - .5) * 60
    return x.clamp(0, 255), dn


def norm(x255):
    return (x255 / 255 - MEAN) / STD


# ---------------------------------------------------------------- models
class Net(nn.Module):  # identical to training/train_attrs2.py so the weights load there
    def __init__(self, pretrained=True):
        super().__init__()
        m = torchvision.models.mobilenet_v3_small(weights="DEFAULT" if pretrained else None)
        self.features, self.pool = m.features, m.avgpool
        self.trunk = nn.Sequential(nn.Linear(576, 256), nn.Hardswish(), nn.Dropout(0.2))
        self.up, self.down, self.bin = nn.Linear(256, len(COL)), nn.Linear(256, len(COL)), nn.Linear(256, len(BIN))

    def forward(self, x):
        z = self.trunk(self.pool(self.features(x)).flatten(1))
        return self.up(z), self.down(z), self.bin(z)


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        m = torchvision.models.resnet50(weights="DEFAULT")
        m.fc = nn.Identity()
        self.body = m
        self.drop = nn.Dropout(0.3)
        self.up, self.down, self.bin = nn.Linear(2048, len(COL)), nn.Linear(2048, len(COL)), nn.Linear(2048, len(BIN))

    def forward(self, x):
        x = F.interpolate(x, size=(256, 128), mode="bilinear", align_corners=False)
        z = self.drop(self.body(x))
        return self.up(z), self.down(z), self.bin(z)


def hard_loss(out, up, dn, bi, pw):
    lu, ld, lb = out
    loss = torch.zeros((), device=dev)
    for lg, y in ((lu, up), (ld, dn)):
        m = y >= 0
        if m.any():
            loss = loss + F.cross_entropy(lg[m].float(), y[m], label_smoothing=.05)
    for k in range(len(BIN)):
        m = bi[:, k] >= 0
        if m.any():
            loss = loss + .5 * F.binary_cross_entropy_with_logits(lb[m, k].float(), bi[m, k], pos_weight=pw[k])
    return loss


@torch.no_grad()
def evaluate(net, X, up, dn, bi, bs=256):
    net.eval()
    outs = [[], [], []]
    for i in range(0, len(X), bs):
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            o = net(norm(torch.from_numpy(X[i:i + bs]).to(dev).permute(0, 3, 1, 2).float()))
        for l, t in zip(outs, o):
            l.append(t.float().cpu())
    pu, pd_, pb = [torch.cat(o) for o in outs]
    res = {}
    for name, p, y in (("upper", pu, up), ("lower", pd_, dn)):
        m = y >= 0
        res[name] = round(float((p.argmax(1).numpy()[m] == y[m]).mean()), 4) if m.any() else None
    for k, n in enumerate(BIN):
        m = bi[:, k] >= 0
        if m.any():
            res[n] = round(float(((torch.sigmoid(pb[:, k]).numpy()[m] >= .5) == (bi[m, k] > .5)).mean()), 4)
    return res


def run_epochs(net, name, data, epochs, lr, bs, teacher=None, T=2.0, alpha=1.0, log=print, evals=None):
    X, U, D, B, is_m = data
    Xg = torch.from_numpy(X)  # stays on CPU, batches are moved
    Ug, Dg, Bg = torch.from_numpy(U), torch.from_numpy(D), torch.from_numpy(B)
    pos = np.array([(B[B[:, k] >= 0, k] == 0).sum() / max((B[B[:, k] >= 0, k] == 1).sum(), 1) for k in range(len(BIN))])
    pw = torch.tensor(np.clip(pos, 1, 6), dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(X) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        if teacher is not None:
            teacher.eval()
        order = rng.permutation(len(X))
        for b in range(len(X) // bs):
            idx = order[b * bs:(b + 1) * bs]
            xb = Xg[idx].to(dev, non_blocking=True)
            up, dn, bi = Ug[idx].to(dev), Dg[idx].to(dev), Bg[idx].to(dev)
            x255, dn = augment(xb, dn, is_m[idx], gen)
            x = norm(x255)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                out = net(x)
                loss = hard_loss(out, up, dn, bi, pw)
                if teacher is not None:
                    with torch.no_grad():
                        to = teacher(x)
                    for s, t in zip(out[:2], to[:2]):
                        loss = loss + alpha * T * T * F.kl_div(F.log_softmax(s.float() / T, 1), F.softmax(t.float() / T, 1), reduction="batchmean")
                    loss = loss + alpha * F.binary_cross_entropy_with_logits(out[2].float(), torch.sigmoid(to[2].float() / T))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            if b % 100 == 0:
                log(f"{name} ep {ep} step {b}/{len(X) // bs} loss {loss.item():.3f} t {time.time() - t0:.0f}s")
        if evals:
            log(f"{name} ep {ep} " + json.dumps({k: evaluate(net, *v) for k, v in evals.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    ap.add_argument("--work", type=Path, default=Path("/kaggle/working/data"))
    ap.add_argument("--pa-n", type=int, default=60000)
    ap.add_argument("--teacher-epochs", type=int, default=10)
    ap.add_argument("--student-epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.pa_n, args.teacher_epochs, args.student_epochs, args.bs = 300, 1, 1, 32
    torch.manual_seed(0)
    args.out.mkdir(parents=True, exist_ok=True); args.work.mkdir(parents=True, exist_ok=True)
    print("device", dev, flush=True)
    t0 = time.time()
    root, attr, pa = fetch(args.work)
    mx, mu, md, mb = market(root, attr, "train", limit=600 if args.smoke else None)
    tx, tu, td, tb = market(root, attr, "test", limit=300 if args.smoke else 4000, seed=1)
    px, pu, pd_, pb = pa100k(pa["train"], args.pa_n, 0)
    vx, vu, vd, vb = pa100k(pa["val"], 300 if args.smoke else 3000, 1)
    data = (np.concatenate([mx, px]), np.concatenate([mu, pu]), np.concatenate([md, pd_]), np.concatenate([mb, pb]),
            np.arange(len(mx) + len(px)) < len(mx))
    print(f"data market {len(mx)} pa {len(px)} test {len(tx)} in {time.time() - t0:.0f}s", flush=True)
    evals = {"market_test": (tx, tu, td, tb), "pa_val": (vx, vu, vd, vb)}
    log = lambda s: print(s, flush=True)
    teacher = Teacher().to(dev)
    run_epochs(teacher, "teacher", data, args.teacher_epochs, 5e-4, args.bs, log=log, evals=evals)
    torch.save(teacher.state_dict(), args.out / "teacher.pt")
    results = {"teacher": {k: evaluate(teacher, *v) for k, v in evals.items()}}
    student = Net().to(dev)
    run_epochs(student, "student_kd", data, args.student_epochs, 2e-3, args.bs, teacher=teacher, log=log, evals=evals)
    torch.save(student.cpu().state_dict(), args.out / "student_kd.pt")
    student.to(dev)
    results["student_kd"] = {k: evaluate(student, *v) for k, v in evals.items()}
    results.update(pa_n=len(px), teacher_epochs=args.teacher_epochs, student_epochs=args.student_epochs)
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    print("RESULTS", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
