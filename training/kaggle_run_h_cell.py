# ruff: noqa
"""Exact colour data of run H. It is appended after kaggle_run_g_cell.py in the same notebook cell and runs before main().
It needs the ATR people parsing dataset, which it downloads itself.
"""
# ---- run H: exact colours. ATR images come with a mask for every garment, so shirt and trousers can be repainted to a known
# colour and then seen under cheap camera light. Labels are true by construction. The camera crops lose the colour labels
# that were wrong (a grey polo taught as blue) or that two people would name differently (grey-blue denim).
ATR_FILES = ["data/train-00000-of-00002-f3a663f7140ee7fd.parquet", "data/train-00001-of-00002-74610e243c32d5d6.parquet"]
# CIE LCh ranges at neutral light: lightness, chroma, hue in degrees. Gaps between names are left out on purpose.
PAINT = {"black": ((4, 20), (0, 5), (0, 360)), "grey": ((33, 70), (0, 6), (0, 360)), "white": ((84, 97), (0, 6), (0, 360)),
         "brown": ((22, 74), (13, 34), (55, 85)), "blue": ((14, 68), (15, 55), (245, 305)), "purple": ((22, 60), (22, 55), (315, 335)),
         "red": ((26, 52), (42, 75), (15, 38)), "pink": ((62, 84), (16, 42), (345, 375)), "green": ((22, 68), (18, 55), (115, 185)),
         "yellow": ((74, 92), (42, 80), (85, 102)), "orange": ((55, 74), (50, 80), (52, 70))}
P_UP = dict(black=.16, grey=.18, white=.15, blue=.17, red=.07, brown=.08, green=.06, purple=.05, pink=.04, yellow=.02, orange=.02)
P_LO = dict(black=.22, grey=.22, blue=.24, brown=.17, white=.09, red=.02, green=.02, purple=.02)
CORRECT = {"0018_P1E": dict(upper="white", lower=None), "0018_P1L": dict(upper="grey", lower=None)}   # his day 2 colours had been copied to day 1
UNSURE_LOWER = {"0001_P1E", "0001_P1L", "0003_P2E", "0005_P2L", "0006_P1E", "0006_P1L", "0007_P2E", "0009_P1E", "0009_P1L", "0009_P2E", "0017_P1E", "0017_P1L"}
UNSURE_UPPER = {"0003_P2E", "0009_P1E", "0009_P1L", "0002_P2E"}
for _o, _v in DEV["outfits"].items():
    _k = "_".join(_o.split("_")[:2])
    if _k in CORRECT: _v.update(CORRECT[_k])
    if _k in UNSURE_LOWER: _v["lower"] = None
    if _k in UNSURE_UPPER: _v["upper"] = None


def sample_colour(rng, table):
    name = list(table)[rng.choice(len(table), p=np.array(list(table.values())) / sum(table.values()))]
    (l0, l1), (c0, c1), (h0, h1) = PAINT[name]
    L, C, h = l0 + (l1 - l0) * rng.random(), c0 + (c1 - c0) * rng.random(), np.radians(h0 + (h1 - h0) * rng.random())
    if name == "blue" and L < 28: C = min(C, 15 + 20 * rng.random())        # navy
    return name, np.array([L, C * np.cos(h), C * np.sin(h)], np.float32)


def repaint(rgb, region, lab_target, rng):
    """Move a garment to a target colour and keep its folds and shadows."""
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    px = lab[region]; mean = px.mean(0); d = px - mean
    keep = np.clip(lab_target[0] / 45, .35, 1.1) * min(1, 9 / (d[:, 0].std() + 1e-3))
    new = lab_target + d * np.array([keep, .25, .25], np.float32)
    out = lab.copy(); out[region] = new
    a = cv2.GaussianBlur(region.astype(np.float32), (0, 0), .8)[..., None]
    out = lab * (1 - a) + out * a
    return np.clip(cv2.cvtColor(out.astype(np.float32), cv2.COLOR_LAB2RGB) * 255, 0, 255).astype(np.uint8)


def room_light(img, rng):
    """Exposure, a warm or cold cast, flat contrast and noise, as on a cheap indoor camera."""
    x = img.astype(np.float32) / 255
    t = (rng.random() - .45) * .5                                   # above zero is warm
    x = x * np.array([1 + .55 * max(t, 0) - .1 * max(-t, 0), 1 + .1 * max(t, 0), 1 - .9 * max(t, 0) + .5 * max(-t, 0)], np.float32)
    x = np.clip(x, 0, 1) ** (.75 + .7 * rng.random()) * (.55 + .5 * rng.random()) + .06 * rng.random()
    return np.clip(x * 255 + rng.normal(0, 1 + 5 * rng.random(), x.shape), 0, 255).astype(np.uint8)


class Data4(Data3):
    def __getitem__(self, i):
        it = self.items[i]
        if it[0] != "r":
            return Data3.__getitem__(self, i)
        _, src, code, mask, seg = it
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1000) % 100000)); code, mask = list(code), list(mask)
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(src, np.uint8), 1), cv2.COLOR_BGR2RGB); s = cv2.imdecode(np.frombuffer(seg, np.uint8), 0)
        for f, ids, table in ((0, (4,), P_UP), (1, (5, 6), P_LO)):
            name, target = sample_colour(rng, table)
            img = repaint(img, np.isin(s, ids), target, rng); code[f] = COLV.index(name); mask[f] = 1
        img = room_light(img, rng)
        h, w = img.shape[:2]
        if rng.random() < .3 and (s[int(.62 * h):] > 0).any(): img = img[:int(h * (.66 + .25 * rng.random()))]
        if rng.random() < .45:
            t, b, l, r = (int(v * h * .06) for v in rng.random(4)); img = img[t:img.shape[0] - b, l:w - r]
        if rng.random() < .5: img = img[:, ::-1]
        if rng.random() < .7:
            q = .22 + .5 * rng.random(); hh, ww = img.shape[:2]
            img = cv2.resize(cv2.resize(np.ascontiguousarray(img), (max(8, int(ww * q)), max(16, int(hh * q))), interpolation=cv2.INTER_AREA), (ww, hh))
        return Image.fromarray(make_input(img, rng)), code, mask


Data = Data4


def atr_items(files, keep=1.0, seed=0):
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed); out, n, t0 = [], 0, time.time()
    for path in files:
        for bt in pq.ParquetFile(path).iter_batches(256):
            for r in bt.to_pylist():
                n += 1
                if rng.random() > keep: continue
                s = cv2.imdecode(np.frombuffer(r["mask"]["bytes"], np.uint8), 0); img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), 1)
                if s is None or img is None or s.shape != img.shape[:2]: continue
                up, lo = s == 4, np.isin(s, (5, 6)); A = (s > 0).sum()
                if (s == 7).sum() > .02 * A or up.sum() < .12 * A or lo.sum() < .10 * A: continue
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
                if lab[up].std(0)[1:].max() > 9 or lab[lo].std(0)[1:].max() > 9 or lab[up][:, 0].std() > 32 or lab[lo][:, 0].std() > 32: continue   # patterned
                ys, xs = np.nonzero(s); h, w = s.shape; m = int(.02 * h)
                a, b, c, d = max(0, ys.min() - m), min(h, ys.max() + m), max(0, xs.min() - 2 * m), min(w, xs.max() + 2 * m)
                if b - a < 200: continue
                img, s = img[a:b, c:d], s[a:b, c:d]; q = min(1, 420 / img.shape[0]); sz = (round(img.shape[1] * q), round(img.shape[0] * q))
                img, s = cv2.resize(img, sz, interpolation=cv2.INTER_AREA), cv2.resize(s, sz, interpolation=cv2.INTER_NEAREST)
                bag, hat = (s == 16).sum() / s.size, (s == 1).sum() / s.size
                code = [0, 0, 0, int(bag > .004), 0, int(hat > .002)]
                out.append(("r", cv2.imencode(".jpg", img, [1, 90])[1].tobytes(), code, [1, 1, 0, int(bag > .004 or bag == 0), 0, int(hat > .002 or hat == 0)], cv2.imencode(".png", s)[1].tobytes()))
    print("repainted people", len(out), "of", n, "with a bag", sum(o[2][3] for o in out), f"{time.time() - t0:.0f}s")
    return out


def build_items5(root, attr, pa, blob, args):
    from huggingface_hub import hf_hub_download
    items = build_items4(root, attr, pa, blob, args)
    files = [hf_hub_download("mattmdjaga/human_parsing_dataset", f, repo_type="dataset", local_dir="/tmp/atr") for f in ATR_FILES]
    return items + atr_items(files) * 5   # painted differently every time


build_items = build_items5
