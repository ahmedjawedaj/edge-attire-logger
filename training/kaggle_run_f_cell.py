# ruff: noqa
"""Training data and answer format of run F. This is one notebook cell, not a module.

It runs after the output of build_vlm_script.py (without its final main() call) and before main(), with
  sys.argv = ['vlm', '--base', 'Qwen/Qwen3.5-0.8B', '--size', '96x192', '--bs', '8', '--accum', '1',
              '--lr', '1e-4', '--fmt', 'v3', '--minutes', '120']
  REPS = 6
The camera crops of 13 ChokePoint people are read from a private bundle that is not redistributed. No benchmark
person is in it, the assert below checks that.
"""
import glob, json, tarfile, os, time
import numpy as np, cv2, torch
from PIL import Image
DEV_ROOT = "/tmp/dev2"
if not os.path.exists(DEV_ROOT + "/labels.json"):
    os.makedirs(DEV_ROOT + "/crops", exist_ok=True)
    tg = sorted(glob.glob("/kaggle/input/**/bundle2_*.tgz", recursive=True))
    print("bundles", tg)
    if tg:
        for t in tg:
            with tarfile.open(t) as archive:
                archive.extractall(DEV_ROOT, filter="data")
    else:  # Kaggle unpacks archives by itself
        import shutil
        for p in glob.glob("/kaggle/input/**/*.jpg", recursive=True): shutil.copy(p, DEV_ROOT + "/crops/")
        shutil.copy(glob.glob("/kaggle/input/**/labels.json", recursive=True)[0], DEV_ROOT + "/labels.json")
with open(DEV_ROOT + "/labels.json") as fh:
    DEV = json.load(fh)
BENCH = {"0010", "0012", "0014", "0015", "0016"} | {f"{i:04d}" for i in range(19, 30)}
assert not {v["o"][:4] for v in DEV["files"].values()} & BENCH, "benchmark person in the training set"
CAP = {"multicolour": "multi", "gray": "grey"}
MULTI, UNK, OUNK = COLV.index("multi"), COLV.index("unk"), OUTV.index("unk")


def dev_code(p):
    # Only three of the 13 camera people wear glasses, so run C learned who wears them instead of seeing them.
    # Glasses are now learned from the public datasets only.
    def col(v):
        return (0, 0) if v is None else (COLV.index(CAP.get(v, v)), 1)
    (u, mu), (l, ml) = col(p["upper"]), col(p["lower"])
    return [u, l, OUTV.index(p["outer"]), int(p["bag"] == "present"), int(p["glasses"] == "present"), 0], [mu, ml, 1, 1, 0, 1]


def cap_h(img):
    h, w = img.shape[:2]
    if h > 256:
        s = 256 / h
        img = cv2.resize(img, (max(8, round(w * s)), 256), interpolation=cv2.INTER_AREA)
    return img


def make_input(img):
    img = cap_h(np.ascontiguousarray(img))
    body = cv2.resize(img, SIZE, interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    hd = img[:max(8, int(h * .2)), int(w * .15):int(w * .85)]
    return np.concatenate([cv2.resize(hd, (SIZE[0], 64), interpolation=cv2.INTER_CUBIC), body], 0)


_orig_build = build_items


def build_items2(root, attr, pa, blob, args):
    lab = json.loads(zlib.decompress(base64.b64decode(blob)))
    import pandas as pd
    df = pd.read_parquet(pa["train"], columns=None).iloc[lab["pa_idx"]]
    cols = list(df.columns); print("PA columns", cols)
    def pick(*keys):
        c = [k for k in cols if all(x in k.lower() for x in keys)]
        assert len(c) == 1, (keys, c)
        return df[c[0]].to_numpy().astype(float) > .5
    up_pat = pick("upper", "stri") | pick("upper", "plaid") | pick("upper", "splice")
    lo_pat = pick("lower", "stri") | pick("lower", "pattern")
    coat, longs = pick("longcoat"), pick("longsleeve")
    items = _orig_build(root, attr, pa, blob, args)
    out, extra, q = [], [], -1
    for kind, src, code in items:   # main() is started without --oversample, so these are the plain items
        code = list(code)
        if kind == "p":
            q += 1
            if up_pat[q]: code[0] = MULTI
            if lo_pat[q]: code[1] = MULTI
            if up_pat[q] and longs[q] and not coat[q]: code[2] = OUTV.index("none")
        mask = [int(code[0] != UNK), int(code[1] != UNK), int(code[2] != OUNK), int(code[3] != 2), int(code[4] != 2), 1]
        it = (kind, src, code, mask); out.append(it)
        r = (3 if code[5] == 1 else 0) + (2 if code[4] == 1 else 0) + (2 if code[2] == 1 else 0) + (1 if code[0] == COLV.index("grey") else 0) + (1 if code[1] in (COLV.index("brown"), MULTI) else 0)
        extra += [it] * min(r, 4)
    assert q + 1 == len(lab["pa"]), (q, len(lab["pa"]))
    for f, m in DEV["files"].items():
        with open(f"{DEV_ROOT}/crops/{f}", "rb") as fh:
            img = fh.read()
        code, mask = dev_code(DEV["outfits"][m["o"]])
        for k in range(REPS):   # two thirds of the camera crops wear blue trousers, so half of those do not teach lower colour
            mk = list(mask)
            if code[1] == COLV.index("blue") and k % 2: mk[1] = 0
            out.append(("d", img, code, mk, m["box"]))
    from collections import Counter
    al = out + extra
    for i, nm in enumerate(["upper", "lower", "outer", "bag", "glasses", "hat"]):
        V = [COLV, COLV, OUTV, YN, YN, YN][i]
        print(nm, Counter(V[it[2][i]] if it[3][i] else "masked" for it in al).most_common(16))
    print("items", len(out), "extra", len(extra), "dev", len(DEV["files"]), "x", REPS)
    return al


class Data2(torch.utils.data.Dataset):
    def __init__(self, items, train, seed=0):
        self.items, self.train, self.seed = items, train, seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        kind, src, code, mask = it[:4]
        code, mask = list(code), list(mask)
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1000) % 100000))
        h, w = img.shape[:2]
        if kind == "d":  # move every box edge by up to 8 percent, inwards or outwards
            x0, y0, x1, y1 = it[4]; bw, bh = x1 - x0, y1 - y0
            e = (rng.random(4) - .5) * .16
            a, b, c, d = int(max(0, x0 + e[0] * bw)), int(max(0, y0 + e[1] * bh)), int(min(w, x1 + e[2] * bw)), int(min(h, y1 + e[3] * bh))
            img = img[b:d, a:c]
            if rng.random() < .2 and (y1 - y0) / (x1 - x0) > 2.2:   # person close to the camera, legs partly out of the frame
                img = img[:int(img.shape[0] * (.62 + .25 * rng.random()))]
        elif kind == "m":
            r = rng.random()
            if r < .12 and code[1] != NV:
                img = img[:int(h * (.62 + .2 * rng.random()))]
            elif r < .18 and code[1] != NV:
                img = img[:int(h * (.35 + .15 * rng.random()))]
                code[1], mask[1] = NV, 1
            elif rng.random() < .45:
                t, b, l, r_ = (int(v * h * .08) for v in rng.random(4)); img = img[t:h - b, l:w - r_]
        elif rng.random() < .45:
            t, b, l, r_ = (int(v * h * .08) for v in rng.random(4)); img = img[t:h - b, l:w - r_]
        if rng.random() < .5:
            img = img[:, ::-1]
        if rng.random() < .5:
            s = (.45 + .55 * rng.random()) if kind == "d" else (.3 + .5 * rng.random())
            hh, ww = img.shape[:2]
            img = cv2.resize(cv2.resize(np.ascontiguousarray(img), (max(8, int(ww * s)), max(16, int(hh * s))), interpolation=cv2.INTER_AREA), (ww, hh))
        img = make_input(img)
        g = 1 + (rng.random(3) - .5) * (.16 if kind == "d" else .08)
        # smaller brightness range than before: plus or minus 30 levels made grey and white look the same
        img = np.clip((img.astype(np.float32) * g - 128) * (.8 + .4 * rng.random()) + 128 + (rng.random() - .5) * 36, 0, 255).astype(np.uint8)
        return Image.fromarray(img), code, mask


def collate2(proc, prompt):
    tok = proc.tokenizer
    chk = [False]

    def f(batch):
        enc = proc(text=[prompt] * len(batch), images=[b[0] for b in batch], return_tensors="pt")
        ids, lab, mm = [], [], []
        P = enc["input_ids"].shape[1]
        for k, (_, code, mask) in enumerate(batch):
            a, keep = [], []
            for j, wd in enumerate(answer(code).split(" ")):
                t = tok(wd if j == 0 else " " + wd, add_special_tokens=False).input_ids
                a += t; keep += [mask[j]] * len(t)
            e = tok("<|im_end|>", add_special_tokens=False).input_ids
            a += e; keep += [1] * len(e)
            if not chk[0]:
                chk[0] = True
                print("tokenisation matches full string:", a == tok(answer(code) + "<|im_end|>", add_special_tokens=False).input_ids, "tokens", len(a))
            ids.append(enc["input_ids"][k].tolist() + a)
            lab.append([-100] * P + [x if m else -100 for x, m in zip(a, keep)])
            mm.append(enc["mm_token_type_ids"][k].tolist() + [0] * len(a))
        L = max(len(x) for x in ids)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        return dict(input_ids=torch.tensor([x + [pad] * (L - len(x)) for x in ids]), attention_mask=torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids]),
                    labels=torch.tensor([x + [-100] * (L - len(x)) for x in lab]), mm_token_type_ids=torch.tensor([x + [0] * (L - len(x)) for x in mm]),
                    pixel_values=enc["pixel_values"], image_grid_thw=enc["image_grid_thw"])
    return f


build_items, Data, collate_fn = build_items2, Data2, collate2
print("patched. REPS", REPS, "SIZE", SIZE)

# ---- run E: outerwear, bag, glasses and hat are answered with ONE token, so a call decodes 3 tokens and not 6.
# 5 outerwear classes x bag x glasses x hat = 40 letters. The loss sums over every letter that agrees with the known
# fields, so a crop with an unknown outerwear label still teaches the other three.
import string
JO = ["none", "coat", "hoodie", "jacket", "other"]
LET = [c for c in string.ascii_uppercase] + [c for c in "bcdefghijklmno"]
JT = [(o, b, g, h) for o in range(5) for b in (0, 1) for g in (0, 1) for h in (0, 1)]
assert len(LET) == len(JT) == 40


def joint_word(code):
    o = JO.index(OUTV[code[2]]) if OUTV[code[2]] in JO else 0
    return LET[JT.index((o, int(code[3] == 1), int(code[4] == 1), int(code[5] == 1)))]


def answer(code):
    return " ".join([COLV[code[0]], COLV[code[1]], joint_word(code)])


def to_code(w):
    a = w.split()
    try:
        o, b, g, h = JT[LET.index(a[2])]
        return [COLV.index(a[0]), COLV.index(a[1]), OUTV.index(JO[o]), b, g, h]
    except (ValueError, IndexError):
        return None


def collate3(proc, prompt):
    tok = proc.tokenizer
    one = lambda s: tok(s, add_special_tokens=False).input_ids
    ids_j = [one(" " + c) for c in LET]
    assert all(len(x) == 1 for x in ids_j)
    ids_j = [x[0] for x in ids_j]

    def f(batch):
        enc = proc(text=[prompt] * len(batch), images=[b[0] for b in batch], return_tensors="pt")
        P = enc["input_ids"].shape[1]
        ids, mm, tgt, msk, comp = [], [], [], [], []
        for k, (_, code, mask) in enumerate(batch):
            a = one(COLV[code[0]]) + one(" " + COLV[code[1]]) + one(" " + joint_word(code)) + one("<|im_end|>")
            assert len(a) == 4, a
            ids.append(enc["input_ids"][k].tolist() + a)
            mm.append(enc["mm_token_type_ids"][k].tolist() + [0] * 4)
            tgt.append(a); msk.append([mask[0], mask[1], 0, 1])
            o = JO.index(OUTV[code[2]]) if mask[2] and OUTV[code[2]] in JO else None
            comp.append([(o is None or j[0] == o) and all(not mask[i] or j[i - 2] == int(code[i] == 1) for i in (3, 4, 5)) for j in JT])
        return dict(input_ids=torch.tensor(ids), attention_mask=torch.ones(len(ids), P + 4, dtype=torch.long), mm_token_type_ids=torch.tensor(mm),
                    pixel_values=enc["pixel_values"], image_grid_thw=enc["image_grid_thw"], tgt=torch.tensor(tgt), msk=torch.tensor(msk, dtype=torch.float32),
                    comp=torch.tensor(comp), jid=torch.tensor(ids_j), P=torch.tensor(P))
    return f


def joint_loss(model, b):
    tgt, msk, comp, jid, P = b.pop("tgt"), b.pop("msk"), b.pop("comp"), b.pop("jid"), int(b.pop("P"))
    lp = torch.log_softmax(model(**b).logits[:, P - 1:P + 3].float(), -1)
    ce = -lp.gather(-1, tgt[..., None])[..., 0]
    j = -torch.logsumexp(lp[:, 2][:, jid].masked_fill(~comp, -1e4), -1)
    return ((ce * msk).sum() + 2.0 * j.sum()) / (msk.sum() + 2.0 * len(j))


collate_fn = collate3
print("joint answer, 3 tokens. Example:", answer([1, 2, 0, 1, 0, 0]))


# ---- run F: outerwear, bag and hat are learned from many different people, not from 13 camera people.
# Runs C to E had one hoodie person and two jacket people on camera, so they learned the people and answered "none".
# Fashionpedia (CC BY 4.0) lists every garment in an image, so it gives thousands of real jackets, coats, bags, glasses and hats.
from collections import Counter
F_SH, F_TS, F_SW, F_CA, F_JK, F_VE, F_PA, F_SO, F_SK, F_CO, F_DR, F_JU, F_CP, F_GL, F_HA = range(15)
F_SHOE, F_BAG, F_HOOD = 23, 24, 27
F_LIMIT = {"none": 3500, "jacket": 3000, "coat": 2200, "hoodie": 600, "other": 500}


def one_person(cat, box, W, H):
    n = Counter(cat)
    if n[F_PA] + n[F_SO] + n[F_SK] + n[F_DR] + n[F_JU] != 1 or n[F_JK] > 1 or n[F_CO] + n[F_CP] > 1 or n[F_GL] > 1 or n[F_HA] > 1 or n[F_SHOE] > 2 or n[F_SH] + n[F_TS] > 2:
        return None
    b = np.array(box, float)[[i for i, c in enumerate(cat) if c <= F_HA or c == F_SHOE]]
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    h, w = y1 - y0, x1 - x0
    top = n[F_GL] + n[F_HA]
    y0 -= (.10 if top else .22) * h
    x0, y0, x1, y1 = [int(v) for v in (max(0, x0 - .08 * w), max(0, y0), min(W, x1 + .08 * w), min(H, y1 + .02 * h))]
    if (y1 - y0) < 1.7 * (x1 - x0) or (y1 - y0) > 5 * (x1 - x0) or y1 - y0 < 250:
        return None
    if n[F_CO] + n[F_CP]: o = "coat"
    elif n[F_JK]: o = "jacket"
    elif n[F_HOOD]: o = "hoodie" if n[F_TS] or n[F_SW] or n[F_CA] else None
    elif n[F_CA]: o = "other"
    else: o = None if n[F_VE] else "none"
    return None if o is None else ((x0, y0, x1, y1), o, int(n[F_BAG] > 0), int(n[F_GL] > 0), int(n[F_HA] > 0))


def fashion_items(files, colours, seed=0):
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed)
    got, items, t0 = Counter(), [], time.time()
    for path in files:
        for bt in pq.ParquetFile(path).iter_batches(256):
            for r in bt.to_pylist():
                p = one_person(r["objects"]["category"], r["objects"]["bbox"], r["width"], r["height"])
                if p is None: continue
                (x0, y0, x1, y1), o, bag, gl, hat = p
                if o == "none" and not (bag or gl or hat) and rng.random() > .25: continue   # plain "none" is common elsewhere
                if got[o] >= F_LIMIT[o]: continue
                got[o] += 1
                img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)[y0:y1, x0:x1]
                hh = int(rng.integers(110, 256)); ww = max(24, round(hh * img.shape[1] / img.shape[0]))   # as small as a camera crop
                jpg = cv2.imencode(".jpg", cv2.resize(img, (ww, hh), interpolation=cv2.INTER_AREA), [1, 85])[1].tobytes()
                u, l = colours[rng.integers(len(colours))]   # no colour labels here: the colour words are random and carry no loss
                it = ("f", jpg, [u, l, OUTV.index(o), bag, gl, hat], [0, 0, 1, 1, 1, 1])
                items += [it] * (4 if o == "hoodie" else 2 if o == "other" else 1)
    print("fashion crops", dict(got), "items", len(items), "bag", sum(i[2][3] for i in items), "glasses", sum(i[2][4] for i in items), "hat", sum(i[2][5] for i in items), f"{time.time() - t0:.0f}s")
    return items


def camera_masks(items):
    """Camera crops: outerwear is not taught, bag and hat on one repeat in three, and each colour is taught about equally often."""
    dev = [i for i, it in enumerate(items) if it[0] == "d"]
    assert len(dev) % REPS == 0
    first = [items[i] for i in dev[::REPS]]   # repeat 0 of every crop still has its full colour masks
    nu, nl = Counter(t[2][0] for t in first if t[3][0]), Counter(t[2][1] for t in first if t[3][1])
    for j, i in enumerate(dev):
        kind, src, code, mask, box = items[i]
        k = j % REPS
        orig = first[j // REPS][3]
        ru = max(1, min(REPS, round(REPS * 90 / max(1, nu[code[0]])))); rl = max(1, min(REPS, round(REPS * 90 / max(1, nl[code[1]]))))
        mask = [int(orig[0] and k < ru), int(orig[1] and (REPS - 1 - k) < rl), 0, int(k % 3 == 0), 0, int(k % 3 == 0)]
        items[i] = (kind, src, code, mask, box)
    for f, nm in ((0, "upper"), (1, "lower")):
        print("camera", nm, "taught", {COLV[c]: n for c, n in Counter(items[i][2][f] for i in dev if items[i][3][f]).items()})
    return items


_run_e_items = build_items2


def build_items3(root, attr, pa, blob, args):
    from huggingface_hub import hf_hub_download
    items = camera_masks(_run_e_items(root, attr, pa, blob, args))
    real = [(it[2][0], it[2][1]) for it in items if it[3][0] and it[3][1]]
    names = ["fe108070118553c3", "f41a5a9c38c9005b", "40bc8456894bcbcd", "9a99ff8dc572e02c", "f4e6f12cd2cedfea", "41d8dfe1edb6591e", "f41b0f2f4bbefac9"]
    files = [hf_hub_download("detection-datasets/fashionpedia", f"data/train-{i:05d}-of-00007-{n}.parquet", repo_type="dataset", local_dir="/tmp/fashion") for i, n in enumerate(names)]
    return items + fashion_items(files, real)   # the 1158 validation images are never used here, they are the blind test


build_items = build_items3

step_loss = joint_loss
