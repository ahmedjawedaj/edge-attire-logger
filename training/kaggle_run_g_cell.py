# ruff: noqa
"""Head strip and glasses data of run G. It is appended to kaggle_run_f_cell.py in the same notebook cell, before the last
line of that file, and runs before main(). It needs the head locator pose_int8_160.onnx as a Kaggle input.
"""
# ---- run G: the head strip is cut tightly around the head, from the full resolution crop, and glasses are also learned
# from thousands of CelebA people. Until run F the crop was shrunk to 256 rows first and the strip was the whole top fifth,
# so a face was about 35 pixels wide. Same image size, same number of tokens.
import onnxruntime as ort
POSE = (glob.glob("/kaggle/input/**/pose_int8_160.onnx", recursive=True) + ["/home/claude/yolo/pose_int8_160.onnx"])[0]
_head = [None]


class Head:
    """Head box from a small pose model. It finds where the head is, not who it is."""
    def __init__(s, path):
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1
        s.m = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
        s.n, s.S = s.m.get_inputs()[0].name, s.m.get_inputs()[0].shape[-1]

    def box(s, bgr):
        h, w = bgr.shape[:2]
        top = bgr[:max(8, min(h, int(1.15 * w)))]
        r = s.S / max(top.shape[0], w)
        q = cv2.resize(top, (max(1, round(w * r)), max(1, round(top.shape[0] * r))), interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        c = np.full((s.S, s.S, 3), 114, np.uint8); c[:q.shape[0], :q.shape[1]] = q
        y = s.m.run(None, {s.n: c[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255})[0][0]
        j = np.argmax(y[4] * np.minimum(1, y[2] * y[3] / (.15 * s.S ** 2)))
        if y[4, j] < .25: return None
        k = y[5:, j].reshape(17, 3) * [1 / r, 1 / r, 1]
        f, sh, d = k[:5], k[5:7], []
        ok = f[:, 2] > .4
        if ok.sum() < 2: return None
        cx, cy = f[ok, :2].mean(0)
        if (sh[:, 2] > .4).all(): d.append(abs(sh[:, 1].mean() - cy) * 1.15)
        if (f[1:3, 2] > .4).all(): d.append(np.hypot(*(f[1, :2] - f[2, :2])) * 2.6)
        if (f[3:5, 2] > .4).all(): d.append(np.hypot(*(f[3, :2] - f[4, :2])) * 1.35)
        if not d or max(d) < 4: return None
        H = max(d)
        return [cx - .75 * H, cy - .55 * H, cx + .75 * H, cy + .45 * H]


def cut_head(img, b, size):
    x0, y0, x1, y1 = b
    M = np.array([[(x1 - x0) / size[0], 0, x0], [0, (y1 - y0) / size[1], y0]], np.float32)
    if x1 - x0 > size[0] * 1.5: img = cv2.GaussianBlur(img, (0, 0), (x1 - x0) / size[0] * .3)
    return cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


def head_strip(rgb, rng=None):
    if _head[0] is None: _head[0] = Head(POSE)
    b = _head[0].box(rgb[:, :, ::-1])
    if b is None or (rng is not None and rng.random() < .05):   # no head found: the top fifth, as before
        h, w = rgb.shape[:2]
        return cv2.resize(rgb[:max(8, int(h * .2)), int(w * .15):int(w * .85)], (SIZE[0], 64), interpolation=cv2.INTER_AREA if h > 320 else cv2.INTER_CUBIC)
    if rng is not None:
        H = b[3] - b[1]; cx, cy = (b[0] + b[2]) / 2 + (rng.random() - .5) * .2 * H, (b[1] + b[3]) / 2 + (rng.random() - .5) * .16 * H; H *= .85 + .4 * rng.random()
        b = [cx - .75 * H, cy - .5 * H, cx + .75 * H, cy + .5 * H]
    return cut_head(rgb, b, (SIZE[0], 64))


def make_input(img, rng=None, strip=None):
    img = np.ascontiguousarray(img)
    if strip is None: strip = head_strip(img, rng)
    return np.concatenate([strip, cv2.resize(cap_h(img), SIZE, interpolation=cv2.INTER_CUBIC)], 0)


def camera_like(img, rng):
    """Make a sharp portrait look like a cheap camera: few pixels, blur, noise, bad light, compression."""
    img = np.ascontiguousarray(img); h, w = img.shape[:2]
    if rng.random() < .85:
        s = (.28 + .6 * rng.random()); img = cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)
    if rng.random() < .3:   # motion blur along the walking direction
        n = int(rng.integers(2, 6)); k = np.zeros((n, n), np.float32); k[n // 2] = 1 / n
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), float(rng.random() * 180), 1), (n, n)); img = cv2.filter2D(img, -1, k / max(k.sum(), 1e-3))
    if rng.random() < .3: img = cv2.GaussianBlur(img, (0, 0), .4 + .8 * rng.random())
    x = img.astype(np.float32)
    x = (x / 255) ** (.6 + 1.1 * rng.random()) * 255 * (.45 + .65 * rng.random()) * (1 + (rng.random(3) - .5) * .35)
    x += rng.normal(0, 1 + 7 * rng.random(), x.shape)
    img = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < .6: img = cv2.imdecode(cv2.imencode(".jpg", img, [1, int(rng.integers(35, 90))])[1], 1)
    return img


class Data3(Data2):
    def __getitem__(self, i):
        it = self.items[i]
        if it[0] != "c":
            return Data2.__getitem__(self, i)
        _, face, code, mask, body = it   # a CelebA head on somebody else's body: only the glasses answer is taught
        rng = np.random.default_rng((self.seed, i, int(time.time() * 1000) % 100000))
        rgb = lambda b: cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        face, body = rgb(face), rgb(body)
        if rng.random() < .5: face = face[:, ::-1]
        if rng.random() < .5: body = body[:, ::-1]
        strip = head_strip(camera_like(face, rng), rng)
        img = make_input(body, strip=strip)
        img = np.clip((img.astype(np.float32) - 128) * (.8 + .4 * rng.random()) + 128 + (rng.random() - .5) * 36, 0, 255).astype(np.uint8)
        return Image.fromarray(img), list(code), list(mask)


Data = Data3
CELEBA = "img_align+identity+attr/train-{:05d}-of-00019.parquet"


def celeba_items(files, bodies, colours, seed=1):
    import pyarrow.parquet as pq
    rng = np.random.default_rng(seed); items, n, t0 = [], [0, 0], time.time()
    for path in files:
        P = pq.ParquetFile(path)
        for g in range(P.num_row_groups):
            y = np.array(P.read_row_group(g, columns=["Eyeglasses"])["Eyeglasses"].to_pylist(), bool)
            pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
            keep = np.concatenate([pos, rng.choice(neg, min(len(neg), len(pos)), replace=False)])
            if not len(keep): continue
            im = P.read_row_group(g, columns=["image"])["image"].take(keep).to_pylist()
            for k, d in zip(keep, im):
                u, l = colours[rng.integers(len(colours))]
                items.append(("c", d["bytes"], [u, l, 0, 0, int(y[k]), 0], [0, 0, 0, 0, 1, 0], bodies[rng.integers(len(bodies))])); n[int(y[k])] += 1
    print("celeba heads without and with glasses", n, f"{time.time() - t0:.0f}s")
    return items


def fashion_big(files, colours):
    """Run F shrank these to 110 to 256 rows. Now up to 460, so a head has as many pixels as on the camera."""
    class R:   # same draws as before, only the height range changes
        def __init__(s, seed): s.r = _rng(seed)
        def integers(s, a, b=None): return s.r.integers(110, 460) if (a, b) == (110, 256) else s.r.integers(a, b)
        def __getattr__(s, k): return getattr(s.r, k)
    _rng, np.random.default_rng = np.random.default_rng, R
    try: return fashion_items(files, colours)
    finally: np.random.default_rng = _rng


def build_items4(root, attr, pa, blob, args):
    from huggingface_hub import hf_hub_download
    items = camera_masks(_run_e_items(root, attr, pa, blob, args))
    real = [(it[2][0], it[2][1]) for it in items if it[3][0] and it[3][1]]
    bodies = [it[1] for it in items if it[0] == "p"][::3]
    names = ["fe108070118553c3", "f41a5a9c38c9005b", "40bc8456894bcbcd", "9a99ff8dc572e02c", "f4e6f12cd2cedfea", "41d8dfe1edb6591e", "f41b0f2f4bbefac9"]
    files = [hf_hub_download("detection-datasets/fashionpedia", f"data/train-{i:05d}-of-00007-{n}.parquet", repo_type="dataset", local_dir="/tmp/fashion") for i, n in enumerate(names)]
    items += fashion_big(files, real)
    faces = []
    for i in range(12):   # training split only
        p = hf_hub_download("flwrlabs/celeba", CELEBA.format(i), repo_type="dataset", local_dir="/tmp/celeba")
        faces += celeba_items([p], bodies, real, seed=i); os.remove(p)
    return items + faces


build_items = build_items4
