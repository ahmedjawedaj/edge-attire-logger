"""LoRA fine-tune of Qwen3.5-2B (the VLM the Pi runs) to answer in five short words, written to run in one go on a Kaggle T4.

Input is one person crop resized to 128x256 (32 image tokens). Output is "upper lower outerwear bag glasses hat", for example
"red blue none no yes no", then end of turn. That is 6 decode steps instead of the 40 of the JSON answer.
Labels come from training/build_vlm_labels.py (ground truth where a dataset has it, the attribute ensemble elsewhere).

Only the language model gets LoRA. The vision tower and projector stay frozen, so the existing mmproj GGUF keeps working.
Writes adapter/ (peft), eval.json and train.log to --out.
"""
import os
os.environ["USE_HUB_KERNELS"] = "NO"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
import argparse, base64, io, json, sys, time, zlib
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

kd = sys.modules.get("kaggle_kd") or sys.modules["__main__"]  # data helpers live in kaggle_kd.py (concatenated in the notebook)

LABEL_BLOB = ""  # filled by training/build_vlm_script.py
COLV = ["black", "white", "grey", "brown", "red", "orange", "yellow", "green", "blue", "purple", "pink", "multi", "other", "unk", "nv"]
OUTV = ["none", "coat", "hoodie", "jacket", "other", "unk", "nv"]
YN = ["no", "yes", "unk"]
SYS = "Describe the person. Reply: upper lower outerwear bag glasses hat."
Q = "attributes?"
BASE = "Qwen/Qwen3.5-2B"
SIZE = (128, 256)  # crop size w, h in pixels (multiples of 32), set by --size
FMT = "v2"  # "v2": system prompt, "attributes?" text and an empty think block. "v3": image only, no think block (about 20 fewer prompt tokens)
V3_PROMPT = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n<|im_start|>assistant\n"
NV = COLV.index("nv")


def words(code):
    a = [ord(c) - 97 for c in code]
    return " ".join([COLV[a[0]], COLV[a[1]], OUTV[a[2]], YN[a[3]], YN[a[4]], YN[a[5]]])


def to_code(w):
    a = w.split()
    try:
        return [COLV.index(a[0]), COLV.index(a[1]), OUTV.index(a[2]), YN.index(a[3]), YN.index(a[4]), YN.index(a[5])]
    except (ValueError, IndexError):
        return None


# ---------------------------------------------------------------- data
class Data(torch.utils.data.Dataset):
    def __init__(self, items, train, seed=0):
        self.items, self.train = items, train  # item: (kind, array_or_bytes, code)
        self.seed = seed

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        kind, src, code = self.items[i]
        img = cv2.cvtColor(cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) if isinstance(src, (bytes, bytearray)) else src
        code = list(code)
        if self.train:
            rng = np.random.default_rng((self.seed, i, int(time.time() * 1000) % 100000))
            h, w = img.shape[:2]
            if rng.random() < .5:
                img = img[:, ::-1]
            if kind == "m" and rng.random() < .25 and code[1] != NV:
                img = img[:int(h * (.4 + .2 * rng.random()))]
                code[1] = NV
            elif rng.random() < .45:
                t, b, l, r = (int(v * h * .08) for v in rng.random(4))
                img = img[t:h - b, l:w - r]
            if rng.random() < .5:
                s = .3 + .5 * rng.random()
                hh, ww = img.shape[:2]
                img = cv2.resize(cv2.resize(np.ascontiguousarray(img), (max(8, int(ww * s)), max(16, int(hh * s))), interpolation=cv2.INTER_AREA), (ww, hh))
        img = cv2.resize(np.ascontiguousarray(img), SIZE, interpolation=cv2.INTER_CUBIC)
        if self.train:
            img = np.clip((img.astype(np.float32) - 128) * (.7 + .6 * rng.random()) + 128 + (rng.random() - .5) * 60, 0, 255).astype(np.uint8)
        return Image.fromarray(img), code


def answer(code):
    return " ".join([COLV[code[0]], COLV[code[1]], OUTV[code[2]], YN[code[3]], YN[code[4]], YN[code[5]]])


def build_items(root, attr, pa_paths, blob, args):
    lab = json.loads(zlib.decompress(base64.b64decode(blob)))
    files = sorted((root / "bounding_box_train").glob("*.jpg"))
    ids = {i: k for k, i in enumerate(attr["train"]["ids"])}
    names = [f for f in files if ids.get(f.name.split("_")[0]) is not None]
    items = []
    for f, row in zip(names, lab["market"]):
        items.append(("m", f.read_bytes(), [ord(c) - 97 for c in row]))
    import pandas as pd
    df = pd.read_parquet(pa_paths["train"]).iloc[lab["pa_idx"]]
    for c, row in zip(df["image"], lab["pa"]):
        items.append(("p", c["bytes"], [ord(ch) - 97 for ch in row]))
    if getattr(args, "oversample", False):  # rare positives seen more often, so recall on hat, glasses and coat improves
        extra = []
        for it in items:
            code = it[2]
            extra += [it] * ((3 if code[5] == 1 else 0) + (1 if code[4] == 1 else 0) + (2 if code[2] == 1 else 0))
        items = items + extra
    return items


def eval_items(root, attr, pa_paths, n):
    mx, mu, md, mb = kd.market(root, attr, "test", limit=n, seed=1)
    px, pu, pd_, pb = kd.pa100k(pa_paths["val"], n, 1)
    return (mx, mu, md, mb), (px, pu, pd_, pb)


# ---------------------------------------------------------------- model
def load_model(dtype):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(BASE)
    proc.image_processor.size = {"shortest_edge": 1024, "longest_edge": 16777216}  # keep 128x256 at 16x8 patches like llama.cpp
    model = AutoModelForImageTextToText.from_pretrained(BASE, torch_dtype=dtype).to("cuda")
    return proc, model


def prompt_text(proc):
    if FMT == "v3":
        return V3_PROMPT
    m = [{"role": "system", "content": SYS}, {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": Q}]}]
    return proc.apply_chat_template(m, add_generation_prompt=True, enable_thinking=False, tokenize=False)


def collate_fn(proc, prompt):
    tok = proc.tokenizer

    def f(batch):
        imgs = [b[0] for b in batch]
        enc = proc(text=[prompt] * len(batch), images=imgs, return_tensors="pt")
        ids, lab, mm = [], [], []
        P = enc["input_ids"].shape[1]
        for k, (_, code) in enumerate(batch):
            a = tok(answer(code) + "<|im_end|>", add_special_tokens=False).input_ids
            ids.append(enc["input_ids"][k].tolist() + a)
            lab.append([-100] * P + a)
            mm.append(enc["mm_token_type_ids"][k].tolist() + [0] * len(a))
        L = max(len(x) for x in ids)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        input_ids = torch.tensor([x + [pad] * (L - len(x)) for x in ids])
        labels = torch.tensor([x + [-100] * (L - len(x)) for x in lab])
        att = torch.tensor([[1] * len(x) + [0] * (L - len(x)) for x in ids])
        mmt = torch.tensor([x + [0] * (L - len(x)) for x in mm])
        return dict(input_ids=input_ids, attention_mask=att, labels=labels, mm_token_type_ids=mmt, pixel_values=enc["pixel_values"], image_grid_thw=enc["image_grid_thw"])
    return f


@torch.no_grad()
def predict(proc, model, prompt, imgs, bs=32):
    proc.tokenizer.padding_side = "left"
    out = []
    for s in range(0, len(imgs), bs):
        chunk = imgs[s:s + bs]
        enc = proc(text=[prompt] * len(chunk), images=chunk, return_tensors="pt", padding=True).to("cuda")
        enc["pixel_values"] = enc["pixel_values"].to(model.dtype)
        gen = model.generate(**enc, max_new_tokens=10, do_sample=False)
        out += [t.strip() for t in proc.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


def score(texts, up, dn, bi_glasses, bi_bag, bi_coat, bi_hat, is_pa):
    s = {k: [0, 0] for k in ("upper", "lower", "bag", "glasses", "hat", "coat")}
    bad = 0
    for k, t in enumerate(texts):
        c = to_code(t)
        if c is None:
            bad += 1
            continue
        if up[k] >= 0:
            s["upper"][1] += 1; s["upper"][0] += COLV[c[0]] == kd.COL[up[k]]
        if dn[k] >= 0:
            s["lower"][1] += 1; s["lower"][0] += COLV[c[1]] == kd.COL[dn[k]] or (kd.COL[dn[k]] == "not_visible" and c[1] == NV)
        if bi_bag[k] >= 0 and c[3] != 2:
            s["bag"][1] += 1; s["bag"][0] += c[3] == int(bi_bag[k] > .5)
        if bi_glasses[k] >= 0 and c[4] != 2:
            s["glasses"][1] += 1; s["glasses"][0] += c[4] == int(bi_glasses[k] > .5)
        if bi_hat[k] >= 0 and c[5] != 2:
            s["hat"][1] += 1; s["hat"][0] += c[5] == int(bi_hat[k] > .5)
        if bi_coat[k] >= 0:
            s["coat"][1] += 1; s["coat"][0] += (OUTV[c[2]] == "coat") == bool(bi_coat[k] > .5)
    r = {k: round(v[0] / max(1, v[1]), 3) for k, v in s.items()}
    r["n"] = {k: v[1] for k, v in s.items()}
    r["unparsed"] = bad
    return r


def evaluate(proc, model, prompt, evs, log):
    res = {}
    (mx, mu, md, mb), (px, pu, pd_, pb) = evs
    imgs = [Image.fromarray(cv2.resize(x, SIZE, interpolation=cv2.INTER_CUBIC)) for x in mx]
    t = predict(proc, model, prompt, imgs)
    res["market_test"] = score(t, mu, md, np.full(len(mx), -1.0), mb[:, 1], np.full(len(mx), -1.0), mb[:, 3], False)
    res["market_samples"] = t[:5]
    imgs = [Image.fromarray(cv2.resize(x, SIZE, interpolation=cv2.INTER_CUBIC)) for x in px]
    t = predict(proc, model, prompt, imgs)
    res["pa_val"] = score(t, pu, pd_, pb[:, 0], pb[:, 1], pb[:, 2], pb[:, 3], True)
    res["pa_samples"] = t[:5]
    log(json.dumps(res))
    return res


def step_loss(model, b):
    return model(**b).loss  # run F replaces this, see kaggle_run_f_cell.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/kaggle/working")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--base", default="Qwen/Qwen3.5-2B")
    ap.add_argument("--size", default="128x256", help="crop WxH, multiples of 32")
    ap.add_argument("--minutes", type=float, default=75)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--n-eval", type=int, default=500)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--fmt", default="v2", choices=["v2", "v3"])
    ap.add_argument("--oversample", action="store_true")
    args = ap.parse_args()
    global BASE, SIZE, FMT
    BASE = args.base
    FMT = args.fmt
    SIZE = tuple(int(x) for x in args.size.split("x"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "train.log").open("a")

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n"); logf.flush()

    t0 = time.time()
    root, attr, pa = kd.fetch(out)
    items = build_items(root, attr, pa, LABEL_BLOB, args)
    evs = eval_items(root, attr, pa, 60 if args.smoke else args.n_eval)
    if args.smoke:
        items = items[:64] + items[-64:]
    log(f"data {len(items)} items, eval {len(evs[0][0])}+{len(evs[1][0])}, {time.time() - t0:.0f}s")
    rng = np.random.default_rng(0)
    order = rng.permutation(len(items))
    items = [items[i] for i in order]

    dtype = getattr(torch, args.dtype)
    proc, model = load_model(dtype)
    prompt = prompt_text(proc)
    log("prompt:", repr(prompt))
    log("zero-shot sample:", predict(proc, model, prompt, [Image.fromarray(cv2.resize(evs[0][0][0], SIZE))])[0:1])

    from peft import LoraConfig, get_peft_model
    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "visual" not in n and "vision" not in n and "lm_head" not in n and n.split(".")[-1] not in ("in_proj_a", "in_proj_b")]
    leaf = sorted({n.split(".")[-1] for n in names})
    log("linear leaf names:", leaf)
    cfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=.05, target_modules=leaf, exclude_modules=r".*(visual|vision).*", bias="none")
    model = get_peft_model(model, cfg)
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    ds = Data(items, True)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True, num_workers=4, collate_fn=collate_fn(proc, prompt), drop_last=True, persistent_workers=True)
    steps = int(len(dl) * args.epochs) // args.accum
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 40) * (0.5 * (1 + np.cos(np.pi * min(1, s / max(1, steps))))))
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16))
    model.train()
    step, run, t1, micro = 0, 0.0, time.time(), 0
    done = False
    opt.zero_grad()
    while not done:
        for b in dl:
            if step == 0 and micro == 0:
                log("first batch ready", f"{time.time() - t1:.1f}s", {k: tuple(v.shape) for k, v in b.items()})
            b = {k: v.to("cuda") for k, v in b.items()}
            b["pixel_values"] = b["pixel_values"].to(dtype)
            with torch.autocast("cuda", dtype=dtype):
                loss = step_loss(model, b)
            if not torch.isfinite(loss):
                log("non-finite loss at step", step, "dtype", args.dtype)
                if step < 10 and args.dtype != "float32":
                    raise SystemExit("rerun with --dtype float32")
                opt.zero_grad(); micro = 0; continue
            scaler.scale(loss / args.accum).backward()
            micro += 1
            lv = loss.item()
            run = lv if (step == 0 and micro == 1) else .95 * run + .05 * lv
            if micro < args.accum:
                continue
            micro = 0
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
            step += 1
            if step % 25 == 0 or step <= 10:
                log(f"step {step}/{steps} loss {run:.4f} lr {sched.get_last_lr()[0]:.2e} {(time.time() - t1) / step:.2f}s/step elapsed {(time.time() - t0) / 60:.1f}min")
            if step % 300 == 0:
                model.save_pretrained(out / "adapter")
            if step >= steps or (time.time() - t0) / 60 > args.minutes:
                done = True
                break
    model.save_pretrained(out / "adapter")
    log(f"trained {step} steps in {(time.time() - t1) / 60:.1f} min")
    model.eval()
    res = evaluate(proc, model, prompt, evs, log)
    res["steps"] = step
    (out / "eval.json").write_text(json.dumps(res, indent=1))
    log("done")


if __name__ == "__main__":
    main()
