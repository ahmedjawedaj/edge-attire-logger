"""Describe client for the fine-tuned short-answer VLM (Qwen3.5 LoRA, llama-server).

Same describe(jpeg) contract as VLMClient and FastClient, so the group pipeline, the record
parser and the sink are unchanged. The v2 model answers with six single-token words
`upper lower outerwear bag glasses hat`, which this client maps to the clothing schema.
The v1 model answers with the first five only (set VLM_PROMPT=v1).

The hat answer is not part of the shared five-field schema, so it travels beside the person in the
response as `extra` and is saved with the exchange. Adding it to the schema is a team decision.
"""
import base64
import json
import math
import os
import time
import urllib.request

import cv2
import numpy as np

SYSTEM_V1 = "Describe the person. Reply: upper lower outerwear bag glasses."
SYSTEM = "Describe the person. Reply: upper lower outerwear bag glasses hat."
COLOUR = {"multi": "multicolour", "nv": "not_visible", "unk": "unknown"}
OUTERWEAR = {"nv": "not_visible", "unk": "unknown"}
YESNO = {"yes": "present", "no": "absent", "nv": "not_visible", "unk": "unknown"}


# Probability thresholds measured on 1112 unseen PA-100K crops on the Pi (docs/VLM_PATH.md).
# Plain argmax is about 0.5. Lower values trade precision for recall on the rare attributes.
DEFAULT_THR = {"glasses": 0.25, "hat": 0.25, "coat": 0.25, "bag": 0.5}


def parse_thresholds(text):
    thr = dict(DEFAULT_THR)
    for part in (text or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            thr[k.strip()] = float(v)
    return thr


def token_probs(choice, n=6):
    """Per answer position, summed probability by lower-cased word, from llama-server top_logprobs."""
    out = []
    for item in ((choice.get("logprobs") or {}).get("content") or [])[:n]:
        acc = {}
        for t in item.get("top_logprobs") or [{"token": item["token"], "logprob": item["logprob"]}]:
            k = t["token"].strip().lower()
            acc[k] = acc.get(k, 0.0) + math.exp(t["logprob"])
        out.append(acc)
    return out


def apply_thresholds(person, extra, probs, thr):
    """Flip an absent answer to present when its probability reaches the threshold."""
    if len(probs) > 2 and person["outerwear"] in ("none", "unknown") and probs[2].get("coat", 0) >= thr["coat"]:
        person["outerwear"] = "coat"
    if len(probs) > 3 and person["bag"] == "absent" and probs[3].get("yes", 0) >= thr["bag"]:
        person["bag"] = "present"
    if len(probs) > 4 and person["glasses"] == "absent" and probs[4].get("yes", 0) >= thr["glasses"]:
        person["glasses"] = "present"
    if len(probs) > 5 and extra.get("hat") == "absent" and probs[5].get("yes", 0) >= thr["hat"]:
        extra["hat"] = "present"
    return person, extra


def parse_answer(text):
    p = text.split()
    if len(p) < 5:
        return None
    person = {"upper_colour": COLOUR.get(p[0], p[0]), "lower_colour": COLOUR.get(p[1], p[1]),
            "outerwear": OUTERWEAR.get(p[2], p[2]), "bag": YESNO.get(p[3], p[3]),
            "glasses": YESNO.get(p[4], p[4])}
    extra = {"hat": YESNO.get(p[5], p[5])} if len(p) > 5 else {}
    return person, extra


# v4 answer: "upper lower X". X is one letter for outerwear, bag, glasses and hat together (5 x 2 x 2 x 2 = 40), so a call
# decodes three tokens and not six. The order must match training/kaggle_vlm_lora.py run E.
JOINT_OUTER = ("none", "coat", "hoodie", "jacket", "other")
JOINT_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZbcdefghijklmno"
JOINT = {c: (o, b, g, h) for c, (o, b, g, h) in zip(JOINT_LETTERS, (
    (o, b, g, h) for o in JOINT_OUTER for b in (0, 1) for g in (0, 1) for h in (0, 1)))}


COLOUR_WORDS = ("black", "white", "grey", "red", "blue", "green", "yellow", "orange", "pink", "purple", "brown", "multi", "nv", "unk")


def joint_grammar(tokenize):
    """Grammar for colour, colour, letter in whole tokens. With the legs out of view the model may skip the second word.

    tokenize(text) returns the token ids. Returns None if a word is not one token, then the answer stays free."""
    def ids(words):
        tokens = [tokenize(w) for w in words]
        return [t[0] for t in tokens] if all(len(t) == 1 for t in tokens) else None
    groups = ids(COLOUR_WORDS), ids([" " + w for w in COLOUR_WORDS]), ids([" " + c for c in JOINT_LETTERS])
    if None in groups:
        return None
    return "root ::= " + " ".join("(" + " | ".join(f"<[{i}]>" for i in g) + ")" for g in groups)


def letter_probs(choice):
    """Probability of each joint letter at the third answer position, normalised over the letters."""
    content = (choice.get("logprobs") or {}).get("content") or []
    acc = {}
    for t in (content[2].get("top_logprobs") or [content[2]]) if len(content) > 2 else []:
        c = t["token"].strip()
        if c in JOINT:
            acc[c] = acc.get(c, 0.0) + math.exp(t["logprob"])
    total = sum(acc.values())
    return {c: p / total for c, p in acc.items()} if total else {}


def colour_probs(choice):
    """Probability of each colour word at the first two answer positions, normalised over the colour words."""
    out = {}
    for name, acc in zip(("upper", "lower"), token_probs(choice, 2)):
        acc = {w: p for w, p in acc.items() if w in COLOUR_WORDS}
        total = sum(acc.values())
        if total:
            out[name] = {w: p / total for w, p in acc.items()}
    return out if len(out) == 2 else {}


def parse_joint(choice, thr=None):
    """Read the v4 answer. Each attribute is decided on its own probability, summed over all letters that contain it."""
    words = choice["message"]["content"].split("</think>")[-1].split()
    if len(words) < 3 or words[2] not in JOINT:
        return None
    return decide_joint(words[:2], letter_probs(choice) or {words[2]: 1.0}, thr)


def decide_joint(words, probs, thr=None):
    """Turn the two colour words and the letter probabilities into one description."""
    thr = thr or {}
    outer = {o: sum(p for c, p in probs.items() if JOINT[c][0] == o) for o in JOINT_OUTER}
    worn = max(JOINT_OUTER[1:], key=outer.get)
    yes = {n: sum(p for c, p in probs.items() if JOINT[c][i]) for i, n in ((1, "bag"), (2, "glasses"), (3, "hat"))}
    state = lambda n: "present" if yes[n] >= thr.get(n, .5) else "absent"
    person = {"upper_colour": COLOUR.get(words[0], words[0]), "lower_colour": COLOUR.get(words[1], words[1]),
              "outerwear": worn if 1 - outer["none"] >= thr.get("coat", .5) else "none",
              "bag": state("bag"), "glasses": state("glasses")}
    return person, {"hat": state("hat")}


class ShortVLMClient:
    def __init__(self, server="http://127.0.0.1:8080", size=(128, 256), max_tokens=6, system=SYSTEM, timeout=60, clock=time, thresholds=None, min_thr_height=100, fovea=False, joint=False, locator=None, mean_colours=False):
        self.joint, self.locator, self.mean_colours = joint, locator, mean_colours
        max_tokens = 3 if joint else max_tokens
        self.fovea = fovea
        self.url = server.rstrip("/") + "/v1/chat/completions"
        self.size, self.max_tokens, self.timeout, self.clock, self.system = size, max_tokens, timeout, clock, system
        self.thr, self.min_thr_height = thresholds, min_thr_height
        self.cancelled = False
        self.base, self.grammar = server.rstrip("/"), ""

    def _grammar(self):
        """Built once from the server's own tokenizer."""
        if self.grammar == "":
            def tokenize(text):
                req = urllib.request.Request(self.base + "/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
                return json.loads(urllib.request.urlopen(req, timeout=5).read())["tokens"]
            try:
                self.grammar = joint_grammar(tokenize)
            except Exception:  # not ready yet: the request below reports it, and the next person tries again
                return None
        return self.grammar

    def cancel(self):
        self.cancelled = True

    def describe(self, jpeg):
        t0 = self.clock.monotonic()
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return self._out(jpeg, t0, None, "request_error: undecodable crop")
        crop_h = image.shape[0]
        small = foveated_input(image, self.size, self.locator) if self.fovea else cv2.resize(image, self.size)
        b64 = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()
        image_part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}
        if self.system is None:  # v3 format: image only, the server template adds the rest
            messages = [{"role": "user", "content": [image_part]}]
        else:
            messages = [{"role": "system", "content": self.system},
                        {"role": "user", "content": [image_part, {"type": "text", "text": "attributes?"}]}]
        body = dict(messages=messages,
                    max_tokens=self.max_tokens, temperature=0, cache_prompt=True,
                    **({"logprobs": True, "top_logprobs": 60 if self.joint else 6} if self.thr or self.joint else {}),
                    **({"grammar": self._grammar()} if self.joint and self._grammar() else {}),
                    chat_template_kwargs={"enable_thinking": False})
        try:
            req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=self.timeout).read())
        except Exception as e:  # network or server error is reported, never raised
            return self._out(jpeg, t0, None, f"request_error: {e}")
        if self.joint:
            parsed = parse_joint(d["choices"][0], self.thr if crop_h >= self.min_thr_height else None)
        else:
            parsed = parse_answer(d["choices"][0]["message"]["content"].split("</think>")[-1].strip())
        if parsed is None:
            return self._out(jpeg, t0, None, "parse_error: short answer")
        person, extra = parsed
        # Far people (short crops) are too small to see glasses or a hat, so lowering the bar there only adds false positives.
        if self.thr and not self.joint and crop_h >= self.min_thr_height:
            person, extra = apply_thresholds(person, extra, token_probs(d["choices"][0]), self.thr)
        response = {"choices": [{"message": {"content": json.dumps({"people": [person]})}, "finish_reason": "stop"}],
                    "model": "edgelog-vlm08", "extra": extra}
        if self.joint:  # kept so that a second look at the same person can be combined with this one
            raw = d["choices"][0]
            words = raw["message"]["content"].split("</think>")[-1].split()
            response["joint"] = {"words": words[:2], "letters": letter_probs(raw) or {words[2]: 1.0},
                                 "colours": colour_probs(raw), "tall": crop_h >= self.min_thr_height}
        return self._out(jpeg, t0, response, None)

    def combine(self, first, second):
        """Two looks at one person. Outerwear, bag, glasses and hat use the mean probability of all looks so far, because a later
        one is usually closer to the face. Colours stay with the first look, where the legs are in view, or with
        `mean_colours` they use the mean of all looks as well. `first` can already be a combined answer, it then counts more."""
        a, b = first["joint"], second["joint"]
        n = a.get("looks", 1)

        def mean(x, y):
            return {c: (n * x.get(c, 0.0) + y.get(c, 0.0)) / (n + 1) for c in {*x, *y}}

        letters, words, colours = mean(a["letters"], b["letters"]), a["words"], a.get("colours", {})
        if self.mean_colours and colours and b.get("colours"):
            colours = {name: mean(colours[name], b["colours"][name]) for name in colours}
            words = [max(colours[name], key=colours[name].get) for name in ("upper", "lower")]
        person, extra = decide_joint(words, letters, self.thr if a["tall"] or b["tall"] else None)
        joint = {"words": words, "letters": letters, "colours": colours, "tall": a["tall"] or b["tall"], "looks": n + 1}
        return {**second, "choices": [{"message": {"content": json.dumps({"people": [person]})}, "finish_reason": "stop"}],
                "extra": extra, "joint": joint}

    def _out(self, jpeg, t0, response, error):
        t1 = self.clock.monotonic()
        return {"request": {"model": "edgelog-vlm08", "image_bytes": len(jpeg)}, "response": response, "error": error,
                "preprocess_s": 0.0, "t_send_mono": t0, "t_recv_mono": t1, "n_images": 1}


def foveated_input(image, size, locator=None):
    """Body at the model size plus a head strip stacked on top, so glasses stay visible at 96 px wide. Must match training (make_input)."""
    rows, top = max(64, size[1] // 3 // 32 * 32), max(256, size[1] * 4 // 3)  # 64 and 256 at 96x192, twice that at 192x384
    head = locator.strip(image, (size[0], rows)) if locator else None  # from the full resolution crop
    h, w = image.shape[:2]
    if h > top:
        image = cv2.resize(image, (max(8, round(w * top / h)), top), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
    body = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    if head is None:
        head = cv2.resize(image[:max(8, int(h * .2)), int(w * .15):int(w * .85)], (size[0], rows), interpolation=cv2.INTER_CUBIC)
    return np.concatenate([head, body], 0)


def make_short_client(server="http://127.0.0.1:8080", size=None):
    w, h = (int(x) for x in (size or os.environ.get("VLM_SIZE", "96x192")).split("x"))
    fmt = os.environ.get("VLM_PROMPT", "v2")
    thr = os.environ.get("VLM_THR", "")
    thresholds = None if thr == "off" else parse_thresholds(thr)
    min_h = int(os.environ.get("VLM_THR_MIN_H", "100"))
    locator = None
    if fmt == "v5":  # run G: the head strip is cut by a head locator
        from src.head_crop import HeadLocator
        locator = HeadLocator(os.environ.get("VLM_HEAD", "models/pose_int8_160.onnx"))
    return ShortVLMClient(server, (w, h), system={"v1": SYSTEM_V1, "v3": None, "v4": None, "v5": None}.get(fmt, SYSTEM), thresholds=thresholds, min_thr_height=min_h, fovea=os.environ.get("VLM_FOVEA", "") == "1", joint=fmt in ("v4", "v5"), locator=locator)
