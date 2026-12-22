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


class ShortVLMClient:
    def __init__(self, server="http://127.0.0.1:8080", size=(128, 256), max_tokens=6, system=SYSTEM, timeout=60, clock=time, thresholds=None, min_thr_height=100, fovea=False):
        self.fovea = fovea
        self.url = server.rstrip("/") + "/v1/chat/completions"
        self.size, self.max_tokens, self.timeout, self.clock, self.system = size, max_tokens, timeout, clock, system
        self.thr, self.min_thr_height = thresholds, min_thr_height
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def describe(self, jpeg):
        t0 = self.clock.monotonic()
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return self._out(jpeg, t0, None, "request_error: undecodable crop")
        crop_h = image.shape[0]
        small = foveated_input(image, self.size) if self.fovea else cv2.resize(image, self.size)
        b64 = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()
        image_part = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}
        if self.system is None:  # v3 format: image only, the server template adds the rest
            messages = [{"role": "user", "content": [image_part]}]
        else:
            messages = [{"role": "system", "content": self.system},
                        {"role": "user", "content": [image_part, {"type": "text", "text": "attributes?"}]}]
        body = dict(messages=messages,
                    max_tokens=self.max_tokens, temperature=0, cache_prompt=True,
                    **({"logprobs": True, "top_logprobs": 6} if self.thr else {}),
                    chat_template_kwargs={"enable_thinking": False})
        try:
            req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
            d = json.loads(urllib.request.urlopen(req, timeout=self.timeout).read())
        except Exception as e:  # network or server error is reported, never raised
            return self._out(jpeg, t0, None, f"request_error: {e}")
        parsed = parse_answer(d["choices"][0]["message"]["content"].split("</think>")[-1].strip())
        if parsed is None:
            return self._out(jpeg, t0, None, "parse_error: short answer")
        person, extra = parsed
        # Far people (short crops) are too small to see glasses or a hat, so lowering the bar there only adds false positives.
        if self.thr and crop_h >= self.min_thr_height:
            person, extra = apply_thresholds(person, extra, token_probs(d["choices"][0]), self.thr)
        response = {"choices": [{"message": {"content": json.dumps({"people": [person]})}, "finish_reason": "stop"}],
                    "model": "edgelog-vlm08", "extra": extra}
        return self._out(jpeg, t0, response, None)

    def _out(self, jpeg, t0, response, error):
        t1 = self.clock.monotonic()
        return {"request": {"model": "edgelog-vlm08", "image_bytes": len(jpeg)}, "response": response, "error": error,
                "preprocess_s": 0.0, "t_send_mono": t0, "t_recv_mono": t1, "n_images": 1}


def foveated_input(image, size):
    """Body at the model size plus a head strip stacked on top, so glasses stay visible at 96 px wide. Must match training (make_input)."""
    h, w = image.shape[:2]
    if h > 256:
        image = cv2.resize(image, (max(8, round(w * 256 / h)), 256), interpolation=cv2.INTER_AREA)
        h, w = image.shape[:2]
    body = cv2.resize(image, size, interpolation=cv2.INTER_CUBIC)
    head = cv2.resize(image[:max(8, int(h * .2)), int(w * .15):int(w * .85)], (size[0], 64), interpolation=cv2.INTER_CUBIC)
    return np.concatenate([head, body], 0)


def make_short_client(server="http://127.0.0.1:8080"):
    w, h = (int(x) for x in os.environ.get("VLM_SIZE", "96x192").split("x"))
    fmt = os.environ.get("VLM_PROMPT", "v2")
    thr = os.environ.get("VLM_THR", "")
    thresholds = None if thr == "off" else parse_thresholds(thr)
    min_h = int(os.environ.get("VLM_THR_MIN_H", "100"))
    return ShortVLMClient(server, (w, h), system={"v1": SYSTEM_V1, "v3": None}.get(fmt, SYSTEM), thresholds=thresholds, min_thr_height=min_h, fovea=os.environ.get("VLM_FOVEA", "") == "1")
