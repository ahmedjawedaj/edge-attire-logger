"""Small ONNX student for clothing attributes, used as FastClient extras.

Trained by training/train_attrs2.py: colours from Market-1501 labels, glasses and bag from PA-100K.
Input is the person crop resized to 128x64. Outputs: upper colour, lower colour, four presence heads.

Rules for turning probabilities into answers:
* A colour is taken from the student only when its top probability is at least `conf_min`.
  Otherwise the pixel reader's answer (already in the person dict) is kept.
* The lower colour is only overridden for full-length boxes (height over 1.75x width). Shorter boxes
  have no visible legs and keep the pixel reader's "not_visible".
* Glasses and bag are "present" above the `hi` threshold, "absent" below `lo`, else "unknown".
  Thresholds were picked on PA-100K validation, see meta.json for the test precision they give.
* Outerwear is not reported, the model could not identify long coats reliably.
"""
import json
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def _softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


class AttrModel:
    def __init__(self, path, meta):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        m = json.loads(Path(meta).read_text())
        self.cols, self.bin, (self.h, self.w) = m["cols"], m["bin"], m["size"]
        self.th, self.conf_min = m["thresholds"], m.get("conf_min", 0.5)
        self.nv = self.cols.index("not_visible")

    def run(self, bgr):
        x = cv2.cvtColor(cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        x = ((x.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        up, down, binary = self.sess.run(None, {self.name: x})
        return _softmax(up[0]), _softmax(down[0]), 1 / (1 + np.exp(-binary[0]))

    def _presence(self, name, p):
        hi, lo = self.th[name]["hi"], self.th[name]["lo"]
        if hi is not None and p >= hi:
            return "present"
        if lo is not None and p <= lo:
            return "absent"
        return "unknown"

    def __call__(self, bgr):
        up, down, binary = self.run(bgr)
        out = {}
        top = int(up.argmax())
        if up[top] >= self.conf_min and top != self.nv:
            out["upper_colour"] = self.cols[top]
        if bgr.shape[0] > 1.75 * bgr.shape[1]:
            body = down[:self.nv]
            top = int(body.argmax())
            if body[top] >= self.conf_min:
                out["lower_colour"] = self.cols[top]
        p = dict(zip(self.bin, binary))
        out["glasses"] = self._presence("glasses", p["glasses"])
        out["bag"] = self._presence("bag", p["bag"])
        return out
