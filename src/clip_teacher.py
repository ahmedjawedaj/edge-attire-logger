"""Zero-shot CLIP teacher for clothing attributes. Used offline to label crops for distillation
and as an accuracy reference. Not run on the Pi."""
import cv2
import numpy as np
import torch

from .fast_colour import _layout, _region

COLOURS = ["black", "white", "grey", "brown", "red", "orange", "yellow", "green", "blue", "purple", "pink"]
UP_T = ["a photo of a person wearing a {} top", "a person in a {} shirt", "a {} jacket or sweater worn by a person"]
LO_T = ["a photo of a person wearing {} trousers", "a person in {} jeans or pants", "a person wearing a {} skirt or shorts"]
OUTER = {"none": ["a person wearing only a t-shirt or shirt", "a person in short sleeves"],
         "jacket": ["a person wearing a jacket", "a person in a zipped jacket"],
         "coat": ["a person wearing a long coat", "a person in an overcoat"],
         "hoodie": ["a person wearing a hoodie", "a person in a hooded sweatshirt"]}
BAG = {"present": ["a person carrying a bag", "a person with a backpack", "a person with a handbag on the shoulder"],
       "absent": ["a person with empty hands and no bag", "a person walking without carrying anything"]}
GLASSES = {"present": ["a person wearing glasses", "a person wearing sunglasses"],
           "absent": ["a person without glasses", "a person with a bare face"]}


def _square(bgr, size=224):
    h, w = bgr.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s, 3), 128, np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = bgr
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


class Teacher:
    def __init__(self, model="ViT-B-32", pretrained="openai", threads=2):
        import open_clip
        torch.set_num_threads(threads)
        self.m, _, _ = open_clip.create_model_and_transforms(model, pretrained=pretrained)
        self.m.eval()
        self.tok = open_clip.get_tokenizer(model)
        self.mean = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
        self.std = np.array([0.26862954, 0.26130259, 0.27577711], np.float32)
        self.t_up = self._text([t.format(c) for c in COLOURS for t in UP_T], len(COLOURS), len(UP_T))
        self.t_lo = self._text([t.format(c) for c in COLOURS for t in LO_T], len(COLOURS), len(LO_T))
        self.t_out = {k: self._text(v, 1, len(v))[0] for k, v in OUTER.items()}
        self.t_bag = {k: self._text(v, 1, len(v))[0] for k, v in BAG.items()}
        self.t_gl = {k: self._text(v, 1, len(v))[0] for k, v in GLASSES.items()}

    @torch.no_grad()
    def _text(self, prompts, n, k):
        f = self.m.encode_text(self.tok(prompts))
        f = f / f.norm(dim=-1, keepdim=True)
        return f.reshape(n, k, -1).mean(1)

    @torch.no_grad()
    def embed(self, bgrs):
        x = np.stack([((cv2.cvtColor(_square(b), cv2.COLOR_BGR2RGB).astype(np.float32) / 255 - self.mean) / self.std)
                      .transpose(2, 0, 1) for b in bgrs])
        f = self.m.encode_image(torch.from_numpy(x))
        return f / f.norm(dim=-1, keepdim=True)

    def _probs(self, f, text, temp=100.0):
        return torch.softmax(temp * f @ text.T, dim=-1).numpy()

    def label(self, bgr):
        """Soft labels for one person crop: dict of probability vectors."""
        h, w = bgr.shape[:2]
        up_box, lo_box = _layout(w, h)
        whole = (0, 0, w, h)
        parts = [bgr, _region(bgr, whole, up_box)]
        if lo_box is not None:
            parts.append(_region(bgr, whole, lo_box))
        f = self.embed(parts)
        out = {"upper": self._probs(f[1:2], self.t_up)[0]}
        out["lower"] = self._probs(f[2:3], self.t_lo)[0] if lo_box is not None else None
        for name, table in (("outer", self.t_out), ("bag", self.t_bag), ("glasses", self.t_gl)):
            keys = list(table)
            out[name] = dict(zip(keys, self._probs(f[0:1], torch.stack([table[k] for k in keys]))[0]))
        return out
