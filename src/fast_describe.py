"""A describe client that never calls a model.

It has the same `describe(jpeg)` contract as VLMClient, so the group pipeline, the record parser
and the sink are unchanged. Colours come from pixels (src/fast_colour.py), which takes a few
milliseconds per person. Attributes that need a model (outerwear, bag, glasses) are reported as
"unknown" rather than guessed, unless an `extras` callable supplies them.
"""
import json
import time

import cv2
import numpy as np

from .fast_colour import clothing_colours

DEFAULTS = {"outerwear": "unknown", "bag": "unknown", "glasses": "unknown"}


class FastClient:
    def __init__(self, extras=None, clock=time):
        self.extras = extras
        self.clock = clock
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def describe(self, jpeg):
        t0 = self.clock.monotonic()
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        error = response = None
        if image is None:
            error = "request_error: undecodable crop"
        else:
            h, w = image.shape[:2]
            person = {**DEFAULTS, **clothing_colours(image, (0, 0, w, h))}
            if self.extras is not None:
                person.update(self.extras(image))
            content = json.dumps({"people": [person]})
            response = {"choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                        "model": "fast-colour"}
        t1 = self.clock.monotonic()
        return {"request": {"model": "fast-colour", "image_bytes": len(jpeg)}, "response": response,
                "error": error, "preprocess_s": 0.0, "t_send_mono": t0, "t_recv_mono": t1, "n_images": 1}


def make_fast_client(attrs_dir=None):
    """FastClient, optionally with the student model (colours, glasses, bag) from `attrs_dir`."""
    if not attrs_dir:
        return FastClient()
    from pathlib import Path
    from .attr_model import AttrModel
    d = Path(attrs_dir)
    return FastClient(extras=AttrModel(d / "attrs2_fp32.onnx", d / "meta.json"))
