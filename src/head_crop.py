"""Cut the head of a person crop tightly, so that thin glasses survive a 96 pixel wide model input.

A small INT8 pose model (YOLOv8n-pose at 160 pixels) says where the head is. It does not say who it is, and nothing is
stored. The arithmetic must stay equal to training/kaggle_run_g_cell.py, tests/test_head_crop.py checks the geometry.
"""
import cv2
import numpy as np

FACE, SHOULDERS = slice(0, 5), slice(5, 7)  # COCO keypoints: nose, eyes, ears, then the shoulders


def head_box(points, scale=1.0):
    """17 x (x, y, score) to a 3:2 box around the head, or None when too few points are visible."""
    k = np.asarray(points, float) * [scale, scale, 1]
    face, shoulders, sizes = k[FACE], k[SHOULDERS], []
    seen = face[:, 2] > .4
    if seen.sum() < 2:
        return None
    cx, cy = face[seen, :2].mean(0)
    if (shoulders[:, 2] > .4).all():
        sizes.append(abs(shoulders[:, 1].mean() - cy) * 1.15)
    if seen[1:3].all():
        sizes.append(np.hypot(*(face[1, :2] - face[2, :2])) * 2.6)
    if seen[3:5].all():
        sizes.append(np.hypot(*(face[3, :2] - face[4, :2])) * 1.35)
    if not sizes or max(sizes) < 4:
        return None
    h = max(sizes)  # the largest estimate, because a turned head shortens the others
    return [cx - .75 * h, cy - .55 * h, cx + .75 * h, cy + .45 * h]


def cut(image, box, size):
    """Resample a box to the strip size. The box may leave the image, the border is repeated."""
    x0, y0, x1, y1 = box
    m = np.array([[(x1 - x0) / size[0], 0, x0], [0, (y1 - y0) / size[1], y0]], np.float32)
    if x1 - x0 > size[0] * 1.5:
        image = cv2.GaussianBlur(image, (0, 0), (x1 - x0) / size[0] * .3)
    return cv2.warpAffine(image, m, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


class HeadLocator:
    def __init__(self, path, threads=2):
        import onnxruntime as ort
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
        o.add_session_config_entry("session.intra_op.allow_spinning", "0")  # leave the cores to the VLM
        self.model = ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])
        self.name, self.size = self.model.get_inputs()[0].name, self.model.get_inputs()[0].shape[-1]

    def box(self, image):
        """Head box in a BGR person crop, or None."""
        h, w = image.shape[:2]
        top = image[:max(8, min(h, int(1.15 * w)))]
        r = self.size / max(top.shape[0], w)
        small = cv2.resize(top, (max(1, round(w * r)), max(1, round(top.shape[0] * r))),
                           interpolation=cv2.INTER_AREA if r < 1 else cv2.INTER_LINEAR)
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[:small.shape[0], :small.shape[1]] = small
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
        y = self.model.run(None, {self.name: x})[0][0]
        best = np.argmax(y[4] * np.minimum(1, y[2] * y[3] / (.15 * self.size ** 2)))  # large and confident
        return head_box(y[5:, best].reshape(17, 3), 1 / r) if y[4, best] >= .25 else None

    def strip(self, image, size):
        box = self.box(image)
        if box is not None:
            return cut(image, box, size)
        h, w = image.shape[:2]  # no head found: the top fifth of the crop
        return cv2.resize(image[:max(8, int(h * .2)), int(w * .15):int(w * .85)], size,
                          interpolation=cv2.INTER_AREA if h > 320 else cv2.INTER_CUBIC)
