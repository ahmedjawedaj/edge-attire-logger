"""Tiled person detection for small people.

A 384x288 CCTV frame letterboxed into a 640 input gives people about 1.7x. Splitting the frame into
overlapping tiles and detecting on each gives them 3x or more, which is what small and crowded people
need. Boxes from all tiles are merged with NMS.
"""
from dataclasses import replace

from .detector import Detection


def tile_grid(w, h, cols=2, rows=2, overlap=0.25):
    tw, th = w / (cols - (cols - 1) * overlap), h / (rows - (rows - 1) * overlap)
    xs = [i * tw * (1 - overlap) for i in range(cols)]
    ys = [j * th * (1 - overlap) for j in range(rows)]
    return [(int(x), int(y), int(min(w, x + tw)), int(min(h, y + th))) for y in ys for x in xs]


def _iou(a, b):
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def _inside(a, b, frac=0.8):
    """True when most of the smaller box a lies inside box b."""
    ix = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    iy = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    return a.area > 0 and ix * iy / a.area >= frac


def merge(dets, iou=0.5):
    kept = []
    for d in sorted(dets, key=lambda d: -d.score):
        if all(_iou(d, k) < iou and not (_inside(d, k) and d.area < 0.6 * k.area) for k in kept):
            kept.append(d)
    return kept


def detect_tiled(detector, bgr, cols=2, rows=2, overlap=0.25, include_full=True):
    h, w = bgr.shape[:2]
    out = list(detector.detect_bgr(bgr)) if include_full else []
    for x0, y0, x1, y1 in tile_grid(w, h, cols, rows, overlap):
        for d in detector.detect_bgr(bgr[y0:y1, x0:x1]):
            # drop boxes cut by an inner tile edge, the neighbouring tile or the full frame holds them whole
            cut = ((d.x0 <= 1 and x0 > 0) or (d.x1 >= x1 - x0 - 1 and x1 < w)
                   or (d.y0 <= 1 and y0 > 0) or (d.y1 >= y1 - y0 - 1 and y1 < h))
            if cut:
                continue
            out.append(replace(d, x0=d.x0 + x0, x1=d.x1 + x0, y0=d.y0 + y0, y1=d.y1 + y0))
    return merge(out)
