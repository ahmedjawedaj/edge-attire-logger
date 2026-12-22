"""Recall of person detectors against CAVIAR boxes, with latency. No VLM involved."""
from pathlib import Path
import argparse
import json
import statistics
import time
import xml.etree.ElementTree as ET

import cv2
from types import SimpleNamespace

from src.gate.onnx_detector import OnnxYoloPersonDetector
from src.person_gate import _iou


def truth(path):
    out = {}
    for frame in ET.parse(path.with_suffix(".xml")).iter("frame"):
        boxes = []
        for obj in frame.findall("objectlist/object"):
            box = obj.find("box")
            if box is not None:
                x, y, w, h = (float(box.get(k)) for k in ("xc", "yc", "w", "h"))
                boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        out[int(frame.get("number"))] = boxes
    return out


def evaluate(path, detect, stride, score):
    gt = truth(path)
    cap = cv2.VideoCapture(str(path))
    n = ann = hit = dets = small = small_hit = full = groups = 0
    times = []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        i, n = n, n + 1
        if i % stride or not gt.get(i):
            continue
        t = time.perf_counter()
        found = [d for d in detect(img) if d.confidence >= score]
        times.append((time.perf_counter() - t) * 1000)
        dets += len(found)
        used, matched = set(), 0
        for box in gt[i]:
            best = max(((_iou(d.box, box), j) for j, d in enumerate(found) if j not in used), default=(0, None))
            is_small = box[3] - box[1] < 64
            small += is_small
            if best[0] >= .5:
                used.add(best[1])
                matched += 1
                small_hit += is_small
        ann += len(gt[i])
        hit += matched
        if len(gt[i]) > 1:
            groups += 1
            full += matched == len(gt[i])
    cap.release()
    return dict(video=path.stem, score=score, recall=round(hit / ann, 3), precision=round(hit / dets, 3) if dets else None,
                small=small, small_recall=round(small_hit / small, 3) if small else None,
                group_frames=groups, group_complete=full, ms_median=round(statistics.median(times), 1),
                ms_p95=round(sorted(times)[int(.95 * len(times))], 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--scores", type=float, nargs="+", default=[.25, .35])
    ap.add_argument("--tiles", action="store_true", help="also detect on a 2x2 overlapping tile grid")
    args = ap.parse_args()
    det = OnnxYoloPersonDetector(args.model, score_threshold=.1)
    det.load()
    from src.gate.tiled import detect_tiled
    raw = (lambda im: detect_tiled(det, im)) if args.tiles else det.detect_bgr
    fn = lambda im: [SimpleNamespace(box=(d.x0, d.y0, d.x1, d.y1), confidence=d.score) for d in raw(im)]
    for v in args.videos:
        for s in args.scores:
            print(json.dumps(dict(model=Path(args.model).name, tiles=args.tiles, **evaluate(v, fn, args.stride, s))), flush=True)
