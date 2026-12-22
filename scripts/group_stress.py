"""Offline CAVIAR detector/track audit. No VLM or posting claims."""
from pathlib import Path
import argparse
import json
import xml.etree.ElementTree as ET

from src.group_replay import YoloCrops
from src.person_gate import PersonGate, _iou


def sample(path, detector, stride):
    import cv2
    frames = {}
    for frame in ET.parse(path.with_suffix(".xml")).iter("frame"):
        boxes = {}
        for obj in frame.findall("objectlist/object"):
            box = obj.find("box")
            if box is None:
                continue
            x, y, w, h = (float(box.get(k)) for k in ("xc", "yc", "w", "h"))
            boxes[obj.get("id")] = (x-w/2, y-h/2, x+w/2, y+h/2)
        frames[int(frame.get("number"))] = boxes
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps:
        raise ValueError(path)
    samples = []
    n = 0
    while True:
        ok, image = cap.read()
        if not ok:
            break
        i = n
        n += 1
        if i % stride:
            continue
        dets = detector(cv2.imencode(".jpg", image)[1].tobytes())
        samples.append((i, frames[i], dets))
    cap.release()
    return samples, n, fps


def audit(path, stride, data, threshold):
    samples, n, fps = data
    gate = PersonGate(continuation=threshold, threshold=max(.65, threshold))
    annotated = hits = det_count = candidates = unmatched = group = full_group = 0
    small = crowded = missed_small = missed_crowded = 0
    covered, ids = set(), set()
    for i, truth, raw in samples:
        dets = [d for d in raw if d.confidence >= threshold]
        events, _, _ = gate.update(i/fps, dets)
        while gate.take(i/fps)[0]:
            pass
        ids.update(truth)
        annotated += len(truth)
        det_count += len(dets)
        candidates += len(events)
        for event in events:
            score, identity = max(((_iou(event.detection.box, b), k)
                                   for k, b in truth.items()), default=(0, None))
            if score >= .5:
                covered.add(identity)
            else:
                unmatched += 1
        pairs = sorted(((_iou(d.box, b), j, k) for j, d in enumerate(dets)
                        for k, b in truth.items()), reverse=True)
        found, used = set(), set()
        for score, j, k in pairs:
            if score >= .5 and j not in used and k not in found:
                found.add(k)
                used.add(j)
        for k, box in truth.items():
            if box[3]-box[1] < 64:
                small += 1
                missed_small += k not in found
            if any(_iou(box, b) >= .1 for j, b in truth.items() if j != k):
                crowded += 1
                missed_crowded += k not in found
        hits += len(found)
        if len(truth) > 1:
            group += 1
            full_group += len(found) == len(truth)
    return dict(video=path.name, threshold=threshold,
                precision=hits/det_count if det_count else None,
                recall=hits/annotated if annotated else None,
                small=small, missed_small=missed_small, overlapping=crowded,
                missed_overlapping=missed_crowded, frames=n, fps=fps, stride=stride, truth_boxes=annotated,
                detections=det_count, matched_boxes=hits, group_frames=group, all_matched=full_group,
                sampled_ids=len(ids), candidate_ids_matched=len(covered), candidates=candidates,
                unmatched_candidates=unmatched)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--scores", type=float, nargs="+", default=[.15, .35, .6])
    args = parser.parse_args()
    if args.stride < 1 or not all(0 <= t <= 1 for t in args.scores):
        parser.error("stride must be positive and scores in [0,1]")
    detector = YoloCrops(args.model)
    detector.detector.score_threshold = min(args.scores)
    for path in args.videos:
        data = sample(path, detector, args.stride)
        for score in args.scores:
            print(json.dumps(audit(path, args.stride, data, score)), flush=True)
