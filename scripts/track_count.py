"""Deterministic comparison of gate settings: detect once, replay the detections through several gates.

  python -m scripts.track_count clip.mp4 detector.onnx --fps 4 --max-seconds 60 --sheet out.jpg

Prints how many people each gate would log. Count the distinct people on the contact sheet by eye to
get ground truth, then the gate with the count closest to it is the better one.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from src.group_replay import YoloCrops
from src.person_gate import PersonGate
from src.track_merge import MergingGate
from src.video_source import VideoSource


def detections_of(video, detector, fps, max_seconds, max_width):
    class Quick(VideoSource):
        pass
    cap = cv2.VideoCapture(str(video))
    native = cap.get(cv2.CAP_PROP_FPS) or 25
    step, out, i, t_next = 1.0 / fps, [], 0, 0.0
    crops = YoloCrops(detector)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / native
        i += 1
        if max_seconds and t > max_seconds:
            break
        if t + 1e-9 < t_next:
            continue
        t_next += step
        if max_width and frame.shape[1] > max_width:
            frame = cv2.resize(frame, (max_width, int(frame.shape[0] * max_width / frame.shape[1])))
        out.append((t + 1.0, crops(cv2.imencode(".jpg", frame)[1].tobytes())))
    return out


def replay(dets, make):
    gate, events = make(), []
    for t, d in dets:
        ev, _, _ = gate.update(t, d)
        events += ev
        gate.take(t)
    return events, getattr(gate, "merged", 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("detector")
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--max-seconds", type=float, default=60)
    ap.add_argument("--max-width", type=int, default=640)
    ap.add_argument("--sheet", type=Path)
    args = ap.parse_args()
    dets = detections_of(args.video, args.detector, args.fps, args.max_seconds, args.max_width)
    base = dict(capacity=8, max_wait=1.5, threshold=.5, hits=3, best_crop=True)
    configs = {"plain ttl1": lambda: PersonGate(**base), "plain ttl2": lambda: PersonGate(ttl=2., **base),
               "merge .80": lambda: MergingGate(**base), "merge .85": lambda: MergingGate(min_similarity=.85, **base),
               "merge .90": lambda: MergingGate(min_similarity=.90, **base),
               "merge .80 ttl2": lambda: MergingGate(ttl=2., **base)}
    keep = None
    for name, make in configs.items():
        ev, merged = replay(dets, make)
        print(f"{name:16s} logged {len(ev):3d} merged {merged}")
        if name == "plain ttl1":
            keep = ev
    if args.sheet:
        ims = []
        for e in keep:
            im = cv2.resize(cv2.imdecode(np.frombuffer(e.detection.crop, np.uint8), 1), (56, 112))
            cv2.putText(im, f"{e.track_id}@{e.first_seen:.0f}", (1, 10), 0, .33, (0, 255, 255), 1)
            ims.append(im)
        rows = [np.hstack(ims[i:i + 14] + [np.zeros((112, 56, 3), np.uint8)] * (14 - len(ims[i:i + 14]))) for i in range(0, len(ims), 14)]
        cv2.imwrite(str(args.sheet), np.vstack(rows))
