"""Draw detector boxes and gate track ids on a video, offline, and print how many tracks were created.

Fewer tracks than people means missed people. More tracks than people means one person was split in two
and would be logged twice."""
import argparse
import json
from pathlib import Path

import cv2

from src.gate.onnx_detector import OnnxYoloPersonDetector
from src.gate.tiled import detect_tiled
from src.person_gate import PersonGate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("model")
    ap.add_argument("out", type=Path)
    ap.add_argument("--fps", type=float, default=5)
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--score", type=float, default=.25)
    ap.add_argument("--threshold", type=float, default=.5)
    ap.add_argument("--hits", type=int, default=3)
    ap.add_argument("--ttl", type=float, default=1.0)
    args = ap.parse_args()
    det = OnnxYoloPersonDetector(args.model, score_threshold=args.score)
    det.load()
    from types import SimpleNamespace as NS
    gate = PersonGate(threshold=args.threshold, continuation=args.score, hits=args.hits, ttl=args.ttl, best_crop=True)
    cap = cv2.VideoCapture(str(args.video))
    native = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(native / args.fps))
    writer, i, n_tracks, per_frame = None, -1, set(), []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        i += 1
        if i % step:
            continue
        raw = detect_tiled(det, img) if args.tiles else det.detect_bgr(img)
        dets = [NS(box=(max(0, d.x0), max(0, d.y0), d.x1, d.y1), confidence=d.score) for d in raw
                if d.x1 > d.x0 and d.y1 > d.y0]
        from src.person_gate import Detection
        dets = [Detection(tuple(d.box), min(1.0, float(d.confidence))) for d in dets]
        gate.update(i / native + 1e-6, dets)
        for k, box in gate.visible.items():
            n_tracks.add(k)
            x0, y0, x1, y1 = map(int, box)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.putText(img, f"#{k}", (x0, max(12, y0 - 4)), 0, .6, (0, 255, 255), 2)
        per_frame.append(len(gate.visible))
        if writer is None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(args.out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (img.shape[1], img.shape[0]))
        writer.write(img)
    writer.release()
    print(json.dumps(dict(video=args.video.name, tracks=len(n_tracks), max_visible=max(per_frame),
                          mean_visible=round(sum(per_frame) / len(per_frame), 2), frames=len(per_frame))))


if __name__ == "__main__":
    main()
