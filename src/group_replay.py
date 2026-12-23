"""Experimental single-camera optimized replay, separate from B0."""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .frame_source import ReplaySource
from .person_gate import Detection, PersonGate
from .record_parser import ALLOWED, parse_and_check
from .record_sink import RecordSink
from .fast_describe import FastClient
from .vlm_client import VLMClient


class YoloCrops:
    def __init__(self, path):
        from .gate.onnx_detector import OnnxYoloPersonDetector
        self.detector = OnnxYoloPersonDetector(Path(path), score_threshold=.35)
        self.detector.load()

    def __call__(self, jpeg):
        import cv2
        import numpy as np
        image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        result = []
        for d in self.detector.detect_bgr(image):
            x, y = max(0, int(d.x0)), max(0, int(d.y0))
            r, b = min(w, int(d.x1)), min(h, int(d.y1))
            if x < r and y < b:
                ok, crop = cv2.imencode(".jpg", image[y:b, x:r])
                if not ok:
                    raise ValueError("JPEG encoding failed")
                result.append(Detection((x, y, r, b), float(d.score), crop.tobytes()))
        return result


def describe(client, sink, job, jpeg):
    start = time.monotonic()
    result = client.describe(jpeg)
    job.update(queue_s=start-job["enqueue_mono"], vlm_s=time.monotonic()-start, start_mono=start, error=result["error"])
    sink.save_exchange(job["job_id"], result["request"], result["response"])
    status, parsed, violations = "request_error", None, []
    if not result["error"]:
        try:
            choice = result["response"]["choices"][0]
            status, parsed, violations = parse_and_check(choice["message"]["content"], choice["finish_reason"])
        except (KeyError, IndexError, TypeError, AttributeError):
            status = "invalid_response"
        if status == "ok" and len(parsed["people"]) != 1:
            status = "ambiguous_crop"
    job.update(parse_status=status, violations=violations)
    posted = sink.post(job, parsed if status == "ok" else None)
    return dict(job_id=job["job_id"], status=status, vlm_s=job["vlm_s"],
                queue_s=job["queue_s"], records=job["n_records_posted"],
                people=parsed["people"] if status == "ok" else [],
                first_seen_to_post_s=posted-job["first_seen"] if status == "ok" else None)


def run(source, detector, gate, client, out, model_ids, dashboard=None, serial=False):
    from contextlib import closing
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pending = {}
    with closing(RecordSink(out, out.name, "optimized", model_ids)) as sink, \
            (out/"events.jsonl").open("w", buffering=1) as trace, ThreadPoolExecutor(1) as worker:
        lock = threading.RLock()  # the worker takes events while the frame loop adds them

        def log(kind, **fields):
            with lock:
                print(json.dumps(dict(kind=kind, mono=time.monotonic(), **fields)), file=trace)
                if dashboard is not None:
                    dashboard.notify(kind, fields)

        def discard(drops, depth):
            for reason, event in drops:
                job = pending.pop(event.track_id)
                log("drop", reason=reason, job_id=job["job_id"], depth=depth)

        future = None

        def work():
            # Drain the queue back to back. A describe step can take a few ms, waiting for the next frame
            # between people would add a whole frame period for each person who appears in the same frame.
            while True:
                with lock:
                    event, drops, depth = gate.take(time.monotonic())
                    discard(drops, depth)
                    if not event:
                        return
                    job = pending.pop(event.track_id)
                    log("dispatch", job_id=job["job_id"], depth=depth)
                log("result", **describe(client, sink, job, event.detection.crop))
                if serial:
                    return  # look at a fresh frame before the next person, or a queue would blind the tracker

        def dispatch():
            nonlocal future
            if future is not None:
                if not future.done():
                    return
                future.result()
                future = None
            with lock:
                waiting = bool(pending)
            if waiting:
                future = worker.submit(work)

        for frame in source:
            if not serial:
                dispatch()
            start = time.monotonic()
            jpeg = frame.read()
            detections = detector(jpeg)
            detected = time.monotonic()
            with lock:
                events, drops, depth = gate.update(frame.capture_mono, detections)
                tracked = time.monotonic()
                log("frame", frame_id=frame.frame_id, detector_s=detected-start,
                    tracker_s=tracked-detected, depth=depth, detections=len(detections))
                for event in events:
                    key = f"track-{event.track_id:06d}"
                    crop_path = sink.save_input_frame(key, event.detection.crop)
                    job = dict(job_id=key, track_id=event.track_id, first_seen=event.first_seen,
                               capture_mono=event.confirmed, capture_wall=frame.wall_time,
                               frame_id=frame.frame_id, source_id=frame.source_id, source_ts=frame.source_ts,
                               bbox=event.detection.box, confidence=event.detection.confidence,
                               source_sha256=frame.sha256(), crop_path=str(crop_path.relative_to(out)))
                    job["enqueue_mono"] = tracked
                    pending[event.track_id] = job
                    log("candidate", **job)
                discard(drops, depth)
            dispatch()
            if dashboard is not None:
                dashboard.preview(jpeg, gate.visible, getattr(gate, "merged", 0))
            if serial and future is not None:
                # Do not detect while the describe worker runs, they share the same cores. Waiting here and not
                # after the next frame is read means that frame is fresh.
                future.result()
                future = None
        while True:
            if future is not None:
                future.result()
                future = None
            with lock:
                if not pending:
                    break
            dispatch()
        log("end", records=sink.n_records, busy_source_loss=source.stats.busy_source_loss)
        return sink.n_records


def make_client(server, tokens=128, timeout=90):
    prompt = ('Describe only the central person. Return JSON only {"people":[{...}]}. '
              'Use unknown if uncertain and not_visible if obscured. Never infer hidden items. '
              'All required fields and allowed values: '+json.dumps({k:sorted(v) for k,v in ALLOWED.items()}))
    return VLMClient(server, "JSON only.", tokens, timeout,
                     chat_template_kwargs={"enable_thinking": False},
                     cache_prompt=True, system_prompt=prompt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "data_root", "detector", "out", "model_id"):
        parser.add_argument(name)
    parser.add_argument("--capacity", type=int, default=8)
    parser.add_argument("--max-wait", type=float, default=10.)
    parser.add_argument("--threshold", type=float, default=.65)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--fast", action="store_true", help="read colours from pixels instead of calling the VLM")
    args = parser.parse_args()
    run(ReplaySource(args.manifest, args.data_root), YoloCrops(args.detector),
        PersonGate(capacity=args.capacity, max_wait=args.max_wait, threshold=args.threshold),
        FastClient() if args.fast else make_client(args.server), args.out,
        dict(detector=args.detector, vlm=args.model_id))


if __name__ == "__main__":
    main()
