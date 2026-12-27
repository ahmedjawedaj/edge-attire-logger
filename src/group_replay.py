"""Experimental single-camera optimized replay, separate from B0."""
import argparse
import json
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from math import isfinite
from pathlib import Path

from .frame_source import ReplaySource
from .person_gate import Detection, PersonGate
from .record_parser import ALLOWED, parse_and_check
from .record_sink import RecordSink
from .fast_describe import FastClient
from .vlm_client import VLMClient


LOOK_MAX_PEOPLE = 2  # a second look needs at most this many people in view
LOOK_WINDOW_S = 3.  # and it is not worth it any more this long after it was due
CHECK_QUIET_S = 1.  # the check model starts only after nobody was in view for this long


EDGE = .01  # a box this close to the edge, as part of the picture size, is cut off


def cut_edges(box, width, height):
    """The edges that cut a person off. Feet out of view are normal for a camera above a door and do not hurt the answers."""
    x, y, r, _ = box
    return tuple(name for name, cut in (("left", x <= EDGE * width), ("right", r >= (1 - EDGE) * width), ("top", y <= EDGE * height)) if cut)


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
                result.append(Detection((x, y, r, b), float(d.score), crop.tobytes(), cut_edges((x, y, r, b), w, h)))
        return result


def describe(client, sink, job, jpeg, looks=None):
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
    if looks is not None and status == "ok":
        looks[job["track_id"]] = (job, result["response"])
    return dict(job_id=job["job_id"], status=status, vlm_s=job["vlm_s"],
                queue_s=job["queue_s"], records=job["n_records_posted"],
                people=parsed["people"] if status == "ok" else [],
                **({"cut_off": job["cut_off"]} if job.get("cut_off") else {}),
                first_seen_to_post_s=posted-job["first_seen"] if status == "ok" else None), result["response"]


class Check:
    """An answer that waits for the check model."""
    def __init__(self, job, crop, small, worth):
        self.job, self.crops, self.answers, self.small, self.worth = job, [crop], [], small, worth


def reuse(sink, job, returning, key, likeness, vector, start):
    """Somebody who was described before came back: post the old answer, without a model call. If nobody else was logged in
    between it is the same visit, and there is no second record."""
    visit = returning.seen_again(key, vector)
    answer = returning.people[key]["answer"]
    job.update(queue_s=start-job["enqueue_mono"], vlm_s=0., start_mono=start, error=None, parse_status="ok", violations=[],
               returned_from=key, likeness=round(likeness, 3))
    posted = sink.post(job, {"people": [dict(answer)] if visit else []})
    return dict(job_id=job["job_id"], status="returned" if visit else "same_visit", vlm_s=0., queue_s=job["queue_s"],
                records=job["n_records_posted"], people=[dict(answer)] if visit else [], returned_from=key,
                **({"cut_off": job["cut_off"]} if job.get("cut_off") else {}),
                likeness=round(likeness, 3), reid_s=posted-start, first_seen_to_post_s=posted-job["first_seen"] if visit else None)


def run(source, detector, gate, client, out, model_ids, dashboard=None, serial=False, second_look=0., crowd=0, returning=None, check=None, check_two=False, check_gate=None, max_looks=2):
    """second_look > 0 describes each person once more, that many seconds after the first crop, and logs the combined answer
    as a "refined" event. It runs only while one or two people are in view and all of them already have a first answer.
    max_looks: how many pictures of one person the model may see in all, each `second_look` seconds after the last one.
    crowd > 0, with serial: from this many people in view, detection goes on while the model runs. Answers get slower, but in
    a pause people walk behind each other and are missed or logged twice.
    returning (src/returning.py) recognises people who come back and uses their old answer instead of a model call.
    check is a second, larger model. It describes the same picture again when nobody is in view, and its answer replaces the first one.
    check_two gives it the picture of the second look as well. Colours come from the first picture, the rest from both.
    check_gate (src/check_gate.py) checks only the answers that are worth it, the most doubtful first, and mixes both answers."""
    from contextlib import closing
    if second_look and not (serial and hasattr(client, "combine")):
        raise ValueError("a second look needs serial mode and a client that can combine two answers")
    if max_looks < 2:
        raise ValueError("max_looks counts the first look too, use second_look=0 to turn later looks off")
    if check_two and not (second_look and hasattr(check, "combine")):
        raise ValueError("a check with two pictures needs a second look and a check model that can combine two answers")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    pending = {}
    checks, checking, last_seen = deque(), None, None  # Check objects that wait for the check model
    looks = {} if second_look else None  # track id -> (job, answer so far), until its last look
    looked = {}  # track id -> (number of looks, time of the last one), from the second look on
    settled = set()  # track ids that have a first answer or were dropped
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
                settled.add(event.track_id)
                log("drop", reason=reason, job_id=job["job_id"], depth=depth)

        future = None

        def pausing():
            return serial and not (crowd and len(gate.visible) >= crowd)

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
                known = None
                if returning is not None:
                    start = time.monotonic()
                    known, likeness, vector = returning.find(event.detection.crop)
                if known is not None:
                    log("result", **reuse(sink, job, returning, known, likeness, vector, start))
                    settled.add(event.track_id)
                    continue
                result, response = describe(client, sink, job, event.detection.crop, looks)
                if check is not None and result["people"]:
                    waiting = Check(job, event.detection.crop, response, check_gate.worth(response) if check_gate else 0.)
                    if check_gate is None or waiting.worth > check_gate.cut:
                        checks.append(waiting)
                    else:
                        log("check_skipped", job_id=job["job_id"], worth=round(waiting.worth, 4))
                if returning is not None and result["people"]:
                    returning.add(job["job_id"], vector, result["people"][0])
                log("result", **result)
                settled.add(event.track_id)
                if pausing():
                    return  # look at a fresh frame before the next person, or a queue would blind the tracker

        def look_again(frame, detections):
            alias = getattr(gate, "alias", {})
            seen = {alias.get(k, k): box for k, box in gate.visible.items()}
            # Every look pauses detection. In a crowd that breaks tracks and logs people twice, so only look when it is quiet.
            if pending or not settled.issuperset(seen) or len(seen) > LOOK_MAX_PEOPLE:
                return
            def last(k):
                return looked[k][1] if k in looked else looks[k][0]["capture_mono"]

            ready = [k for k in seen if k in looks and second_look <= frame.capture_mono - last(k) <= second_look + LOOK_WINDOW_S]
            if not ready:
                return
            k = min(ready, key=last)
            job, first = looks.pop(k)
            number = looked.pop(k, (1, None))[0] + 1
            crop = next(d.crop for d in detections if d.box == seen[k])
            key = job["job_id"] + f"-look{number}"
            sink.save_input_frame(key, crop)
            if check_two and number == 2:
                for waiting in checks:
                    if waiting.job is job:
                        waiting.crops.append(crop)
            start = time.monotonic()
            result = client.describe(crop)
            sink.save_exchange(key, result["request"], result["response"])
            people = []
            if not result["error"]:
                both = client.combine(first, result["response"])
                if number < max_looks:
                    looks[k], looked[k] = (job, both), (number, frame.capture_mono)
                for waiting in checks:
                    if waiting.job is job:
                        waiting.small = both
                choice = both["choices"][0]
                people = parse_and_check(choice["message"]["content"], choice["finish_reason"])[1]["people"]
            if returning is not None and people:
                returning.improve(job["job_id"], people[0])
            done = time.monotonic()
            log("refined", job_id=job["job_id"], error=result["error"], people=people, vlm_s=done-start,
                look_gap_s=frame.capture_mono-job["capture_mono"], first_seen_to_refined_s=done-job["first_seen"])

        def check_one(item):
            """One picture. With a second one left the job goes back to the front, so that a new person waits for one call at most."""
            job, crops, answers = item.job, item.crops, item.answers
            key = job["job_id"] + ("-check2" if answers else "-check")
            result, people = check.describe(crops[len(answers)]), []
            sink.save_exchange(key, result["request"], result["response"])
            answers.append(result)
            if not result["error"] and len(answers) < len(crops):
                checks.appendleft(item)
                return
            good = [a["response"] for a in answers if not a["error"]]
            if good:
                answer = check.combine(*good) if len(good) == 2 else good[0]
                if check_gate is not None:
                    answer = check_gate.mix(item.small, answer, check.thr)
                choice = answer["choices"][0]
                people = parse_and_check(choice["message"]["content"], choice["finish_reason"])[1]["people"]
            if returning is not None and people:
                returning.improve(job["job_id"], people[0])
            log("refined", source="check", job_id=job["job_id"], error=result["error"], people=people, pictures=len(good),
                worth=round(item.worth, 4) if check_gate and isfinite(item.worth) else None,
                vlm_s=sum(a["t_recv_mono"]-a["t_send_mono"] for a in answers), first_seen_to_refined_s=time.monotonic()-job["first_seen"])

        def next_check():
            """The answer that is most worth a check. One that already has its first picture done is finished first."""
            best = max(range(len(checks)), key=lambda i: (bool(checks[i].answers), checks[i].worth, -i))
            item = checks[best]
            del checks[best]
            return item

        def check_when_quiet(now):
            """One picture at a time, on the describe worker. Detection goes on, a new person waits for the end of this call."""
            nonlocal checking, last_seen
            if checking is not None and checking.done():
                checking.result()
                checking = None
            with lock:
                if gate.visible or pending or last_seen is None:
                    last_seen = now
            if checks and checking is None and future is None and now - last_seen >= CHECK_QUIET_S:
                checking = worker.submit(check_one, next_check())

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

        def add(events, frame, mono):
            for event in events:
                key = f"track-{event.track_id:06d}"
                crop_path = sink.save_input_frame(key, event.detection.crop)
                job = dict(job_id=key, track_id=event.track_id, first_seen=event.first_seen,
                           capture_mono=event.confirmed, capture_wall=frame.wall_time,
                           frame_id=frame.frame_id, source_id=frame.source_id, source_ts=frame.source_ts,
                           bbox=event.detection.box, confidence=event.detection.confidence,
                           source_sha256=frame.sha256(), crop_path=str(crop_path.relative_to(out)))
                if event.detection.cut:
                    job["cut_off"] = list(event.detection.cut)
                job["enqueue_mono"] = mono
                pending[event.track_id] = job
                log("candidate", **job)

        frame = None
        for frame in source:
            if not pausing():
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
                add(events, frame, tracked)
                # The same person came back: no new job, but keep a trace and the picture, so that every join can be checked.
                for join in getattr(gate, "joins", ()):
                    key = f"reid-{join['new_id']:06d}"
                    crop_path = sink.save_input_frame(key, join["crop"])
                    log("reid", job_id=f"track-{join['old_id']:06d}", new_id=join["new_id"], likeness=join["likeness"],
                        gap_s=join["gap_s"], source_ts=frame.source_ts, bbox=join["box"], crop_path=str(crop_path.relative_to(out)))
                discard(drops, depth)
            dispatch()
            if dashboard is not None:
                dashboard.preview(jpeg, gate.visible, getattr(gate, "merged", 0))
            if pausing() and future is not None:
                # Do not detect while the describe worker runs, they share the same cores. Waiting here and not
                # after the next frame is read means that frame is fresh.
                future.result()
                future = None
            elif second_look and future is None:
                look_again(frame, detections)
            if check is not None:
                check_when_quiet(time.monotonic())
        if getattr(gate, "edge_wait", 0) and frame is not None:  # the source ended while somebody was held for a better picture
            with lock:
                add(gate.release(time.monotonic()), frame, time.monotonic())
        while True:
            if future is not None:
                future.result()
                future = None
            with lock:
                if not pending:
                    break
            dispatch()
        if checking is not None:
            checking.result()
        while checks:
            check_one(next_check())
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
