"""Experimental optimized gate. Feed person detections after detector NMS.

One producer calls update, one VLM consumer calls take. Times are monotonic
seconds in one clock domain. Track IDs are local to a continuous visit.
"""
from collections import deque
from dataclasses import dataclass
from math import isfinite
from threading import Lock


@dataclass(frozen=True)
class Detection:
    box: tuple  # x1,y1,x2,y2 in source image coordinates
    confidence: float
    crop: object = None  # owned crop, e.g. JPEG bytes
    cut: tuple = ()  # picture edges that cut this person off: left, right, top. Feet out of view do not count

    def __post_init__(self):
        x, y, r, b = self.box
        if not (all(map(isfinite, self.box)) and 0 <= x < r and 0 <= y < b
                and 0 <= self.confidence <= 1):
            raise ValueError("invalid detection")


@dataclass(frozen=True)
class Event:
    track_id: int
    first_seen: float
    confirmed: float
    detection: Detection


@dataclass
class _Track:
    first: float
    last: float
    box: tuple
    hits: int = 1
    velocity: tuple = (0., 0.)
    best: object = None
    best_quality: float = -1.

    def predict(self, now):
        return tuple(v + self.velocity[i % 2] * (now - self.last)
                     for i, v in enumerate(self.box))

    def observe(self, now, box):
        self.velocity = tuple((box[i] + box[i+2] - self.box[i] - self.box[i+2])
                              / (2 * (now - self.last)) for i in (0, 1))
        self.last, self.box = now, box
        self.hits += 1


def _quality(d):
    """Prefer a large, confident, standing-shaped box when choosing which crop to describe."""
    x, y, r, b = d.box
    w, h = r - x, b - y
    shape = 1. if 1.7 <= h / w <= 3.5 else .6
    return d.confidence * (w * h) ** .5 * shape


def _iou(a, b):
    w, h = (max(0, min(a[i+2], b[i+2]) - max(a[i], b[i])) for i in (0, 1))
    area = sum((r-x)*(bottom-y) for x, y, r, bottom in (a, b))
    return w*h / (area - w*h)


class PersonGate:
    def __init__(self, *, capacity=8, max_wait=1., ttl=1., min_iou=.2,
                 threshold=.65, continuation=.35, hits=2, best_crop=False, max_blind=0.):
        if not (type(capacity) is int and capacity > 0 and type(hits) is int and hits > 0
                and 0 < max_wait < float('inf') and 0 < ttl < float('inf')
                and 0 < min_iou <= 1 and 0 <= continuation <= threshold <= 1
                and 0 <= max_blind < float('inf')):
            raise ValueError("invalid gate configuration")
        self.capacity, self.max_wait, self.ttl = capacity, max_wait, ttl
        self.min_iou, self.threshold, self.continuation = min_iou, threshold, continuation
        self.hits = hits
        self.best_crop = best_crop
        self.max_blind = max_blind  # longest pause between frames that a visible person's track survives
        self._tracks = {}
        self.visible = {}
        self._serial = 0
        self._last = float('-inf')
        self._queue = deque()
        self._lock = Lock()

    def update(self, now, detections):
        """Return (confirmed events, [(reason,event), ...], pending count).

        Use a high confidence threshold to start visits. After high-score
        matching, weaker detections may maintain, but never start, a track.
        """
        if not isfinite(now) or now <= self._last:
            raise ValueError("frame timestamps must increase")
        previous, self._last = self._last, now
        # Detection can pause while a model call runs. Someone seen in the latest frame was not missed during the
        # pause, nobody looked, so keep that track for up to max_blind seconds instead of ttl.
        tracks = self._tracks = {k:t for k,t in self._tracks.items() if now-t.last <= self.ttl
                                 or (t.last == previous and now-t.last <= self.max_blind)}
        dets = [d for d in detections if d.confidence >= self.continuation]
        edges = []
        for k, t in tracks.items():
            predicted = t.predict(now)
            for i, d in enumerate(dets):
                score = max(_iou(predicted, d.box), .75 * _iou(t.box, d.box))
                if score >= self.min_iou:
                    edges.append((d.confidence < self.threshold, -score, k, i))
        matched = {}
        used = set()
        for _, _, k, i in sorted(edges):
            if k not in used and i not in matched:
                matched[i] = k
                used.add(k)
        events = []
        self.visible = {}
        for i, d in enumerate(dets):
            if i in matched:
                k = matched[i]
                tracks[k].observe(now, d.box)
            elif d.confidence >= self.threshold:
                self._serial += 1
                k = self._serial
                tracks[k] = _Track(now, now, d.box)
            else:
                continue
            self.visible[k] = d.box
            q = _quality(d)
            if q > tracks[k].best_quality:
                tracks[k].best, tracks[k].best_quality = d, q
            if tracks[k].hits == self.hits:
                events.append(Event(k, tracks[k].first, now, tracks[k].best if self.best_crop else d))
        with self._lock:
            drops = self._expire(now)
            for event in events:
                if now - event.first_seen >= self.max_wait:
                    drops.append(("expired", event))
                    continue
                if len(self._queue) == self.capacity:
                    drops.append(("overflow", self._queue.popleft()))
                self._queue.append(event)
            return events, drops, len(self._queue)

    def _expire(self, now):
        drops = []
        for _ in range(len(self._queue)):
            event = self._queue.popleft()
            if now - event.first_seen >= self.max_wait:
                drops.append(("expired", event))
            else:
                self._queue.append(event)
        return drops

    def take(self, now):
        """Nonblocking (event or None, drops, remaining count)."""
        if not isfinite(now):
            raise ValueError("invalid time")
        with self._lock:
            drops = self._expire(now)
            return self._queue.popleft() if self._queue else None, drops, len(self._queue)
