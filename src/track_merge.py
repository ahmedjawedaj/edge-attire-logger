"""Stop one person from being logged twice when the tracker loses and re-finds them.

`MergingGate` is a PersonGate. When a new track is confirmed, it is compared with confirmed tracks that
vanished a few seconds ago. If the clothing looks the same and the new box starts near where the old one
ended, the new track inherits the old id and no second event is raised (counted in `merged`).
"""
import cv2
import numpy as np

from .person_gate import PersonGate


def appearance(jpeg):
    """Normalised HSV histograms of head, torso and leg bands of a person crop. None if undecodable."""
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR) if isinstance(jpeg, (bytes, bytearray)) else None
    if img is None or img.shape[0] < 12 or img.shape[1] < 6:
        return None
    img = cv2.resize(img, (32, 64), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    parts = []
    for a, b in ((0.0, 0.25), (0.25, 0.6), (0.6, 1.0)):
        band = hsv[int(a * 64):int(b * 64), 6:26]
        h = cv2.calcHist([band], [0, 1, 2], None, [12, 4, 4], [0, 180, 0, 256, 0, 256]).ravel()
        parts.append(h / max(h.sum(), 1))
    return parts


def similarity(a, b):
    """Mean Bhattacharyya coefficient over torso and legs, 1 means identical histograms."""
    return float(np.mean([np.sqrt(x * y).sum() for x, y in zip(a[1:], b[1:])]))


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


class MergingGate(PersonGate):
    def __init__(self, *args, window=8.0, min_similarity=0.80, max_move=1.2, **kwargs):
        super().__init__(*args, **kwargs)
        self.window, self.min_similarity, self.max_move = window, min_similarity, max_move
        self._seen = {}      # id -> dict(app, latest, box, last)
        self.alias = {}      # new track id -> id it was merged into
        self.merged = 0

    def update(self, now, detections):
        events, drops, pending = super().update(now, detections)
        for k, box in self.visible.items():
            k = self.alias.get(k, k)
            if k in self._seen:
                self._seen[k]["box"], self._seen[k]["last"] = box, now
        kept = []
        for ev in events:
            target = self._match(ev, now)
            if target is None:
                kept.append(ev)
                app = appearance(ev.detection.crop)
                if app is not None:
                    self._seen[ev.track_id] = dict(app=app, latest=app, box=ev.detection.box, last=now)
            else:
                self.alias[ev.track_id] = target
                self.merged += 1
                with self._lock:
                    try:
                        self._queue.remove(ev)
                    except ValueError:
                        pass
        # The first crop is often only a head and shoulders, so remember the latest look as well. This runs after
        # matching and includes the frame a person is confirmed in, because a pause may follow straight away.
        crops = {d.box: d.crop for d in detections}
        for k, box in self.visible.items():
            k = self.alias.get(k, k)
            if k in self._seen:
                self._seen[k]["latest"] = appearance(crops[box]) or self._seen[k]["latest"]
        self._seen = {k: v for k, v in self._seen.items() if now - v["last"] <= self.window + 5}
        return kept, drops, pending - (len(events) - len(kept))

    def _match(self, ev, now):
        app = appearance(ev.detection.crop)
        if app is None:
            return None
        cx, cy = _centre(ev.detection.box)
        best, best_s = None, self.min_similarity
        visible = {self.alias.get(k, k) for k in self.visible if k != ev.track_id}  # ids already on screen
        for k, seen in self._seen.items():
            if k == ev.track_id or k in visible or now - seen["last"] > self.window:
                continue
            ox, oy = _centre(seen["box"])
            height = seen["box"][3] - seen["box"][1]
            reach = self.max_move * height * (1 + (now - seen["last"]))
            if ((cx - ox) ** 2 + (cy - oy) ** 2) ** .5 > reach:
                continue
            s = max(similarity(app, seen["app"]), similarity(app, seen["latest"]))
            if s > best_s:
                best, best_s = k, s
        return best
