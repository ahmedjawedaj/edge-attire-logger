"""Keep people apart in a group: a track continues only on a person who also looks like the person it was on.

`PersonGate` matches by overlap alone. In a crowd, and after every pause of a model call, a track then often jumps to a
neighbour. The neighbour never gets a record, and the first person is logged again. `LooksGate` changes two things:

* A. A detection continues a track only if its looks fit as well (`veto`).
* B. A newly confirmed person is compared with people who were logged and lost a moment ago. If place, walking direction and
  looks fit (`same`), the old id goes on and no second record is made (counted in `merged`, listed in `joins`).

Looks come from a small re-identification network, OSNet x0.25. They are computed only when they are needed: following a single
person from frame to frame costs nothing.
"""
import cv2
import numpy as np

from .person_gate import Event, PersonGate, _iou, _quality, _Track

WHOLE = 1e6
GONE_S = .6  # somebody who waits for a better picture and was not seen for this long gets no better one
NO_PAUSE_S = .5  # two frames closer together than this had no model call between them


class OsnetLooks:
    """JPEG crop -> unit vector. Two crops of one person give similar vectors, for a second or two."""

    def __init__(self, path, threads=1):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.set_denormal_as_zero", "1")
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.calls = 0

    def __call__(self, jpeg):
        self.calls += 1
        image = cv2.cvtColor(cv2.resize(cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR), (128, 256)), cv2.COLOR_BGR2RGB)
        x = (image / 255. - (.485, .456, .406)) / (.229, .224, .225)
        v = self.session.run(None, {self.input: x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        return v / np.linalg.norm(v)


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _height(box):
    return box[3] - box[1]


class _Look:
    """One picture of a person. The vector is computed the first time it is needed."""

    def __init__(self, crop, embed):
        self.crop, self.embed, self.vector = crop, embed, None

    def __matmul__(self, other):
        for look in (self, other):
            if look.vector is None:
                look.vector, look.crop = look.embed(look.crop), None
        return float(self.vector @ other.vector)


class LooksGate(PersonGate):
    def __init__(self, embed, *args, veto=.6, veto_single=.45, weight=.5, same=.8, direction=.1, fade=.02, memory=3.5, reach=1.,
                 clear=.5, covered=.3, n_looks=4, edge_wait=0., group=0, group_hits=3, group_same=.74, group_memory=8., **kwargs):
        """group > 0: from this many people in view, and for `group_memory` seconds after, a new person must be seen `group_hits`
        times and `group_same` is enough to continue somebody who was lost. Use it only if detection never pauses in a group.
        edge_wait > 0: somebody who is cut off at the left, right or top edge is held for up to this many seconds, until there is a
        picture that is not cut off."""
        super().__init__(*args, **kwargs)
        self.group, self._alone, self._group = group, (self.hits, same, memory), (group_hits, group_same, group_memory)
        self._group_seen = float("-inf")
        self.embed, self.veto, self.veto_single, self.weight = embed, veto, veto_single, weight
        self.same, self.direction, self.fade, self.memory, self.reach = same, direction, fade, memory, reach
        self.clear, self.covered, self.n_looks = clear, covered, n_looks
        self.edge_wait = edge_wait
        self._held = {}       # track id -> (track, time to stop waiting)
        self._looks = {}      # track id -> latest looks
        self._start = {}      # track id -> first box, for the walking direction
        self._confirmed = set()
        self._lost = {}       # confirmed track id -> track, for `memory` seconds after it was last seen
        self.alias = {}       # new track id -> id it was joined with
        self.merged = 0
        self.joins = []       # what the last update joined

    def update(self, now, detections):
        if not now > self._last:
            raise ValueError("frame timestamps must increase")
        previous, self._last = self._last, now
        if self.group:
            if sum(d.confidence >= self.threshold for d in detections) >= self.group:
                self._group_seen = now
            self.hits, self.same, self.memory = self._group if now - self._group_seen <= self._group[2] else self._alone
        alive = {}
        for k, t in self._tracks.items():
            if now - t.last <= self.ttl or (t.last == previous and now - t.last <= self.max_blind):
                alive[k] = t
            elif k in self._confirmed:
                self._lost[k] = t
        tracks = self._tracks = alive
        self._lost = {k: t for k, t in self._lost.items() if now - t.last <= self.memory}
        dets = [d for d in detections if d.confidence >= self.continuation]
        looks = [_Look(d.crop, self.embed) for d in dets]
        matched = self._match(now, tracks, dets, looks)

        fresh, events, self.visible, self.joins = [], [], {}, []
        for i, d in enumerate(dets):
            if i in matched:
                k = matched[i]
                tracks[k].observe(now, d.box)
            elif d.confidence >= self.threshold:
                self._serial += 1
                k = self._serial
                tracks[k] = _Track(now, now, d.box)
                self._start[k], self._looks[k] = d.box, []
            else:
                continue
            self.visible[k] = d.box
            # A box that covers another person shows both, so it is a bad memory of either.
            if not self._looks[k] or all(j == i or _iou(d.box, o.box) <= self.covered for j, o in enumerate(dets)):
                self._looks[k] = (self._looks[k] + [looks[i]])[-self.n_looks:]
            q = _quality(d)
            if self.edge_wait and not d.cut:
                q += WHOLE  # any whole picture is better than every picture that is cut off
            if q > tracks[k].best_quality:
                tracks[k].best, tracks[k].best_quality = d, q
            if tracks[k].hits >= self.hits and k not in self._confirmed:
                fresh.append((k, d))
        for k, d in fresh:
            old, likeness = self._who(k, now)
            if old is None:
                self._confirmed.add(k)
                if self.edge_wait and tracks[k].best.cut:
                    self._held[k] = (tracks[k], now + self.edge_wait)
                else:
                    events.append(Event(k, tracks[k].first, now, tracks[k].best if self.best_crop else d))
            else:
                gone = self._lost.get(old) or tracks[old]
                self.joins.append(dict(old_id=old, new_id=k, likeness=round(likeness, 3), gap_s=round(tracks[k].first - gone.last, 3),
                                       box=d.box, crop=d.crop))
                self._join(k, old)
        events += self._ready(now)
        keep = tracks.keys() | self._lost.keys()
        self._looks = {k: v for k, v in self._looks.items() if k in keep}
        self._start = {k: v for k, v in self._start.items() if k in keep}
        self._confirmed &= keep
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

    def _ready(self, now):
        """People who waited for a whole picture and have one, or will not get one."""
        ready = [k for k, (t, until) in self._held.items() if not t.best.cut or now >= until or now - t.last > GONE_S]
        return [Event(k, t.first, now, t.best) for k in ready for t in (self._held.pop(k)[0],)]

    def release(self, now):
        """The end of the source: everybody who still waits gets a record from the best picture so far."""
        held, self._held = self._held, {}
        events = [Event(k, t.first, now, t.best) for k, (t, _) in held.items()]
        with self._lock:
            self._queue.extend(events)
        return events

    def _match(self, now, tracks, dets, looks):
        """detection index -> track id. Strong detections first, then overlap and looks together."""
        place = {}
        for k, t in tracks.items():
            predicted = t.predict(now)
            for i, d in enumerate(dets):
                overlap = max(_iou(predicted, d.box), .75 * _iou(t.box, d.box))
                if overlap >= self.min_iou:
                    place[k, i] = overlap
        edges = []
        for (k, i), overlap in place.items():
            # Nobody else in view and no pause since the last frame: it cannot be anybody else.
            alone = len(dets) == 1 and len(tracks) == 1 and overlap >= self.clear and now - tracks[k].last <= NO_PAUSE_S
            likeness = 1. if alone else max(look @ looks[i] for look in self._looks[k])
            # The strict limit keeps neighbours apart. One person who turns during a pause has no neighbour.
            if likeness >= (self.veto_single if len(dets) == 1 and len(tracks) == 1 else self.veto):
                edges.append((dets[i].confidence < self.threshold, -overlap - self.weight * likeness, k, i))
        matched, used = {}, set()
        for _, _, k, i in sorted(edges):
            if k not in used and i not in matched:
                matched[i] = k
                used.add(k)
        return matched

    def _who(self, k, now):
        """(id, likeness) of the lost person this new track continues, or (None, 0).

        `same` is strict on purpose. A missed join costs one double record, a wrong join means a person is never logged.
        In crowds a limit of .66 made more wrong joins than right ones.
        """
        t = self._tracks[k]
        x, foot, height = _centre(t.box)[0], t.box[3], _height(t.box)
        best, best_score, best_look = None, self.same, 0.
        gone = dict(self._lost)
        gone.update({o: u for o, u in self._tracks.items() if o in self._confirmed and o not in self.visible})
        for old, u in gone.items():
            if u.last >= t.first:
                continue  # both were on screen at the same time
            (cx, cy), (nx, ny), gap = _centre(u.box), _centre(t.box), now - u.last
            if np.hypot(nx - cx, ny - cy) > self.reach * max(height, _height(u.box)) * (.5 + gap):
                continue
            first = self._start[old]
            mx, my = cx - _centre(first)[0], u.box[3] - first[3]
            walked = max(np.hypot(mx, my), .3 * _height(u.box))
            onward = np.clip(((x - cx) * mx + (foot - u.box[3]) * my) / walked / _height(u.box), -1, 1)
            look = max(a @ b for a in self._looks[k] for b in self._looks[old])
            score = look + self.direction * onward - self.fade * gap
            if score >= best_score:
                best, best_score, best_look = old, score, look
        return best, best_look

    def _join(self, k, old):
        t = self._tracks.pop(k)
        self._lost.pop(old, None)
        t.hits += self.hits
        self._tracks[old] = t
        if old in self._held:  # still waits for a whole picture, now with the pictures of both parts
            before, until = self._held[old]
            if before.best_quality >= t.best_quality:
                t.best, t.best_quality = before.best, before.best_quality
            t.first, self._held[old] = before.first, (t, until)
        self._looks[old] = (self._looks[old] + self._looks.pop(k))[-self.n_looks:]
        self.visible[old] = self.visible.pop(k)
        self.alias[k] = old
        self.merged += 1
