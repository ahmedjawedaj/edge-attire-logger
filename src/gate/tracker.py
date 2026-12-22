"""GATE-02 prep: minimal track store for mock detections.

Ignores empty-scene changes by not creating tracks when no detections exist.
Not ByteTrack; not measured on Pi; not a B0 win claim.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .detector import Detection


@dataclass
class Track:
    track_id: int
    box: tuple[float, float, float, float]
    score: float
    hits: int = 1
    age: int = 1
    active: bool = True


@dataclass
class MockTracker:
    """Greedy IoU matcher for unit tests / empty-scene demos."""

    iou_threshold: float = 0.3
    _next_id: int = 1
    tracks: dict[int, Track] = field(default_factory=dict)

    @staticmethod
    def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
        ax0, ay0, ax1, ay1 = a
        bx0, by0, bx1, by1 = b
        ix0, iy0 = max(ax0, bx0), max(ay0, by0)
        ix1, iy1 = min(ax1, bx1), min(ay1, by1)
        iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
        inter = iw * ih
        if inter <= 0:
            return 0.0
        area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections: list[Detection]) -> list[Track]:
        if not detections:
            for tr in self.tracks.values():
                tr.active = False
                tr.age += 1
            return []

        unmatched = set(self.tracks)
        assigned: list[Track] = []
        for det in detections:
            box = (det.x0, det.y0, det.x1, det.y1)
            best_id, best_iou = None, 0.0
            for tid in unmatched:
                iou = self._iou(self.tracks[tid].box, box)
                if iou > best_iou:
                    best_id, best_iou = tid, iou
            if best_id is not None and best_iou >= self.iou_threshold:
                tr = self.tracks[best_id]
                tr.box = box
                tr.score = det.score
                tr.hits += 1
                tr.age += 1
                tr.active = True
                unmatched.remove(best_id)
                assigned.append(tr)
            else:
                tid = self._next_id
                self._next_id += 1
                tr = Track(track_id=tid, box=box, score=det.score)
                self.tracks[tid] = tr
                assigned.append(tr)

        for tid in unmatched:
            self.tracks[tid].active = False
            self.tracks[tid].age += 1
        return assigned

    def active_tracks(self) -> list[Track]:
        return [t for t in self.tracks.values() if t.active]

    def snapshot(self) -> dict[str, Any]:
        return {
            "n_tracks": len(self.tracks),
            "n_active": len(self.active_tracks()),
            "track_ids": sorted(self.tracks),
        }
