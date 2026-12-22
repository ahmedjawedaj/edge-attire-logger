"""GATE-01 prep: tiny person-detector interface + deterministic mock.

Mock only — no ONNX weights, no Pi claim, no keep/discard vs B0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Detection:
    """Axis-aligned box in pixel coordinates (x0,y0,x1,y1) plus confidence."""

    x0: float
    y0: float
    x1: float
    y1: float
    score: float
    label: str = "person"

    @property
    def area(self) -> float:
        return max(0.0, self.x1 - self.x0) * max(0.0, self.y1 - self.y0)


class MockPersonDetector:
    """Returns scripted detections keyed by frame_id (laptop/empty-scene tests)."""

    def __init__(
        self,
        *,
        script: dict[str, Sequence[Detection]] | None = None,
        score_threshold: float = 0.4,
    ) -> None:
        self.script = dict(script or {})
        self.score_threshold = float(score_threshold)

    def detect(self, frame_id: str, frame_wh: tuple[int, int] | None = None) -> list[Detection]:
        del frame_wh  # mock ignores pixels; real GATE-01 will use them
        hits = list(self.script.get(frame_id, ()))
        return [d for d in hits if d.score >= self.score_threshold]

    def is_empty_scene(self, frame_id: str) -> bool:
        return len(self.detect(frame_id)) == 0


def filter_person_only(dets: Iterable[Detection]) -> list[Detection]:
    return [d for d in dets if d.label == "person"]
