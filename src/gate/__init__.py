"""GATE-01/02 prep: mock person detector + tracker + live presence gate."""

from .detector import Detection, MockPersonDetector
from .presence import PresenceBox, PresenceDecision, evaluate_presence
from .tracker import MockTracker, Track

__all__ = [
    "Detection",
    "MockPersonDetector",
    "MockTracker",
    "Track",
    "PresenceBox",
    "PresenceDecision",
    "evaluate_presence",
]
