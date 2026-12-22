"""GATE-01/02 prep — mock detector/tracker empty-scene tests (laptop/mock)."""
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

import config  # noqa: E402
from gate.detector import Detection, MockPersonDetector  # noqa: E402
from gate.tracker import MockTracker  # noqa: E402


class TestGateMock(unittest.TestCase):
    def test_empty_scene_has_no_detections(self):
        det = MockPersonDetector(script={
            "door_shadow": [],
            "person_a": [Detection(10, 20, 110, 220, 0.9)],
        })
        self.assertTrue(det.is_empty_scene("door_shadow"))
        self.assertFalse(det.is_empty_scene("person_a"))
        self.assertEqual(det.detect("missing_frame"), [])

    def test_score_threshold_filters(self):
        det = MockPersonDetector(
            script={"f": [Detection(0, 0, 10, 10, 0.2), Detection(0, 0, 10, 10, 0.8)]},
            score_threshold=0.5,
        )
        hits = det.detect("f")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].score, 0.8)

    def test_tracker_ignores_empty_then_creates_on_person(self):
        tr = MockTracker()
        self.assertEqual(tr.update([]), [])
        self.assertEqual(tr.active_tracks(), [])
        tracks = tr.update([Detection(10, 10, 50, 80, 0.9)])
        self.assertEqual(len(tracks), 1)
        self.assertTrue(tracks[0].active)
        # same place → same track
        again = tr.update([Detection(12, 12, 52, 82, 0.88)])
        self.assertEqual(again[0].track_id, tracks[0].track_id)
        self.assertEqual(again[0].hits, 2)

    def test_gate_config_is_optimized_scaffold(self):
        cfg = config.load_config(REPO / "configs" / "optimized" / "OPT_GATE_mock_detector.yaml")
        self.assertEqual(config.validate_optimized(cfg), [])
        self.assertTrue(cfg["scheduler"]["detector_enabled"])
        self.assertTrue(cfg["scheduler"]["tracker_enabled"])
        # B0 still rejects detector under B0 id
        b0 = config.load_config(REPO / "configs" / "b0_teacher.yaml")
        self.assertFalse(b0["scheduler"]["detector_enabled"])


if __name__ == "__main__":
    unittest.main()
