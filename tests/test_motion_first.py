"""The detector may only be skipped when nothing moved and nobody is in view."""
import unittest

import cv2
import numpy as np

from src.motion_first import MotionFirst


def frame(box=None, light=0):
    image = np.full((600, 800, 3), 90 + light, np.uint8)
    if box:
        cv2.rectangle(image, box[:2], box[2:], (30, 60, 200), -1)
    return cv2.imencode(".jpg", image)[1].tobytes()


class MotionFirstTest(unittest.TestCase):
    def setUp(self):
        self.calls, self.busy = 0, False

        def detector(_):
            self.calls += 1
            return ["person"]

        self.gate = MotionFirst(detector, lambda: self.busy, fps=4)
        for _ in range(24):
            self.gate(frame())
        self.calls = 0

    def test_quiet_scene_is_checked_every_two_seconds(self):
        for _ in range(40):
            self.gate(frame())
        self.assertEqual(self.calls, 5)
        self.assertEqual(self.gate.skipped, 24 - 20 - 1 + 35)

    def test_a_person_wakes_the_detector_at_once(self):
        self.gate(frame())
        self.assertEqual(self.gate(frame((300, 200, 420, 560))), ["person"])

    def test_it_stays_awake_while_somebody_is_tracked(self):
        self.busy = True
        for _ in range(10):
            self.gate(frame())
        self.assertEqual(self.calls, 10)


if __name__ == "__main__":
    unittest.main()
