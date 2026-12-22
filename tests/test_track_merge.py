import unittest

import cv2
import numpy as np

from src.person_gate import Detection
from src.track_merge import MergingGate


def person_jpeg(torso, legs):
    img = np.full((128, 64, 3), 120, np.uint8)
    img[16:76] = torso
    img[76:] = legs
    return cv2.imencode(".jpg", img)[1].tobytes()


def det(box, torso, legs, conf=.9):
    return Detection(box, conf, person_jpeg(torso, legs))


RED, BLUE, BLACK, WHITE = (40, 40, 200), (200, 80, 40), (20, 20, 20), (235, 235, 235)


def run(gate, steps):
    out = []
    for t, dets in steps:
        events, drops, _ = gate.update(t, dets)
        out.append((events, drops))
    return out


class MergeTest(unittest.TestCase):
    def gate(self):
        return MergingGate(hits=2, ttl=.5, max_wait=5., threshold=.5)

    def appear(self, t0, box, torso, legs, n=3):
        return [(t0 + .25 * i, [det(box, torso, legs)]) for i in range(n)]

    def test_same_person_found_again_is_one_event(self):
        g = self.gate()
        steps = self.appear(0, (100, 50, 164, 178), RED, BLACK) + self.appear(3., (110, 50, 174, 178), RED, BLACK)
        res = run(g, steps)
        self.assertEqual(sum(len(e) for e, _ in res), 1)
        self.assertEqual(g.merged, 1)

    def test_different_clothes_are_two_events(self):
        g = self.gate()
        res = run(g, self.appear(0, (100, 50, 164, 178), RED, BLACK) + self.appear(3., (110, 50, 174, 178), BLUE, WHITE))
        self.assertEqual(sum(len(e) for e, _ in res), 2)

    def test_far_away_is_two_events(self):
        g = self.gate()
        res = run(g, self.appear(0, (10, 50, 74, 178), RED, BLACK) + self.appear(2., (500, 50, 564, 178), RED, BLACK))
        self.assertEqual(sum(len(e) for e, _ in res), 2)

    def test_after_window_is_two_events(self):
        g = self.gate()
        res = run(g, self.appear(0, (100, 50, 164, 178), RED, BLACK) + self.appear(30., (100, 50, 164, 178), RED, BLACK))
        self.assertEqual(sum(len(e) for e, _ in res), 2)

    def test_two_people_in_frame_stay_two(self):
        g = self.gate()
        steps = [(.25 * i, [det((100, 50, 164, 178), RED, BLACK), det((300, 50, 364, 178), RED, BLACK)]) for i in range(3)]
        res = run(g, steps)
        self.assertEqual(sum(len(e) for e, _ in res), 2)


if __name__ == "__main__":
    unittest.main()
