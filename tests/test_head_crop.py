"""Head strip geometry, without the pose model."""
import unittest

import numpy as np

from src.head_crop import HeadLocator, cut, head_box


def person(nose=(50, 30), eyes=8, shoulder_y=60, score=.9):
    x, y = nose
    k = np.zeros((17, 3))
    k[:7] = [[x, y, score], [x + eyes, y, score], [x - eyes, y, score], [x + 14, y, score], [x - 14, y, score],
             [x + 25, shoulder_y, score], [x - 25, shoulder_y, score]]
    return k


class HeadBox(unittest.TestCase):
    def test_box_holds_the_face_and_is_three_by_two(self):
        x0, y0, x1, y1 = head_box(person())
        self.assertAlmostEqual((x1 - x0) / (y1 - y0), 1.5)
        self.assertTrue(x0 < 36 and x1 > 64 and y0 < 22 and y1 > 38)

    def test_turned_head_keeps_its_size(self):
        front, turned = head_box(person()), head_box(person(eyes=1))
        self.assertAlmostEqual(front[3] - front[1], turned[3] - turned[1], delta=7)

    def test_box_is_scaled_back_to_the_crop(self):
        np.testing.assert_allclose(head_box(person(), 2.5), np.array(head_box(person())) * 2.5)

    def test_back_of_the_head_gives_no_box(self):
        self.assertIsNone(head_box(person(score=.1)))

    def test_box_outside_the_crop_repeats_the_border(self):
        image = np.full((40, 40, 3), 7, np.uint8)
        self.assertTrue((cut(image, [-30, -20, 30, 20], (96, 64)) == 7).all())

    def test_no_head_falls_back_to_the_top_fifth(self):
        locator = HeadLocator.__new__(HeadLocator)
        locator.box = lambda image: None
        image = np.zeros((100, 40, 3), np.uint8)
        image[:20] = 200
        self.assertTrue((locator.strip(image, (96, 64)) == 200).all())


if __name__ == "__main__":
    unittest.main()
