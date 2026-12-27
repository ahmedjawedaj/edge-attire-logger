"""The camera source must always hand out the newest picture, also after the consumer was busy."""
import threading
import time
import unittest.mock

import numpy as np

from src import video_source


class FakeCapture:
    """30 pictures per second. The grey value of each picture is its number."""

    def __init__(self, device, opened=True, limit=200):
        self.n, self.opened, self.limit, self.released, self.lock = 0, opened, limit, False, threading.Lock()

    def isOpened(self):
        return self.opened

    def set(self, *a):
        return True

    def read(self):
        time.sleep(1 / 30)
        with self.lock:
            self.n += 1
            return (True, np.full((60, 80, 3), self.n, np.uint8)) if self.n < self.limit else (False, None)

    def release(self):
        self.released = True


def value(frame):
    import cv2
    return int(cv2.imdecode(np.frombuffer(frame.data, np.uint8), 1).mean())


class LiveCameraTest(unittest.TestCase):
    def run_source(self, cap, **kw):
        with unittest.mock.patch.object(video_source.cv2, "VideoCapture", return_value=cap):
            yield from video_source.LiveCamera("0", **kw)

    def test_after_a_pause_the_picture_is_new(self):
        cap = FakeCapture(0)
        frames = self.run_source(cap, fps=10)
        first = next(frames)
        time.sleep(1.0)
        after = next(frames)
        self.assertGreater(value(after), value(first) + 20)
        self.assertLessEqual(cap.n - value(after), 5)
        frames.close()
        self.assertTrue(cap.released)

    def test_rate_and_end_of_time(self):
        got = list(self.run_source(FakeCapture(0), fps=5, max_seconds=1.5))
        self.assertTrue(6 <= len(got) <= 9, len(got))
        self.assertTrue(all(b.source_ts > a.source_ts for a, b in zip(got, got[1:])))

    def test_a_turned_camera_gives_a_tall_picture(self):
        for turn, size in ((0, (80, 60)), (90, (60, 80)), (180, (80, 60)), (270, (60, 80))):
            frames = self.run_source(FakeCapture(0), fps=30, rotate=turn)
            frame = next(frames)
            self.assertEqual((frame.width, frame.height), size)
            frames.close()
        with self.assertRaises(ValueError):
            video_source.LiveCamera("0", rotate=45)

    def test_a_large_picture_is_asked_compressed(self):
        for size, compressed in (((800, 600), False), ((1280, 720), True)):
            cap, asked = FakeCapture(0), []
            cap.set = lambda key, value, asked=asked: asked.append(key)
            frames = self.run_source(cap, fps=30, size=size)
            next(frames)
            frames.close()
            self.assertEqual(video_source.cv2.CAP_PROP_FOURCC in asked, compressed)

    def test_camera_that_stops_ends_the_run(self):
        self.assertTrue(list(self.run_source(FakeCapture(0, limit=10), fps=30)))

    def test_missing_camera_is_an_error(self):
        with self.assertRaises(RuntimeError):
            next(self.run_source(FakeCapture(0, opened=False)))


if __name__ == "__main__":
    unittest.main()
