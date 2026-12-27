"""Play a video file as a frame source, paced on the wall clock like a camera.

Frames are sampled at `fps`. If the consumer is late by more than one period the frame is dropped and
counted (busy_source_loss), exactly like ReplaySource, so latency numbers match a live camera.
"""
import threading
import time

import cv2

from .frame_source import Frame, RealClock, SourceStats, _wall


class VideoSource:
    def __init__(self, path, fps=4.0, speed=1.0, max_seconds=None, max_width=None, clock=None):
        self.path, self.fps, self.speed = str(path), float(fps), float(speed)
        self.max_seconds, self.max_width = max_seconds, max_width
        self.clock = clock or RealClock()
        self.stats = SourceStats()
        self.stream_id = self.path.rsplit("/", 1)[-1].rsplit(".", 1)[0]

    def __iter__(self):
        cap = cv2.VideoCapture(self.path)
        native = cap.get(cv2.CAP_PROP_FPS) or 25.0
        step = max(1, round(native / self.fps))
        period = 1.0 / self.fps / self.speed
        t0, i, emitted = self.clock.monotonic(), -1, 0
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                i += 1
                if i % step:
                    continue
                ts = i / native
                if self.max_seconds and ts > self.max_seconds:
                    break
                deadline = t0 + ts / self.speed
                now = self.clock.monotonic()
                if now - deadline > period:
                    self.stats.busy_source_loss += 1
                    continue
                if deadline > now:
                    self.clock.sleep(deadline - now)
                if self.max_width and image.shape[1] > self.max_width:
                    s = self.max_width / image.shape[1]
                    image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                self.stats.frames_emitted += 1
                self.stats.observe(ts)
                yield Frame(frame_id=f"{self.stream_id}:{emitted:06d}", source_id=self.stream_id, source_ts=ts,
                            capture_mono=self.clock.monotonic(), wall_time=_wall(),
                            width=image.shape[1], height=image.shape[0], data=data)
                emitted += 1
        finally:
            cap.release()


class LiveCamera:
    """A USB camera as a frame source. A thread keeps only the newest picture, so after a pause for the model the
    detector sees the present and not old pictures from the camera's buffer. `device` is a number or a path.
    `rotate` is 0, 90, 180 or 270 degrees clockwise, for a camera that is mounted on its side."""

    TURN = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}

    def __init__(self, device, fps=4.0, max_seconds=None, max_width=None, size=(800, 600), clock=None, rotate=0):
        if rotate and rotate not in self.TURN:
            raise ValueError("rotate must be 0, 90, 180 or 270")
        self.rotate = rotate
        self.device = int(device) if str(device).isdigit() else str(device)
        self.fps, self.max_seconds, self.max_width, self.size = float(fps), max_seconds, max_width, size
        self.clock = clock or RealClock()
        self.stats = SourceStats()
        self.stream_id = "camera"

    def __iter__(self):
        cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError(f"cannot open camera {self.device}")
        if self.size[0] * self.size[1] > 800 * 600:  # uncompressed, large pictures come slowly over USB
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        newest, fresh, done = [None], threading.Condition(), threading.Event()

        def reader():
            while not done.is_set():
                ok, image = cap.read()
                with fresh:
                    newest[0] = (image, self.clock.monotonic()) if ok else None
                    if not ok:
                        done.set()
                    fresh.notify()

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        t0, emitted, due = self.clock.monotonic(), 0, 0.0
        try:
            while not done.is_set():
                wait = t0 + due - self.clock.monotonic()
                if wait > 0:
                    self.clock.sleep(wait)
                with fresh:
                    if newest[0] is None and not done.is_set():
                        fresh.wait(2.0)
                    taken, newest[0] = newest[0], None
                if taken is None:
                    continue
                image, mono = taken
                ts = mono - t0
                if self.max_seconds and ts > self.max_seconds:
                    break
                due = max(due + 1.0 / self.fps, ts)
                if self.rotate:
                    image = cv2.rotate(image, self.TURN[self.rotate])
                if self.max_width and image.shape[1] > self.max_width:
                    s = self.max_width / image.shape[1]
                    image = cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
                self.stats.frames_emitted += 1
                self.stats.observe(ts)
                yield Frame(frame_id=f"{self.stream_id}:{emitted:06d}", source_id=self.stream_id, source_ts=ts,
                            capture_mono=mono, wall_time=_wall(), width=image.shape[1], height=image.shape[0], data=data)
                emitted += 1
        finally:
            done.set()
            thread.join(timeout=3)
            cap.release()
