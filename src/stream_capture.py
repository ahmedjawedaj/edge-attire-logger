"""Continuous USB camera capture at a capped sample rate (Task 4 / 9).

Uses OpenCV VideoCapture when available; otherwise falls back to timed
ffmpeg still grabs (same device).

``max_fps`` caps how often frames are *yielded* (preview can be 10–15 FPS;
the gate monitor may run detect/VLM on a slower cadence).
"""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class StreamFrame:
    jpeg: bytes
    t_mono: float
    frame_index: int
    source: str  # "opencv" | "ffmpeg_still"


@dataclass
class UsbMjpegStream:
    device: str = "/dev/video0"
    width: int = 1280
    height: int = 720
    max_fps: float = 5.0
    prefer_opencv: bool = True
    _cap: Any = field(default=None, repr=False)
    _backend: str = field(default="", repr=False)
    _index: int = 0
    _next_due: float = 0.0

    def open(self) -> None:
        if self.prefer_opencv:
            try:
                import cv2

                cap = cv2.VideoCapture(self.device if self.device.startswith("/dev") else int(self.device))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                # Request a real camera rate above the preview cap so USB MJPEG keeps flowing.
                cap.set(cv2.CAP_PROP_FPS, min(30.0, max(15.0, self.max_fps * 2)))
                if cap.isOpened():
                    self._cap = cap
                    self._backend = "opencv"
                    return
            except Exception:  # noqa: BLE001
                self._cap = None
        self._backend = "ffmpeg_still"

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # noqa: BLE001
                pass
            self._cap = None

    def __enter__(self) -> "UsbMjpegStream":
        self.open()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def frames(self) -> Iterator[StreamFrame]:
        """Yield JPEG frames throttled to max_fps."""
        if not self._backend:
            self.open()
        min_dt = 1.0 / max(0.1, float(self.max_fps))
        while True:
            now = time.monotonic()
            if now < self._next_due:
                time.sleep(min(0.005, self._next_due - now))
                continue
            self._next_due = now + min_dt
            jpeg = self._grab_once()
            if jpeg is None:
                time.sleep(0.05)
                continue
            self._index += 1
            yield StreamFrame(jpeg=jpeg, t_mono=time.monotonic(), frame_index=self._index, source=self._backend)

    def _grab_once(self) -> bytes | None:
        if self._backend == "opencv" and self._cap is not None:
            import cv2

            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                return None
            # Slightly lower quality → faster encode for live MJPEG preview.
            ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if not ok:
                return None
            return buf.tobytes()
        return self._ffmpeg_still()

    def _ffmpeg_still(self) -> bytes | None:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "v4l2", "-input_format", "mjpeg",
            "-video_size", f"{self.width}x{self.height}",
            "-i", self.device,
            "-frames:v", "1",
            "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=5)
        except (subprocess.TimeoutExpired, FileNotFoundError):
            return None
        if proc.returncode != 0 or not proc.stdout:
            return None
        return proc.stdout
