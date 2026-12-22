"""Low-latency CCTV-style MJPEG preview (live camera only).

Capture runs on its own thread so YOLO/VLM never stalls the video.
A tiny HTTP server streams the latest JPEG from memory (no disk round-trip).

Frame-pass uploads do not use this module.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable


BOUNDARY = b"edgelogcctv"


@dataclass
class FrameHub:
    """Latest camera frames shared by capture / detect / MJPEG server."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    preview_jpeg: bytes = b""
    process_jpeg: bytes = b""
    frame_index: int = 0
    t_mono: float = 0.0

    def publish(self, *, preview: bytes, process: bytes, frame_index: int) -> None:
        with self.lock:
            self.preview_jpeg = preview
            self.process_jpeg = process
            self.frame_index = int(frame_index)
            self.t_mono = time.monotonic()

    def get_preview(self) -> tuple[bytes, int]:
        with self.lock:
            return self.preview_jpeg, self.frame_index

    def get_process(self) -> tuple[bytes, int, float]:
        with self.lock:
            return self.process_jpeg, self.frame_index, self.t_mono


class CameraCaptureThread(threading.Thread):
    """Grab USB frames continuously; publish preview + process JPEGs."""

    def __init__(
        self,
        hub: FrameHub,
        *,
        device: str = "/dev/video0",
        width: int = 1280,
        height: int = 720,
        preview_width: int = 640,
        preview_height: int = 360,
        target_fps: float = 20.0,
        preview_quality: int = 60,
        process_quality: int = 80,
        on_preview: Callable[[bytes], None] | None = None,
    ) -> None:
        super().__init__(daemon=True, name="cctv-capture")
        self.hub = hub
        self.device = device
        self.width = width
        self.height = height
        self.preview_width = preview_width
        self.preview_height = preview_height
        self.target_fps = max(5.0, float(target_fps))
        self.preview_quality = int(preview_quality)
        self.process_quality = int(process_quality)
        self.on_preview = on_preview
        self._stop_capture = threading.Event()
        self._cap: Any = None
        self.error: str | None = None

    def stop(self) -> None:
        self._stop_capture.set()

    def run(self) -> None:
        try:
            import cv2
        except ImportError as exc:
            self.error = f"opencv missing: {exc}"
            return
        try:
            cap = cv2.VideoCapture(
                self.device if self.device.startswith("/dev") else int(self.device),
                cv2.CAP_V4L2,
            )
            if not cap.isOpened():
                cap = cv2.VideoCapture(
                    self.device if self.device.startswith("/dev") else int(self.device)
                )
            if not cap.isOpened():
                self.error = f"cannot open {self.device}"
                return
            # Prefer low-latency USB settings.
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:  # noqa: BLE001
                pass
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, min(30.0, self.target_fps))
            # Ask for MJPEG from UVC cams when available (less CPU than YUYV).
            try:
                fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                cap.set(cv2.CAP_PROP_FOURCC, fourcc)
            except Exception:  # noqa: BLE001
                pass
            self._cap = cap
        except Exception as exc:  # noqa: BLE001
            self.error = str(exc)
            return

        min_dt = 1.0 / self.target_fps
        idx = 0
        assert self._cap is not None
        while not self._stop_capture.is_set():
            t0 = time.monotonic()
            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                time.sleep(0.01)
                continue

            idx += 1
            h, w = bgr.shape[:2]
            # Preview: small + low quality for smooth LAN stream.
            if w != self.preview_width or h != self.preview_height:
                prev = cv2.resize(bgr, (self.preview_width, self.preview_height), interpolation=cv2.INTER_AREA)
            else:
                prev = bgr
            ok_p, buf_p = cv2.imencode(
                ".jpg", prev, [int(cv2.IMWRITE_JPEG_QUALITY), self.preview_quality]
            )
            ok_f, buf_f = cv2.imencode(
                ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.process_quality]
            )
            if not ok_p or not ok_f:
                continue
            preview = buf_p.tobytes()
            process = buf_f.tobytes()
            self.hub.publish(preview=preview, process=process, frame_index=idx)
            if self.on_preview is not None:
                try:
                    self.on_preview(preview)
                except Exception:  # noqa: BLE001
                    pass

            elapsed = time.monotonic() - t0
            sleep_for = min_dt - elapsed
            if sleep_for > 0.001:
                time.sleep(sleep_for)

        try:
            self._cap.release()
        except Exception:  # noqa: BLE001
            pass
        self._cap = None


def _make_handler(hub: FrameHub, stream_fps: float) -> type[BaseHTTPRequestHandler]:
    interval = 1.0 / max(5.0, float(stream_fps))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
            return  # quiet — high QPS

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/stream.mjpg", "/stream.mjpeg", "/"):
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=edgelogcctv",
                )
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                last_idx = -1
                try:
                    while True:
                        jpeg, idx = hub.get_preview()
                        if jpeg and idx != last_idx:
                            last_idx = idx
                            header = (
                                b"--edgelogcctv\r\n"
                                b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                            )
                            self.wfile.write(header)
                            self.wfile.write(jpeg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        time.sleep(interval)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            if path == "/health":
                jpeg, idx = hub.get_preview()
                body = f'{{"ok": true, "frames": {idx}, "bytes": {len(jpeg)}}}\n'.encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404, "use /stream.mjpg")

    return Handler


class MjpegPreviewServer:
    """Threading HTTP MJPEG server for CCTV preview."""

    def __init__(
        self,
        hub: FrameHub,
        *,
        host: str = "0.0.0.0",
        port: int = 8091,
        stream_fps: float = 20.0,
    ) -> None:
        self.hub = hub
        self.host = host
        self.port = int(port)
        self.stream_fps = stream_fps
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}/stream.mjpg"

    def start(self) -> None:
        handler = _make_handler(self.hub, self.stream_fps)
        httpd = ThreadingHTTPServer((self.host, self.port), handler)
        httpd.daemon_threads = True
        self._httpd = httpd

        def _serve() -> None:
            httpd.serve_forever(poll_interval=0.2)

        self._thread = threading.Thread(target=_serve, daemon=True, name="cctv-mjpeg")
        self._thread.start()

    def stop(self) -> None:
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
            except Exception:  # noqa: BLE001
                pass
            try:
                self._httpd.server_close()
            except Exception:  # noqa: BLE001
                pass
        self._httpd = None
