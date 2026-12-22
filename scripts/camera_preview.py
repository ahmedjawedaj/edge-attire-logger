#!/usr/bin/env python3
"""Live camera preview for aiming the doorway camera (setup aid, not part of any measured run).

Captures from the webcam with ffmpeg and serves the latest frame as an MJPEG stream:
    http://<pi-address>:8090/         page with the stream and framing grid
    http://<pi-address>:8090/stream   raw MJPEG stream
    http://<pi-address>:8090/snap.jpg single current frame
Run on the Pi:  python3 scripts/camera_preview.py   (Ctrl+C or SIGTERM to stop)
With --record FILE.mkv it also saves the camera's own MJPEG stream (all frames, no re-encode)
while the preview runs; the file is finalised cleanly on stop.
"""
import argparse
import signal
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>EdgeLog camera preview</title>
<style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui;display:flex;flex-direction:column;align-items:center}
.wrap{position:relative;margin-top:12px}
img{display:block;max-width:100vw}
.g{position:absolute;inset:0;pointer-events:none;
background-image:linear-gradient(to right,transparent calc(33.33% - 1px),rgba(255,255,0,.5) calc(33.33% - 1px),rgba(255,255,0,.5) 33.33%,transparent 33.33%,transparent calc(66.66% - 1px),rgba(255,255,0,.5) calc(66.66% - 1px),rgba(255,255,0,.5) 66.66%,transparent 66.66%),
linear-gradient(to bottom,transparent calc(33.33% - 1px),rgba(255,255,0,.5) calc(33.33% - 1px),rgba(255,255,0,.5) 33.33%,transparent 33.33%,transparent calc(66.66% - 1px),rgba(255,255,0,.5) calc(66.66% - 1px),rgba(255,255,0,.5) 66.66%,transparent 66.66%)}
</style></head><body>
<p>EdgeLog doorway camera &middot; %SIZE% &middot; %REC% grid = thirds &middot; <a style="color:#9cf" href="/snap.jpg">snapshot</a></p>
<div class="wrap"><img src="/stream"><div class="g"></div></div>
</body></html>"""


class FrameSource(threading.Thread):
    """Run ffmpeg and keep the most recent complete JPEG frame."""

    def __init__(self, device, size, fps, record=None):
        super().__init__(daemon=True)
        self.cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error",
                    "-f", "v4l2", "-input_format", "mjpeg", "-video_size", size, "-framerate", "30",
                    "-i", device]
        if record:
            self.cmd += ["-map", "0:v", "-c:v", "copy", "-f", "matroska", record]
        self.cmd += ["-map", "0:v", "-r", str(fps), "-c:v", "mjpeg", "-q:v", "5", "-f", "mjpeg", "pipe:1"]
        self.frame = None
        self.cond = threading.Condition()
        self.proc = None

    def stop(self):
        """Ask ffmpeg to finish (SIGINT) so a recording is closed properly."""
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def run(self):
        proc = self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        buf = b""
        while True:
            chunk = proc.stdout.read(65536)
            if not chunk:
                break
            buf += chunk
            while True:
                start = buf.find(b"\xff\xd8")
                end = buf.find(b"\xff\xd9", start + 2)
                if start == -1 or end == -1:
                    break
                with self.cond:
                    self.frame = buf[start:end + 2]
                    self.cond.notify_all()
                buf = buf[end + 2:]

    def wait_frame(self, timeout=5):
        with self.cond:
            self.cond.wait(timeout)
            return self.frame


def make_handler(source, size, recording=False):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/":
                rec = '<b style="color:#f55">&#9679; REC</b> &middot;' if recording else ""
                body = PAGE.replace("%SIZE%", size).replace("%REC%", rec).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/snap.jpg":
                frame = source.frame or source.wait_frame()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(frame)))
                self.end_headers()
                self.wfile.write(frame)
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                try:
                    while True:
                        frame = source.wait_frame()
                        if frame:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                             + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_error(404)
    return Handler


def raise_interrupt(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--size", default="800x600")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--record", help="also save the camera stream to this .mkv file")
    args = parser.parse_args()

    # The C930e resets this on every reconnect; 1 = 50 Hz mains (Pakistan) to avoid flicker banding.
    subprocess.run(["v4l2-ctl", "-d", args.device, "--set-ctrl=power_line_frequency=1"], check=False)
    source = FrameSource(args.device, args.size, args.fps, args.record)
    source.start()
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(source, args.size, bool(args.record)))
    server.daemon_threads = True
    signal.signal(signal.SIGTERM, raise_interrupt)
    rec = f", recording to {args.record}" if args.record else ""
    print(f"preview on http://0.0.0.0:{args.port}/  ({args.size} @ {args.fps} fps{rec})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        source.stop()
        print("stopped", flush=True)


if __name__ == "__main__":
    main()
