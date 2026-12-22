"""Frame sources with one interface for replay and camera (spec section 6.2).

Every frame carries: frame_id, source_id, source_ts (stream time, s), capture_mono (when it was produced
on this machine), wall_time, width, height, and either a file path (replay, read lazily) or JPEG bytes
(camera). Sources never wait for inference: replay paces on the wall clock and drops frames it is too late
for (counted as busy_source_loss); the camera reader counts gaps in the capture timeline (capture_loss).
Replay reads a frame's bytes only when the scheduler accepts it, so sampling skips cost no I/O.
"""
import datetime
import hashlib
import json
import os
import select
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path


class RealClock:
    monotonic = staticmethod(time.monotonic)
    sleep = staticmethod(time.sleep)


class FakeClock:
    """Deterministic clock for tests: sleep() advances time instantly."""

    def __init__(self, start=0.0):
        self.t = start

    def monotonic(self):
        return self.t

    def sleep(self, seconds):
        self.t += max(0.0, seconds)


@dataclass
class Frame:
    frame_id: str
    source_id: str
    source_ts: float
    capture_mono: float
    wall_time: str
    width: int
    height: int
    path: Path = None
    data: bytes = None
    sha256_expected: str = None
    meta: dict = field(default_factory=dict)

    def read(self):
        """Return the JPEG bytes (reading the file for replay frames)."""
        if self.data is None:
            self.data = Path(self.path).read_bytes()
        return self.data

    def sha256(self):
        return hashlib.sha256(self.read()).hexdigest()


def _wall():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


@dataclass
class SourceStats:
    frames_emitted: int = 0
    busy_source_loss: int = 0
    capture_loss: int = 0
    # Observational source progress: recorded, never used for pacing, sampling or dropping. It lets a
    # run that ended early report the footage it really presented instead of its nominal duration.
    frames_declared: int = None
    declared_duration_s: float = None
    first_source_ts: float = None
    last_source_ts: float = None
    #: how a camera capture ended (CameraSource.stop); None for replay
    capture_stop: dict = None

    def observe(self, source_ts):
        """Note that the source presented this stream-time instant (progress evidence only)."""
        if self.first_source_ts is None:
            self.first_source_ts = source_ts
        self.last_source_ts = source_ts


class ReplaySource:
    """Replay a stream manifest at `speed` x real time without ever waiting for the consumer.

    Manifest (data/manifests/streams/<id>.json): {"stream_id", "fps", "width", "height",
    "frames": [{"t": <s>, "path": <relative to data_root>, "sha256": ...}, ...]}.
    A frame is emitted at t0 + t/speed. If the loop is already later than its deadline by more than one
    frame period, the frame is dropped and counted (busy_source_loss) instead of being delayed.
    """

    def __init__(self, manifest, data_root, speed=1.0, clock=None, on_drop=None):
        if isinstance(manifest, (str, Path)):
            manifest = json.loads(Path(manifest).read_text())
        self.manifest = manifest
        self.stream_id = manifest["stream_id"]
        self.fps = float(manifest.get("fps", 30))
        self.width, self.height = manifest.get("width", 800), manifest.get("height", 600)
        self.data_root = Path(data_root)
        self.speed = float(speed)
        self.clock = clock or RealClock()
        self.on_drop = on_drop
        self.stats = SourceStats()
        self.t0 = None

    @property
    def duration_s(self):
        frames = self.manifest["frames"]
        return frames[-1]["t"] + 1.0 / self.fps if frames else 0.0

    def __iter__(self):
        period = 1.0 / self.fps / self.speed
        self.t0 = self.clock.monotonic()
        self.stats.frames_declared = len(self.manifest["frames"])
        self.stats.declared_duration_s = self.duration_s
        for i, entry in enumerate(self.manifest["frames"]):
            deadline = self.t0 + entry["t"] / self.speed
            now = self.clock.monotonic()
            if now - deadline > period:
                self.stats.busy_source_loss += 1
                if self.on_drop:
                    self.on_drop(entry, now - deadline)
                continue
            if deadline > now:
                self.clock.sleep(deadline - now)
            self.stats.frames_emitted += 1
            self.stats.observe(float(entry["t"]))
            yield Frame(frame_id=f"{self.stream_id}:{i:06d}", source_id=self.stream_id, source_ts=float(entry["t"]),
                        capture_mono=self.clock.monotonic(), wall_time=_wall(), width=self.width, height=self.height,
                        path=self.data_root / entry["path"], sha256_expected=entry.get("sha256"),
                        meta={k: v for k, v in entry.items() if k not in ("t", "path", "sha256")})


#: Bounded camera shutdown (`CameraSource.stop`), in seconds. SIGINT first, because that is what lets
#: ffmpeg write the trailer of its recording; then escalate. Overridable per instance (tests use small
#: values); the flush window keeps the previous 10 s policy.
CAMERA_FLUSH_S = 10.0        # how long ffmpeg may take to finalize its recording after SIGINT
CAMERA_TERMINATE_S = 2.0     # then SIGTERM
CAMERA_KILL_S = 2.0          # then SIGKILL
CAMERA_DRAIN_SLICE_S = 0.05  # how long one select() slice waits for more capture output


class CameraSource:
    """Read MJPEG frames from a UVC camera through ffmpeg (no re-encode: original camera JPEGs).

    capture_loss counts gaps longer than 1.5 frame periods in the arrival timeline.
    """

    def __init__(self, device="/dev/video0", size="800x600", fps=30, source_id="camera0", clock=None,
                 duration_s=None, record_path=None, stop_flush_s=CAMERA_FLUSH_S,
                 stop_terminate_s=CAMERA_TERMINATE_S, stop_kill_s=CAMERA_KILL_S,
                 stop_drain_slice_s=CAMERA_DRAIN_SLICE_S):
        self.device, self.size, self.fps, self.source_id = device, size, fps, source_id
        self.width, self.height = (int(v) for v in size.split("x"))
        self.clock = clock or RealClock()
        self.duration_s = duration_s
        self.record_path = record_path  # also save the original MJPEG stream (.mkv) for later annotation/replay
        self.stats = SourceStats()
        self.proc = None
        self._stop = threading.Event()
        self.stop_flush_s = float(stop_flush_s)
        self.stop_terminate_s = float(stop_terminate_s)
        self.stop_kill_s = float(stop_kill_s)
        self.stop_drain_slice_s = float(stop_drain_slice_s)
        self._stop_lock = threading.Lock()   # one stop at a time, and repeated stops are no-ops
        self.stop_outcome = None             # how capture ended, once it has ended
        self._drained_bytes = 0
        self._drain_problem = None           # why draining could not run, when it could not
        self._pipe_eof = False               # True once the capture pipe has reached end of file
        self._readers = 0                    # capture loops currently inside a buffered read

    # ---- shutdown ---------------------------------------------------------------------------------
    @staticmethod
    def _signal(proc, send):
        """Send one signal; a child that has already gone is not an error."""
        try:
            send()
            return True
        except (ProcessLookupError, OSError, ValueError):
            return False

    @staticmethod
    def _wait(proc, timeout):
        """The child's exit code within `timeout`, or None if it is still running."""
        try:
            return proc.wait(timeout=max(0.0, timeout))
        except subprocess.TimeoutExpired:
            return None

    def _capture_fd(self):
        """The raw descriptor of the capture pipe, or None when there is nothing to read from."""
        proc = self.proc
        stdout = proc.stdout if proc is not None else None
        if stdout is None or stdout.closed:
            return None
        try:
            return stdout.fileno()
        except (OSError, ValueError):
            return None

    def _set_nonblocking(self, fd):
        """Put the capture descriptor in non-blocking mode, for teardown only.

        `select` only says that bytes *were* ready a moment ago. This source deliberately supports a
        `stop()` that runs while a capture loop is still reading, and that competing reader can consume
        the ready bytes in between - on a blocking descriptor `os.read` would then wait for the next
        write, which never comes if the writer is gone or is an inherited grandchild. Non-blocking turns
        that stale readiness into `EAGAIN` instead of an unbounded wait.

        Returns (ok, problem). The capture path is untouched until `stop()` sets this.
        """
        try:
            os.set_blocking(fd, False)
            return True, None
        except (OSError, ValueError, AttributeError) as exc:
            return False, (f"cannot set the capture pipe non-blocking ({type(exc).__name__}: {exc}): "
                           "the pipe is not drained during shutdown, which is bounded by the signal "
                           "escalation instead")

    def _pump(self, fd, slice_s):
        """Read whatever is already in the capture pipe, waiting at most `slice_s` for it.

        `select` plus `os.read` on the raw descriptor, deliberately *not* `stdout.read()`:

        * `select` makes the wait bounded by a clock, which a blocking read can never be - checking the
          time before `read(65536)` was the first version of this defect;
        * `os.read` does not take the `BufferedReader` lock, so it can neither deadlock against the
          capture loop nor leave that lock held - a drain thread holding it is what made
          `stdout.close()` hang in the second version, when the direct child had exited but a grandchild
          still held the pipe open;
        * the descriptor is non-blocking by the time this runs (`_set_nonblocking`), so even if a
          competing reader empties the pipe between `select` and `os.read`, the read returns `EAGAIN`
          instead of waiting for a write that may never come.

        Returns the number of bytes consumed. End of file and errors are recorded on the source, because
        "the writer is gone" and "we gave up waiting" are different shutdown outcomes.
        """
        if fd is None:
            return 0
        try:
            ready, _, _ = select.select([fd], [], [], max(0.0, slice_s))
        except (OSError, ValueError) as exc:          # no select on this descriptor/platform
            self._drain_problem = f"{type(exc).__name__}: {exc}"
            return 0
        if not ready:
            return 0
        try:
            chunk = os.read(fd, 65536)
        except BlockingIOError:
            return 0
        except (OSError, ValueError) as exc:
            self._drain_problem = f"{type(exc).__name__}: {exc}"
            self._pipe_eof = True                     # nothing more can be read from it either way
            return 0
        if not chunk:
            self._pipe_eof = True
            return 0
        self._drained_bytes += len(chunk)
        return len(chunk)

    def _wait_draining(self, proc, fd, timeout_s):
        """Wait up to `timeout_s` for the child, draining the pipe meanwhile; exit code or None.

        Draining has to continue during shutdown: ffmpeg keeps writing frames to the pipe while it
        finalizes its recording, and with a 64 KiB pipe buffer and nobody reading it blocks there instead
        of exiting, losing the trailer. Every wait here is bounded by the clock.
        """
        deadline = time.monotonic() + max(0.0, timeout_s)
        while True:
            code = proc.poll()
            if code is not None:
                return code
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if fd is not None and not self._pipe_eof:
                self._pump(fd, min(self.stop_drain_slice_s, remaining))
            else:
                try:
                    return proc.wait(timeout=min(self.stop_drain_slice_s, remaining))
                except subprocess.TimeoutExpired:
                    continue

    def _close_capture_pipe(self):
        """Close the capture pipe only when that cannot block, and say so when it is left open.

        `BufferedReader.close()` takes the buffer lock, so closing while another thread is inside
        `stdout.read()` would block for as long as that read does - unbounded if something still holds
        the write end. It is therefore attempted only at end of file (a read then returns immediately)
        or when no capture loop is inside a read; otherwise the descriptor is left to the process and
        reported as deferred.
        """
        proc = self.proc
        stdout = proc.stdout if proc is not None else None
        if stdout is None:
            return True, None
        if stdout.closed:
            return True, None
        if not (self._pipe_eof or self._readers == 0):
            return False, ("a capture loop is still inside a read and the pipe is not at end of file: "
                           "closing it would block on the buffer lock, so the descriptor is left to the "
                           "process")
        try:
            stdout.close()
            return True, None
        except (OSError, ValueError) as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def stop(self):
        """Stop capture within a bounded time, reap the direct child, and report what is left.

        SIGINT first, so ffmpeg can write the trailer of `session.mkv` (duration, cues) instead of
        leaving a truncated file; then SIGTERM, then SIGKILL, each with its own bounded wait while the
        pipe is drained. Safe to call more than once.

        What is guaranteed: this returns within roughly `stop_flush_s + stop_terminate_s + stop_kill_s`,
        it never waits on a blocking pipe read, it never closes the pipe while a reader may be inside it,
        and the process **it started** is signalled and reaped (`reaped`). What is *not* guaranteed: a
        grandchild that inherited the capture pipe is neither signalled nor reaped here - it keeps the
        pipe open, which is reported as `writer_still_open` with `pipe_at_eof: false`. The outcome is
        kept on the source and in `stats.capture_stop` as run evidence.
        """
        self._stop.set()
        with self._stop_lock:
            if self.stop_outcome is not None:
                # A deferred close may have become possible since (e.g. the capture loop has returned).
                if not self.stop_outcome["pipe_closed"]:
                    closed, reason = self._close_capture_pipe()
                    self.stop_outcome.update(pipe_closed=closed, pipe_close_deferred_reason=reason)
                return self.stop_outcome
            proc = self.proc
            if proc is None:
                # Nothing was started yet; do not latch an outcome, because __iter__ may still spawn
                # ffmpeg and its own `finally` will call stop() again.
                return {"state": "not_started", "reaped": None, "escalation": [], "returncode": None}
            t0 = time.monotonic()
            fd = self._capture_fd()
            if fd is not None:
                # Teardown only: from here no read on this descriptor may wait, whoever else reads it.
                ok, problem = self._set_nonblocking(fd)
                if not ok:
                    self._drain_problem = problem
                    fd = None            # escalate on the clock alone rather than risk a blocking read
            escalation = []
            code = proc.poll()
            if code is None:
                self._signal(proc, lambda: proc.send_signal(signal.SIGINT))
                escalation.append("sigint")
                code = self._wait_draining(proc, fd, self.stop_flush_s)
                for name, send, timeout in (("sigterm", proc.terminate, self.stop_terminate_s),
                                            ("sigkill", proc.kill, self.stop_kill_s)):
                    if code is not None:
                        break
                    self._signal(proc, send)
                    escalation.append(name)
                    code = self._wait_draining(proc, fd, timeout)
            else:
                code = self._wait(proc, 0.0)          # already exited: reap it, never leave a zombie
            if code is not None and fd is not None and not self._pipe_eof:
                self._pump(fd, 0.0)                   # whatever is still buffered, without waiting
            closed, close_reason = self._close_capture_pipe()
            self.stop_outcome = {
                "state": "exited" if code is not None else "unreaped",
                "returncode": code, "reaped": code is not None,
                "escalation": escalation,
                "finalized_by": escalation[-1] if escalation else "already_exited",
                "recording_finalized_cleanly": bool(escalation[:1] == ["sigint"] and code == 0)
                if escalation else None,
                "drained_bytes": self._drained_bytes, "drain_problem": self._drain_problem,
                "pipe_at_eof": self._pipe_eof,
                "writer_still_open": bool(code is not None and not self._pipe_eof),
                "writer_note": ("the capture pipe is still held open by a process this source did not "
                                "start (a grandchild that inherited it); it is not signalled or reaped "
                                "here" if code is not None and not self._pipe_eof else None),
                "pipe_closed": closed, "pipe_close_deferred_reason": close_reason,
                "capture_loops_in_read": self._readers,
                "stop_seconds": round(time.monotonic() - t0, 3),
                "bounds_s": {"flush": self.stop_flush_s, "terminate": self.stop_terminate_s,
                             "kill": self.stop_kill_s, "drain_slice": self.stop_drain_slice_s},
            }
            self.stats.capture_stop = self.stop_outcome
            return self.stop_outcome

    def __iter__(self):
        # The C930e resets this to 60 Hz on reconnect; 1 = 50 Hz mains (Pakistan), see docs/decisions.md.
        subprocess.run(["v4l2-ctl", "-d", self.device, "--set-ctrl=power_line_frequency=1"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.stats.declared_duration_s = self.duration_s
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "v4l2", "-input_format", "mjpeg",
               "-video_size", self.size, "-framerate", str(self.fps), "-i", self.device]
        if self.record_path:
            cmd += ["-map", "0:v", "-c:v", "copy", "-f", "matroska", str(self.record_path)]
        cmd += ["-map", "0:v", "-c:v", "copy", "-f", "mjpeg", "pipe:1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL)
        period = 1.0 / self.fps
        t_start = last = None
        buf = b""
        i = 0
        try:
            while not self._stop.is_set():
                # The counter is only bookkeeping for shutdown: `stop()` must not close the pipe while
                # this read holds the buffer lock. Reading and frame extraction are unchanged.
                self._readers += 1
                ended_by_shutdown = False
                try:
                    chunk = self.proc.stdout.read(65536)
                except (BlockingIOError, OSError, ValueError):
                    # A shutdown in another thread put the descriptor in non-blocking mode or closed it;
                    # that ends capture. Outside shutdown the error is real and is not swallowed.
                    if not self._stop.is_set():
                        raise
                    ended_by_shutdown, chunk = True, b""
                finally:
                    self._readers -= 1
                if not chunk:
                    # Only a real empty read means the writer is gone; EAGAIN during teardown does not.
                    self._pipe_eof = self._pipe_eof or not ended_by_shutdown
                    break
                buf += chunk
                while True:
                    start = buf.find(b"\xff\xd8")
                    end = buf.find(b"\xff\xd9", start + 2)
                    if start == -1 or end == -1:
                        break
                    jpeg, buf = buf[start:end + 2], buf[end + 2:]
                    now = self.clock.monotonic()
                    t_start = now if t_start is None else t_start
                    if last is not None and now - last > 1.5 * period:
                        self.stats.capture_loss += round((now - last) / period) - 1
                    last = now
                    self.stats.frames_emitted += 1
                    self.stats.observe(now - t_start)
                    yield Frame(frame_id=f"{self.source_id}:{i:06d}", source_id=self.source_id,
                                source_ts=now - t_start, capture_mono=now, wall_time=_wall(),
                                width=self.width, height=self.height, data=jpeg)
                    i += 1
                    if self.duration_s is not None and now - t_start >= self.duration_s:
                        return
        finally:
            self.stop()


def mock_manifest(n_frames, fps=30, stream_id="mock", path="mock.jpg"):
    """A synthetic stream manifest (every frame points at the same small image) for tests/dry runs."""
    return {"stream_id": stream_id, "fps": fps, "width": 800, "height": 600,
            "frames": [{"t": i / fps, "path": path} for i in range(n_frames)]}


def data_root():
    """Dataset root from EDGELOG_DATA_ROOT (PC: D:\\EdgeLog_data, Pi: ~/data)."""
    return Path(os.environ.get("EDGELOG_DATA_ROOT", Path.home() / "data"))
