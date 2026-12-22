"""`CameraSource.stop` must return within its bounds and reap its own child (real pipes, real processes).

Two defects are pinned here, both reproduced by a reviewer against a shipped revision:

1. the drain loop was `while time.monotonic() < deadline and self.proc.stdout.read(65536)`. A pipe read
   returns only after 65536 bytes or EOF and the clock is checked *before* it, so a child that ignores
   SIGINT and has written less than one pipe buffer made `stop()` wait for ever - on a Pi, an unattended
   live run that never ends with ffmpeg still holding the camera;
2. the replacement drained in a thread. When the direct child exited on SIGINT but a **grandchild**
   inherited the capture pipe, that thread stayed blocked in `read()` holding the `BufferedReader` lock,
   and `stop()` then blocked in `proc.stdout.close()` on the same lock. The bound must not depend on the
   pipe reaching EOF when the direct child exits.

What has to stay true at the same time: ffmpeg must still be able to flush and finalize `session.mkv`
after SIGINT, which needs somebody to keep reading the pipe (a 64 KiB buffer with nobody reading blocks
the child instead of letting it exit). All of that is tested here.

What is *not* claimed: a grandchild holding the inherited pipe is neither signalled nor reaped by
`stop()`; the test asserts that this is reported, not that it cannot happen.

No camera and no ffmpeg: every child is a small Python script written by the test, so this runs with the
webcam unplugged and touches no device. Each `stop()` is called under a watchdog, so a regression fails the
test instead of hanging `unittest discover`, and every process the tests start is cleaned up within a
bounded wait.  python -m unittest discover -s tests -v
"""
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import frame_source  # noqa: E402
from frame_source import CameraSource  # noqa: E402

# A child that ignores SIGINT *and* SIGTERM and writes less than one pipe buffer: the stuck ffmpeg case.
IGNORES_SIGNALS = """
import signal, sys, time
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
sys.stdout.buffer.write(b"\\xff\\xd8 partial frame, far less than 65536 bytes")
sys.stdout.buffer.flush()
sys.stderr.write("ready\\n")
sys.stderr.flush()
time.sleep(600)
"""

# A well-behaved child: on SIGINT it finalizes its "recording" and exits 0, like ffmpeg writing its trailer.
FINALIZES_ON_SIGINT = """
import signal, sys, time
trailer = sys.argv[1]
payload = int(sys.argv[2])

def on_sigint(signum, frame):
    if payload:                      # ffmpeg keeps writing frames to the pipe while it closes the file
        sys.stdout.buffer.write(b"\\xff\\xd8" + b"f" * payload + b"\\xff\\xd9")
        sys.stdout.buffer.flush()
    with open(trailer, "w") as f:
        f.write("mkv trailer written\\n")
    sys.exit(0)

signal.signal(signal.SIGINT, on_sigint)
sys.stdout.buffer.write(b"\\xff\\xd8 one frame \\xff\\xd9")
sys.stdout.buffer.flush()
sys.stderr.write("ready\\n")
sys.stderr.flush()
time.sleep(600)
"""

EXITS_AT_ONCE = """
import sys
sys.exit(3)
"""

# The reviewer's case: the direct child exits on SIGINT, but a grandchild inherits the capture pipe (fd 1)
# and keeps it open, so the pipe never reaches EOF. The grandchild sleeps for a bounded time of its own, so
# even a failed cleanup cannot leave it around for long.
LEAKS_PIPE_TO_GRANDCHILD = """
import subprocess, signal, sys, time
pidfile, grandchild_life = sys.argv[1], sys.argv[2]

def on_sigint(signum, frame):
    kid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(%s)" % grandchild_life])
    with open(pidfile, "w") as f:
        f.write(str(kid.pid))
    sys.exit(0)

signal.signal(signal.SIGINT, on_sigint)
sys.stdout.buffer.write(b"\\xff\\xd8 partial \\xff\\xd9")
sys.stdout.buffer.flush()
sys.stderr.write("ready\\n")
sys.stderr.flush()
time.sleep(600)
"""


class CameraStopCase(unittest.TestCase):
    """Builds a CameraSource whose `proc` is a test-owned child, with small bounded stop timeouts."""

    #: generous enough for a loaded CI machine, far below the 10 s production flush window
    FLUSH_S = 0.4
    TERMINATE_S = 0.4
    KILL_S = 1.0
    #: the whole stop must fit in this, which is what the old blocking read could not promise
    BOUND_S = 4.0

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="a2 camera stop ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def child(self, body, *args):
        path = self.root / f"child_{abs(hash(body)) % 10**8}.py"
        path.write_text(body)
        return [sys.executable, str(path), *map(str, args)]

    def source(self, command, wait_for_ready=True, **overrides):
        """A CameraSource wired to a test child over a real pipe (no camera, no ffmpeg)."""
        settings = dict(stop_flush_s=self.FLUSH_S, stop_terminate_s=self.TERMINATE_S,
                        stop_kill_s=self.KILL_S, stop_drain_slice_s=0.05)
        settings.update(overrides)
        source = CameraSource(device="/dev/null", source_id="camera_test", **settings)
        source.proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       stdin=subprocess.DEVNULL)
        self.addCleanup(self.reap, source.proc)
        if wait_for_ready:
            self.assertEqual(source.proc.stderr.readline(), b"ready\n", "the child never started")
        return source

    @staticmethod
    def reap(proc):
        """Never leave a test child behind, whatever the assertions did."""
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except (OSError, ValueError):
                    pass

    def run_bounded(self, call, bound_s, what):
        """Run `call` in a daemon thread and insist it returns within `bound_s`.

        A regression then fails this test instead of hanging `unittest discover`, and the interpreter can
        still exit because the thread is a daemon.
        """
        box, done = {}, threading.Event()

        def body():
            try:
                box["value"] = call()
            except BaseException as exc:                      # noqa: BLE001 - reported, not swallowed
                box["error"] = exc
            finally:
                done.set()

        t0 = time.monotonic()
        threading.Thread(target=body, daemon=True, name="test-bounded").start()
        returned = done.wait(bound_s)
        elapsed = time.monotonic() - t0
        self.assertTrue(returned, f"{what} had not returned after {elapsed:.1f} s: it is not bounded")
        if "error" in box:
            raise box["error"]
        return box["value"], elapsed

    def timed_stop(self, source, bound_s=None):
        """Call `stop()` under the watchdog above."""
        return self.run_bounded(source.stop, self.BOUND_S if bound_s is None else bound_s, "stop()")

    def kill_later(self, pidfile, what="grandchild"):
        """Bounded cleanup for a process the *child* started: the test owns it, so the test ends it."""
        def cleanup():
            if not pidfile.is_file():
                return
            pid = int(pidfile.read_text().strip())
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                return
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    os.kill(pid, 0)
                except OSError:
                    return
                time.sleep(0.05)
            self.fail(f"the {what} ({pid}) survived the test's own bounded cleanup")

        self.addCleanup(cleanup)

    @staticmethod
    def wait_for_file(path, timeout_s=3.0):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if path.is_file() and path.read_text().strip():
                return True
            time.sleep(0.02)
        return False


class TestStopIsBounded(CameraStopCase):
    def test_a_child_that_ignores_sigint_and_writes_nothing_more_cannot_hang_stop(self):
        """The reproduction: without the fix this waits for ever inside read(65536)."""
        source = self.source(self.child(IGNORES_SIGNALS))
        outcome, elapsed = self.timed_stop(source)
        self.assertEqual(outcome["escalation"], ["sigint", "sigterm", "sigkill"])
        self.assertEqual(outcome["finalized_by"], "sigkill")
        self.assertTrue(outcome["reaped"], outcome)
        self.assertIsNotNone(source.proc.returncode, "the child was not reaped")
        self.assertFalse(outcome["recording_finalized_cleanly"],
                         "a killed capture must not claim a cleanly finalized recording")
        self.assertGreater(outcome["drained_bytes"], 0, "the partial frame should still be drained")
        self.assertLessEqual(outcome["stop_seconds"], elapsed + 0.1)
        self.assertEqual(outcome["bounds_s"]["flush"], self.FLUSH_S)

    def test_the_stuck_child_is_really_gone_and_the_pipe_is_closed(self):
        source = self.source(self.child(IGNORES_SIGNALS))
        proc = source.proc
        self.timed_stop(source)
        self.assertIsNotNone(proc.poll(), "the process is still running after stop()")
        self.assertTrue(proc.stdout.closed, "the capture pipe was left open")

    def test_stop_is_bounded_even_with_a_tiny_flush_window(self):
        source = self.source(self.child(IGNORES_SIGNALS), stop_flush_s=0.05, stop_terminate_s=0.05,
                             stop_kill_s=1.0, stop_drain_slice_s=0.02)
        outcome, _ = self.timed_stop(source)
        self.assertTrue(outcome["reaped"], outcome)
        self.assertEqual(outcome["escalation"][-1], "sigkill")


class TestStaleReadinessCannotBlockTheDrain(CameraStopCase):
    """`select` only proves bytes *were* ready: a competing capture reader may take them first.

    `stop()` is supported while a capture loop is still reading, so between `select` and `os.read` the
    pipe can be emptied by that other reader. On a blocking descriptor the read would then wait for the
    next write - for ever if the writer is gone or is an inherited grandchild. The descriptor is
    therefore made non-blocking for teardown, which turns stale readiness into EAGAIN.
    """

    def real_pipe(self):
        """A real pipe whose write end stays open, so a blocking read on it really would wait."""
        read_fd, write_fd = os.pipe()
        self.addCleanup(lambda: [os.close(fd) for fd in (read_fd, write_fd) if self.still_open(fd)])
        return read_fd, write_fd

    @staticmethod
    def still_open(fd):
        try:
            os.fstat(fd)
            return True
        except OSError:
            return False

    def test_pump_returns_promptly_when_another_reader_empties_the_ready_pipe(self):
        read_fd, write_fd = self.real_pipe()
        os.write(write_fd, b"\xff\xd8 bytes that the capture loop will take first \xff\xd9")
        source = CameraSource(device="/dev/null")
        ok, problem = source._set_nonblocking(read_fd)      # what stop() does before pumping
        self.assertTrue(ok, problem)
        real_select = frame_source.select.select
        stolen = []

        def stealing_select(rlist, wlist, xlist, timeout):
            ready = real_select(rlist, wlist, xlist, timeout)
            if ready[0]:
                stolen.append(os.read(read_fd, 65536))      # the competing capture reader wins the race
            return ready

        with patch.object(frame_source.select, "select", stealing_select):
            (drained, _) = self.run_bounded(lambda: source._pump(read_fd, 0.05), 2.0, "_pump()")
        self.assertTrue(stolen and stolen[0], "the test's competing reader did not consume the bytes")
        self.assertEqual(drained, 0, "nothing was left to read")
        self.assertFalse(source._pipe_eof, "EAGAIN is not end of file: the writer is still there")
        self.assertIsNone(source._drain_problem)

    def test_a_pump_on_a_blocking_descriptor_is_the_defect_being_prevented(self):
        """Control: with the descriptor left blocking, the same race does not return. Bounded here."""
        read_fd, write_fd = self.real_pipe()
        os.write(write_fd, b"ready bytes")
        source = CameraSource(device="/dev/null")
        real_select = frame_source.select.select

        def stealing_select(rlist, wlist, xlist, timeout):
            ready = real_select(rlist, wlist, xlist, timeout)
            if ready[0]:
                os.read(read_fd, 65536)
            return ready

        box, done = {}, threading.Event()

        def pump():
            try:
                box["drained"] = source._pump(read_fd, 0.05)
            finally:
                done.set()

        with patch.object(frame_source.select, "select", stealing_select):
            threading.Thread(target=pump, daemon=True, name="blocking-pump").start()
            returned = done.wait(1.0)
        self.assertFalse(returned, "a blocking descriptor is expected to hang here; the fix is to not "
                                   "use one, and the daemon thread is released below")
        os.write(write_fd, b"release the blocked read")      # let the parked thread finish
        self.assertTrue(done.wait(2.0), "the control thread never finished")

    def test_the_capture_descriptor_is_blocking_until_stop_switches_it(self):
        """Normal capture keeps a blocking pipe; only teardown switches it, and only that descriptor."""
        source = self.source(self.child(IGNORES_SIGNALS))
        fd = source.proc.stdout.fileno()
        self.assertTrue(os.get_blocking(fd), "the normal capture path must stay blocking")
        calls, real_set_blocking = [], os.set_blocking

        def spy(target_fd, blocking):
            calls.append((target_fd, blocking))
            return real_set_blocking(target_fd, blocking)

        with patch.object(frame_source.os, "set_blocking", spy):
            self.timed_stop(source)
        self.assertEqual(calls, [(fd, False)], "stop() must switch exactly the capture descriptor")

    def test_a_descriptor_that_cannot_be_switched_degrades_to_the_bounded_escalation(self):
        source = self.source(self.child(IGNORES_SIGNALS))
        with patch.object(frame_source.os, "set_blocking",
                          side_effect=OSError("ioctl not supported here")):
            outcome, _ = self.timed_stop(source)
        self.assertIn("cannot set the capture pipe non-blocking", outcome["drain_problem"])
        self.assertEqual(outcome["drained_bytes"], 0, "no read is attempted in that mode")
        self.assertTrue(outcome["reaped"], outcome)
        self.assertEqual(outcome["escalation"], ["sigint", "sigterm", "sigkill"])


class TestAnInheritedPipeCannotHangStop(CameraStopCase):
    """The reviewer's reproduction: the pipe outlives the direct child, held by a grandchild.

    The previous revision printed "CALL STOP" and never returned with 0.2/0.2/0.2/0.1 s bounds, because
    the drain thread was blocked in `read()` holding the buffer lock that `stdout.close()` needs.
    """

    #: the grandchild limits itself too, so even a failed cleanup cannot leave it around
    GRANDCHILD_LIFE_S = 20

    def leaky_source(self, **overrides):
        pidfile = self.root / "grandchild.pid"
        self.kill_later(pidfile)
        source = self.source(self.child(LEAKS_PIPE_TO_GRANDCHILD, pidfile, self.GRANDCHILD_LIFE_S),
                             **overrides)
        return source, pidfile

    def test_stop_returns_within_its_bounds_with_the_reviewers_timings(self):
        source, pidfile = self.leaky_source(stop_flush_s=0.2, stop_terminate_s=0.2, stop_kill_s=0.2,
                                            stop_drain_slice_s=0.05)
        outcome, elapsed = self.timed_stop(source, bound_s=4.0)
        self.assertLess(elapsed, 2.0, f"stop() took {elapsed:.2f} s with 0.2 s bounds")
        # The direct child did exit on SIGINT and was reaped ...
        self.assertEqual(outcome["escalation"], ["sigint"])
        self.assertEqual(outcome["returncode"], 0)
        self.assertTrue(outcome["reaped"], outcome)
        # ... while the pipe is still held open by a process this source did not start.
        self.assertTrue(self.wait_for_file(pidfile), "the child never recorded its grandchild")
        self.assertFalse(outcome["pipe_at_eof"], "the inherited pipe cannot be at end of file")
        self.assertTrue(outcome["writer_still_open"], outcome)
        self.assertIn("did not start", outcome["writer_note"])
        self.assertIsNone(outcome["drain_problem"], outcome)

    def test_the_pipe_is_closed_when_no_capture_loop_is_inside_a_read(self):
        """Closing is what used to deadlock; with no reader inside the buffer it is safe and bounded."""
        source, _ = self.leaky_source()
        outcome, _ = self.timed_stop(source)
        self.assertEqual(outcome["capture_loops_in_read"], 0)
        self.assertTrue(outcome["pipe_closed"], outcome)
        self.assertIsNone(outcome["pipe_close_deferred_reason"])
        self.assertTrue(source.proc.stdout.closed)

    def test_a_reader_inside_the_buffer_defers_the_close_instead_of_blocking(self):
        """With a reader parked in `stdout.read()` the close is reported as deferred, never attempted.

        This is the honest half of the fix: the descriptor stays with the process, and the outcome says
        so. A later `stop()` closes it once the reader has left.
        """
        source, _ = self.leaky_source()
        reading = threading.Event()
        released = threading.Event()

        def parked_reader():
            source._readers += 1
            reading.set()
            try:
                released.wait(10)          # stands in for a capture loop blocked on the inherited pipe
            finally:
                source._readers -= 1

        threading.Thread(target=parked_reader, daemon=True, name="parked-reader").start()
        self.assertTrue(reading.wait(3), "the stand-in reader never started")
        outcome, _ = self.timed_stop(source)
        self.assertTrue(outcome["reaped"], outcome)
        self.assertFalse(outcome["pipe_closed"], outcome)
        self.assertIn("buffer lock", outcome["pipe_close_deferred_reason"])
        self.assertFalse(source.proc.stdout.closed)
        released.set()
        time.sleep(0.05)
        again = source.stop()              # the deferred close is retried once the reader has gone
        self.assertIs(again, outcome)
        self.assertTrue(again["pipe_closed"], again)
        self.assertTrue(source.proc.stdout.closed)


class TestRecordingStillFinalizes(CameraStopCase):
    def test_sigint_lets_the_child_finalize_its_recording(self):
        trailer = self.root / "session.trailer"
        source = self.source(self.child(FINALIZES_ON_SIGINT, trailer, 0))
        outcome, _ = self.timed_stop(source)
        self.assertEqual(outcome["escalation"], ["sigint"], "SIGINT alone had to be enough")
        self.assertEqual(outcome["returncode"], 0)
        self.assertTrue(outcome["recording_finalized_cleanly"], outcome)
        self.assertTrue(trailer.is_file(), "the child never got to write its trailer")
        self.assertTrue(outcome["pipe_at_eof"], "the child closed the pipe when it exited")
        self.assertTrue(outcome["pipe_closed"], outcome)

    def test_a_child_that_writes_more_than_a_pipe_buffer_while_closing_still_exits(self):
        """Without draining during shutdown, ffmpeg blocks on a full 64 KiB pipe and has to be killed."""
        trailer = self.root / "big.trailer"
        source = self.source(self.child(FINALIZES_ON_SIGINT, trailer, 1024 * 1024),
                             stop_flush_s=3.0, stop_drain_slice_s=0.05)
        outcome, _ = self.timed_stop(source)
        self.assertEqual(outcome["escalation"], ["sigint"])
        self.assertEqual(outcome["returncode"], 0)
        self.assertGreater(outcome["drained_bytes"], 64 * 1024,
                           "the pipe was not drained past one buffer, so the child could not have exited")
        self.assertTrue(trailer.is_file())


class TestStopHandlesEveryProcessState(CameraStopCase):
    def test_repeated_stops_are_idempotent_and_never_raise(self):
        source = self.source(self.child(IGNORES_SIGNALS))
        first, _ = self.timed_stop(source)
        code = source.proc.returncode
        for _ in range(3):
            again = source.stop()
            self.assertIs(again, first, "a repeated stop must return the recorded outcome unchanged")
        self.assertEqual(source.proc.returncode, code)

    def test_a_child_that_already_exited_is_reaped_without_escalation(self):
        source = self.source(self.child(EXITS_AT_ONCE), wait_for_ready=False)
        source.proc.wait(timeout=10)                     # it is gone before stop() is called
        outcome, _ = self.timed_stop(source)
        self.assertEqual(outcome["escalation"], [])
        self.assertEqual(outcome["finalized_by"], "already_exited")
        self.assertEqual(outcome["returncode"], 3)
        self.assertTrue(outcome["reaped"])

    def test_an_exiting_child_is_reaped_whether_or_not_stop_won_the_race(self):
        """No `wait()` before `stop()`: whoever wins, the child must be reaped, never left a zombie.

        Either it had already exited with 3, or `stop()` signalled it while it was still starting, in
        which case it dies of that signal. Both are fine; an unreaped child is not.
        """
        source = self.source(self.child(EXITS_AT_ONCE), wait_for_ready=False)
        outcome, _ = self.timed_stop(source)
        self.assertTrue(outcome["reaped"], outcome)
        self.assertIsNotNone(source.proc.returncode)
        self.assertIn(source.proc.returncode, (3, -2, -15, -9), outcome)

    def test_an_already_closed_pipe_does_not_break_stop(self):
        source = self.source(self.child(IGNORES_SIGNALS))
        source.proc.stdout.close()                       # the reader closed it first
        outcome, _ = self.timed_stop(source)
        self.assertTrue(outcome["reaped"], outcome)
        self.assertEqual(outcome["drained_bytes"], 0)

    def test_stopping_before_anything_started_does_not_latch_an_outcome(self):
        """A stop before __iter__ must not stop a later real capture from being reaped."""
        source = CameraSource(device="/dev/null", stop_flush_s=self.FLUSH_S,
                              stop_terminate_s=self.TERMINATE_S, stop_kill_s=self.KILL_S,
                              stop_drain_slice_s=0.05)
        early = source.stop()
        self.assertEqual(early["state"], "not_started")
        self.assertIsNone(source.stop_outcome, "an unstarted stop must not latch")
        self.assertTrue(source._stop.is_set())
        source.proc = subprocess.Popen(self.child(IGNORES_SIGNALS), stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
        self.addCleanup(self.reap, source.proc)
        self.assertEqual(source.proc.stderr.readline(), b"ready\n")
        outcome, _ = self.timed_stop(source)
        self.assertTrue(outcome["reaped"], outcome)

    def test_the_outcome_is_recorded_as_run_evidence(self):
        source = self.source(self.child(IGNORES_SIGNALS))
        outcome, _ = self.timed_stop(source)
        self.assertIs(source.stats.capture_stop, outcome)
        self.assertIsNone(source.stats.first_source_ts, "stop() must not invent source progress")

    def test_the_iterator_contract_of_replay_is_untouched(self):
        """The fix is shutdown-only: replay pacing and its stats stay exactly as they were."""
        from frame_source import FakeClock, ReplaySource, mock_manifest
        clock = FakeClock()
        source = ReplaySource(mock_manifest(30), ".", clock=clock)
        frames = list(source)
        self.assertEqual(len(frames), 30)
        self.assertEqual(source.stats.busy_source_loss, 0)
        self.assertIsNone(source.stats.capture_stop)


if __name__ == "__main__":
    unittest.main()
