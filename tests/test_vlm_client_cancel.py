"""VLMClient against a real local HTTP server (IF-03, FIX-02): cancellation must be bounded.

The fixture is a ThreadingHTTPServer that answers like llama-server, with one handler that sends the
response headers and then stalls the body until the test releases it - the shape of a Pi request that is
still generating when the run has to stop. `cancel()` is called from another thread and must return at
once and make the blocked read end, without touching the response object the reading thread owns.

No model, no network beyond 127.0.0.1, no Pi.
"""
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from baseline_scheduler import BaselineScheduler  # noqa: E402
from frame_source import ReplaySource  # noqa: E402
from record_sink import RecordSink  # noqa: E402
from vlm_client import CANCELLED, VLMClient  # noqa: E402

ANSWER = '</think>{"people": []}'
BODY = json.dumps({"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": ANSWER}}],
                   "timings": {"prompt_ms": 1.0, "predicted_ms": 2.0},
                   "usage": {"prompt_tokens": 1}}).encode()
TAIL = b" " * 4096   # promised but never sent while the body is stalled


class StallingHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        self.server.requests += 1
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        stall = self.server.stall
        payload = BODY if not stall else BODY[:1]
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(BODY) + (len(TAIL) if stall else 0)))
        self.end_headers()
        try:
            self.wfile.write(payload)
            self.wfile.flush()
        except OSError:
            return
        if not stall:
            return
        self.server.body_stalled.set()
        self.server.release.wait(30)
        try:                       # the socket is usually gone by now: that is the point of the test
            self.wfile.write(BODY[1:] + TAIL)
            self.wfile.flush()
        except OSError:
            pass

    def log_message(self, *args):
        pass


class StallServerCase(unittest.TestCase):
    """Base fixture: a local server that can stall a response body until released (no tests of its own)."""

    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), StallingHandler)
        self.server.stall = False
        self.server.requests = 0
        self.server.body_stalled = threading.Event()
        self.server.release = threading.Event()
        threading.Thread(target=self.server.serve_forever, daemon=True, name="stall-server").start()
        host, port = self.server.server_address
        self.client = VLMClient(f"http://{host}:{port}", "prompt", 64, timeout_s=30)

    def tearDown(self):
        self.server.release.set()
        self.server.shutdown()
        self.server.server_close()


class RealHttpCancellation(StallServerCase):
    """cancel() against a real request in flight."""

    def describe_in_thread(self):
        """Call describe() in a worker thread, as the scheduler does; returns (thread, box)."""
        box = {}

        def call():
            try:
                box["result"] = self.client.describe(b"\xff\xd8jpeg")
            except BaseException as exc:            # a raising describe would break the scheduler contract
                box["raised"] = f"{type(exc).__name__}: {exc}"
        thread = threading.Thread(target=call, name="vlm-worker")
        thread.start()
        return thread, box

    def test_normal_request_against_the_real_server(self):
        result = self.client.describe(b"\xff\xd8jpeg")
        self.assertIsNone(result["error"])
        self.assertEqual(result["response"]["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual(result["request"]["cache_prompt"], False)
        self.assertEqual(result["request"]["messages"][0]["content"][0]["image_url"],
                         {"elided": True, "bytes": len(b"\xff\xd8jpeg")})
        self.assertGreaterEqual(result["t_recv_mono"], result["t_send_mono"])
        self.assertEqual(self.server.requests, 1)

    def test_cancel_during_a_stalled_body_returns_at_once_and_ends_the_read(self):
        self.server.stall = True
        thread, box = self.describe_in_thread()
        self.assertTrue(self.server.body_stalled.wait(10), "the server never stalled the body")
        time.sleep(0.1)   # the client is now blocked inside resp.read()

        t0 = time.monotonic()
        self.client.cancel()
        cancel_s = time.monotonic() - t0
        self.assertLess(cancel_s, 0.5, f"cancel() blocked for {cancel_s:.2f} s")

        thread.join(5)
        self.assertFalse(thread.is_alive(), "the cancelled request never returned")
        self.assertNotIn("raised", box, box.get("raised"))
        self.assertEqual(box["result"]["error"], CANCELLED)
        self.assertIsNone(box["result"]["response"])
        self.assertTrue(self.client.cancelled)

    def test_cancel_before_a_request_sends_nothing(self):
        self.client.cancel()
        result = self.client.describe(b"\xff\xd8jpeg")
        self.assertEqual(result["error"], CANCELLED)
        self.assertIsNone(result["response"])
        self.assertEqual(self.server.requests, 0, "no further model call may be sent after cancel()")

    def test_cancel_without_a_request_in_flight_is_harmless(self):
        self.client.cancel()
        self.client.cancel()
        self.assertTrue(self.client.cancelled)

    def test_server_error_response_is_reported_not_cancelled(self):
        self.server.shutdown()
        self.server.server_close()
        result = self.client.describe(b"\xff\xd8jpeg")
        self.assertIsNone(result["response"])
        self.assertTrue(result["error"].startswith("request_error:"), result["error"])


class SchedulerShutdownWithARealStalledRequest(StallServerCase):
    """End to end: the scheduler stops a run whose real HTTP request is still generating."""

    def test_shutdown_is_bounded_and_the_request_is_counted_stopped_in_flight(self):
        self.server.stall = True
        root = Path(tempfile.mkdtemp())
        frame = (REPO / "data" / "smoke" / "synthetic_scene.jpg").read_bytes()
        (root / "f").mkdir()
        (root / "f" / "0000.jpg").write_bytes(frame)
        stream = {"stream_id": "t", "fps": 30, "width": 800, "height": 600, "duration_s": 1.0,
                  "frames": [{"t": i / 30, "path": "f/0000.jpg", "sha256": hashlib.sha256(frame).hexdigest()}
                             for i in range(30)]}

        class GatedSource:
            """Keeps the run going only until the server has stalled the body of the first request."""

            def __init__(self, inner, stalled):
                self.inner, self.stalled, self.stats = inner, stalled, inner.stats

            def __iter__(self):
                for i, f in enumerate(self.inner):
                    yield f
                    if i == 0:
                        self.stalled.wait(10)

        sink = RecordSink(root / "run", "t", "B0_test", {})
        source = GatedSource(ReplaySource(stream, root, speed=10), self.server.body_stalled)
        sched = BaselineScheduler(source, self.client, sink, interval_s=0.5, join_timeout_s=0.3,
                                  should_stop=lambda: self.server.body_stalled.is_set(), log=lambda m: None)
        errors = []
        previous_hook, threading.excepthook = threading.excepthook, errors.append
        try:
            t0 = time.monotonic()
            res = sched.run()
            elapsed = time.monotonic() - t0
            sink.close()
        finally:
            threading.excepthook = previous_hook
        self.assertLess(elapsed, 5.0, "the real stalled request held shutdown open")
        self.assertTrue(res["cancel_requested"])
        self.assertTrue(res["cancel_returned"], "cancel() must return inside its own bound")
        self.assertIsNone(res["abandoned_in_flight"], res)
        self.assertEqual(res["accounting"]["stopped_in_flight"], 1)
        self.assertEqual(res["accounting"]["pending"], 1)
        self.assertTrue(res["accounting_ok"], res)
        self.assertIsNone(res["fatal"], res)
        self.assertEqual(errors, [])
        jobs = [json.loads(x) for x in (root / "run" / "jobs.jsonl").read_text().splitlines() if x.strip()]
        self.assertEqual([j["parse_status"] for j in jobs], ["stopped_in_flight"])
        saved = json.loads((root / "run" / "responses" / "j00000.json").read_text())
        self.assertEqual(saved, {"error": CANCELLED}, "the cancelled exchange is kept as evidence")


if __name__ == "__main__":
    unittest.main()
