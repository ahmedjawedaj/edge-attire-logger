"""VLM client for one description job, plus a MockVLM for tests and the non-model-path measurement.

The client sends the original JPEG bytes (no resize, runtime-default preprocessing), the frozen B0 prompt,
cache_prompt=false and max_tokens from the config. It records client-side timestamps around the request and
returns the raw response untouched; parsing happens in record_parser.

`cancel()` (FIX-02) is the shutdown hand-off the scheduler uses. Ownership is strict: the requesting
thread owns the response object and closes it, while `cancel()` only shuts the socket down
(`socket.shutdown`, which another thread may call and which never waits). A blocked body read then ends
with a short read instead of holding shutdown open; `cancel()` never calls `close()`/`read()` on objects
the reading thread owns, which is what raced inside http.client. A server that has not yet accepted the
connection still cannot be interrupted before `timeout_s`, so the scheduler must be able to abandon such
a request instead of waiting for it.
"""
import base64
import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request

CANCELLED = "cancelled: run shutdown"


class _CancellableConnection(http.client.HTTPConnection):
    """Hands its socket to the client as soon as it is connected.

    The socket must be captured here: urllib sends `Connection: close`, so http.client passes the socket
    to the response and clears `connection.sock` before the body is read. The socket object itself stays
    alive with the response, which is what `cancel()` needs in order to shut it down.
    """

    def __init__(self, host, client=None, **kwargs):
        super().__init__(host, **kwargs)
        self._client = client

    def connect(self):
        super().connect()
        if self._client is not None:
            self._client._register_socket(self.sock)


class _ConnectionHandler(urllib.request.HTTPHandler):
    """HTTP handler that uses _CancellableConnection; urllib gives no public access to the socket of a
    request in flight."""

    def __init__(self, client):
        super().__init__()
        self.client = client

    def http_open(self, req):
        return self.do_open(self._new_connection, req)

    def _new_connection(self, host, **kwargs):
        return _CancellableConnection(host, client=self.client, **kwargs)


class VLMClient:
    def __init__(
        self,
        server_url,
        prompt,
        max_tokens,
        timeout_s,
        clock=time,
        chat_template_kwargs=None,
        *,
        cache_prompt: bool = False,
        system_prompt: str | None = None,
    ):
        self.url = f"{server_url}/v1/chat/completions"
        self.prompt = prompt
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.clock = clock
        # Optional llama.cpp chat-template knobs (e.g. {"enable_thinking": False} for live JSON).
        # Leave None for B0 / default template behaviour.
        self.chat_template_kwargs = chat_template_kwargs
        # Tip/live only: cache a *text-only* system prefix. Images stay in the user turn
        # so we never reuse image features across people (cross-image risk).
        self.cache_prompt = bool(cache_prompt)
        self.system_prompt = system_prompt
        self.cancelled = False
        self._sock = None                    # socket of the request in flight, if any
        self._cancel_lock = threading.Lock()
        self._opener = urllib.request.build_opener(_ConnectionHandler(self))

    def _register_socket(self, sock):
        with self._cancel_lock:
            self._sock = sock

    def _shutdown_socket(self):
        """End a blocked send/read on the request in flight without touching the reader's objects."""
        with self._cancel_lock:
            sock = self._sock
        if sock is None:
            return False
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass            # already closed or never connected: nothing left to interrupt
        return True

    def cancel(self):
        """Interrupt the request in flight and refuse further ones.

        Returns immediately and is safe from another thread: it only sets the flag and shuts the socket
        down. Closing the response and the socket stays with the thread that is reading them.
        """
        with self._cancel_lock:
            self.cancelled = True
        self._shutdown_socket()

    def build_request(self, jpeg):
        """Build chat-completions body. `jpeg` may be one bytes blob or a list of images.

        When ``system_prompt`` is set with ``cache_prompt=True``, the schema lives in a
        text-only system message (safe to cache). The user turn always carries the image(s)
        plus a short instruction so image features are never reused across people.
        """
        images = list(jpeg) if isinstance(jpeg, (list, tuple)) else [jpeg]
        if not images:
            raise ValueError("build_request requires at least one JPEG")
        content = [
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(img).decode()},
            }
            for img in images
        ]
        content.append({"type": "text", "text": self.prompt})
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": content})
        # Safe cache only when a text-only system prefix exists; otherwise keep B0-off.
        use_cache = bool(self.cache_prompt and self.system_prompt)
        body = {
            "messages": messages,
            "max_tokens": self.max_tokens,
            "cache_prompt": use_cache,
            "stream": False,
        }
        if self.chat_template_kwargs is not None:
            body["chat_template_kwargs"] = self.chat_template_kwargs
        return body
    def describe(self, jpeg):
        """Return dict: request (with image elided), response or error, preprocess/send/recv times.

        `jpeg` may be a single JPEG bytes or a sequence of JPEGs (multi-view live describe).
        """
        images = list(jpeg) if isinstance(jpeg, (list, tuple)) else [jpeg]
        t_pre = self.clock.monotonic()
        body = self.build_request(images)
        data = json.dumps(body).encode()
        t_send = self.clock.monotonic()
        req = urllib.request.Request(self.url, data=data, headers={"Content-Type": "application/json"})
        response = error = None
        if self.cancelled:   # the run is shutting down: never start another model call
            error = CANCELLED
        else:
            try:
                try:
                    resp = self._opener.open(req, timeout=self.timeout_s)
                    if self.cancelled:       # cancelled while the request was being sent
                        self._shutdown_socket()
                    with resp:               # the requesting thread owns and closes the response
                        response = json.loads(resp.read())
                finally:
                    with self._cancel_lock:
                        self._sock = None    # the response owns it now; never close it from cancel()
            except TimeoutError:
                error = "watchdog_cancelled"
            except (urllib.error.URLError, ConnectionError, OSError, http.client.HTTPException,
                    json.JSONDecodeError, ValueError) as exc:
                error = CANCELLED if self.cancelled else f"request_error: {type(exc).__name__}: {exc}"
        t_recv = self.clock.monotonic()
        # Elide image payloads from the returned request copy.
        for i, img in enumerate(images):
            try:
                body["messages"][-1]["content"][i]["image_url"] = {"elided": True, "bytes": len(img)}
            except (KeyError, IndexError, TypeError):
                break
        return {"request": body, "response": response, "error": error,
                "preprocess_s": t_send - t_pre, "t_send_mono": t_send, "t_recv_mono": t_recv,
                "n_images": len(images)}


class MockVLM:
    """Stands in for llama-server: fixed delay, optional failures, canned answer. Never touches the network."""

    def __init__(self, delay_s=0.0, fail_every=0, answer='<think>mock</think>{"people": []}', clock=time,
                 prompt="mock", max_tokens=4096):
        self.delay_s, self.fail_every, self.answer, self.clock = delay_s, fail_every, answer, clock
        self.prompt, self.max_tokens = prompt, max_tokens
        self.calls = 0
        self.cancelled = False
        self.cancel_calls = 0

    def cancel(self):
        """Same shutdown hand-off as VLMClient: refuse further requests (nothing real to abort)."""
        self.cancel_calls += 1
        self.cancelled = True

    def describe(self, jpeg):
        self.calls += 1
        t_send = self.clock.monotonic()
        self.clock.sleep(self.delay_s)
        t_recv = self.clock.monotonic()
        request = {"mock": True, "bytes": len(jpeg), "cache_prompt": False, "max_tokens": self.max_tokens}
        if self.cancelled:
            return {"request": request, "response": None, "error": CANCELLED,
                    "preprocess_s": 0.0, "t_send_mono": t_send, "t_recv_mono": t_recv}
        if self.fail_every and self.calls % self.fail_every == 0:
            return {"request": request, "response": None, "error": "request_error: mock failure",
                    "preprocess_s": 0.0, "t_send_mono": t_send, "t_recv_mono": t_recv}
        response = {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": self.answer}}],
                    "timings": {"cache_n": 0, "prompt_n": 0, "prompt_ms": 0.0, "predicted_n": 0, "predicted_ms": 0.0},
                    "usage": {"prompt_tokens": 0, "prompt_tokens_details": {"cached_tokens": 0}}}
        return {"request": request, "response": response, "error": None,
                "preprocess_s": 0.0, "t_send_mono": t_send, "t_recv_mono": t_recv}
