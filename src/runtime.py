"""Start/stop llama-server with telemetry and the fault stop; shared by run.py subcommands.

Server flags come from the config (B0: docs/decisions.md D3-D6, D9, D10). On the Pi the telemetry
sampler and the D11 fault monitor run alongside; on the PC neither exists (host runs are quality-only).
"""
import json
import socket
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

from fault_stop import FaultMonitor

REPO = Path(__file__).resolve().parent.parent


def server_command(binary, decoder, mmproj, port, cfg_runtime, offload=None):
    """llama-server command line for a config's runtime section (cache off, raw thinking, declared sampling).

    offload is the explicit offload flag list from platform_runtime.offload_flags(backend): a CPU run
    disables both language-layer and vision-projector offload, even when the selected binary was built
    with Metal or CUDA. An empty/None list adds nothing, preserving an inherited launch command.
    """
    s = cfg_runtime["sampling"]
    offload = list(offload or [])
    return [str(binary), "-m", str(decoder), "--mmproj", str(mmproj),
            "--host", "127.0.0.1", "--port", str(port), "-t", str(cfg_runtime["threads"]),
            "-c", str(cfg_runtime["context_size"]), "-np", str(cfg_runtime["parallel_slots"]),
            "--no-cache-prompt", "--cache-ram", "0", "--ctx-checkpoints", "0",
            "--reasoning-format", "none", "--metrics",
            "--temp", str(s["temperature"]), "--top-k", str(s["top_k"]), "--top-p", str(s["top_p"]),
            "--min-p", str(s["min_p"]), "--presence-penalty", str(s["presence_penalty"]),
            "--repeat-penalty", str(s["repeat_penalty"]), *offload]


def port_free(port):
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def http_json(url, timeout=10):
    import urllib.request
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def stop_proc(proc, sig_timeout=15):
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=sig_timeout)
        except subprocess.TimeoutExpired:
            proc.kill()


class Runtime:
    def __init__(self, out, cmd, port, telemetry_on, fault_thresholds, log):
        self.out, self.cmd, self.port, self.log = Path(out), cmd, port, log
        self.telemetry_on = telemetry_on
        self.fault_thresholds = fault_thresholds or {}
        self.server = self.telemetry = self.monitor = None
        self.url = f"http://127.0.0.1:{port}"

    @property
    def fault(self):
        return self.monitor.fault if self.monitor else None

    def start(self):
        (self.out / "launch_command.txt").write_text(" ".join(self.cmd) + "\n")
        if self.telemetry_on:
            self.telemetry = subprocess.Popen([sys.executable, str(REPO / "scripts" / "telemetry.py"),
                                               "--out-dir", str(self.out), "--interval", "0.5"])
        self.server_log = open(self.out / "server.log", "w")
        self.server = subprocess.Popen(self.cmd, stdout=self.server_log, stderr=subprocess.STDOUT)
        if self.telemetry_on:
            def on_fault(fault):
                self.log(f"FAULT STOP: {fault['reason']} ({fault['detail']}); stopping llama-server")
                (self.out / "fault.json").write_text(json.dumps(fault, indent=2))
                stop_proc(self.server)
            self.monitor = FaultMonitor(self.out / "telemetry.csv", on_fault, **self.fault_thresholds)
            self.monitor.start()

    def wait_ready(self, timeout_s=900):
        start = time.monotonic()
        while time.monotonic() - start < timeout_s:
            if self.server.poll() is not None:
                raise RuntimeError(f"llama-server exited during load with code {self.server.returncode} (see server.log)")
            if self.fault:
                raise RuntimeError(f"fault during load: {self.fault['reason']}")
            try:
                if http_json(f"{self.url}/health", timeout=5).get("status") == "ok":
                    return time.monotonic() - start
            except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError, OSError):
                pass
            time.sleep(1)
        raise TimeoutError(f"llama-server not ready after {timeout_s}s")

    def props(self):
        props = http_json(f"{self.url}/props")
        (self.out / "props.json").write_text(json.dumps(props, indent=2))
        return props

    def stop(self):
        if self.monitor:
            self.monitor.stop()
        stop_proc(self.server)
        stop_proc(self.telemetry)
        if getattr(self, "server_log", None):
            self.server_log.close()


def sampling_matches(props, declared):
    params = (props.get("default_generation_settings") or {}).get("params") or {}
    effective = {k: params.get(k) for k in declared}
    ok = all(effective[k] is not None and abs(float(effective[k]) - float(v)) < 1e-6 for k, v in declared.items())
    return ok, effective
