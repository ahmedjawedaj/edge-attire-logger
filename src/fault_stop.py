"""Fault stop (docs/decisions.md D11): end a run cleanly when the Pi hardware is genuinely in trouble.

Not a scheduler and not a pause: on a healthy Pi it never fires, so it changes no measurement.
A fired fault makes the caller stop the client and llama-server and mark the run
`terminated: <reason>` (spec section 5, resource-limit handling).

Faults (thresholds are recorded in the run manifest):
  thermal_fault  temperature >= THERMAL_C continuously for THERMAL_HOLD_S seconds
  power_fault    under-voltage-now bit (bit 0 of get_throttled) set in any sample
  fan_fault      fan reads 0 RPM while temperature >= FAN_MIN_TEMP_C, for FAN_HOLD_S seconds
"""
import csv
import threading
import time
from pathlib import Path

DEFAULTS = {"thermal_c": 85.0, "thermal_hold_s": 60.0, "fan_min_temp_c": 60.0, "fan_hold_s": 15.0}
UNDERVOLTAGE_NOW = 0x1


class FaultDetector:
    """Feed telemetry samples in time order; returns a fault dict the first time a condition holds."""

    def __init__(self, **thresholds):
        self.t = {**DEFAULTS, **thresholds}
        self.hot_since = None
        self.fan_dead_since = None

    def update(self, sample):
        """sample: dict with monotonic_s, temp_c, throttled_hex, fan_rpm (strings or numbers)."""
        try:
            now = float(sample["monotonic_s"])
            temp = float(sample["temp_c"])
            throttled = int(str(sample["throttled_hex"]), 16)
        except (KeyError, TypeError, ValueError):
            return None  # e.g. a half-written line
        fan = sample.get("fan_rpm")
        fan = int(fan) if fan not in (None, "") else None

        if throttled & UNDERVOLTAGE_NOW:
            return {"reason": "power_fault", "detail": f"under-voltage bit set (throttled={sample['throttled_hex']})",
                    "monotonic_s": now, "temp_c": temp}

        self.hot_since = (self.hot_since or now) if temp >= self.t["thermal_c"] else None
        if self.hot_since is not None and now - self.hot_since >= self.t["thermal_hold_s"]:
            return {"reason": "thermal_fault",
                    "detail": f">= {self.t['thermal_c']} C for {now - self.hot_since:.0f} s", "monotonic_s": now, "temp_c": temp}

        fan_dead = fan == 0 and temp >= self.t["fan_min_temp_c"]
        self.fan_dead_since = (self.fan_dead_since or now) if fan_dead else None
        if self.fan_dead_since is not None and now - self.fan_dead_since >= self.t["fan_hold_s"]:
            return {"reason": "fan_fault",
                    "detail": f"fan 0 RPM at {temp} C for {now - self.fan_dead_since:.0f} s", "monotonic_s": now, "temp_c": temp}
        return None


def first_fault(samples, **thresholds):
    """Run a detector over a list of samples; return the first fault or None (used by tests)."""
    detector = FaultDetector(**thresholds)
    for sample in samples:
        fault = detector.update(sample)
        if fault:
            return fault
    return None


class FaultMonitor(threading.Thread):
    """Tail <run>/telemetry.csv while a run is active and call on_fault(fault) once."""

    def __init__(self, telemetry_csv, on_fault, poll_s=1.0, **thresholds):
        super().__init__(daemon=True)
        self.path = Path(telemetry_csv)
        self.on_fault = on_fault
        self.poll_s = poll_s
        self.detector = FaultDetector(**thresholds)
        self.thresholds = self.detector.t
        self.fault = None
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def run(self):
        while not self.path.exists() and not self._stop.is_set():
            time.sleep(self.poll_s)
        with open(self.path, newline="", errors="replace") as f:
            header = None
            pending = ""
            while not self._stop.is_set():
                chunk = f.read()
                if not chunk:
                    time.sleep(self.poll_s)
                    continue
                pending += chunk
                *lines, pending = pending.split("\n")  # keep a partial last line for the next read
                for line in lines:
                    if not line.strip():
                        continue
                    if header is None:
                        header = next(csv.reader([line]))
                        continue
                    row = dict(zip(header, next(csv.reader([line]))))
                    fault = self.detector.update(row)
                    if fault:
                        self.fault = fault
                        self.on_fault(fault)
                        return
