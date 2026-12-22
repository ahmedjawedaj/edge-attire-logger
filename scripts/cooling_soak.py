#!/usr/bin/env python3
"""HW-01 sustained cooling soak: log Pi temperature, throttle flags and fan for a fixed window.

Run on the shared Pi (not a laptop). Writes a JSON summary plus a CSV sample log.

Example (5 minutes, sample every 5 s):

  python3 scripts/cooling_soak.py --minutes 5 --interval-s 5 \\
    --out docs/hw01_cooling/soak_20261105.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def run(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        return f"ERROR:{exc}"


def measure_temp() -> float | None:
    raw = run(["vcgencmd", "measure_temp"])
    m = re.search(r"temp=([0-9.]+)", raw)
    return float(m.group(1)) if m else None


def get_throttled() -> str:
    raw = run(["vcgencmd", "get_throttled"])
    m = re.search(r"throttled=(0x[0-9a-fA-F]+)", raw)
    return m.group(1) if m else raw


def fan_rpm() -> str:
    for path in (
        Path("/sys/class/hwmon/hwmon0/fan1_input"),
        Path("/sys/class/hwmon/hwmon1/fan1_input"),
        Path("/sys/devices/platform/cooling_fan/hwmon/hwmon2/fan1_input"),
    ):
        if path.is_file():
            try:
                return path.read_text().strip()
            except OSError:
                continue
    # fallback used on some Pi OS builds
    raw = run(["cat", "/sys/class/thermal/cooling_device0/cur_state"])
    return raw


def ext5v() -> str:
    return run(["vcgencmd", "pmic_read_adc", "EXT5V_V"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=5.0, help="soak duration (default 5)")
    ap.add_argument("--interval-s", type=float, default=5.0, help="sample period seconds (default 5)")
    ap.add_argument("--out", type=Path, required=True, help="JSON summary output path")
    ap.add_argument("--note", default="", help="operator note (lid/fan/PSU confirmation)")
    args = ap.parse_args()

    out: Path = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    csv_path = out.with_suffix(".csv")

    started = datetime.now(timezone.utc).isoformat()
    deadline = time.monotonic() + max(0.1, args.minutes * 60.0)
    samples = []
    print(f"HW-01 soak {args.minutes:g} min, every {args.interval_s:g}s -> {out}")

    while True:
        now = time.monotonic()
        temp = measure_temp()
        throttled = get_throttled()
        fan = fan_rpm()
        row = {
            "t_mono": round(now, 3),
            "temp_c": temp,
            "throttled": throttled,
            "fan": fan,
            "ext5v": ext5v(),
            "wall_utc": datetime.now(timezone.utc).isoformat(),
        }
        samples.append(row)
        print(f"  temp={temp} throttled={throttled} fan={fan}")
        if now >= deadline:
            break
        time.sleep(max(0.2, min(args.interval_s, deadline - time.monotonic())))

    temps = [s["temp_c"] for s in samples if s["temp_c"] is not None]
    flags = sorted({s["throttled"] for s in samples})
    active_throttle = [f for f in flags if f not in ("0x0", "0x0\n") and not str(f).startswith("ERROR")]
    # bits: under-voltage / freq-cap / throttled / soft-temp currently active are low nibble / mid
    summary = {
        "task": "HW-01 sustained cooling soak",
        "started_utc": started,
        "ended_utc": datetime.now(timezone.utc).isoformat(),
        "minutes_requested": args.minutes,
        "interval_s": args.interval_s,
        "n_samples": len(samples),
        "temp_c_min": min(temps) if temps else None,
        "temp_c_max": max(temps) if temps else None,
        "temp_c_last": temps[-1] if temps else None,
        "throttled_flags_seen": flags,
        "any_non_zero_throttle_flag": bool(active_throttle),
        "operator_note": args.note,
        "csv": str(csv_path),
        "pass_criteria": {
            "no_active_throttle_preferred": "throttled stays 0x0 (history bits alone are noted but not a hard fail here)",
            "temp_below_soft_limit": "peak temp < 85 C during this short soak",
        },
        "result": {
            "peak_under_85c": (max(temps) < 85.0) if temps else False,
            "only_zero_throttle": flags == ["0x0"] or flags == [],
        },
    }
    out.write_text(json.dumps(summary, indent=2) + "\n")
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["wall_utc", "t_mono", "temp_c", "throttled", "fan", "ext5v"])
        w.writeheader()
        for s in samples:
            w.writerow(s)
    print(json.dumps(summary["result"], indent=2))
    print(f"wrote {out} and {csv_path}")
    return 0 if summary["result"]["peak_under_85c"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
