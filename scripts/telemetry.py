#!/usr/bin/env python3
"""Pi telemetry collector, run alongside any smoke/baseline run (spec §8).

Every interval it records temperature, throttle flags, ARM clock, fan speed, PMIC rail power,
system memory/swap and the RSS of watched processes. Writes:
  telemetry.csv     one row per sample (derived values)
  pmic_raw.jsonl    raw `vcgencmd pmic_read_adc` rails per sample (kept for audit)

Power is the sum of V x I over the PMIC rails that report both values. It is a
board-rail estimate, not calibrated wall-input power, and excludes USB peripheral draw.
"""
import argparse
import csv
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

FAN_RPM = next(iter(sorted(Path("/sys/devices/platform/cooling_fan/hwmon").glob("hwmon*/fan1_input"))), None)
RAIL_RE = re.compile(r"^\s*(\S+)_(A|V)\s+(?:current|volt)\(\d+\)=([0-9.]+)[AV]\s*$")


def vcgencmd(*args):
    return subprocess.run(["vcgencmd", *args], capture_output=True, text=True, check=True).stdout.strip()


def read_pmic():
    amps, volts = {}, {}
    for line in vcgencmd("pmic_read_adc").splitlines():
        m = RAIL_RE.match(line)
        if m:
            (amps if m.group(2) == "A" else volts)[m.group(1)] = float(m.group(3))
    return amps, volts


def read_meminfo():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, value = line.split(":", 1)
            info[key] = int(value.split()[0])  # kB
    return info


def pids_matching(names):
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            comm = Path(f"/proc/{entry}/comm").read_text().strip()
        except OSError:
            continue
        if comm in names:
            pids.append(int(entry))
    return pids


def rss_kb(pid):
    """Return (VmRSS, VmHWM) in kB for a process, or (0, 0) if it has exited."""
    rss = hwm = 0
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm = int(line.split()[1])
    except OSError:
        pass
    return rss, hwm


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--interval", type=float, default=1.0, help="seconds between samples")
    parser.add_argument("--watch", nargs="*", default=["llama-server", "llama-mtmd-cli"],
                        help="process names (comm) whose RSS is recorded")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stop = False

    def handle_stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    fields = ["wall_time", "monotonic_s", "temp_c", "throttled_hex", "arm_clock_hz", "fan_rpm",
              "pmic_power_w", "pmic_rails_used", "ext5v_v",
              "mem_available_kb", "swap_used_kb", "watched_pids", "watched_rss_kb", "watched_hwm_kb"]
    with open(args.out_dir / "telemetry.csv", "w", newline="") as csv_file, \
            open(args.out_dir / "pmic_raw.jsonl", "w") as raw_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        while not stop:
            t_mono = time.monotonic()
            wall = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            amps, volts = read_pmic()
            paired = sorted(set(amps) & set(volts))
            power_w = sum(amps[r] * volts[r] for r in paired)
            mem = read_meminfo()
            pids = pids_matching(set(args.watch))
            rss = [rss_kb(p) for p in pids]
            writer.writerow({
                "wall_time": wall,
                "monotonic_s": f"{t_mono:.3f}",
                "temp_c": vcgencmd("measure_temp").split("=")[1].rstrip("'C"),
                "throttled_hex": vcgencmd("get_throttled").split("=")[1],
                "arm_clock_hz": vcgencmd("measure_clock", "arm").split("=")[1],
                "fan_rpm": FAN_RPM.read_text().strip() if FAN_RPM else "",
                "pmic_power_w": f"{power_w:.4f}",
                "pmic_rails_used": len(paired),
                "ext5v_v": volts.get("EXT5V", ""),
                "mem_available_kb": mem["MemAvailable"],
                "swap_used_kb": mem["SwapTotal"] - mem["SwapFree"],
                "watched_pids": " ".join(map(str, pids)),
                "watched_rss_kb": sum(r for r, _ in rss),
                "watched_hwm_kb": sum(h for _, h in rss),
            })
            raw_file.write(json.dumps({"monotonic_s": round(t_mono, 3), "amps": amps, "volts": volts}) + "\n")
            csv_file.flush()
            raw_file.flush()
            time.sleep(max(0.0, args.interval - (time.monotonic() - t_mono)))


if __name__ == "__main__":
    main()
