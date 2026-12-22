#!/usr/bin/env python3
"""Pi environment inventory -> manifests/environment.json (spec §3).

Records board, RAM, kernel, OS, CPU governor/clock, storage, swap, boot target,
camera devices, fan state and the pinned llama.cpp build. Run on the Pi.
"""
import json
import platform
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def sh(cmd):
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return (result.stdout or result.stderr).strip()


def read(path):
    try:
        return Path(path).read_text().replace("\x00", "").strip()
    except OSError:
        return None


def main():
    build_dir = REPO / "manifests" / "build"
    fan_hwmon = sorted(Path("/sys/devices/platform/cooling_fan/hwmon").glob("hwmon*"))
    env = {
        "status": "measured",
        "collected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "board": {
            "model": read("/proc/device-tree/model"),
            "revision_code": sh("awk '/Revision/ {print $3}' /proc/cpuinfo"),
            "serial_suffix": (read("/proc/device-tree/serial-number") or "")[-4:],
            "mem_total_kb": int(sh("awk '/MemTotal/ {print $2}' /proc/meminfo")),
            "cpu": sh("lscpu | grep -E 'Model name|^CPU\\(s\\)' | tr -s ' '"),
            "architecture": platform.machine(),
        },
        "os": {
            "pretty_name": sh(". /etc/os-release && echo $PRETTY_NAME"),
            "kernel": platform.release(),
            "kernel_version": platform.version(),
            "boot_default_target": sh("systemctl get-default"),
            "firmware": sh("vcgencmd version"),
            "bootloader": sh("vcgencmd bootloader_version | head -1"),
        },
        "cpu_power": {
            "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "min_khz": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
            "max_khz": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
            "arm_freq_config": sh("vcgencmd get_config arm_freq"),
            "over_voltage_config": sh("vcgencmd get_config over_voltage"),
            "throttled": sh("vcgencmd get_throttled"),
            "temp": sh("vcgencmd measure_temp"),
            "ext5v": sh("vcgencmd pmic_read_adc EXT5V_V"),
            "usb_max_current_enable": sh("vcgencmd get_config usb_max_current_enable"),
        },
        "cooling": {
            "fan_present": bool(fan_hwmon),
            "fan_rpm": read(fan_hwmon[0] / "fan1_input") if fan_hwmon else None,
            "fan_pwm": read(fan_hwmon[0] / "pwm1") if fan_hwmon else None,
            "hardware_description": ("official Raspberry Pi Active Cooler, thermal pads re-seated 2026-10-19, "
                                     "case lid off, board upright (docs/decisions.md D8e)"),
        },
        "storage": {
            "root": sh("df -B1 --output=source,size,used,avail / | tail -1"),
            "device": sh("lsblk -dno NAME,SIZE,MODEL,TRAN /dev/mmcblk0 2>/dev/null || lsblk -dno NAME,SIZE,MODEL,TRAN"),
            "card_cid_name": read("/sys/block/mmcblk0/device/name"),
            "card_manfid": read("/sys/block/mmcblk0/device/manfid"),
        },
        "swap": {
            "swaps": sh("cat /proc/swaps"),
            "swappiness": read("/proc/sys/vm/swappiness"),
            "zram": sh("ls /sys/block | grep zram || true"),
        },
        "power_supply": {
            "max_current_ma": sh("od -An -tu4 --endian=big /proc/device-tree/chosen/power/max_current | tr -d ' '"),
            "usb_max_current_enable": sh("od -An -tu4 --endian=big /proc/device-tree/chosen/power/usb_max_current_enable | tr -d ' '"),
            "usbpd_power_data_objects": sh("od -An -tu4 --endian=big /proc/device-tree/chosen/power/usbpd_power_data_objects | tr -s ' '"),
        },
        "camera": {
            "usb_devices": sh("lsusb"),
            "v4l2_devices": sh("v4l2-ctl --list-devices 2>&1"),
            "c930e_controls": sh("v4l2-ctl -d /dev/video0 --list-ctrls 2>&1"),
        },
        "journald": sh("cat /etc/systemd/journald.conf.d/*.conf 2>/dev/null"),
        "network": {"hostname": platform.node()},
        "toolchain": {
            "python": platform.python_version(),
            "gcc": sh("gcc --version | head -1"),
            "cmake": sh("cmake --version | head -1"),
        },
        "llama_cpp": {
            "commit": read(build_dir / "llama_cpp_commit.txt"),
            "local_changes": read(build_dir / "llama_cpp_local_changes.txt"),
            "versions": read(build_dir / "toolchain_versions.txt"),
            "cmake_cache": "manifests/build/CMakeCache.txt",
        },
    }
    out = REPO / "manifests" / "environment.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(env, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
