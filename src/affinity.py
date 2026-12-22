"""CPU affinity helpers for Task 4 (report + optional pin on Pi)."""
from __future__ import annotations

import os
from typing import Any


def current_affinity() -> list[int] | None:
    try:
        return sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return None


def pin_process(cpus: list[int], *, pid: int = 0) -> dict[str, Any]:
    """Best-effort pin current process (pid=0) or another PID; returns a report dict."""
    target = int(pid)
    try:
        before = sorted(os.sched_getaffinity(target))
    except (AttributeError, OSError):
        before = None
    try:
        os.sched_setaffinity(target, set(int(c) for c in cpus))
        after = sorted(os.sched_getaffinity(target))
        return {
            "ok": True,
            "pid": target or os.getpid(),
            "requested": list(cpus),
            "before": before,
            "after": after,
        }
    except (AttributeError, OSError, ValueError) as exc:
        return {
            "ok": False,
            "pid": target or os.getpid(),
            "requested": list(cpus),
            "before": before,
            "after": before,
            "error": f"{type(exc).__name__}: {exc}",
        }


def snapshot() -> dict[str, Any]:
    return {
        "pid": os.getpid(),
        "affinity": current_affinity(),
        "cpu_count": os.cpu_count(),
    }
