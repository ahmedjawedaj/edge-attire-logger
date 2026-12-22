#!/usr/bin/env python3
"""P3: report / optionally pin detector vs VLM process affinities separately."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from affinity import current_affinity, pin_process, snapshot  # noqa: E402


def _parse_cpus(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip() != ""]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector-cpus", default="", help="e.g. 0,1 — pin this process as detector role")
    ap.add_argument("--vlm-cpus", default="", help="e.g. 2,3 — record intended VLM CPUs (other PID)")
    ap.add_argument("--vlm-pid", type=int, default=None, help="optional llama-server PID to inspect")
    ap.add_argument("--pin-self-as", choices=("", "detector", "vlm"), default="")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    report = {
        "self": snapshot(),
        "roles": {
            "detector_cpus_requested": _parse_cpus(args.detector_cpus) if args.detector_cpus else None,
            "vlm_cpus_requested": _parse_cpus(args.vlm_cpus) if args.vlm_cpus else None,
        },
        "pin": None,
        "vlm_process": None,
        "note": (
            "Pinning the gate monitor alone does not place the VLM. "
            "Record llama-server PID affinity separately."
        ),
    }

    if args.pin_self_as == "detector" and args.detector_cpus:
        report["pin"] = pin_process(_parse_cpus(args.detector_cpus))
    elif args.pin_self_as == "vlm" and args.vlm_cpus:
        report["pin"] = pin_process(_parse_cpus(args.vlm_cpus))

    if args.vlm_pid:
        try:
            aff = sorted(os.sched_getaffinity(args.vlm_pid))
            report["vlm_process"] = {"pid": args.vlm_pid, "affinity": aff, "ok": True}
        except (AttributeError, OSError, ProcessLookupError) as exc:
            report["vlm_process"] = {
                "pid": args.vlm_pid,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            }
        # T3: optionally enforce VLM pin on the live llama PID
        if args.vlm_cpus and report["vlm_process"].get("ok"):
            pin_rep = pin_process(_parse_cpus(args.vlm_cpus), pid=int(args.vlm_pid))
            report["vlm_pin"] = pin_rep
            try:
                report["vlm_process"]["affinity_after_pin"] = sorted(
                    os.sched_getaffinity(args.vlm_pid)
                )
            except (AttributeError, OSError, ProcessLookupError):
                pass

    print(json.dumps(report, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
