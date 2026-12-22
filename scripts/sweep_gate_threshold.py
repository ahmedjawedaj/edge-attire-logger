#!/usr/bin/env python3
"""P3: sweep detector score threshold at ≥3 points; write a comparison table skeleton.

Uses ONNX detector on a labeled JSONL (same format as bench_detector_pr.py).
Full live gate power/queue series still require Pi end-to-end runs (fill later).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--thresholds", default="0.25,0.40,0.55")
    ap.add_argument("--input-size", type=int, default=320)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    thrs = [float(x) for x in args.thresholds.split(",") if x.strip()]
    if len(thrs) < 3:
        print("ERROR: need at least 3 thresholds", file=sys.stderr)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)
    points = []
    for thr in thrs:
        point_path = args.out.parent / f"thr_{thr:.2f}.json"
        cmd = [
            sys.executable,
            str(REPO / "scripts" / "bench_detector_pr.py"),
            "--model",
            str(args.model),
            "--labels",
            str(args.labels),
            "--score-threshold",
            str(thr),
            "--input-size",
            str(args.input_size),
            "--out",
            str(point_path),
        ]
        print("RUN", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
        data = json.loads(point_path.read_text(encoding="utf-8"))
        s = data["summary"]
        s["threshold"] = thr
        points.append(s)

    table = {
        "points": points,
        "claim_level": "component_threshold_sweep_not_full_gate_power",
        "todo_pi": [
            "VLM invocations / missed entries / false triggers on held-out streams",
            "queue length / drop time series",
            "PMIC power + thermal",
        ],
    }
    args.out.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
