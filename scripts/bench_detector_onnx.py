#!/usr/bin/env python3
"""Benchmark ONNX person detector latency on JPEG folder or single image.

Writes results/gate_detector_bench/<run_id>/bench.json + bench.csv
Target: last/mean ms < 100 on Pi.

  PYTHONPATH=src python3 scripts/bench_detector_onnx.py \
    --model models/detectors/yolov8n.onnx \
    --frames "$HOME/Desktop/EdgeLog content/frames/P1E_S1_C1" \
    --limit 30
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics as st
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--input-size", type=int, default=320)
    ap.add_argument("--out-root", type=Path, default=REPO / "results" / "gate_detector_bench")
    args = ap.parse_args()

    files = sorted(args.frames.glob("*.jpg"))[: args.limit]
    if not files:
        files = sorted(args.frames.glob("*.jpeg"))[: args.limit]
    if not files:
        print(f"no JPEGs in {args.frames}", file=sys.stderr)
        return 2

    det = OnnxYoloPersonDetector(model_path=args.model, input_size=args.input_size)
    det.load()

    rows = []
    # warmup
    det.detect_jpeg(files[0].read_bytes())
    for p in files:
        t0 = time.perf_counter()
        dets = det.detect_jpeg(p.read_bytes())
        ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "frame": p.name,
                "ms": round(ms, 3),
                "n_people": len(dets),
                "under_100ms": ms < 100.0,
            }
        )

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out_root / run_id
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "bench.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    ms_list = [r["ms"] for r in rows]
    summary = {
        "model": str(args.model),
        "n": len(rows),
        "mean_ms": st.mean(ms_list),
        "p50_ms": st.median(ms_list),
        "max_ms": max(ms_list),
        "pct_under_100ms": sum(1 for r in rows if r["under_100ms"]) / len(rows),
        "mean_people": st.mean(r["n_people"] for r in rows),
        "budget_ms": 100,
        "pass_budget": st.mean(ms_list) < 100.0,
        "detector_stats": det.stats.snapshot(),
    }
    (out / "bench.json").write_text(json.dumps(summary, indent=2))
    (out / "SUMMARY.md").write_text(
        "# Detector bench\n\n"
        + "\n".join(f"- **{k}**: {v}" for k, v in summary.items() if k != "detector_stats")
        + "\n"
    )
    print(json.dumps(summary, indent=2))
    print(f"wrote {out}")
    return 0 if summary["pass_budget"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
