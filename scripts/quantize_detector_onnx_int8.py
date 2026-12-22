#!/usr/bin/env python3
"""Task 7 — export/quantize YOLO ONNX toward INT8 (static ORT quantization).

Requires: pip install onnx onnxruntime
Input: FP32/FP16 yolov8n.onnx  →  yolov8n_int8.onnx

  python3 scripts/quantize_detector_onnx_int8.py \\
    --model models/detectors/yolov8n.onnx \\
    --out models/detectors/yolov8n_int8.onnx

Then bench both with scripts/bench_detector_onnx.py and log the winner in
docs/decisions.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.model.is_file():
        print(f"missing {args.model}", file=sys.stderr)
        return 2
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic  # type: ignore
    except ImportError:
        print("pip install onnxruntime onnx", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"dynamic INT8 quantize {args.model} -> {args.out}")
    quantize_dynamic(
        model_input=str(args.model),
        model_output=str(args.out),
        weight_type=QuantType.QUInt8,
    )
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes)")
    print("Next: PYTHONPATH=src python3 scripts/bench_detector_onnx.py --model", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
