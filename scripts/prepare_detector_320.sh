#!/usr/bin/env bash
# Build YOLOv8n @320 (+ optional INT8) for D04 <100 ms tip.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
mkdir -p models/detectors

python3 scripts/fetch_yolo_onnx.py --imgsz 320 --force \
  --out models/detectors/yolov8n_320.onnx

python3 scripts/quantize_detector_onnx_int8.py \
  --model models/detectors/yolov8n_320.onnx \
  --out models/detectors/yolov8n_int8_320.onnx

echo "Tip models ready:"
ls -lh models/detectors/yolov8n_320.onnx models/detectors/yolov8n_int8_320.onnx
echo
echo "Bench (Pi):"
echo "  PYTHONPATH=src python3 scripts/bench_detector_onnx.py \\"
echo "    --model models/detectors/yolov8n_int8_320.onnx \\"
echo "    --frames ~/data/chokepoint/frames/P1E_S1_C1 --limit 40"
