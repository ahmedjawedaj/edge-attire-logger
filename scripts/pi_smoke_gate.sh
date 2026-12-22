#!/usr/bin/env bash
set -euo pipefail
echo "=== HOST ==="
hostname; hostname -I; whoami; date
REPO="${REPO:-$HOME/edgelog}"
cd "$REPO" || { echo "MISSING $REPO"; exit 2; }
echo "=== GIT ==="
git rev-parse --short HEAD 2>/dev/null || true
git status -sb 2>/dev/null | head -5 || true
echo "=== PYTHON UNIT (gate) ==="
PYTHONPATH=src python3 -m unittest \
  tests.test_opt_queue tests.test_gate_reid tests.test_gate_mock tests.test_affinity \
  tests.test_live_motion_gate -v
echo "=== MOCK GATE MONITOR (12s) ==="
PYTHONPATH=src python3 scripts/live_gate_monitor.py --mock --duration 12
echo "=== PIPELINE STATS ==="
python3 - <<'PY'
import json
from pathlib import Path
p = Path("results/live_dashboard/pipeline_stats.json")
print("exists", p.exists())
if p.exists():
  d = json.loads(p.read_text())
  print({k: d.get(k) for k in ["detector_name","frames_to_vlm","n_posts","sample_fps","queue_len","dropped_jobs"]})
  print("pipeline", d.get("pipeline"))
  print("reid", d.get("reid"))
PY
echo "=== SHOW HARNESS (if B0 reports present) ==="
python3 scripts/show_harness_scores.py || true
echo "=== ONNX MODEL / RUNTIME ==="
python3 - <<'PY'
import importlib.util
print("onnxruntime", bool(importlib.util.find_spec("onnxruntime")))
print("cv2", bool(importlib.util.find_spec("cv2")))
from pathlib import Path
cands = list(Path("models").rglob("*.onnx")) + list(Path.home().joinpath("models").glob("**/yolo*.onnx"))
print("onnx files", [str(p) for p in cands[:10]])
PY
if [[ -f models/detectors/yolov8n.onnx || -f $HOME/models/yolov8n.onnx ]]; then
  M=models/detectors/yolov8n.onnx
  [[ -f "$M" ]] || M=$HOME/models/yolov8n.onnx
  FR="$HOME/data/chokepoint/frames/P1E_S1_C1"
  if [[ -d "$FR" ]]; then
    echo "=== DETECTOR BENCH (10 frames) ==="
    PYTHONPATH=src python3 scripts/bench_detector_onnx.py --model "$M" --frames "$FR" --limit 10 || true
  else
    echo "SKIP detector bench: no $FR"
  fi
else
  echo "SKIP detector bench: no yolov8n.onnx (run scripts/fetch_yolo_onnx.py)"
fi
echo "=== SMOKE DONE ==="
