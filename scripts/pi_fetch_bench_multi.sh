#!/usr/bin/env bash
# Pi: pull tip, bench YOLOv8n@320, stage multi-frame inbox batch, store summaries.
set -euo pipefail
REPO="${REPO:-$HOME/edgelog}"
cd "$REPO"
# shellcheck disable=SC1091
source .venv/bin/activate

echo "=== [1/5] git fetch/pull ==="
git fetch origin
git checkout base/BASE-04-05-06-thermal-guard
git pull --ff-only origin base/BASE-04-05-06-thermal-guard
echo "HEAD=$(git log -1 --oneline)"

mkdir -p models/detectors results/live_dashboard/inbox

ONNX320_INT8=models/detectors/yolov8n_int8_320.onnx
ONNX320=models/detectors/yolov8n_320.onnx
if [[ -f "$ONNX320_INT8" ]]; then
  ONNX_TIP="$ONNX320_INT8"
elif [[ -f "$ONNX320" ]]; then
  ONNX_TIP="$ONNX320"
elif [[ -f models/detectors/yolov8n_int8.onnx ]]; then
  ONNX_TIP=models/detectors/yolov8n_int8.onnx
else
  ONNX_TIP=models/detectors/yolov8n.onnx
fi
echo "detector tip: $ONNX_TIP"
if [[ ! -f "$ONNX_TIP" ]]; then
  echo "ERROR: missing ONNX tip — scp yolov8n_int8_320.onnx from laptop first" >&2
  exit 2
fi

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_ROOT="results/pi_bench_multi_${STAMP}"
mkdir -p "$OUT_ROOT/detector" "$OUT_ROOT/gate_vs_baseline"
FRAMES="${FRAMES:-$HOME/data/chokepoint/frames/P1E_S1_C1}"

if [[ "$ONNX_TIP" == *"_int8.onnx" && "$ONNX_TIP" != *"320"* ]]; then
  echo "WARN: tip is 640 INT8 (~170ms on Pi). SCP yolov8n_int8_320.onnx for <100ms." >&2
fi

echo "=== [2/5] detector latency bench ==="
set +e
PYTHONPATH=src python3 scripts/bench_detector_onnx.py \
  --model "$ONNX_TIP" \
  --frames "$FRAMES" \
  --limit 40 \
  --out-root "$OUT_ROOT/detector" | tee "$OUT_ROOT/detector_bench.json.txt"
det_rc=$?
set -e
echo "detector_bench_exit=$det_rc (1 means over 100ms budget — still saved)"

echo "=== [3/5] gate vs baseline component bench ==="
PYTHONPATH=src python3 scripts/compare_gate_vs_baseline.py \
  --frames "$FRAMES" \
  --onnx "$ONNX_TIP" \
  --limit 80 --stride 1 --skip 600 --no-motion-prefilter \
  --out-root "$OUT_ROOT/gate_vs_baseline" | tee "$OUT_ROOT/gate_vs_baseline.txt" || true

echo "=== [4/5] multi-frame inbox batch (same person 601–605) ==="
BATCH_ID="multi_smoke_${STAMP}"
INBOX=results/live_dashboard/inbox
mkdir -p "$INBOX"
NAMES=()
idx=0
for f in \
  "$FRAMES/00000601.jpg" \
  "$FRAMES/00000602.jpg" \
  "$FRAMES/00000603.jpg" \
  "$FRAMES/00000604.jpg" \
  "$FRAMES/00000605.jpg"
do
  if [[ ! -f "$f" ]]; then
    echo "missing $f" >&2
    exit 2
  fi
  dest=$(printf '%s/%s__%02d.jpg' "$INBOX" "$BATCH_ID" "$idx")
  cp -f "$f" "$dest"
  NAMES+=("$(basename "$dest")")
  idx=$((idx + 1))
done
NAMES_JSON=$(printf '%s\n' "${NAMES[@]}" | python3 -c 'import json,sys; print(json.dumps([l.strip() for l in sys.stdin if l.strip()]))')
python3 - <<PY
import json
from pathlib import Path
inbox = Path("$INBOX")
batch = "$BATCH_ID"
files = json.loads('''$NAMES_JSON''')
(inbox / f"{batch}__DONE.json").write_text(
    json.dumps(
        {"batch_id": batch, "n": len(files), "files": files, "note": "same_person_multi_frame"},
        indent=2,
    ),
    encoding="utf-8",
)
print("wrote", inbox / f"{batch}__DONE.json", "n=", len(files))
PY

echo "=== [5/5] SUMMARY ==="
{
  echo "# Pi bench + multi-frame smoke ($STAMP)"
  echo
  echo "- host: $(hostname)"
  echo "- head: $(git log -1 --oneline)"
  echo "- onnx: $ONNX_TIP"
  echo "- detector: $OUT_ROOT/detector"
  echo "- gate: $OUT_ROOT/gate_vs_baseline"
  echo "- inbox batch: $BATCH_ID"
  echo "- next: ensure llama :8080 + dashboard :8090 + live_gate_monitor with --onnx-model $ONNX_TIP"
} | tee "$OUT_ROOT/SUMMARY.md"
echo "DONE $OUT_ROOT"
