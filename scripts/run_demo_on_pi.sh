#!/usr/bin/env bash
# Run EdgeLog live demo ON the Pi (VLM + dashboard + camera) and open the local browser.
# Double-click Run_EdgeLog_On_Pi.desktop on the Pi desktop, or:
#   bash ~/edgelog/scripts/run_demo_on_pi.sh
set -euo pipefail

REPO="${EDGELOG_REPO:-$HOME/edgelog}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/a2/third_party/llama.cpp/build/bin/llama-server}"
DEC="${DEC:-$HOME/models/qwen3.5-2b-q4_k_m.gguf}"
# Tip: prefer Q8 mmproj when present (below-F16). Force F16 with USE_F16_MMPROJ=1.
MMP_F16="${MMP_F16:-$HOME/models/mmproj-qwen3.5-2b-f16.gguf}"
MMP_Q8="${MMP_Q8:-$HOME/models/mmproj-qwen3.5-2b-q8_0.gguf}"
if [[ -n "${MMP:-}" ]]; then
  :
elif [[ "${USE_F16_MMPROJ:-0}" == "1" && -f "$MMP_F16" ]]; then
  MMP="$MMP_F16"
elif [[ -f "$MMP_Q8" ]]; then
  MMP="$MMP_Q8"
else
  MMP="$MMP_F16"
fi
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
CAPTURE_SIZE="${CAPTURE_SIZE:-1280x720}"
VLM_MAX_EDGE="${VLM_MAX_EDGE:-600}"
DEMO_DURATION_S="${DEMO_DURATION_S:-3600}"
DASH_PORT="${DASH_PORT:-8090}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
DASH_URL="${DASH_URL:-http://127.0.0.1:${DASH_PORT}/}"
LOG_DIR="${LOG_DIR:-$HOME/logs}"

mkdir -p "$LOG_DIR" "$REPO/results/live_dashboard"

echo "=== EdgeLog demo (on Pi) ==="
echo "Repo: $REPO"
echo "Dash: $DASH_URL"
echo "VLM:  $(basename "$DEC") + $(basename "$MMP")"
echo

if [[ ! -d "$REPO" ]]; then
  echo "Missing repo: $REPO"
  read -r -p "Press Enter…" || true
  exit 1
fi
if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "Missing llama-server: $LLAMA_BIN"
  read -r -p "Press Enter…" || true
  exit 1
fi
if [[ ! -f "$DEC" || ! -f "$MMP" ]]; then
  echo "Missing model files under $HOME/models/"
  read -r -p "Press Enter…" || true
  exit 1
fi
if [[ ! -e "$CAMERA_DEVICE" ]]; then
  echo "WARN: camera not found at $CAMERA_DEVICE (continuing anyway)"
fi

echo "[1/4] Stopping old demo processes…"
pkill -f '/llama-server' 2>/dev/null || true
pkill -f 'dashboard/app.py' 2>/dev/null || true
pkill -f 'scripts/live_clothing_monitor.py' 2>/dev/null || true
pkill -f 'scripts/live_gate_monitor.py' 2>/dev/null || true
sleep 1

echo "[2/4] Starting VLM on :${LLAMA_PORT}…"
nohup "$LLAMA_BIN" \
  -m "$DEC" --mmproj "$MMP" \
  --host 127.0.0.1 --port "$LLAMA_PORT" -t 4 -c 8192 -np 1 \
  --n-gpu-layers 0 --no-mmproj-offload \
  --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 \
  --reasoning-format none --metrics \
  --temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.0 \
  >"$LOG_DIR/llama_demo.log" 2>&1 &
echo "  llama pid=$!"

echo "  Waiting for llama health…"
ready=0
for _ in $(seq 1 60); do
  if curl -sf -m 2 "http://127.0.0.1:${LLAMA_PORT}/health" >/dev/null 2>&1; then
    ready=1
    echo "  llama ready."
    break
  fi
  sleep 2
done
if [[ "$ready" -ne 1 ]]; then
  echo "llama did not become healthy — see $LOG_DIR/llama_demo.log"
  read -r -p "Press Enter…" || true
  exit 1
fi

echo "[3/4] Starting dashboard :${DASH_PORT} + camera…"
cd "$REPO"
nohup python3 dashboard/app.py --host 0.0.0.0 --port "$DASH_PORT" \
  >"$LOG_DIR/dashboard_demo.log" 2>&1 &
echo "  dashboard pid=$!"
sleep 2

# Prefer YOLOv8n 320² tip for D04 (<100 ms): INT8_320 → FP_320 → INT8_640 → FP_640.
if [[ -z "${ONNX_MODEL:-}" ]]; then
  for _cand in \
    "$REPO/models/detectors/yolov8n_int8_320.onnx" \
    "$REPO/models/detectors/yolov8n_320.onnx" \
    "$REPO/models/detectors/yolov8n_int8.onnx" \
    "$REPO/models/detectors/yolov8n.onnx"
  do
    if [[ -f "$_cand" ]]; then
      ONNX_MODEL="$_cand"
      break
    fi
  done
fi
AFFINITY="${AFFINITY:-0,1}"
nohup env PYTHONPATH=src python3 scripts/live_gate_monitor.py \
  --camera --device "$CAMERA_DEVICE" \
  --vlm-url "http://127.0.0.1:${LLAMA_PORT}" \
  --consent-confirmed \
  --duration "$DEMO_DURATION_S" \
  --max-fps "${MAX_FPS:-3}" \
  --preview-fps "${PREVIEW_FPS:-20}" \
  --preview-port "${PREVIEW_PORT:-8091}" \
  --vlm-max-edge "$VLM_MAX_EDGE" \
  --onnx-model "$ONNX_MODEL" \
  --affinity "$AFFINITY" \
  >"$LOG_DIR/camera_demo.log" 2>&1 &
echo "  camera/gate pid=$! (onnx=$ONNX_MODEL preview=${PREVIEW_FPS:-12} process=${MAX_FPS:-3})"
echo "  commit=$(git -C "$REPO" log -1 --oneline 2>/dev/null || true)"

echo "[4/4] Opening dashboard in browser…"
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$DASH_URL" >/dev/null 2>&1 || true
elif command -v chromium-browser >/dev/null 2>&1; then
  chromium-browser "$DASH_URL" >/dev/null 2>&1 || true
elif command -v chromium >/dev/null 2>&1; then
  chromium "$DASH_URL" >/dev/null 2>&1 || true
elif command -v firefox >/dev/null 2>&1; then
  firefox "$DASH_URL" >/dev/null 2>&1 || true
else
  echo "  Open manually: $DASH_URL"
fi

echo
echo "Demo running."
echo "  Dashboard: $DASH_URL  (Live camera tab)"
echo "  Logs:      $LOG_DIR/llama_demo.log"
echo "             $LOG_DIR/dashboard_demo.log"
echo "             $LOG_DIR/camera_demo.log"
echo "  Stop:      double-click Stop EdgeLog On Pi, or:"
echo "             bash $REPO/scripts/stop_demo_on_pi.sh"
echo
read -r -p "Press Enter to close this window (demo keeps running)…" || true
