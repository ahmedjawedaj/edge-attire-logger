#!/usr/bin/env bash
# Start VLM + dashboard + gate for Frame-pass / live camera.
# T2: tip requires Q8 mmproj + INT8@320 (no silent F16/FP fallback).
#      Fresh OUT dir per scored run; write run_manifest.json with hashes.
#
# Tip (scored):
#   bash scripts/start_frame_pass_stack.sh
#
# Diagnostic F16 vision:
#   ALLOW_DIAGNOSTIC_FALLBACK=1 USE_F16_MMPROJ=1 bash scripts/start_frame_pass_stack.sh
#
# Diagnostic FP detector (no INT8):
#   ALLOW_DIAGNOSTIC_FALLBACK=1 ALLOW_FP_DETECTOR=1 bash scripts/start_frame_pass_stack.sh
#
# Legacy cumulative dashboard dir (NOT for scored claims):
#   CUMULATIVE_LIVE=1 bash scripts/start_frame_pass_stack.sh
set -euo pipefail
REPO="${REPO:-$HOME/edgelog}"
cd "$REPO"
# shellcheck disable=SC1091
source .venv/bin/activate

LOG_DIR="${LOG_DIR:-$HOME/logs/frame_pass}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/a2/third_party/llama.cpp/build/bin/llama-server}"
# T7 tip keep: Task8 LoRA Q4 when present; override with MODEL=.../qwen3.5-2b-q4_k_m.gguf to roll back.
PARENT_GGUF="${PARENT_GGUF:-$MODELS_DIR/qwen3.5-2b-q4_k_m.gguf}"
TASK8_GGUF="${TASK8_GGUF:-$MODELS_DIR/qwen3.5-2b-task8_lora-q4_k_m.gguf}"
if [[ -z "${MODEL:-}" ]]; then
  if [[ -f "$TASK8_GGUF" ]]; then
    MODEL="$TASK8_GGUF"
  else
    MODEL="$PARENT_GGUF"
  fi
fi
RUN_ID="${RUN_ID:-live_$(date -u +%Y%m%dT%H%M%SZ)}"
MAX_FPS="${MAX_FPS:-3}"
PREVIEW_FPS="${PREVIEW_FPS:-20}"
PREVIEW_PORT="${PREVIEW_PORT:-8091}"
# T3: non-overlapping cores — gate 0,1 / VLM 2,3 (override with VLM_CPUS=)
GATE_AFFINITY="${GATE_AFFINITY:-0,1}"
VLM_CPUS="${VLM_CPUS:-2,3}"
# T3: tip scored runs keep cache off; CACHE_PROMPT=1 is diagnostic compare only
CACHE_PROMPT="${CACHE_PROMPT:-0}"
# Demo/Part A-B: text-only system-prefix cache (images never cached). Safe for live tip.
SAFE_PROMPT_CACHE="${SAFE_PROMPT_CACHE:-0}"
# Re-ID already-available window (seconds); clamped 60–1200 in IdentityStore
REUSE_TTL_S="${REUSE_TTL_S:-1200}"

mkdir -p "$LOG_DIR" models/detectors

# --- T2 output dir: fresh per scored run (default) ---
mkdir -p results
if [[ "${CUMULATIVE_LIVE:-0}" == "1" ]]; then
  OUT="results/live_dashboard"
  echo "WARN: CUMULATIVE_LIVE=1 — mixing sessions; not valid for scored claim rates" >&2
  # Keep a real directory (do not mv the OUT path out from under ourselves).
  if [[ -L "$OUT" ]]; then
    rm -f "$OUT"
  fi
  mkdir -p "$OUT/inbox"
else
  OUT="results/runs/${RUN_ID}"
  mkdir -p "$OUT/inbox"
  if [[ -L results/live_dashboard ]]; then
    rm -f results/live_dashboard
  elif [[ -d results/live_dashboard ]]; then
    ARCHIVE="results/live_dashboard_archive_$(date -u +%Y%m%dT%H%M%SZ)"
    echo "WARN: moving prior cumulative live_dashboard → $ARCHIVE" >&2
    mv results/live_dashboard "$ARCHIVE"
  fi
  ln -sfn "$(cd "$OUT" && pwd)" results/live_dashboard
fi
# Scored (non-cumulative) path already symlinked above; cumulative uses OUT dir directly.
if [[ "${CUMULATIVE_LIVE:-0}" != "1" ]]; then
  :
elif [[ ! -e results/live_dashboard ]]; then
  ln -sfn "$(cd "$OUT" && pwd)" results/live_dashboard
fi

# --- T2 preflight + manifest ---
PRE_ARGS=(
  --repo "$REPO"
  --models-dir "$MODELS_DIR"
  --run-id "$RUN_ID"
  --out-dir "$OUT"
  --llama-bin "$LLAMA_BIN"
  --decoder "$MODEL"
  --max-fps "$MAX_FPS"
  --preview-fps "$PREVIEW_FPS"
)
[[ -n "${MMPROJ:-}" ]] && PRE_ARGS+=(--mmproj "$MMPROJ")
if [[ "${MOCK:-0}" == "1" ]]; then
  PRE_ARGS+=(--mock)
else
  PRE_ARGS+=(--camera-device "${CAMERA_DEVICE:-/dev/video0}")
fi

set +e
PRE_OUT=$(PYTHONPATH=src python3 src/run_identity.py "${PRE_ARGS[@]}" 2>"$LOG_DIR/preflight.err")
PRE_RC=$?
set -e
if [[ "$PRE_RC" -ne 0 ]]; then
  echo "T2 preflight FAILED:" >&2
  cat "$LOG_DIR/preflight.err" >&2
  exit 2
fi
echo "$PRE_OUT"
# shellcheck disable=SC2046
eval $(echo "$PRE_OUT" | grep -E '^(RUN_LABEL|DECODER|MMPROJ|DETECTOR|DIAGNOSTIC|MANIFEST)=')
ONNX="$DETECTOR"
echo "T2 run_id=$RUN_ID label=$RUN_LABEL out=$OUT diagnostic=$DIAGNOSTIC"
echo "T2 manifest=$MANIFEST"
cp -f "$MANIFEST" "$LOG_DIR/run_manifest.json" 2>/dev/null || true

pkill -f '/llama-server' 2>/dev/null || true
pkill -f 'dashboard/app.py' 2>/dev/null || true
pkill -f 'scripts/live_gate_monitor.py' 2>/dev/null || true
sleep 1

LLAMA_CACHE_ARGS=(--no-cache-prompt --cache-ram 0 --ctx-checkpoints 0)
if [[ "$CACHE_PROMPT" == "1" ]]; then
  LLAMA_CACHE_ARGS=()
  echo "WARN: CACHE_PROMPT=1 — diagnostic cache-on server (not tip scored default)" >&2
fi

# T3: pin llama to VLM_CPUS via taskset so it does not share gate cores 0,1
LLAMA_N_THREADS="${LLAMA_N_THREADS:-2}"
if [[ -n "$VLM_CPUS" ]] && command -v taskset >/dev/null 2>&1; then
  LLAMA_LAUNCH=(taskset -c "$VLM_CPUS" "$LLAMA_BIN")
  echo "T3 VLM pinned to CPUs $VLM_CPUS (threads=$LLAMA_N_THREADS)"
else
  LLAMA_LAUNCH=("$LLAMA_BIN")
  LLAMA_N_THREADS="${LLAMA_N_THREADS:-4}"
  echo "WARN: taskset/VLM_CPUS unavailable — llama may use all cores" >&2
fi

nohup "${LLAMA_LAUNCH[@]}" \
  -m "$DECODER" \
  --mmproj "$MMPROJ" \
  --host 127.0.0.1 --port 8080 -t "$LLAMA_N_THREADS" -c 8192 -np 1 \
  --n-gpu-layers 0 --no-mmproj-offload \
  "${LLAMA_CACHE_ARGS[@]}" \
  --reasoning-format none --metrics \
  --temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.0 \
  >"$LOG_DIR/llama.log" 2>&1 &
LLAMA_PID=$!
echo "llama pid=$LLAMA_PID → $LOG_DIR/llama.log"
# Double-check affinity after spawn
if [[ -n "$VLM_CPUS" ]] && command -v taskset >/dev/null 2>&1; then
  taskset -cp "$VLM_CPUS" "$LLAMA_PID" 2>/dev/null || true
  echo "llama affinity: $(taskset -cp "$LLAMA_PID" 2>/dev/null || echo unknown)"
fi

echo -n "waiting for VLM health"
for _ in $(seq 1 90); do
  if curl -sf http://127.0.0.1:8080/health >/dev/null; then
    echo " OK"
    break
  fi
  echo -n "."
  sleep 2
done
curl -sf http://127.0.0.1:8080/health || {
  echo "VLM not healthy — see $LOG_DIR/llama.log" >&2
  exit 1
}

nohup python3 dashboard/app.py --host 0.0.0.0 --port 8090 \
  >"$LOG_DIR/dashboard.log" 2>&1 &
echo "dashboard pid=$! → :8090"

: >"$LOG_DIR/gate.log"
GATE_ARGS=(
  --vlm-url http://127.0.0.1:8080
  --onnx-model "$ONNX"
  --vlm-max-edge 600
  --max-fps "$MAX_FPS"
  --affinity "$GATE_AFFINITY"
  --out "$OUT"
  --duration 7200
  --reuse-ttl-s "$REUSE_TTL_S"
)
if [[ "$SAFE_PROMPT_CACHE" == "1" || "$CACHE_PROMPT" == "1" ]]; then
  GATE_ARGS+=(--safe-prompt-cache)
  echo "safe prompt cache ON (system schema only; images not cached)"
fi

if [[ "${MOCK:-0}" == "1" ]]; then
  GATE_ARGS=(--mock "${GATE_ARGS[@]}")
  echo "gate mode=MOCK (Frame-pass uploads OK; no live camera stream)"
else
  CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
  if [[ ! -e "$CAMERA_DEVICE" ]]; then
    echo "ERROR: $CAMERA_DEVICE missing. Plug camera or run MOCK=1 $0" >&2
    exit 2
  fi
  GATE_ARGS=(
    --camera --device "$CAMERA_DEVICE" --consent-confirmed
    --preview-fps "$PREVIEW_FPS"
    --preview-port "$PREVIEW_PORT"
    "${GATE_ARGS[@]}"
  )
  echo "gate mode=CAMERA device=$CAMERA_DEVICE CCTV=:${PREVIEW_PORT} @${PREVIEW_FPS}fps detect@${MAX_FPS}fps"
fi
nohup env PYTHONUNBUFFERED=1 PYTHONPATH=src \
  python3 -u scripts/live_gate_monitor.py \
  "${GATE_ARGS[@]}" \
  >>"$LOG_DIR/gate.log" 2>&1 &
GATE_PID=$!
echo "gate pid=$GATE_PID onnx=$ONNX → $LOG_DIR/gate.log"
sleep 3
if ! kill -0 "$GATE_PID" 2>/dev/null; then
  echo "ERROR: gate exited early — last log lines:" >&2
  tail -40 "$LOG_DIR/gate.log" >&2 || true
  exit 1
fi
echo "--- gate.log (startup) ---"
head -30 "$LOG_DIR/gate.log" || true
echo "--------------------------"
ls -la "$OUT/inbox" 2>/dev/null || true

IP=$(hostname -I | awk '{print $1}')
echo
echo "run_id=$RUN_ID  label=$RUN_LABEL  out=$OUT"
echo "manifest: $OUT/run_manifest.json"
echo "Open dashboard: http://${IP}:8090/"
echo "CCTV stream:  http://${IP}:${PREVIEW_PORT:-8091}/stream.mjpg"
echo "After uploads: PYTHONPATH=src python3 scripts/summarize_frame_pass_run.py"
echo "Tail gate: tail -f $LOG_DIR/gate.log"
