#!/usr/bin/env bash
# On the Pi: stop camera, run dataset A/B (Q4 then B0 BF16), write COMPARISON.md
# Usage:
#   LIMIT=20 bash scripts/run_ab_dataset_bench_on_pi.sh
set -euo pipefail

REPO="${REPO:-$HOME/edgelog}"
FRAMES="${FRAMES:-$HOME/data/chokepoint/frames/P1E_S1_C1}"
LIMIT="${LIMIT:-20}"
EDGE="${EDGE:-960}"
OUT="${OUT:-$REPO/results/ab_dataset_bench}"
LLAMA="$HOME/a2/third_party/llama.cpp/build/bin/llama-server"
Q4="$HOME/models/qwen3.5-2b-q4_k_m.gguf"
BF16="$HOME/models/qwen3.5-2b-bf16.gguf"
MMP="$HOME/models/mmproj-qwen3.5-2b-f16.gguf"

cd "$REPO"
mkdir -p "$OUT" "$HOME/logs"

if [[ ! -d "$FRAMES" ]]; then
  echo "ERROR: missing $FRAMES"
  exit 1
fi

echo "=== Stopping camera / old llama ==="
pkill -f 'scripts/live_clothing_monitor.py' 2>/dev/null || true
pkill -f '/llama-server' 2>/dev/null || true
sleep 2

start_llama() {
  local model="$1"
  local tag="$2"
  pkill -f '/llama-server' 2>/dev/null || true
  sleep 1
  nohup "$LLAMA" -m "$model" --mmproj "$MMP" \
    --host 127.0.0.1 --port 8080 -t 4 -c 8192 -np 1 \
    --n-gpu-layers 0 --no-mmproj-offload \
    --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 \
    --reasoning-format none --metrics \
    --temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.0 \
    >"$HOME/logs/llama_ab_${tag}.log" 2>&1 &
  echo "llama $tag pid=$!"
  for _ in $(seq 1 120); do
    if curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null; then
      echo "READY $tag"
      return 0
    fi
    sleep 2
  done
  echo "FAILED health $tag — see ~/logs/llama_ab_${tag}.log"
  return 1
}

# Fresh CSV for this campaign (archive old if present)
if [[ -f "$OUT/bench_table.csv" ]]; then
  mv "$OUT/bench_table.csv" "$OUT/bench_table_prev_$(date +%Y%m%d_%H%M%S).csv"
fi

echo "=== [1/2] Q4_K_M + F16 (live model) on $LIMIT frames ==="
start_llama "$Q4" q4
PYTHONPATH=src python3 scripts/ab_dataset_vlm_bench.py \
  --config-id C_q4km_f16 --decoder q4_k_m --mmproj f16 \
  --frames "$FRAMES" --limit "$LIMIT" --vlm-max-edge "$EDGE" \
  --vlm-url http://127.0.0.1:8080 --out "$OUT" \
  --recording P1E_S1_C1

echo "=== [2/2] B0 BF16 + F16 (baseline) on same $LIMIT frames ==="
test -f "$BF16" || { echo "ERROR: missing $BF16"; exit 1; }
start_llama "$BF16" bf16
PYTHONPATH=src python3 scripts/ab_dataset_vlm_bench.py \
  --config-id A_bf16_f16 --decoder bf16 --mmproj f16 \
  --frames "$FRAMES" --limit "$LIMIT" --vlm-max-edge "$EDGE" \
  --vlm-url http://127.0.0.1:8080 --out "$OUT" \
  --recording P1E_S1_C1

echo
echo "=== DONE ==="
echo "Comparison: $OUT/COMPARISON.md"
echo "CSV:        $OUT/bench_table.csv"
echo "Keep dashboard if you want UI: python3 dashboard/app.py --host 0.0.0.0 --port 8090"
echo "Open: http://<pi-ip>:8090/  (or <pi-hostname>.local:8090)"
head -40 "$OUT/COMPARISON.md" || true
