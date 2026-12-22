#!/usr/bin/env bash
# Task 8 COMP-04/05: load Task8 LoRA GGUF on Pi, smoke vs tip parent, write evidence.
set -euo pipefail
REPO="${REPO:-$HOME/edgelog}"
cd "$REPO"
# shellcheck disable=SC1091
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export PYTHONPATH=src

RUN_ID="${RUN_ID:-p5_task8_gguf_$(date -u +%Y%m%dT%H%M%SZ)}"
OUT="evidence/${RUN_ID}"
mkdir -p "$OUT"/{raw,telemetry,score,models}

TASK8_GGUF="${TASK8_GGUF:-$HOME/models/qwen3.5-2b-task8_lora-q4_k_m.gguf}"
TIP_GGUF="${TIP_GGUF:-$HOME/models/qwen3.5-2b-q4_k_m.gguf}"
MMPROJ="${MMPROJ:-$HOME/models/mmproj-qwen3.5-2b-q8_0.gguf}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/a2/third_party/llama.cpp/build/bin/llama-server}"
PORT="${PORT:-8088}"
# Pi CPU load of ~1.2G + mmproj often needs several minutes
WAIT_SECS="${WAIT_SECS:-600}"

if [[ ! -f "$TASK8_GGUF" ]]; then
  echo "MISSING Task8 GGUF: $TASK8_GGUF"
  exit 2
fi
if [[ ! -f "$MMPROJ" ]]; then
  echo "MISSING mmproj: $MMPROJ"; exit 2
fi
if [[ ! -x "$LLAMA_BIN" ]]; then
  echo "MISSING llama-server: $LLAMA_BIN"; exit 2
fi

sha256() { sha256sum "$1" | awk '{print $1}'; }

cat > "$OUT/score/COMPARE_TIP_VS_TASK8.json" <<EOF
{
  "tip_decoder": "$TIP_GGUF",
  "tip_bytes": $(stat -c%s "$TIP_GGUF" 2>/dev/null || echo null),
  "tip_sha256": "$( [[ -f $TIP_GGUF ]] && sha256 "$TIP_GGUF" || echo missing)",
  "task8_decoder": "$TASK8_GGUF",
  "task8_bytes": $(stat -c%s "$TASK8_GGUF"),
  "task8_sha256": "$(sha256 "$TASK8_GGUF")",
  "mmproj": "$MMPROJ",
  "mmproj_sha256": "$(sha256 "$MMPROJ")"
}
EOF

pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true
sleep 1

echo "== starting Task8 GGUF on :$PORT (wait up to ${WAIT_SECS}s) =="
"$LLAMA_BIN" \
  -m "$TASK8_GGUF" \
  --mmproj "$MMPROJ" \
  --port "$PORT" \
  --host 127.0.0.1 \
  -c 4096 \
  --n-gpu-layers 0 --no-mmproj-offload \
  >"$OUT/telemetry/llama_task8.log" 2>&1 &
LPID=$!
echo "pid $LPID"

ok=0
elapsed=0
while [[ "$elapsed" -lt "$WAIT_SECS" ]]; do
  if ! kill -0 "$LPID" 2>/dev/null; then
    echo "llama-server exited early — see $OUT/telemetry/llama_task8.log"
    tail -n 80 "$OUT/telemetry/llama_task8.log" || true
    break
  fi
  if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1 \
     || curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 \
     || curl -sf "http://127.0.0.1:${PORT}/props" >/dev/null 2>&1; then
    ok=1
    echo "ready after ${elapsed}s"
    break
  fi
  sleep 5
  elapsed=$((elapsed + 5))
  if (( elapsed % 30 == 0 )); then
    echo "… still loading (${elapsed}s)"
  fi
done

LOAD_OK=false
if [[ "$ok" == "1" ]]; then
  LOAD_OK=true
  curl -s "http://127.0.0.1:${PORT}/v1/models" >"$OUT/telemetry/v1_models.json" || true
  curl -s "http://127.0.0.1:${PORT}/health" >"$OUT/telemetry/health.json" || true
fi

# always keep log snippet in score for evidence
tail -n 120 "$OUT/telemetry/llama_task8.log" >"$OUT/score/llama_task8_tail.txt" || true

python3 - <<PY
import json
from datetime import datetime, timezone
from pathlib import Path
out = Path("$OUT")
cmp = json.loads((out/"score/COMPARE_TIP_VS_TASK8.json").read_text())
load_ok = $( [[ "$LOAD_OK" == "true" ]] && echo True || echo False )
tip_b = cmp.get("tip_bytes") or 0
t8_b = cmp.get("task8_bytes") or 0
delta = None if not tip_b else round((t8_b - tip_b) / tip_b * 100, 2)
decision = "load_ok_candidate" if load_ok else "load_failed"
card = {
  "schema": "edgelog_task8_gguf_load_v1",
  "created": datetime.now(timezone.utc).isoformat(),
  "load_ok": load_ok,
  "port": int("$PORT"),
  "wait_secs": int("$WAIT_SECS"),
  "size_delta_pct_vs_tip": delta,
  "keep_discard": decision,
  "note": "Smoke load only. Tip live stack unchanged until owner accepts keep.",
  "compare": cmp,
}
(out/"score/task8_gguf_load_scorecard.json").write_text(json.dumps(card, indent=2)+"\n")
md = f"""# Task 8 GGUF Pi load — {out.name}

## Load
- **ok:** {load_ok}
- Task8 GGUF: \`{cmp['task8_decoder']}\`
- mmproj (tip Q8): \`{cmp['mmproj']}\`
- size vs tip decoder: {delta}%
- wait_secs: {int("$WAIT_SECS")}

## Decision
\`{decision}\` — does **not** auto-switch live tip.
See \`llama_task8_tail.txt\` if load_ok is false.
"""
(out/"score/TASK8_GGUF_LOAD.md").write_text(md)
print(json.dumps(card, indent=2))
PY

(
  cd "$OUT"
  find . -type f ! -name checksums.sha256 -print0 | sort -z | xargs -0 sha256sum > checksums.sha256
)

kill "$LPID" 2>/dev/null || true
pkill -f "llama-server.*--port ${PORT}" 2>/dev/null || true

echo "== done: $OUT =="
ls -lah "$OUT/score"
if [[ "$LOAD_OK" != "true" ]]; then
  echo "LOAD FAILED — inspect $OUT/score/llama_task8_tail.txt"
  exit 1
fi
