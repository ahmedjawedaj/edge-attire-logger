#!/usr/bin/env bash
# EdgeLog one-click live demo launcher (laptop → Pi).
# Starts llama-server (Q4), dashboard :8090, camera monitor; opens browser.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONF="$DIR/config.env"
LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOCAL_LOG="$LOG_DIR/start_demo_${STAMP}.log"

exec > >(tee -a "$LOCAL_LOG") 2>&1

if [[ ! -f "$CONF" ]]; then
  echo "Missing $CONF — copy config.env.example to config.env and edit."
  exit 1
fi
# shellcheck source=/dev/null
source "$CONF"

# Dual access: local = .local (same LAN); remote = Tailscale (any network).
ACCESS_MODE="${ACCESS_MODE:-local}"
PI_HOST_LOCAL="${PI_HOST_LOCAL:-pi5.local}"
PI_HOST_REMOTE="${PI_HOST_REMOTE:-pi5-remote}"
DASH_PORT="${DASH_PORT:-8090}"
DASH_URL_LOCAL="${DASH_URL_LOCAL:-http://${PI_HOST_LOCAL}:${DASH_PORT}/}"
DASH_URL_REMOTE="${DASH_URL_REMOTE:-http://${PI_HOST_REMOTE}:${DASH_PORT}/}"

if [[ -z "${PI_HOST:-}" ]]; then
  case "${ACCESS_MODE}" in
    remote) PI_HOST="$PI_HOST_REMOTE" ;;
    *)      PI_HOST="$PI_HOST_LOCAL" ;;
  esac
fi
if [[ -z "${DASH_URL:-}" ]]; then
  case "${ACCESS_MODE}" in
    remote) DASH_URL="$DASH_URL_REMOTE" ;;
    *)      DASH_URL="$DASH_URL_LOCAL" ;;
  esac
fi

PI_USER="${PI_USER:-ahmed}"
PI_REPO="${PI_REPO:-~/edgelog}"
CAMERA_DEVICE="${CAMERA_DEVICE:-/dev/video0}"
CAPTURE_SIZE="${CAPTURE_SIZE:-1280x720}"
VLM_MAX_EDGE="${VLM_MAX_EDGE:-600}"
DEMO_DURATION_S="${DEMO_DURATION_S:-3600}"
LLAMA_PORT="${LLAMA_PORT:-8080}"
DASH_URL="${DASH_URL:-http://${PI_HOST}:${DASH_PORT}/}"

TARGET="${PI_USER}@${PI_HOST}"
ASKPASS="$DIR/lib/askpass.sh"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ConnectTimeout=12)

echo "=== EdgeLog Start Demo ==="
echo "Mode:   $ACCESS_MODE"
echo "Target: $TARGET"
echo "Dash:   $DASH_URL"
echo "Log:    $LOCAL_LOG"
echo

# Prefer key auth; use SSH_ASKPASS only if PI_PASSWORD is set.
ssh_cmd() {
  if [[ -n "${PI_PASSWORD:-}" ]]; then
    DISPLAY="${DISPLAY:-:0}" \
      SSH_ASKPASS="$ASKPASS" \
      SSH_ASKPASS_REQUIRE=force \
      setsid -w ssh "${SSH_OPTS[@]}" "$TARGET" "$@"
  else
    ssh -o BatchMode=yes "${SSH_OPTS[@]}" "$TARGET" "$@"
  fi
}

echo "[1/5] Checking SSH…"
if ! ssh_cmd 'echo SSH_OK; hostname; hostname -I | awk "{print \$1}"'; then
  echo
  echo "SSH failed."
  echo "  • Fill PI_PASSWORD in: $CONF  (chmod 600 — already)"
  echo "  • Or one-time key (more secure):  ssh-copy-id $TARGET"
  echo "  • Host must resolve: ping -c1 $PI_HOST"
  exit 1
fi

echo "[2/5] Stopping old demo processes on Pi…"
ssh_cmd bash -s <<'REMOTE'
set -euo pipefail
# Avoid killing our own ssh shell: match concrete commands only.
pkill -f '/llama-server' 2>/dev/null || true
pkill -f 'dashboard/app.py' 2>/dev/null || true
pkill -f 'scripts/live_clothing_monitor.py' 2>/dev/null || true
sleep 1
echo "cleared"
REMOTE

echo "[3/5] Starting VLM (Q4 + F16) on :${LLAMA_PORT}…"
ssh_cmd bash -s <<REMOTE
set -euo pipefail
mkdir -p "\$HOME/logs"
LLAMA="\$HOME/a2/third_party/llama.cpp/build/bin/llama-server"
DEC="\$HOME/models/qwen3.5-2b-q4_k_m.gguf"
MMP="\$HOME/models/mmproj-qwen3.5-2b-f16.gguf"
test -x "\$LLAMA" || { echo "missing \$LLAMA"; exit 1; }
test -f "\$DEC" || { echo "missing \$DEC"; exit 1; }
test -f "\$MMP" || { echo "missing \$MMP"; exit 1; }
nohup "\$LLAMA" \\
  -m "\$DEC" --mmproj "\$MMP" \\
  --host 127.0.0.1 --port ${LLAMA_PORT} -t 4 -c 8192 -np 1 \\
  --n-gpu-layers 0 --no-mmproj-offload \\
  --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 \\
  --reasoning-format none --metrics \\
  --temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.0 \\
  > "\$HOME/logs/llama_demo.log" 2>&1 &
echo "llama pid=\$!"
REMOTE

echo "    Waiting for llama health…"
for i in $(seq 1 60); do
  if ssh_cmd "curl -sf -m 2 http://127.0.0.1:${LLAMA_PORT}/health >/dev/null" 2>/dev/null; then
    echo "    llama ready."
    break
  fi
  if [[ "$i" -eq 60 ]]; then
    echo "llama did not become healthy — check Pi ~/logs/llama_demo.log"
    exit 1
  fi
  sleep 2
done

echo "[4/5] Starting dashboard :${DASH_PORT} + camera monitor…"
ssh_cmd bash -s <<REMOTE
set -euo pipefail
REPO="${PI_REPO}"
# Expand ~
REPO="\${REPO/#\\~/\$HOME}"
cd "\$REPO" || { echo "missing repo \$REPO"; exit 1; }
mkdir -p "\$HOME/logs" results/live_dashboard

nohup python3 dashboard/app.py --port ${DASH_PORT} \\
  > "\$HOME/logs/dashboard_demo.log" 2>&1 &
echo "dashboard pid=\$!"

# Give dashboard a moment
sleep 2

nohup env PYTHONPATH=src python3 scripts/live_clothing_monitor.py \\
  --camera --device ${CAMERA_DEVICE} --size ${CAPTURE_SIZE} \\
  --vlm-url http://127.0.0.1:${LLAMA_PORT} \\
  --consent-confirmed \\
  --duration ${DEMO_DURATION_S} --interval 1.0 \\
  --vlm-max-edge ${VLM_MAX_EDGE} \\
  > "\$HOME/logs/camera_demo.log" 2>&1 &
echo "camera pid=\$!"
echo "repo=\$(pwd)"
echo "commit=\$(git log -1 --oneline 2>/dev/null || true)"
REMOTE

echo "[5/5] Opening browser → ${DASH_URL}"
if command -v xdg-open >/dev/null; then
  xdg-open "${DASH_URL}" >/dev/null 2>&1 || true
elif command -v sensible-browser >/dev/null; then
  sensible-browser "${DASH_URL}" >/dev/null 2>&1 || true
fi

echo
echo "Demo started."
echo "  Dashboard: ${DASH_URL}  (Live camera tab)"
echo "  Pi logs:   ~/logs/llama_demo.log  dashboard_demo.log  camera_demo.log"
echo "  Stop:      double-click Stop_EdgeLog_Demo or run ./stop_demo.sh"
echo

read -r -p "Press Enter to close…" || true
