#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=/dev/null
source "$DIR/config.env"

ACCESS_MODE="${ACCESS_MODE:-local}"
PI_HOST_LOCAL="${PI_HOST_LOCAL:-pi5.local}"
PI_HOST_REMOTE="${PI_HOST_REMOTE:-pi5-remote}"
if [[ -z "${PI_HOST:-}" ]]; then
  case "${ACCESS_MODE}" in
    remote) PI_HOST="$PI_HOST_REMOTE" ;;
    *)      PI_HOST="$PI_HOST_LOCAL" ;;
  esac
fi

PI_USER="${PI_USER:-pi}"
TARGET="${PI_USER}@${PI_HOST}"
ASKPASS="$DIR/lib/askpass.sh"
SSH_OPTS=(-o StrictHostKeyChecking=accept-new -o ConnectTimeout=12)

ssh_cmd() {
  if [[ -n "${PI_PASSWORD:-}" ]]; then
    DISPLAY="${DISPLAY:-:0}" SSH_ASKPASS="$ASKPASS" SSH_ASKPASS_REQUIRE=force \
      setsid -w ssh "${SSH_OPTS[@]}" "$TARGET" "$@"
  else
    ssh -o BatchMode=yes "${SSH_OPTS[@]}" "$TARGET" "$@"
  fi
}

echo "Stopping EdgeLog demo on $TARGET (mode=$ACCESS_MODE)…"
ssh_cmd bash -s <<'REMOTE'
pkill -f '/llama-server' 2>/dev/null || true
pkill -f 'dashboard/app.py' 2>/dev/null || true
pkill -f 'scripts/live_clothing_monitor.py' 2>/dev/null || true
echo "stopped"
REMOTE
echo "Done."

read -r -p "Press Enter to close…" || true
