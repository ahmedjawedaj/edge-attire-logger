#!/usr/bin/env bash
# Stop EdgeLog live demo processes on this Pi.
set -euo pipefail

echo "Stopping EdgeLog demo on Pi…"
pkill -f '/llama-server' 2>/dev/null || true
pkill -f 'dashboard/app.py' 2>/dev/null || true
pkill -f 'scripts/live_clothing_monitor.py' 2>/dev/null || true
pkill -f 'scripts/live_gate_monitor.py' 2>/dev/null || true
sleep 1
echo "Stopped."
read -r -p "Press Enter…" || true
