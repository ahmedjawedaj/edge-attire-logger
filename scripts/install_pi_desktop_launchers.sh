#!/usr/bin/env bash
# Copy clickable Start/Stop launchers to the Pi Desktop.
set -euo pipefail

REPO="${EDGELOG_REPO:-$HOME/edgelog}"
DESK="${XDG_DESKTOP_DIR:-$HOME/Desktop}"
mkdir -p "$DESK"

chmod +x "$REPO/scripts/run_demo_on_pi.sh" "$REPO/scripts/stop_demo_on_pi.sh"
cp -f "$REPO/scripts/Run_EdgeLog_On_Pi.desktop" "$DESK/"
cp -f "$REPO/scripts/Stop_EdgeLog_On_Pi.desktop" "$DESK/"
chmod +x "$DESK/Run_EdgeLog_On_Pi.desktop" "$DESK/Stop_EdgeLog_On_Pi.desktop"

# Mark trusted on GNOME/Pi OS file managers when gio is available.
if command -v gio >/dev/null 2>&1; then
  gio set "$DESK/Run_EdgeLog_On_Pi.desktop" metadata::trusted true 2>/dev/null || true
  gio set "$DESK/Stop_EdgeLog_On_Pi.desktop" metadata::trusted true 2>/dev/null || true
fi

echo "Installed:"
echo "  $DESK/Run_EdgeLog_On_Pi.desktop"
echo "  $DESK/Stop_EdgeLog_On_Pi.desktop"
echo
echo "If double-click asks to trust: right-click → Allow Launching, then open again."
