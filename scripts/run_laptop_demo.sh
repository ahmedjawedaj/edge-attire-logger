#!/usr/bin/env bash
# Laptop-only Detected / REVISITED demo (no Pi, no real VLM).
# Starts dashboard :8090 + gate monitor (YOLO + mock describe + Re-ID).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
# shellcheck disable=SC1091
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
export PYTHONPATH=src

OUT="${OUT:-$REPO/results/live_dashboard}"
mkdir -p "$OUT/inbox" "$OUT/vlm_frames"
LOG_DIR="${LOG_DIR:-/tmp/edgelog_laptop_demo}"
mkdir -p "$LOG_DIR"

# Fresh people store + Re-ID gallery for a clean demo recording
python3 - <<PY
from pathlib import Path
import json
import shutil
live = Path("$OUT")
live.mkdir(parents=True, exist_ok=True)
(live / "inbox").mkdir(exist_ok=True)
(live / "people.json").write_text(json.dumps({"people": {}}, indent=2) + "\n")
(live / "events.jsonl").write_text("")
for name in ("vlm_calls.jsonl", "describe_details.jsonl", "vlm_raw_responses.jsonl", "schema_violations.jsonl"):
    p = live / name
    if p.exists():
        p.write_text("")
# Critical: wipe SQLite gallery or every upload matches old P1/P2 as REVISITED
for p in live.glob("edgelog_people.sqlite3*"):
    p.unlink(missing_ok=True)
for sub in ("inbox", "vlm_frames", "frames", "people"):
    d = live / sub
    if d.is_dir():
        for child in d.iterdir():
            if child.is_file():
                child.unlink(missing_ok=True)
            elif child.is_dir():
                shutil.rmtree(child, ignore_errors=True)
print("cleared", live)
PY

pkill -f "dashboard/app.py" 2>/dev/null || true
pkill -f "live_gate_monitor.py" 2>/dev/null || true
sleep 1

nohup python3 dashboard/app.py --host 0.0.0.0 --port 8090 \
  >"$LOG_DIR/dashboard.log" 2>&1 &
echo "dashboard pid=$! → http://127.0.0.1:8090/"

nohup python3 scripts/live_gate_monitor.py \
  --inbox-only \
  --duration 7200 \
  --max-fps 3 \
  --onnx-model models/detectors/yolov8n_int8_320.onnx \
  --reuse-ttl-s 1200 \
  --out "$OUT" \
  >"$LOG_DIR/gate.log" 2>&1 &
echo "gate pid=$! (inbox-only: YOLO + mock describe + Re-ID)"

sleep 2
curl -sf http://127.0.0.1:8090/api/live >/dev/null && echo "dashboard OK"
echo
echo "Screen-record: open http://127.0.0.1:8090/"
echo "Upload order: person1 → person2 → person3 → person1 again (REVISITED red)"
echo "Videos: $REPO/evidence/demo_passage_videos/"
echo "Or auto-run: PYTHONPATH=src python3 scripts/run_reid_demo_sequence.py --dash http://127.0.0.1:8090 --settle-s 8"
