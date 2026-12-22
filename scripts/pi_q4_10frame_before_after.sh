#!/usr/bin/env bash
# Pi-only: pull → Q4×10 @ edge 600 → gate (prefer INT8) → compare vs frozen Pi BEFORE.
#
# BEFORE (Pi, tip f57f704, edge 960, FP detect unless noted):
#   VLM:  C_q4km_f16_pi_tuned
#   Gate: 20261201T103651Z (FP yolov8n@640)
# INT8 mid (same day): 20261201T125334Z detect ~184 ms
#
# Usage on Pi:
#   cd ~/edgelog && source .venv/bin/activate
#   bash scripts/pi_q4_10frame_before_after.sh
set -euo pipefail

REPO="${EDGELOG_REPO:-$HOME/edgelog}"
cd "$REPO"
# shellcheck disable=SC1091
source "${VENV:-$REPO/.venv}/bin/activate" 2>/dev/null || true

BRANCH="${BRANCH:-base/BASE-04-05-06-thermal-guard}"
FRAMES_SRC="${FRAMES_SRC:-$HOME/data/chokepoint/frames/P1E_S1_C1}"
FRAMES_10="${FRAMES_10:-/tmp/frames_601_610}"
OUT_AB="${OUT_AB:-$REPO/results/ab_dataset_bench}"
OUT_GATE="${OUT_GATE:-$REPO/results/gate_vs_baseline}"
CONFIG_ID="${CONFIG_ID:-C_q4km_f16_edge600}"
LLAMA_BIN="${LLAMA_BIN:-$HOME/a2/third_party/llama.cpp/build/bin/llama-server}"
DEC="${DEC:-$HOME/models/qwen3.5-2b-q4_k_m.gguf}"
MMP="${MMP:-$HOME/models/mmproj-qwen3.5-2b-f16.gguf}"
VLM_EDGE="${VLM_MAX_EDGE:-600}"
if [[ -z "${ONNX_MODEL:-}" ]]; then
  if [[ -f "$REPO/models/detectors/yolov8n_int8.onnx" ]]; then
    ONNX="$REPO/models/detectors/yolov8n_int8.onnx"
  else
    ONNX="$REPO/models/detectors/yolov8n.onnx"
  fi
else
  ONNX="$ONNX_MODEL"
fi
LOG_DIR="${LOG_DIR:-$HOME/logs}"
mkdir -p "$LOG_DIR" "$OUT_AB" "$FRAMES_10"

echo "=== [1/5] git fetch/pull ($BRANCH) ==="
git fetch origin
git checkout "$BRANCH"
git pull --ff-only origin "$BRANCH"
echo "commit=$(git log -1 --oneline)"

echo "=== [2/5] stage frames 601–610 ==="
cp "$FRAMES_SRC"/0000060{1..9}.jpg "$FRAMES_SRC"/00000610.jpg "$FRAMES_10"/
ls "$FRAMES_10"

echo "=== [3/5] restart Q4 llama ==="
pkill -f '/llama-server' 2>/dev/null || true
pkill -f 'scripts/live_gate_monitor.py' 2>/dev/null || true
sleep 2
nohup "$LLAMA_BIN" \
  -m "$DEC" --mmproj "$MMP" \
  --host 127.0.0.1 --port 8080 -t 4 -c 8192 -np 1 \
  --n-gpu-layers 0 --no-mmproj-offload \
  --no-cache-prompt --cache-ram 0 --ctx-checkpoints 0 \
  --reasoning-format none --metrics \
  --temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.0 \
  >"$LOG_DIR/llama_q4_edge600.log" 2>&1 &
echo "waiting for Q4 health…"
for _ in $(seq 1 90); do
  curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && break
  sleep 2
done
curl -sf http://127.0.0.1:8080/health
echo

echo "=== [4/5] Q4 VLM bench 10 frames ($CONFIG_ID, edge=$VLM_EDGE) ==="
PYTHONPATH=src python3 scripts/ab_dataset_vlm_bench.py \
  --config-id "$CONFIG_ID" --decoder q4_k_m --mmproj f16 \
  --frames "$FRAMES_10" --limit 10 --vlm-max-edge "$VLM_EDGE" \
  --vlm-url http://127.0.0.1:8080 \
  --out "$OUT_AB"

echo "=== [5/5] gate component bench (onnx=$ONNX) ==="
PYTHONPATH=src python3 scripts/compare_gate_vs_baseline.py \
  --frames "$FRAMES_SRC" \
  --onnx "$ONNX" \
  --limit 80 --stride 1 --skip 600 \
  --no-motion-prefilter \
  --out-root "$OUT_GATE" | tee "$LOG_DIR/gate_edge600_summary.md"

echo "=== Pi BEFORE vs AFTER (edge600 + INT8) ==="
CONFIG_ID="$CONFIG_ID" PYTHONPATH=src python3 - <<'PY'
import csv, json, os
from pathlib import Path

repo = Path.home() / "edgelog"
ab = repo / "results" / "ab_dataset_bench"
gate_root = repo / "results" / "gate_vs_baseline"
after_id = os.environ.get("CONFIG_ID", "C_q4km_f16_edge600")

# Frozen Pi BEFORE = last edge-960 Q4 run on Pi
before_q4 = {
    "tag": "Pi C_q4km_f16_pi_tuned @960",
    "mean_wall": 39.616,
    "person": 8,
    "mean_compl": 59.7,
    "mean_prompt": 653.0,
    "edge": 960,
    "frames": {
        "00000601.jpg": (41.437, 1, "beige/beige t-shirt", 653, 73),
        "00000602.jpg": (33.785, 0, "empty", 653, 15),
        "00000603.jpg": (40.892, 1, "yellow/yellow", 653, 70),
        "00000604.jpg": (33.805, 0, "empty", 653, 15),
        "00000605.jpg": (41.218, 1, "beige/beige", 653, 72),
        "00000606.jpg": (40.988, 1, "yellow/yellow", 653, 70),
        "00000607.jpg": (40.970, 1, "yellow/grey", 653, 70),
        "00000608.jpg": (40.962, 1, "yellow/yellow", 653, 70),
        "00000609.jpg": (40.904, 1, "yellow/grey", 653, 70),
        "00000610.jpg": (41.195, 1, "beige/beige", 653, 72),
    },
}
before_gate_fp = {
    "stamp": "20261201T103651Z",
    "detect_ms": 230.863,
    "track_reid_ms": 13.434,
    "gate_total_ms": 251.693,
    "motion_ms": 7.39,
    "vlm_reduction_pct": 80.0,
    "jobs": "16/80",
    "onnx": "yolov8n.onnx@640",
}
before_gate_int8 = {
    "stamp": "20261201T125334Z",
    "detect_ms": 184.052,
    "track_reid_ms": 13.381,
    "gate_total_ms": 204.828,
    "motion_ms": 7.389,
    "vlm_reduction_pct": 81.25,
    "jobs": "15/80",
    "onnx": "yolov8n_int8.onnx@640",
}

rows = list(csv.DictReader((ab / "bench_table.csv").open()))
after_rows = [r for r in rows if r.get("config_id") == after_id][-10:]
if len(after_rows) < 10:
    raise SystemExit(f"need 10 after rows for {after_id}, got {len(after_rows)}")

def fnum(x, d=0.0):
    try:
        return float(x)
    except Exception:
        return d

walls = [fnum(r["wall_s"]) for r in after_rows]
people = [int(fnum(r.get("n_people", 0))) for r in after_rows]
compl = [fnum(r.get("completion_tokens") or 0) for r in after_rows]
prompt = [fnum(r.get("prompt_tokens") or 0) for r in after_rows]
descs = {
    r["frame"]: (
        (r.get("description") or "")[:70],
        int(fnum(r.get("n_people", 0))),
        fnum(r["wall_s"]),
        fnum(r.get("prompt_tokens") or 0),
        fnum(r.get("completion_tokens") or 0),
        r.get("send_wh") or "?",
    )
    for r in after_rows
}
after_mean = sum(walls) / len(walls)
after_person = sum(1 for p in people if p > 0)
after_compl = sum(compl) / len(compl)
after_prompt = sum(prompt) / len(prompt)

skip = {before_gate_fp["stamp"], before_gate_int8["stamp"]}
reports = sorted(gate_root.glob("*/report.json"), key=lambda p: p.stat().st_mtime)
gate_after, after_stamp = {}, "none"
for p in reversed(reports):
    if p.parent.name in skip:
        continue
    gate_after = json.loads(p.read_text())
    after_stamp = p.parent.name
    break
if after_stamp == "none" and reports:
    gate_after = json.loads(reports[-1].read_text())
    after_stamp = reports[-1].parent.name

g = gate_after.get("gate") or {}
lat = g.get("latency_ms") or {}
filt = g.get("filter_rates") or {}
detect_m = lat.get("detect_mean")
track_m = lat.get("track_reid_mean")
total_m = lat.get("gate_total_mean")
motion_m = lat.get("motion_mean")
red = filt.get("est_vlm_reduction_pct")
vlm_jobs = filt.get("est_vlm_calls_gated")
ungated = filt.get("est_vlm_calls_if_ungated")

md = []
md.append("# Pi BEFORE vs AFTER — edge 600 + INT8 prefer")
md.append("")
md.append(f"AFTER VLM=`{after_id}` edge=600. AFTER gate=`{after_stamp}`.")
md.append("BEFORE VLM=`C_q4km_f16_pi_tuned` edge=960. Gate BEFORE FP=`20261201T103651Z`; INT8 mid=`20261201T125334Z`.")
md.append("")
md.append("## Overall VLM (quality / tokens / latency)")
md.append("")
md.append("| Metric | Pi BEFORE @960 | Pi AFTER @600 | Delta |")
md.append("|--------|---------------:|--------------:|------:|")
md.append(f"| Mean wall s | {before_q4['mean_wall']:.3f} | {after_mean:.3f} | {after_mean - before_q4['mean_wall']:+.3f} |")
md.append(f"| Person /10 | {before_q4['person']}/10 | {after_person}/10 | {after_person - before_q4['person']:+d} |")
md.append(f"| Mean prompt tok | {before_q4['mean_prompt']:.1f} | {after_prompt:.1f} | {after_prompt - before_q4['mean_prompt']:+.1f} |")
md.append(f"| Mean completion tok | {before_q4['mean_compl']:.1f} | {after_compl:.1f} | {after_compl - before_q4['mean_compl']:+.1f} |")
md.append("")
md.append("## Per-frame VLM (desc quality + tokens)")
md.append("")
md.append("| Frame | BEFORE wall/people/desc | AFTER send | AFTER wall | AFTER people/desc | AFTER tok p/c |")
md.append("|-------|-------------------------|------------|-----------:|-------------------|--------------:|")
for fr in sorted(before_q4["frames"]):
    bw, bp, bd, bpt, bct = before_q4["frames"][fr]
    ad, ap, aw, apt, act, swh = descs.get(fr, ("?", 0, 0.0, 0, 0, "?"))
    md.append(
        f"| {fr} | {bw:.2f}s · {bp} · {bd} | {swh} | {aw:.2f}s | {ap} · {ad} | {apt:.0f}/{act:.0f} |"
    )
md.append("")
md.append("## Per-component gate")
md.append("")
md.append("| Component | BEFORE FP | BEFORE INT8 mid | AFTER | Δ vs FP | Δ vs INT8 |")
md.append("|-----------|----------:|----------------:|------:|--------:|----------:|")

def cell(a):
    return "n/a" if a is None else f"{float(a):.3f}"

def dlt(a, b):
    if a is None:
        return ""
    return f"{float(a) - b:+.3f}"

md.append(
    f"| Motion ms | {before_gate_fp['motion_ms']:.3f} | {before_gate_int8['motion_ms']:.3f} | {cell(motion_m)} | {dlt(motion_m, before_gate_fp['motion_ms'])} | {dlt(motion_m, before_gate_int8['motion_ms'])} |"
)
md.append(
    f"| Detect ms | {before_gate_fp['detect_ms']:.3f} | {before_gate_int8['detect_ms']:.3f} | {cell(detect_m)} | {dlt(detect_m, before_gate_fp['detect_ms'])} | {dlt(detect_m, before_gate_int8['detect_ms'])} |"
)
md.append(
    f"| Track+re-id ms | {before_gate_fp['track_reid_ms']:.3f} | {before_gate_int8['track_reid_ms']:.3f} | {cell(track_m)} | {dlt(track_m, before_gate_fp['track_reid_ms'])} | {dlt(track_m, before_gate_int8['track_reid_ms'])} |"
)
md.append(
    f"| Gate total ms | {before_gate_fp['gate_total_ms']:.3f} | {before_gate_int8['gate_total_ms']:.3f} | {cell(total_m)} | {dlt(total_m, before_gate_fp['gate_total_ms'])} | {dlt(total_m, before_gate_int8['gate_total_ms'])} |"
)
md.append(
    f"| VLM reduction % | {before_gate_fp['vlm_reduction_pct']:.2f} | {before_gate_int8['vlm_reduction_pct']:.2f} | {cell(red)} | {dlt(red, before_gate_fp['vlm_reduction_pct'])} | {dlt(red, before_gate_int8['vlm_reduction_pct'])} |"
)
md.append(
    f"| Jobs gated/ungated | {before_gate_fp['jobs']} | {before_gate_int8['jobs']} | {vlm_jobs}/{ungated} | | |"
)
md.append(
    f"| Detector | {before_gate_fp['onnx']} | {before_gate_int8['onnx']} | {Path(str(gate_after.get('onnx','?'))).name}@{gate_after.get('input_size','?')} | | |"
)
md.append("")
md.append("## Overall")
md.append("")
md.append("| Layer | BEFORE @960 + FP | AFTER @600 + INT8 prefer |")
md.append("|-------|------------------|--------------------------|")
md.append(
    f"| VLM Q4 | {before_q4['mean_wall']:.1f}s · {before_q4['person']}/10 · tok {before_q4['mean_prompt']:.0f}/{before_q4['mean_compl']:.0f} | {after_mean:.1f}s · {after_person}/10 · tok {after_prompt:.0f}/{after_compl:.0f} |"
)
md.append(
    f"| Detect | {before_gate_fp['detect_ms']:.1f} ms (FP) / {before_gate_int8['detect_ms']:.1f} ms (INT8) | {detect_m} ms |"
)
md.append(
    f"| Gate total | {before_gate_fp['gate_total_ms']:.1f} / {before_gate_int8['gate_total_ms']:.1f} ms | {total_m} ms |"
)
md.append(
    f"| Filter | {before_gate_fp['vlm_reduction_pct']:.0f}% / {before_gate_int8['vlm_reduction_pct']:.0f}% | {red}% |"
)
md.append("")

text = "\n".join(md) + "\n"
out = ab / "COMPARE_PI_EDGE600_BEFORE_AFTER.md"
out.write_text(text, encoding="utf-8")
print(text)
print(f"wrote {out}")
PY

echo "Done. Open: $OUT_AB/COMPARE_PI_EDGE600_BEFORE_AFTER.md"
