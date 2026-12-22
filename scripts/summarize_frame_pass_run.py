#!/usr/bin/env python3
"""Summarize Frame-pass live run → markdown (stack + per-component means).

  PYTHONPATH=src python3 scripts/summarize_frame_pass_run.py \\
    --out-dir results/live_dashboard \\
    --report ~/Desktop/EdgeLog_FramePass_Live_Stats.md
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _mean(xs: list[float]) -> float | None:
    return round(st.mean(xs), 3) if xs else None


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _cmd(cmd: list[str]) -> str:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        return (p.stdout or p.stderr or "").strip().splitlines()[0][:120] if (p.stdout or p.stderr) else "n/a"
    except Exception:  # noqa: BLE001
        return "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "results" / "live_dashboard")
    ap.add_argument(
        "--report",
        type=Path,
        default=None,
        help="markdown report path (default: results/live_dashboard/FRAME_PASS_STATS.md)",
    )
    ap.add_argument("--desktop-copy", type=Path, default=None)
    args = ap.parse_args()
    out = args.out_dir
    report = args.report or (out / "FRAME_PASS_STATS.md")

    stats = {}
    sp = out / "pipeline_stats.json"
    if sp.is_file():
        stats = json.loads(sp.read_text(encoding="utf-8"))

    vlm_rows = _load_jsonl(out / "vlm_calls.jsonl")
    events = _load_jsonl(out / "events.jsonl")
    det = stats.get("detector_stats") or {}
    pipe = stats.get("pipeline") or {}

    walls = [float(r["wall_s"]) for r in vlm_rows if r.get("wall_s") is not None]
    prompt_ms = [float(r["prompt_ms"]) for r in vlm_rows if r.get("prompt_ms") is not None]
    pred_ms = [float(r["predicted_ms"]) for r in vlm_rows if r.get("predicted_ms") is not None]
    prompt_tok = [int(r["prompt_tokens"]) for r in vlm_rows if r.get("prompt_tokens") is not None]
    comp_tok = [int(r["completion_tokens"]) for r in vlm_rows if r.get("completion_tokens") is not None]
    total_tok = [int(r["total_tokens"]) for r in vlm_rows if r.get("total_tokens") is not None]
    tok_gen = [float(r["tok_s_gen"]) for r in vlm_rows if r.get("tok_s_gen") is not None]
    tok_wall = [float(r["tok_s_wall"]) for r in vlm_rows if r.get("tok_s_wall") is not None]
    e2e = [float(r["e2e_job_s"]) for r in vlm_rows if r.get("e2e_job_s") is not None]
    n_people = [int(r.get("n_people_parsed") or 0) for r in vlm_rows]
    posted = sum(1 for e in events if e.get("kind") == "description" and e.get("status") == "posted")
    empty = sum(1 for r in vlm_rows if int(r.get("n_people_parsed") or 0) == 0)

    det_name = stats.get("detector_name") or "unknown"
    onnx_path = ""
    for line in (out.parent.parent / "models" / "detectors").glob("yolov8n*.onnx") if False else []:
        pass
    # Prefer explicit tip from env file written by start script if present
    tip_note = Path.home() / "logs" / "frame_pass" / "gate.log"
    if tip_note.is_file():
        for ln in tip_note.read_text(encoding="utf-8", errors="ignore").splitlines()[:40]:
            if "ONNX detector ready" in ln or "detector=" in ln:
                onnx_path = ln.strip()
                break

    llama_ver = _cmd([str(Path.home() / "a2/third_party/llama.cpp/build/bin/llama-server"), "--version"])
    ort_ver = _cmd([sys.executable, "-c", "import onnxruntime as o; print(o.__version__)"])
    cv_ver = _cmd([sys.executable, "-c", "import cv2; print(cv2.__version__)"])

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines = [
        f"# EdgeLog Frame-pass live stats",
        f"",
        f"Generated: **{stamp}**  ",
        f"Host: `{_cmd(['hostname'])}`  ",
        f"Repo HEAD: `{_cmd(['git', '-C', str(REPO), 'log', '-1', '--oneline'])}`  ",
        f"Live dir: `{out}`",
        f"",
        f"## Stack / versions",
        f"",
        f"| Component | Name / version | Notes |",
        f"|-----------|----------------|-------|",
        f"| Host | Raspberry Pi 5 (`{_cmd(['uname', '-m'])}`) | edge device |",
        f"| VLM runtime | llama-server / llama.cpp | `{llama_ver}` |",
        f"| VLM weights | Qwen3.5-2B `qwen3.5-2b-q4_k_m.gguf` | Q4_K_M decoder |",
        f"| Vision projector | `mmproj-qwen3.5-2b-f16.gguf` | F16 |",
        f"| Prompt | `configs/prompts/b0_people_v1.txt` | clothing JSON schema |",
        f"| VLM input | long-edge **600** | fit up/down |",
        f"| Detector | `{det_name}` | ORT `{ort_ver}`; `{onnx_path or 'see gate log'}` |",
        f"| Tracker | `MockTracker` IoU **0.3** | OpenCV `{cv_ver}` |",
        f"| Re-id | IdentityStore HSV+RGB 120-d thr **0.85** + SQLite | R2 |",
        f"| Queue | bounded keep-best-per-track (8) | |",
        f"| Sample rate | {stats.get('sample_fps', '—')} FPS | doorway tip |",
        f"",
        f"## Means (this session)",
        f"",
        f"| Metric | Mean | n | Definition |",
        f"|--------|------|---|------------|",
        f"| Detector latency (ms) | {det.get('mean_ms', '—')} | {det.get('n_calls', 0)} | ONNX person detect wall |",
        f"| Detector last (ms) | {det.get('last_ms', '—')} | | under_budget_last={det.get('under_budget_last')} |",
        f"| Motion (pipeline) | {(pipe.get('motion_ms') or pipe.get('mean_motion_ms') or '—')} | | if present in snapshot |",
        f"| VLM prompt_ms | {_mean(prompt_ms)} | {len(prompt_ms)} | llama encode/prefill |",
        f"| VLM predicted_ms | {_mean(pred_ms)} | {len(pred_ms)} | llama decode |",
        f"| VLM wall_s | {_mean(walls)} | {len(walls)} | client send→recv |",
        f"| tok/s (gen, predicted_ms) | {_mean(tok_gen)} | {len(tok_gen)} | completion_tokens / predicted_s |",
        f"| tok/s (wall) | {_mean(tok_wall)} | {len(tok_wall)} | completion_tokens / wall_s |",
        f"| prompt_tokens | {_mean([float(x) for x in prompt_tok])} | {len(prompt_tok)} | |",
        f"| completion_tokens | {_mean([float(x) for x in comp_tok])} | {len(comp_tok)} | |",
        f"| total_tokens | {_mean([float(x) for x in total_tok])} | {len(total_tok)} | prompt+completion |",
        f"| **E2E describe job (s)** | **{_mean(e2e)}** | {len(e2e)} | one Frame-pass / queue job end-to-end |",
        f"| People parsed / call | {_mean([float(x) for x in n_people])} | {len(n_people)} | JSON people[] length |",
        f"| Descriptions posted | {posted} | events | kind=description status=posted |",
        f"| Empty people[] calls | {empty} | vlm_calls | accuracy proxy (miss/empty) |",
        f"",
        f"### Accuracy note",
        f"",
        f"- Live Frame-pass has no automatic clothing GT; use **posted vs empty** and spot-check descriptions.",
        f"- Detector recall proxy on labeled stills: re-run `bench_detector_onnx.py` / `compare_gate_vs_baseline.py` with skip=600.",
        f"",
        f"## Per-call VLM log",
        f"",
    ]
    if not vlm_rows:
        lines.append("_No `vlm_calls.jsonl` yet — upload a frame after gate+VLM are running._")
    else:
        lines.append("| time | mode | wall_s | prompt_tok | comp_tok | tok/s_gen | e2e_s | people |")
        lines.append("|------|------|--------|------------|----------|-----------|-------|--------|")
        for r in vlm_rows[-30:]:
            lines.append(
                f"| {r.get('time','')} | {r.get('mode','')} | {r.get('wall_s','')} | "
                f"{r.get('prompt_tokens','')} | {r.get('completion_tokens','')} | "
                f"{r.get('tok_s_gen','')} | {r.get('e2e_job_s','')} | {r.get('n_people_parsed','')} |"
            )

    lines.extend(
        [
            "",
            "## How to refresh after more uploads",
            "",
            "```bash",
            "cd ~/edgelog && source .venv/bin/activate",
            "PYTHONPATH=src python3 scripts/summarize_frame_pass_run.py \\",
            "  --report results/live_dashboard/FRAME_PASS_STATS.md",
            "# copy to laptop Desktop:",
            "# scp <user>@<pi-host>.local:~/edgelog/results/live_dashboard/FRAME_PASS_STATS.md ~/Desktop/",
            "```",
            "",
        ]
    )
    text = "\n".join(lines) + "\n"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    print(f"wrote {report}")
    if args.desktop_copy:
        args.desktop_copy.parent.mkdir(parents=True, exist_ok=True)
        args.desktop_copy.write_text(text, encoding="utf-8")
        print(f"wrote {args.desktop_copy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
