#!/usr/bin/env python3
"""A/B dataset-frame bench: Baseline B0 (BF16+F16) vs live Q4 — no camera.

Measures per frame:
  - wall_s (end-to-end describe)
  - preprocess_s (JPEG→request body, incl. base64)
  - network_s (HTTP send→recv)
  - prompt_tokens / completion_tokens (from llama usage/timings when present)
  - prompt_ms / predicted_ms / encode-ish timings when present
  - effective_fps = 1/wall_s
  - n_people, parse_ok, description text
  - optional field overlap vs attributes_v1.json ground truth

Example (on Pi, llama already loaded for that config):

  PYTHONPATH=src python3 scripts/ab_dataset_vlm_bench.py \\
    --config-id C_q4km_f16 --decoder q4_k_m --mmproj f16 \\
    --frames ~/data/chokepoint/frames/P1E_S1_C1 --limit 50 --vlm-max-edge 600

  # Then restart llama as BF16+F16 and:
  PYTHONPATH=src python3 scripts/ab_dataset_vlm_bench.py \\
    --config-id A_bf16_f16 --decoder bf16 --mmproj f16 \\
    --frames ~/data/chokepoint/frames/P1E_S1_C1 --limit 50 --vlm-max-edge 600

Outputs under results/ab_dataset_bench/:
  bench_table.csv, COMPARISON.md, runs/<config_id>/*.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_clothing_bridge import format_people, parse_people_json  # noqa: E402
from vlm_client import VLMClient  # noqa: E402

PROMPT = (REPO / "configs" / "prompts" / "b0_people_v1.txt").read_text(encoding="utf-8")
LIVE_SUFFIX = "\nOutput the JSON object only. Do not write explanations or <think> blocks."
DEFAULT_OUT = REPO / "results" / "ab_dataset_bench"
CSV_FIELDS = [
    "config_id",
    "decoder",
    "mmproj",
    "frame",
    "send_wh",
    "jpeg_bytes",
    "wall_s",
    "preprocess_s",
    "network_s",
    "effective_fps",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_ms",
    "predicted_ms",
    "predicted_n",
    "n_people",
    "parse_ok",
    "description",
    "gt_fields_ok",
    "gt_fields_total",
    "gt_accuracy",
    "error",
    "finished_at",
]


def now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def resize_jpeg(jpeg: bytes, max_long_edge: int) -> tuple[bytes, tuple[int, int]]:
    """Fit long edge to target (upscale or downscale)."""
    from vlm_image_prep import fit_long_edge_jpeg

    return fit_long_edge_jpeg(jpeg, max_long_edge)


def list_frames(folder: Path, limit: int, stride: int) -> list[Path]:
    files = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}],
        key=lambda p: p.name,
    )
    return files[:: max(1, stride)][:limit]


def extract_usage(response: dict[str, Any] | None) -> dict[str, float | int | None]:
    out: dict[str, float | int | None] = {
        "prompt_tokens": None,
        "completion_tokens": None,
        "total_tokens": None,
        "prompt_ms": None,
        "predicted_ms": None,
        "predicted_n": None,
    }
    if not response:
        return out
    usage = response.get("usage") or {}
    if isinstance(usage, dict):
        out["prompt_tokens"] = usage.get("prompt_tokens")
        out["completion_tokens"] = usage.get("completion_tokens")
        out["total_tokens"] = usage.get("total_tokens")
        if out["total_tokens"] is None and out["prompt_tokens"] is not None:
            ct = out["completion_tokens"] or 0
            try:
                out["total_tokens"] = int(out["prompt_tokens"]) + int(ct)
            except (TypeError, ValueError):
                pass

    timings = response.get("timings") or {}
    if isinstance(timings, dict):
        out["prompt_ms"] = timings.get("prompt_ms")
        out["predicted_ms"] = timings.get("predicted_ms")
        out["predicted_n"] = timings.get("predicted_n")
        if out["prompt_tokens"] is None and timings.get("prompt_n") is not None:
            out["prompt_tokens"] = timings.get("prompt_n")
        if out["completion_tokens"] is None and timings.get("predicted_n") is not None:
            out["completion_tokens"] = timings.get("predicted_n")
    # also check choices[0].timings
    try:
        t2 = response["choices"][0].get("timings") or {}
        if isinstance(t2, dict):
            out["prompt_ms"] = out["prompt_ms"] if out["prompt_ms"] is not None else t2.get("prompt_ms")
            out["predicted_ms"] = (
                out["predicted_ms"] if out["predicted_ms"] is not None else t2.get("predicted_ms")
            )
            out["predicted_n"] = (
                out["predicted_n"] if out["predicted_n"] is not None else t2.get("predicted_n")
            )
    except (KeyError, IndexError, TypeError):
        pass
    return out


def load_gt_for_recording(recording: str) -> dict[int, dict[str, str]]:
    """Map frame_index → attributes from attributes_v1 evidence (best-effort)."""
    path = REPO / "data/manifests/clothing/attributes_v1.json"
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    by_frame: dict[int, dict[str, str]] = {}
    for key in data.get("keys") or []:
        attrs = key.get("attributes") or {}
        evidence = key.get("evidence_by_field") or {}
        for field, refs in evidence.items():
            for ref in refs or []:
                if ref.get("recording") != recording:
                    continue
                try:
                    fi = int(ref["frame"])
                except (KeyError, TypeError, ValueError):
                    continue
                by_frame.setdefault(fi, {})
                if field in attrs:
                    by_frame[fi][field] = str(attrs[field])
    return by_frame


def frame_index(name: str) -> int | None:
    stem = Path(name).stem
    try:
        return int(stem)
    except ValueError:
        return None


def score_vs_gt(people: list[dict], gt: dict[str, str]) -> tuple[int, int]:
    if not people or not gt:
        return 0, 0
    p0 = people[0]
    ok = 0
    total = 0
    for field, want in gt.items():
        total += 1
        got = p0.get(field)
        if got is None:
            continue
        if str(got).strip().lower() == str(want).strip().lower():
            ok += 1
    return ok, total


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def write_comparison(out_dir: Path, rows: list[dict]) -> None:
    path = out_dir / "COMPARISON.md"
    lines = [
        "# Dataset A/B VLM bench — B0 BF16 vs Q4",
        "",
        f"Updated: {now_iso()}",
        "",
        "Camera was **not** used. Same folder frames for each config.",
        "",
        "## Per-frame",
        "",
        "| Config | Frame | Wall s | FPS | Pre s | Net s | Prompt tok | Compl tok | People | Parse | Desc | GT acc |",
        "|--------|-------|--------|-----|-------|-------|------------|-----------|--------|-------|------|--------|",
    ]
    for r in rows:
        desc = (str(r.get("description") or "")[:60]).replace("|", "/")
        gt = r.get("gt_accuracy")
        lines.append(
            f"| {r.get('config_id')} | {r.get('frame')} | {r.get('wall_s')} | {r.get('effective_fps')} | "
            f"{r.get('preprocess_s')} | {r.get('network_s')} | {r.get('prompt_tokens')} | "
            f"{r.get('completion_tokens')} | {r.get('n_people')} | {r.get('parse_ok')} | {desc} | {gt} |"
        )

    lines += ["", "## Summary by config", "", "| Config | N | Mean wall s | Mean FPS | Mean prompt tok | Mean compl tok | Parse rate | Mean GT acc |", "|--------|---|-------------|----------|-----------------|----------------|------------|-------------|"]

    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(str(r.get("config_id")), []).append(r)

    def nums(vals: list, key: str) -> list[float]:
        out = []
        for v in vals:
            try:
                if v.get(key) in ("", None):
                    continue
                out.append(float(v[key]))
            except (TypeError, ValueError):
                continue
        return out

    for cfg, vals in sorted(by.items()):
        walls = nums(vals, "wall_s")
        fps = nums(vals, "effective_fps")
        pt = nums(vals, "prompt_tokens")
        ct = nums(vals, "completion_tokens")
        parses = [1.0 if str(v.get("parse_ok")).lower() in {"1", "true"} else 0.0 for v in vals]
        gts = nums(vals, "gt_accuracy")
        def mean(xs: list[float]) -> str:
            return f"{sum(xs)/len(xs):.2f}" if xs else "—"
        lines.append(
            f"| {cfg} | {len(vals)} | {mean(walls)} | {mean(fps)} | {mean(pt)} | {mean(ct)} | "
            f"{mean(parses)} | {mean(gts)} |"
        )
    lines += [
        "",
        "## How to read",
        "",
        "- **wall_s**: full describe latency (prep + network + model).",
        "- **preprocess_s**: time to build request (resize already done; mostly base64).",
        "- **network_s**: HTTP round-trip including model compute on server.",
        "- **effective_fps**: `1/wall_s` (not camera FPS — still-image throughput).",
        "- **tokens**: from llama `usage` / `timings` when exposed.",
        "- **GT acc**: fraction of labelled attribute fields matching `attributes_v1.json` when that frame has evidence.",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-id", required=True)
    ap.add_argument("--decoder", default="")
    ap.add_argument("--mmproj", default="")
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--vlm-max-edge", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--recording", default="P1E_S1_C1", help="for GT lookup in attributes_v1")
    args = ap.parse_args()

    folder = args.frames.expanduser().resolve()
    if not folder.is_dir():
        print(f"ERROR: missing frames dir {folder}", file=sys.stderr)
        return 1
    frames = list_frames(folder, args.limit, args.stride)
    if not frames:
        print("ERROR: no frames", file=sys.stderr)
        return 1

    out_dir = args.out.expanduser().resolve()
    run_dir = out_dir / "runs" / args.config_id
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "bench_table.csv"
    gt_map = load_gt_for_recording(args.recording)

    prompt = PROMPT if "Output the JSON object only" in PROMPT else (PROMPT.rstrip() + LIVE_SUFFIX)
    client = VLMClient(
        args.vlm_url.rstrip("/"),
        prompt,
        args.max_tokens,
        args.timeout_s,
        chat_template_kwargs={"enable_thinking": False},
    )

    meta = {
        "config_id": args.config_id,
        "decoder": args.decoder,
        "mmproj": args.mmproj,
        "frames_dir": str(folder),
        "n_frames": len(frames),
        "vlm_max_edge": args.vlm_max_edge,
        "vlm_url": args.vlm_url,
        "started_at": now_iso(),
        "note": "dataset stills — not camera; not a B0 tip change",
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))

    for i, path in enumerate(frames, 1):
        raw = path.read_bytes()
        jpeg, dims = resize_jpeg(raw, args.vlm_max_edge)
        print(f"[{args.config_id}] {i}/{len(frames)} {path.name} → send {dims[0]}x{dims[1]} ({len(jpeg)} B)")
        t0 = time.monotonic()
        result = client.describe(jpeg)
        wall = time.monotonic() - t0
        preprocess_s = float(result.get("preprocess_s") or 0.0)
        # network includes model time on server
        t_send = float(result.get("t_send_mono") or t0)
        t_recv = float(result.get("t_recv_mono") or (t0 + wall))
        network_s = max(0.0, t_recv - t_send)
        err = result.get("error") or ""
        response = result.get("response")
        text = ""
        if response:
            try:
                text = response["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                text = json.dumps(response)[:2000]
        if err:
            text = f"error: {err}"
        people = parse_people_json(text) if text and not str(text).startswith("error:") else []
        usage = extract_usage(response if isinstance(response, dict) else None)
        fi = frame_index(path.name)
        gt = gt_map.get(fi or -1, {})
        gt_ok, gt_total = score_vs_gt(people, gt)
        gt_acc = (gt_ok / gt_total) if gt_total else ""
        desc = format_people(people) if people else (text[:180] if text else "empty")
        desc_csv = " ".join(str(desc).split())  # one line for CSV
        row = {
            "config_id": args.config_id,
            "decoder": args.decoder,
            "mmproj": args.mmproj,
            "frame": path.name,
            "send_wh": f"{dims[0]}x{dims[1]}",
            "jpeg_bytes": len(jpeg),
            "wall_s": round(wall, 3),
            "preprocess_s": round(preprocess_s, 3),
            "network_s": round(network_s, 3),
            "effective_fps": round((1.0 / wall) if wall > 0 else 0.0, 4),
            "prompt_tokens": usage["prompt_tokens"] if usage["prompt_tokens"] is not None else "",
            "completion_tokens": usage["completion_tokens"] if usage["completion_tokens"] is not None else "",
            "total_tokens": usage["total_tokens"] if usage["total_tokens"] is not None else "",
            "prompt_ms": usage["prompt_ms"] if usage["prompt_ms"] is not None else "",
            "predicted_ms": usage["predicted_ms"] if usage["predicted_ms"] is not None else "",
            "predicted_n": usage["predicted_n"] if usage["predicted_n"] is not None else "",
            "n_people": len(people),
            "parse_ok": bool(people),
            "description": desc_csv,
            "gt_fields_ok": gt_ok,
            "gt_fields_total": gt_total,
            "gt_accuracy": round(float(gt_acc), 3) if gt_acc != "" else "",
            "error": err,
            "finished_at": now_iso(),
        }
        detail = {**row, "people": people, "raw_preview": (text or "")[:2500], "usage_raw": usage}
        (run_dir / f"{path.stem}_result.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
        append_csv(csv_path, row)
        print(
            f"  wall={row['wall_s']}s fps={row['effective_fps']} "
            f"tok={row['prompt_tokens']}/{row['completion_tokens']} "
            f"people={row['n_people']} gt={row['gt_accuracy']} | {desc[:100]}"
        )

    # reload all rows for comparison md
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8"))) if csv_path.is_file() else []
    write_comparison(out_dir, rows)
    print(f"CSV: {csv_path}")
    print(f"MD:  {out_dir / 'COMPARISON.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
