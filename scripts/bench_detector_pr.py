#!/usr/bin/env python3
"""P4: detector precision/recall proxy on person-present vs empty frames @ fixed input size.

Uses folder heuristics or a simple JSONL of {path, has_person:bool}.
Not a substitute for held-out passage scoring — component diagnostic only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gate.onnx_detector import load_detector_or_none  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input-size", type=int, default=320)
    ap.add_argument(
        "--labels",
        type=Path,
        required=True,
        help="JSONL lines: {\"path\": \"...\", \"has_person\": true/false}",
    )
    ap.add_argument("--score-threshold", type=float, default=0.4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    det = load_detector_or_none(
        args.model,
        score_threshold=args.score_threshold,
        input_size=args.input_size,
    )
    if det is None:
        print("ERROR: detector not loaded", file=sys.stderr)
        return 2

    rows = []
    for line in args.labels.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    if args.limit > 0:
        rows = rows[: args.limit]

    tp = fp = tn = fn = 0
    lat = []
    per = []
    for row in rows:
        path = Path(row["path"])
        has = bool(row["has_person"])
        jpeg = path.read_bytes()
        boxes = det.detect_jpeg(jpeg)
        pred = len(boxes) > 0
        ms = float(det.stats.last_ms or 0.0)
        lat.append(ms)
        if has and pred:
            tp += 1
        elif (not has) and pred:
            fp += 1
        elif (not has) and (not pred):
            tn += 1
        else:
            fn += 1
        per.append({"path": str(path), "has_person": has, "pred": pred, "n_boxes": len(boxes), "ms": ms})

    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    mean_ms = sum(lat) / len(lat) if lat else None
    summary = {
        "model": str(args.model),
        "input_size": args.input_size,
        "n": len(rows),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(prec, 4) if prec is not None else None,
        "recall": round(rec, 4) if rec is not None else None,
        "mean_ms": round(mean_ms, 3) if mean_ms is not None else None,
        "claim_level": "component_diagnostic_not_heldout_passage",
        "integer_ops_note": "Confirm ONNX graph has ConvInteger (not filename alone).",
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"summary": summary, "per_frame": per}, indent=2) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
