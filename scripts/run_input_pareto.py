#!/usr/bin/env python3
"""Task 6: long-edge ladder on person crops vs full frame (tokens proxy + optional VLM).

Without --vlm-url this only measures JPEG bytes / pixel counts / resize cost
(no model). With --vlm-url it can call describe (Pi). Always writes a new run dir.

  PYTHONPATH=src python3 scripts/run_input_pareto.py \
    --frames "$HOME/Desktop/EdgeLog content/frames/P1E_S1_C1" \
    --limit 5 --edges 960,720,640,512,384

  make show-input-pareto   # reprint latest SUMMARY
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from PIL import Image  # noqa: E402


def long_edge_resize(jpeg: bytes, edge: int) -> tuple[bytes, int, int]:
    img = Image.open(BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    scale = edge / float(max(w, h))
    if scale < 1.0:
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    nw, nh = img.size
    return buf.getvalue(), nw, nh


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=10)
    # Tip live path uses 600; include it in the ladder (≥4 edges for P4).
    ap.add_argument("--edges", default="960,720,600,512,384")
    ap.add_argument("--variant", choices=("full", "crop"), default="full",
                    help="crop uses HOG/ONNX presence box when available")
    ap.add_argument("--onnx-model", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, default=REPO / "results" / "input_pareto")
    args = ap.parse_args()

    edges = [int(x) for x in args.edges.split(",") if x.strip()]
    files = sorted(args.frames.glob("*.jpg"))[: args.limit]
    if not files:
        print("no frames", file=sys.stderr)
        return 2

    detector = None
    if args.variant == "crop":
        from gate.onnx_detector import load_detector_or_none
        from gate.presence import PresenceBox, crop_presence_jpeg, evaluate_presence

        detector = load_detector_or_none(args.onnx_model, repo_root=REPO)

    def prepare_source(jpeg: bytes) -> bytes:
        if args.variant != "crop":
            return jpeg
        from gate.presence import PresenceBox, crop_presence_jpeg, evaluate_presence

        if detector is not None:
            dets = detector.detect_jpeg(jpeg)
            if dets:
                d = max(dets, key=lambda x: (x.y1 - x.y0))
                from PIL import Image
                from io import BytesIO as _B

                ow, oh = Image.open(_B(jpeg)).size
                box = PresenceBox(
                    int(d.x0), int(d.y0), int(d.x1), int(d.y1),
                    ow, oh,
                    ((d.x1 - d.x0) * (d.y1 - d.y0)) / max(1, ow * oh),
                    (d.y1 - d.y0) / max(1, oh),
                    (d.x1 - d.x0) / max(1, ow),
                    False,
                    "onnx",
                )
                cropped, _ = crop_presence_jpeg(jpeg, box)
                return cropped
        pr = evaluate_presence(jpeg, background=None, prefer_hog=True)
        if pr.ok and pr.box is not None:
            cropped, _ = crop_presence_jpeg(jpeg, pr.box)
            return cropped
        return jpeg

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{args.variant}"
    out = args.out_root / run_id
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in files:
        raw = prepare_source(p.read_bytes())
        for edge in edges:
            t0 = time.perf_counter()
            blob, w, h = long_edge_resize(raw, edge)
            ms = (time.perf_counter() - t0) * 1000.0
            # Proxy for image tokens ~ proportional to pixels (Qwen scales with pixels)
            pixels = w * h
            rows.append(
                {
                    "frame": p.name,
                    "variant": args.variant,
                    "long_edge": edge,
                    "width": w,
                    "height": h,
                    "aspect": round(w / max(1, h), 4),
                    "jpeg_bytes": len(blob),
                    "pixels": pixels,
                    "resize_ms": round(ms, 3),
                    "token_proxy": pixels,  # replace with real usage when --vlm-url wired
                }
            )

    csv_path = out / "pareto_rows.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate by edge
    by = {}
    for r in rows:
        by.setdefault(r["long_edge"], []).append(r)
    summary = []
    for edge, rs in sorted(by.items(), reverse=True):
        summary.append(
            {
                "long_edge": edge,
                "mean_pixels": sum(x["pixels"] for x in rs) / len(rs),
                "mean_jpeg_bytes": sum(x["jpeg_bytes"] for x in rs) / len(rs),
                "mean_resize_ms": sum(x["resize_ms"] for x in rs) / len(rs),
                "n": len(rs),
            }
        )
    (out / "summary.json").write_text(json.dumps({"variant": args.variant, "by_edge": summary}, indent=2))
    md = ["# Input Pareto (resize proxy — no VLM in this run)", ""]
    md.append("| long_edge | mean_pixels | mean_jpeg_bytes | mean_resize_ms |")
    md.append("|---:|---:|---:|---:|")
    for s in summary:
        md.append(
            f"| {s['long_edge']} | {s['mean_pixels']:.0f} | {s['mean_jpeg_bytes']:.0f} | {s['mean_resize_ms']:.2f} |"
        )
    md.append("")
    md.append("Next: add --vlm-url for real prompt/completion tokens + attribute accuracy.")
    (out / "SUMMARY.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
