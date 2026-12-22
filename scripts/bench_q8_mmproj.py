#!/usr/bin/env python3
"""Task 7 — vision < F16: compare F16 vs Q8 mmproj on the same frames (decoder fixed).

Does not start llama-server for you. Point --vlm-url at an already-loaded server.

Typical Pi workflow:
  1) Start llama with BF16/Q4 decoder + mmproj-F16 → run this script --tag f16
  2) Restart llama with same decoder + mmproj-Q8 → run --tag q8
  3) make show-q8-mmproj

  PYTHONPATH=src python3 scripts/bench_q8_mmproj.py \\
    --vlm-url http://127.0.0.1:8080 \\
    --frames \"$HOME/Desktop/EdgeLog content/frames/P1E_S1_C1\" \\
    --limit 5 --tag f16 --decoder q4_k_m --mmproj f16
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_clothing_bridge import describe_with_vlm  # noqa: E402

PROMPT = (REPO / "configs" / "prompts" / "b0_people_v1.txt").read_text(encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-url", required=True)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--tag", required=True, help="e.g. f16 or q8")
    ap.add_argument("--decoder", default="q4_k_m")
    ap.add_argument("--mmproj", default="f16")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--edge", type=int, default=960)
    ap.add_argument("--out-root", type=Path, default=REPO / "results" / "quant_mmproj")
    args = ap.parse_args()

    files = sorted(args.frames.glob("*.jpg"))[: args.limit]
    if not files:
        print("no frames", file=sys.stderr)
        return 2

    from io import BytesIO
    from PIL import Image

    def resize(jpeg: bytes) -> bytes:
        img = Image.open(BytesIO(jpeg)).convert("RGB")
        w, h = img.size
        long = max(w, h)
        if long <= args.edge:
            return jpeg
        s = args.edge / float(long)
        out = img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)
        buf = BytesIO()
        out.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{args.tag}"
    out = args.out_root / run_id
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in files:
        raw = resize(p.read_bytes())
        t0 = time.perf_counter()
        people, text = describe_with_vlm(
            raw,
            prompt=PROMPT,
            server=args.vlm_url.rstrip("/"),
            max_tokens=args.max_tokens,
            timeout_s=1800.0,
            enable_thinking=False,
        )
        wall = time.perf_counter() - t0
        rows.append(
            {
                "frame": p.name,
                "tag": args.tag,
                "decoder": args.decoder,
                "mmproj": args.mmproj,
                "wall_s": round(wall, 3),
                "n_people": len(people),
                "raw_len": len(text or ""),
            }
        )
        print(p.name, f"{wall:.1f}s", f"people={len(people)}")

    with (out / "bench.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    walls = [r["wall_s"] for r in rows]
    summary = {
        "tag": args.tag,
        "decoder": args.decoder,
        "mmproj": args.mmproj,
        "n": len(rows),
        "mean_wall_s": sum(walls) / len(walls),
        "total_wall_s": sum(walls),
        "claim": "Task7 vision sensitivity — compare f16 vs q8 tags on same frames/decoder",
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "SUMMARY.md").write_text(
        "# mmproj bench\n\n" + "\n".join(f"- **{k}**: {v}" for k, v in summary.items()) + "\n"
    )
    print(json.dumps(summary, indent=2))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
