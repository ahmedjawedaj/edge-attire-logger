#!/usr/bin/env python3
"""Send a folder of JPEGs to a running llama-server (live Q4 path, not B0) and print/dashboard results.

Example (laptop → Pi Q4 on :8080; dashboard on :8090 reading same out dir OR Pi dashboard):

  PYTHONPATH=src python3 scripts/vlm_frame_folder_probe.py \\
    --frames data/frames/P1E_S1_C1 \\
    --limit 50 --vlm-url http://10.42.0.94:8080 --vlm-max-edge 960 \\
    --out results/live_dashboard
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from live_clothing_bridge import (  # noqa: E402
    append_event,
    describe_with_vlm,
    finish_describe,
    format_people,
    save_frame,
    ClothingEvent,
    now_iso,
)

PROMPT = (REPO / "configs" / "prompts" / "b0_people_v1.txt").read_text(encoding="utf-8")


def resize_jpeg(jpeg: bytes, max_long_edge: int) -> tuple[bytes, tuple[int, int]]:
    from PIL import Image

    with Image.open(BytesIO(jpeg)) as img:
        img = img.convert("RGB")
        w, h = img.size
        long_edge = max(w, h)
        if max_long_edge <= 0 or long_edge <= max_long_edge:
            return jpeg, (w, h)
        scale = max_long_edge / float(long_edge)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        out = img.resize((nw, nh), Image.Resampling.LANCZOS)
        buf = BytesIO()
        out.save(buf, format="JPEG", quality=90, optimize=True)
        return buf.getvalue(), (nw, nh)


def list_frames(folder: Path, limit: int, stride: int) -> list[Path]:
    files = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}],
        key=lambda p: p.name,
    )
    files = files[:: max(1, stride)]
    return files[:limit]


def main() -> int:
    ap = argparse.ArgumentParser(description="Probe VLM on a folder of frames (Q4 live, not B0).")
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth frame after sort")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--vlm-max-edge", type=int, default=960)
    ap.add_argument("--vlm-max-tokens", type=int, default=384)
    ap.add_argument("--vlm-timeout", type=float, default=600.0)
    ap.add_argument(
        "--out",
        type=Path,
        default=REPO / "results" / "live_dashboard",
        help="dashboard events/frame dir",
    )
    ap.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="write JSONL summary (default: <out>/folder_probe_summary.jsonl)",
    )
    args = ap.parse_args()

    folder = args.frames.expanduser().resolve()
    if not folder.is_dir():
        print(f"ERROR: frames folder not found: {folder}", file=sys.stderr)
        return 1

    frames = list_frames(folder, args.limit, args.stride)
    if not frames:
        print(f"ERROR: no images in {folder}", file=sys.stderr)
        return 1

    out_dir = args.out.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = (args.summary or (out_dir / "folder_probe_summary.jsonl")).resolve()

    print(f"Model path: LIVE describe via {args.vlm_url} (Q4 expected — not B0 BF16)")
    print(f"Frames:     {folder}  count={len(frames)}  max_edge={args.vlm_max_edge}")
    print(f"Dashboard:  {out_dir}  (events.jsonl + frame.jpg)")
    print(f"Summary:    {summary_path}")
    print()

    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="event",
            detail=(
                f"Folder probe started: {len(frames)} frames from {folder.name} "
                f"→ VLM {args.vlm_url} (live Q4 path, not B0)."
            ),
        ),
        out_dir,
    )

    with summary_path.open("w", encoding="utf-8") as summary_f:
        for i, path in enumerate(frames, 1):
            raw = path.read_bytes()
            jpeg, dims = resize_jpeg(raw, args.vlm_max_edge)
            save_frame(jpeg, out_dir)
            append_event(
                ClothingEvent(
                    time=now_iso(),
                    kind="system",
                    status="event",
                    detail=f"[{i}/{len(frames)}] Describing {path.name} ({dims[0]}x{dims[1]})…",
                ),
                out_dir,
            )
            print(f"[{i}/{len(frames)}] {path.name} → VLM {dims[0]}x{dims[1]} …", flush=True)
            t0 = time.monotonic()

            def _describe(j: bytes, _jpeg=jpeg):
                return describe_with_vlm(
                    _jpeg,
                    prompt=PROMPT,
                    server=args.vlm_url.rstrip("/"),
                    max_tokens=args.vlm_max_tokens,
                    timeout_s=args.vlm_timeout,
                    enable_thinking=False,
                )

            try:
                event = finish_describe(jpeg, describe=_describe, out_dir=out_dir)
                wall = time.monotonic() - t0
                people = event.people or []
                print(
                    f"    wall={wall:.1f}s  people={len(people)}  {event.detail[:200]}",
                    flush=True,
                )
                if people:
                    print(f"    formatted: {format_people(people)}", flush=True)
                row = {
                    "i": i,
                    "frame": path.name,
                    "dims": list(dims),
                    "wall_s": round(wall, 2),
                    "n_people": len(people),
                    "detail": event.detail,
                    "people": people,
                    "status": event.status,
                }
            except Exception as exc:  # noqa: BLE001
                wall = time.monotonic() - t0
                msg = f"ERROR on {path.name}: {exc}"
                print(f"    {msg}", flush=True)
                append_event(
                    ClothingEvent(
                        time=now_iso(),
                        kind="system",
                        status="event",
                        detail=msg,
                    ),
                    out_dir,
                )
                row = {
                    "i": i,
                    "frame": path.name,
                    "dims": list(dims),
                    "wall_s": round(wall, 2),
                    "n_people": 0,
                    "detail": msg,
                    "people": [],
                    "status": "error",
                }
            summary_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            summary_f.flush()

    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="event",
            detail=f"Folder probe finished ({len(frames)} frames). See {summary_path.name}.",
        ),
        out_dir,
    )
    print()
    print(f"Done. Summary: {summary_path}")
    print(f"Dashboard out: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
