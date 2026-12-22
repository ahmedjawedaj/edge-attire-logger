#!/usr/bin/env python3
"""Part A harness: extract doorway-passage frames from a video → frame-pass inbox.

While you finish the video, this script is ready. When the file lands:

  # Extract every Nth frame into results/live_dashboard/inbox/ (gate must be running)
  PYTHONPATH=src python3 scripts/run_part_a_frame_video.py \\
    --video /path/to/passage.mp4 --every-n 15 --limit 40

  # Or dry-run: write JPEGs under --frames-dir without touching the live inbox
  PYTHONPATH=src python3 scripts/run_part_a_frame_video.py \\
    --video /path/to/passage.mp4 --frames-dir /tmp/reid_demo_frames --every-n 10

Expect (with gate + VLM up):
  1) First sighting → VLM describe → person card in people.json + SQLite
  2) Return within TTL (default 20 min), same clothes → already available (no VLM)
  3) Clothing change → new VLM describe on same or new person id
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "results" / "live_dashboard"


def extract_frames(
    video: Path,
    *,
    every_n: int,
    limit: int,
    dest: Path,
    prefix: str = "parta",
) -> list[Path]:
    """Extract JPEG frames with OpenCV (preferred) or ffmpeg CLI."""
    dest.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    try:
        import cv2  # type: ignore
    except ImportError:
        cv2 = None

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f"cannot open video: {video}")
        idx = 0
        kept = 0
        while kept < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % max(1, every_n) == 0:
                path = dest / f"{prefix}_{kept:04d}.jpg"
                cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                written.append(path)
                kept += 1
            idx += 1
        cap.release()
        return written

    # ffmpeg fallback
    import subprocess

    pattern = str(dest / f"{prefix}_%04d.jpg")
    # select every Nth frame via fps filter approximation: fps = source_fps/N is hard;
    # use select='not(mod(n\,N))'
    vf = f"select=not(mod(n\\,{max(1, every_n)})),setpts=N/TB"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video),
        "-vf",
        vf,
        "-frames:v",
        str(limit),
        "-q:v",
        "3",
        pattern,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    written = sorted(dest.glob(f"{prefix}_*.jpg"))[:limit]
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Part A: video → frame-pass inbox")
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="live_dashboard root")
    ap.add_argument(
        "--frames-dir",
        type=Path,
        default=None,
        help="write frames here instead of inbox (dry extract)",
    )
    ap.add_argument("--every-n", type=int, default=15, help="keep every Nth video frame")
    ap.add_argument("--limit", type=int, default=40, help="max frames to extract")
    ap.add_argument(
        "--pace-s",
        type=float,
        default=0.0,
        help="if >0 and writing to inbox, sleep between drops so gate can drain",
    )
    ap.add_argument("--prefix", default="parta")
    args = ap.parse_args(argv)

    if not args.video.is_file():
        print(f"ERROR: video not found: {args.video}", file=sys.stderr)
        return 2

    inbox = args.out / "inbox"
    dest = args.frames_dir or (args.out / "_part_a_extract")
    print(f"extracting from {args.video} → {dest} (every {args.every_n}, limit {args.limit})")
    frames = extract_frames(
        args.video,
        every_n=args.every_n,
        limit=args.limit,
        dest=dest,
        prefix=args.prefix,
    )
    print(f"extracted {len(frames)} frames")

    if args.frames_dir is not None and args.frames_dir == dest:
        print("dry extract only — not copying to inbox")
        return 0

    inbox.mkdir(parents=True, exist_ok=True)
    for i, src in enumerate(frames):
        target = inbox / src.name
        shutil.copy2(src, target)
        print(f"inbox ← {target.name}")
        if args.pace_s > 0:
            time.sleep(args.pace_s)
    print(
        f"done: {len(frames)} frames queued in {inbox}\n"
        "Watch dashboard People/Re-ID: first pass = describe, return = already available."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
