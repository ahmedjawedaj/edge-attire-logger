#!/usr/bin/env python3
"""Build an MP4 from P1E frame ranges (demo / Part A source).

Default = the three S1_C1 passages requested for the video:
  960-1011, 1097-1180, 1274-1350
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path


DEFAULT_RANGES = [(960, 1011), (1097, 1180), (1274, 1350)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--frames-dir",
        type=Path,
        default=Path("data/frames/P1E_S1_C1"),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("evidence/checklist_1_10_laptop/P1E_S1_C1_passages.mp4"),
    )
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument(
        "--ranges",
        default="960-1011,1097-1180,1274-1350",
        help="comma-separated start-end inclusive",
    )
    args = ap.parse_args()

    ranges = []
    for part in args.ranges.split(","):
        a, b = part.strip().split("-")
        ranges.append((int(a), int(b)))

    duration = 1.0 / max(1.0, args.fps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "list.txt"
        n = 0
        with lst.open("w", encoding="utf-8") as fh:
            for start, end in ranges:
                for i in range(start, end + 1):
                    path = args.frames_dir / f"{i:08d}.jpg"
                    if not path.is_file():
                        raise SystemExit(f"missing frame: {path}")
                    fh.write(f"file '{path}'\n")
                    fh.write(f"duration {duration:.6f}\n")
                    n += 1
            # concat demuxer: repeat last file
            last = args.frames_dir / f"{ranges[-1][1]:08d}.jpg"
            fh.write(f"file '{last}'\n")
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(args.fps),
            "-movflags",
            "+faststart",
            str(args.out),
        ]
        subprocess.run(cmd, check=True)
    print(f"wrote {args.out} n_frames={n} ranges={ranges}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
