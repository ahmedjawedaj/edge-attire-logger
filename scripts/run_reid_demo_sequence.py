#!/usr/bin/env python3
"""Demo sequence for the doorway monitor (Detected / REVISITED).

Uploads the three individual person clips one-by-one into the gate inbox via the
dashboard ``/api/describe-video`` endpoint, waits for each to settle, then
re-uploads person1 so Re-ID should mark **REVISITED** (same ID, no new card).

  # On Pi (dashboard :8090 + live_gate_monitor running, tip VLM :8080):
  python3 scripts/run_reid_demo_sequence.py \\
    --dash http://127.0.0.1:8090 \\
    --videos-dir evidence/demo_passage_videos \\
    --settle-s 45

Order: person1 → person2 → person3 → person1 again (revisited).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def _post_video(dash: str, path: Path, *, every_n: int, limit: int, prefix: str) -> dict:
    boundary = "----EdgeLogDemoBoundary7a3f"
    raw = path.read_bytes()
    body = (
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
            f"Content-Type: video/mp4\r\n\r\n"
        ).encode()
        + raw
        + (
            f"\r\n--{boundary}\r\n"
            f'Content-Disposition: form-data; name="every_n"\r\n\r\n{every_n}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="limit"\r\n\r\n{limit}\r\n'
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="prefix"\r\n\r\n{prefix}\r\n'
            f"--{boundary}--\r\n"
        ).encode()
    )
    req = urllib.request.Request(
        dash.rstrip("/") + "/api/describe-video",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _live(dash: str) -> dict:
    with urllib.request.urlopen(dash.rstrip("/") + "/api/live", timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dash", default="http://127.0.0.1:8090")
    ap.add_argument("--videos-dir", type=Path, default=Path("evidence/demo_passage_videos"))
    ap.add_argument("--every-n", type=int, default=8)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--settle-s", type=float, default=40.0, help="wait after each upload")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    vids = [
        ("person1", args.videos_dir / "person1_P1E_S1_C1_960-1011.mp4"),
        ("person2", args.videos_dir / "person2_P1E_S1_C1_1097-1180.mp4"),
        ("person3", args.videos_dir / "person3_P1E_S1_C1_1274-1350.mp4"),
        ("person1_again", args.videos_dir / "person1_P1E_S1_C1_960-1011.mp4"),
    ]
    for _, p in vids:
        if not p.is_file():
            print(f"ERROR: missing {p}", file=sys.stderr)
            return 2

    log = []
    print(f"dash={args.dash}", flush=True)
    for i, (tag, path) in enumerate(vids, 1):
        print(f"\n=== step {i}/4 {tag} · {path.name} ===", flush=True)
        try:
            res = _post_video(
                args.dash,
                path,
                every_n=args.every_n,
                limit=args.limit,
                prefix=f"demo_{tag}",
            )
        except urllib.error.URLError as exc:
            print(f"UPLOAD FAIL: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(res, indent=2), flush=True)
        log.append({"step": i, "tag": tag, "upload": res})
        print(f"settling {args.settle_s}s …", flush=True)
        time.sleep(float(args.settle_s))
        live = _live(args.dash)
        people = live.get("people") or []
        reid = live.get("reid") or {}
        snap = {
            "n_people": len(people),
            "people": [
                {
                    "person_id": p.get("person_id"),
                    "last_reid_action": p.get("last_reid_action"),
                    "n_reuse_hits": p.get("n_reuse_hits"),
                    "description": (p.get("description") or "")[:160],
                }
                for p in people[:8]
            ],
            "reid": {
                "n_new": reid.get("n_new"),
                "n_reuse_no_vlm": reid.get("n_reuse_no_vlm"),
                "n_described": reid.get("n_described"),
            },
        }
        print(json.dumps(snap, indent=2), flush=True)
        log.append({"step": i, "tag": tag, "live": snap})

    out = args.out or (
        Path("evidence")
        / f"reid_demo_sequence_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"schema": "edgelog_reid_demo_sequence_v1", "log": log}, indent=2) + "\n")
    print(f"\nwrote {out}", flush=True)
    print(
        "Expect: 3 unique IDs after steps 1–3; step 4 person1 → REVISITED / reuse_no_vlm (red).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
