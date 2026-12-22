#!/usr/bin/env python3
"""Laptop screen-record demo: feed 3 people then revisit person1.

Uses YOLO person crops + mock describe (no Pi / no llama). Writes directly into
``results/live_dashboard`` so the dashboard monitor UI shows DETECTED / REVISITED.

  bash scripts/run_laptop_demo.sh          # dashboard + gate
  PYTHONPATH=src python3 scripts/run_laptop_demo_feed.py

Order: person1 → person2 → person3 → person1 again (REVISITED, same ID).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402
from gate.presence import PresenceBox, crop_presence_jpeg  # noqa: E402
from live_clothing_bridge import (  # noqa: E402
    append_event,
    ClothingEvent,
    mock_describe,
    note_reid_reuse,
    now_iso,
)
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402


def _frame_at(video: Path, every_n: int, want: int = 1) -> list[bytes]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    out: list[bytes] = []
    idx = 0
    while len(out) < want:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % max(1, every_n) == 0:
            ok2, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok2:
                out.append(bytes(buf))
        idx += 1
    cap.release()
    return out


def _best_crop(det: OnnxYoloPersonDetector, jpeg: bytes) -> bytes:
    from PIL import Image

    boxes = list(det.detect_jpeg(jpeg) or [])
    if not boxes:
        return jpeg
    best = max(boxes, key=lambda b: (b.y1 - b.y0) * (b.x1 - b.x0))
    with Image.open(BytesIO(jpeg)) as im:
        fw, fh = im.size
    bw = max(0.0, best.x1 - best.x0)
    bh = max(0.0, best.y1 - best.y0)
    pbox = PresenceBox(
        x0=int(round(best.x0)),
        y0=int(round(best.y0)),
        x1=int(round(best.x1)),
        y1=int(round(best.y1)),
        width=fw,
        height=fh,
        area_frac=(bw * bh) / float(max(1, fw * fh)),
        height_frac=bh / float(max(1, fh)),
        width_frac=bw / float(max(1, fw)),
        edge_touch=False,
        source="onnx",
    )
    crop, _ = crop_presence_jpeg(jpeg, pbox)
    send, _ = fit_long_edge_jpeg(crop, 160)
    return send


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results" / "live_dashboard")
    ap.add_argument("--videos-dir", type=Path, default=REPO / "evidence" / "demo_passage_videos")
    ap.add_argument("--onnx", type=Path, default=REPO / "models" / "detectors" / "yolov8n_int8_320.onnx")
    ap.add_argument("--pace-s", type=float, default=4.0, help="pause between people for screen record")
    ap.add_argument("--every-n", type=int, default=16)
    args = ap.parse_args()

    clips = [
        ("P1", args.videos_dir / "person1_P1E_S1_C1_960-1011.mp4", False),
        ("P2", args.videos_dir / "person2_P1E_S1_C1_1097-1180.mp4", False),
        ("P3", args.videos_dir / "person3_P1E_S1_C1_1274-1350.mp4", False),
        ("P1", args.videos_dir / "person1_P1E_S1_C1_960-1011.mp4", True),  # revisited
    ]
    for _, p, _ in clips:
        if not p.is_file():
            print(f"ERROR missing {p}", file=sys.stderr)
            return 2

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "vlm_frames").mkdir(exist_ok=True)
    (args.out / "inbox").mkdir(exist_ok=True)

    det = OnnxYoloPersonDetector(model_path=args.onnx, score_threshold=0.30, input_size=320)
    det.load()

    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="idle",
            detail="Laptop demo feed started (YOLO + mock describe + forced IDs for screen record).",
        ),
        args.out,
    )

    pipe = {
        "n_frames": 0,
        "frames_to_vlm": 0,
        "detector_name": "yolov8n_int8_320",
        "sample_fps": 3,
        "queue_len": 0,
        "dropped_jobs": 0,
        "preview_port": 8091,
        "reid": {
            "n_new": 0,
            "n_reuse_no_vlm": 0,
            "n_described": 0,
            "reuse_ttl_min": 20,
            "reuse_ttl_s": 1200,
        },
        "last_vlm": {},
    }

    for step, (pid, video, revisited) in enumerate(clips, 1):
        print(f"\n=== step {step}/4 {pid} {'REVISITED' if revisited else 'DETECTED'} · {video.name} ===", flush=True)
        frames = _frame_at(video, args.every_n, want=3)
        # Prefer a frame that actually has a person box.
        crop = None
        full = frames[0] if frames else None
        for jpeg in frames:
            boxes = list(det.detect_jpeg(jpeg) or [])
            if boxes:
                crop = _best_crop(det, jpeg)
                full = jpeg
                break
        if crop is None:
            crop = full or b""
        if not crop:
            print("skip: no frames", flush=True)
            continue

        # Show latest frame in the monitor video pane.
        (args.out / "frame.jpg").write_bytes(full or crop)

        people, raw = mock_describe(crop)
        # Clearer screen-record colours per demo person (mock only).
        demo_look = {
            "P1": {"upper_colour": "orange", "lower_colour": "blue", "outerwear": "none", "bag": "absent", "glasses": "absent"},
            "P2": {"upper_colour": "blue", "lower_colour": "blue", "outerwear": "none", "bag": "absent", "glasses": "absent"},
            "P3": {"upper_colour": "white", "lower_colour": "grey", "outerwear": "none", "bag": "present", "glasses": "absent"},
        }
        if pid in demo_look:
            people = [dict(demo_look[pid])]
        # Stable demo IDs (not embedding merges across hallway clips).
        if revisited:
            note_reid_reuse(args.out, person_id=pid, reason="reuse_no_vlm", age_s=30.0)
            pipe["reid"]["n_reuse_no_vlm"] = int(pipe["reid"]["n_reuse_no_vlm"]) + 1
            print(f"{pid} REVISITED — same ID, VLM skipped", flush=True)
        else:
            rel = f"vlm_frames/{pid}_{int(time.time())}.jpg"
            (args.out / rel).write_bytes(crop)
            # Build people.json row
            idx_path = args.out / "people.json"
            try:
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                idx = {"people": {}}
            people_map = idx.setdefault("people", {})
            row = people_map.setdefault(
                pid,
                {
                    "person_id": pid,
                    "signature": [],
                    "description": "",
                    "frames": [],
                    "vlm_frames": [],
                    "first_seen": now_iso(),
                    "last_seen": now_iso(),
                    "last_reid_action": "new",
                    "n_reuse_hits": 0,
                },
            )
            des = (
                f"{pid}: upper {people[0].get('upper_colour')} · lower {people[0].get('lower_colour')} · "
                f"outerwear {people[0].get('outerwear')} · bag {people[0].get('bag')} · "
                f"glasses {people[0].get('glasses')}"
            )
            row["description"] = des
            row["last_seen"] = now_iso()
            row["last_reid_action"] = "described"
            if rel not in row["vlm_frames"]:
                row["vlm_frames"].append(rel)
            if rel not in row["frames"]:
                row["frames"].append(rel)
            idx_path.write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")
            append_event(
                ClothingEvent(
                    time=now_iso(),
                    kind="description",
                    status="posted",
                    detail=des,
                    person_id=pid,
                    people=people,
                ),
                args.out,
            )
            pipe["reid"]["n_new"] = int(pipe["reid"]["n_new"]) + 1
            pipe["reid"]["n_described"] = int(pipe["reid"]["n_described"]) + 1
            pipe["frames_to_vlm"] = int(pipe["frames_to_vlm"]) + 1
            pipe["last_vlm"] = {
                "wall_s": 0.05,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "posted": True,
                "n_people_parsed": 1,
                "person_id": pid,
            }
            print(des, flush=True)

        pipe["n_frames"] = int(pipe["n_frames"]) + 1
        (args.out / "pipeline_stats.json").write_text(json.dumps(pipe, indent=2) + "\n")
        time.sleep(float(args.pace_s))

    print("\nDemo feed done. Dashboard should show P1/P2/P3 and P1 REVISITED in red.", flush=True)
    print("URL: http://127.0.0.1:8090/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
