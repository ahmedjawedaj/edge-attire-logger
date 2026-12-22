#!/usr/bin/env python3
"""Stream-wise laptop demo for screen recording (no Pi).

Plays the three person clips **one after another** into the live dashboard
video pane (frame-by-frame), then plays person1 again as **REVISITED**.

  1) bash scripts/run_laptop_demo.sh          # dashboard only is enough
  2) PYTHONPATH=src python3 scripts/run_laptop_stream_demo.py

Open http://127.0.0.1:8090/ and start screen recording before step 2.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from io import BytesIO
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402
from gate.presence import PresenceBox, crop_presence_jpeg  # noqa: E402
from live_clothing_bridge import (  # noqa: E402
    ClothingEvent,
    append_event,
    now_iso,
)
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402

DEMO_LOOK = {
    "P1": {
        "upper_colour": "orange",
        "lower_colour": "blue",
        "outerwear": "none",
        "bag": "absent",
        "glasses": "absent",
    },
    "P2": {
        "upper_colour": "blue",
        "lower_colour": "blue",
        "outerwear": "none",
        "bag": "absent",
        "glasses": "absent",
    },
    "P3": {
        "upper_colour": "white",
        "lower_colour": "grey",
        "outerwear": "none",
        "bag": "present",
        "glasses": "absent",
    },
}


def _clear(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for sub in ("inbox", "vlm_frames", "frames", "people"):
        d = out / sub
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)
    (out / "people.json").write_text(json.dumps({"people": {}}, indent=2) + "\n")
    (out / "events.jsonl").write_text("")
    for name in (
        "vlm_calls.jsonl",
        "describe_details.jsonl",
        "vlm_raw_responses.jsonl",
        "schema_violations.jsonl",
    ):
        (out / name).write_text("")
    for p in out.glob("edgelog_people.sqlite3*"):
        p.unlink(missing_ok=True)


def _load_people(out: Path) -> dict:
    path = out / "people.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"people": {}}


def _save_people(out: Path, idx: dict) -> None:
    (out / "people.json").write_text(json.dumps(idx, indent=2) + "\n", encoding="utf-8")


def _write_pipe(out: Path, pipe: dict) -> None:
    (out / "pipeline_stats.json").write_text(json.dumps(pipe, indent=2) + "\n")


def _annotate(jpeg: bytes, box, label: str, revisited: bool) -> bytes:
    """Draw green person box + id / REVISITED label on the streamed frame."""
    import cv2
    import numpy as np

    arr = np.frombuffer(jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return jpeg
    color = (0, 60, 220) if revisited else (80, 200, 80)  # BGR
    if box is not None:
        x0, y0, x1, y1 = [int(v) for v in box]
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        tag = f"REVISITED {label}" if revisited else f"id: {label}"
        cv2.putText(
            img,
            tag,
            (x0, max(20, y0 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return bytes(buf) if ok else jpeg


def _best_box(det: OnnxYoloPersonDetector, jpeg: bytes):
    boxes = list(det.detect_jpeg(jpeg) or [])
    if not boxes:
        return None
    return max(boxes, key=lambda b: (b.y1 - b.y0) * (b.x1 - b.x0))


def _crop(jpeg: bytes, box) -> bytes:
    from PIL import Image

    with Image.open(BytesIO(jpeg)) as im:
        fw, fh = im.size
    bw = max(0.0, box.x1 - box.x0)
    bh = max(0.0, box.y1 - box.y0)
    pbox = PresenceBox(
        x0=int(round(box.x0)),
        y0=int(round(box.y0)),
        x1=int(round(box.x1)),
        y1=int(round(box.y1)),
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


def _describe(pid: str) -> str:
    a = DEMO_LOOK[pid]
    return (
        f"{pid}: upper {a['upper_colour']} · lower {a['lower_colour']} · "
        f"outerwear {a['outerwear']} · bag {a['bag']} · glasses {a['glasses']}"
    )


def _ensure_demo_thumbs(
    *,
    det: OnnxYoloPersonDetector,
    videos_dir: Path,
    thumb_dir: Path,
) -> dict[str, Path]:
    """Extract one clear person crop per clip and save under thumb_dir/P{n}.jpg."""
    thumb_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "P1": videos_dir / "person1_P1E_S1_C1_960-1011.mp4",
        "P2": videos_dir / "person2_P1E_S1_C1_1097-1180.mp4",
        "P3": videos_dir / "person3_P1E_S1_C1_1274-1350.mp4",
    }
    out_paths: dict[str, Path] = {}
    for pid, video in mapping.items():
        dest = thumb_dir / f"{pid}.jpg"
        if dest.is_file() and dest.stat().st_size > 1000:
            out_paths[pid] = dest
            continue
        import cv2

        cap = cv2.VideoCapture(str(video))
        best_jpeg = None
        best_area = 0.0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % 5 == 0:
                ok2, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                if ok2:
                    jpeg = bytes(buf)
                    box = _best_box(det, jpeg)
                    if box is not None:
                        area = max(0.0, box.x1 - box.x0) * max(0.0, box.y1 - box.y0)
                        if area > best_area:
                            best_area = area
                            best_jpeg = _crop(jpeg, box)
            idx += 1
        cap.release()
        if best_jpeg is None:
            raise RuntimeError(f"no person crop for {pid} in {video.name}")
        dest.write_bytes(best_jpeg)
        out_paths[pid] = dest
        print(f"saved thumb {dest} ({len(best_jpeg)} bytes)", flush=True)
    return out_paths


def _register_new(out: Path, pid: str, crop: bytes, pipe: dict, thumb: Path | None = None) -> None:
    # Prefer a pre-saved clear portrait; fall back to live crop.
    src_bytes = thumb.read_bytes() if thumb and thumb.is_file() else crop
    rel = f"vlm_frames/{pid}.jpg"
    (out / rel).write_bytes(src_bytes)
    idx = _load_people(out)
    people = idx.setdefault("people", {})
    row = people.setdefault(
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
    des = _describe(pid)
    row["description"] = des
    row["last_seen"] = now_iso()
    row["last_reid_action"] = "described"
    row["n_reuse_hits"] = 0
    row["vlm_frames"] = [rel]
    row["frames"] = [rel]
    _save_people(out, idx)
    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="description",
            status="posted",
            detail=des,
            person_id=pid,
            people=[DEMO_LOOK[pid]],
        ),
        out,
    )
    pipe["reid"]["n_new"] = int(pipe["reid"].get("n_new") or 0) + 1
    pipe["reid"]["n_described"] = int(pipe["reid"].get("n_described") or 0) + 1
    pipe["frames_to_vlm"] = int(pipe.get("frames_to_vlm") or 0) + 1
    pipe["last_vlm"] = {
        "wall_s": 0.04,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "posted": True,
        "n_people_parsed": 1,
        "person_id": pid,
    }
    print(f"  DETECTED {des}", flush=True)


def _register_revisit(out: Path, pid: str, pipe: dict) -> None:
    idx = _load_people(out)
    people = idx.setdefault("people", {})
    row = people.get(pid)
    if row is None:
        # Should not happen in ordered demo; create thin card.
        row = {
            "person_id": pid,
            "signature": [],
            "description": _describe(pid),
            "frames": [],
            "vlm_frames": [],
            "first_seen": now_iso(),
            "last_seen": now_iso(),
            "last_reid_action": "reuse_no_vlm",
            "n_reuse_hits": 0,
        }
        people[pid] = row
    row["last_seen"] = now_iso()
    row["last_reid_action"] = "reuse_no_vlm"
    row["n_reuse_hits"] = int(row.get("n_reuse_hits") or 0) + 1
    _save_people(out, idx)
    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="reid",
            status="already_available",
            detail=f"{pid}: already available — skipped VLM (reuse_no_vlm)",
            person_id=pid,
        ),
        out,
    )
    pipe["reid"]["n_reuse_no_vlm"] = int(pipe["reid"].get("n_reuse_no_vlm") or 0) + 1
    print(f"  REVISITED {pid} (same ID · VLM skipped · ×{row['n_reuse_hits']})", flush=True)


def stream_clip(
    *,
    det: OnnxYoloPersonDetector,
    out: Path,
    video: Path,
    pid: str,
    revisited: bool,
    pipe: dict,
    fps: float,
    every_n: int,
    thumbs: dict[str, Path] | None = None,
) -> None:
    import cv2

    print(
        f"\n=== stream {pid} {'REVISITED' if revisited else 'DETECTED'} · {video.name} ===",
        flush=True,
    )
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")

    delay = 1.0 / max(1.0, fps)
    idx = 0
    described = False
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ok2, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok2:
            idx += 1
            continue
        jpeg = bytes(buf)
        box = None
        if idx % max(1, every_n) == 0:
            box = _best_box(det, jpeg)

        ann = _annotate(
            jpeg,
            (box.x0, box.y0, box.x1, box.y1) if box is not None else None,
            pid,
            revisited,
        )
        # Atomic replace — avoids MJPEG reading a half-written JPEG (dashboard blink).
        tmp = out / "frame.jpg.tmp"
        tmp.write_bytes(ann)
        tmp.replace(out / "frame.jpg")
        pipe["n_frames"] = int(pipe.get("n_frames") or 0) + 1
        pipe["detector_name"] = "yolov8n_int8_320"
        pipe["sample_fps"] = fps
        # Don't rewrite pipeline_stats every frame (causes UI poll churn); every ~0.5s.
        if idx % max(1, int(fps // 2) or 1) == 0:
            _write_pipe(out, pipe)

        # First person-hit frame in this clip → register DETECTED or REVISITED once.
        if box is not None and not described:
            crop = _crop(jpeg, box)
            if revisited:
                _register_revisit(out, pid, pipe)
            else:
                _register_new(out, pid, crop, pipe, thumb=(thumbs or {}).get(pid))
            described = True
            _write_pipe(out, pipe)

        time.sleep(delay)
        idx += 1
    cap.release()
    # Short gap between people (empty-ish hold on last frame)
    time.sleep(1.2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "results" / "live_dashboard")
    ap.add_argument(
        "--videos-dir",
        type=Path,
        default=REPO / "evidence" / "demo_passage_videos",
    )
    ap.add_argument(
        "--onnx",
        type=Path,
        default=REPO / "models" / "detectors" / "yolov8n_int8_320.onnx",
    )
    ap.add_argument("--fps", type=float, default=8.0, help="playback fps into dashboard")
    ap.add_argument("--every-n", type=int, default=4, help="run detector every N frames")
    args = ap.parse_args()

    clips = [
        ("P1", args.videos_dir / "person1_P1E_S1_C1_960-1011.mp4", False),
        ("P2", args.videos_dir / "person2_P1E_S1_C1_1097-1180.mp4", False),
        ("P3", args.videos_dir / "person3_P1E_S1_C1_1274-1350.mp4", False),
        ("P1", args.videos_dir / "person1_P1E_S1_C1_960-1011.mp4", True),
    ]
    for _, p, _ in clips:
        if not p.is_file():
            print(f"ERROR missing {p}", file=sys.stderr)
            return 2

    # Stop inbox gate so it does not fight the stream writer.
    import subprocess

    subprocess.run(["pkill", "-f", "live_gate_monitor.py"], check=False)
    time.sleep(0.5)

    _clear(args.out)
    pipe = {
        "n_frames": 0,
        "frames_to_vlm": 0,
        "detector_name": "yolov8n_int8_320",
        "sample_fps": args.fps,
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
    _write_pipe(args.out, pipe)
    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="idle",
            detail="Stream demo: person1 → person2 → person3 → person1 REVISITED",
        ),
        args.out,
    )

    det = OnnxYoloPersonDetector(
        model_path=args.onnx, score_threshold=0.30, input_size=320
    )
    det.load()

    thumb_dir = REPO / "evidence" / "demo_person_thumbs"
    thumbs = _ensure_demo_thumbs(
        det=det, videos_dir=args.videos_dir, thumb_dir=thumb_dir
    )
    # Stage thumbs into live vlm_frames early so UI can resolve paths.
    for pid, path in thumbs.items():
        dest = args.out / "vlm_frames" / f"{pid}.jpg"
        dest.write_bytes(path.read_bytes())

    print("Open http://127.0.0.1:8090/  · start screen record now", flush=True)
    time.sleep(1.5)

    for pid, video, revisited in clips:
        stream_clip(
            det=det,
            out=args.out,
            video=video,
            pid=pid,
            revisited=revisited,
            pipe=pipe,
            fps=float(args.fps),
            every_n=int(args.every_n),
            thumbs=thumbs,
        )

    print("\nStream demo finished.", flush=True)
    print("P1 / P2 / P3 DETECTED, then P1 REVISITED (red).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
