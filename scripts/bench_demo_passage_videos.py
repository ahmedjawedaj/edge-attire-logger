#!/usr/bin/env python3
"""Benchmark tip detector+VLM on the demo passage videos (3 people + combined).

For each video:
  - sample frames (every Nth, capped)
  - ONNX person detector → hit rate + mean ms
  - VLM describe on up to K person-crops/frames → attribute JSON + wall_s

  PYTHONPATH=src python3 scripts/bench_demo_passage_videos.py \\
    --videos-dir evidence/demo_passage_videos \\
    --onnx models/detectors/yolov8n_int8_320.onnx \\
    --vlm-url http://127.0.0.1:8080 \\
    --out evidence/demo_video_bench_<UTC>/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402
from live_clothing_bridge import LIVE_PROMPT_SUFFIX, parse_people_json  # noqa: E402
from vlm_client import VLMClient  # noqa: E402
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402

PROMPT = (REPO / "configs/prompts/b0_people_v1.txt").read_text(encoding="utf-8").rstrip()


def extract_frames(video: Path, every_n: int, limit: int) -> list[tuple[int, bytes]]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video}")
    out: list[tuple[int, bytes]] = []
    idx = 0
    while len(out) < limit:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % max(1, every_n) == 0:
            ok2, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
            if ok2:
                out.append((idx, bytes(buf)))
        idx += 1
    cap.release()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=REPO / "models/detectors/yolov8n_int8_320.onnx")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--score-threshold", type=float, default=0.40)
    ap.add_argument("--every-n", type=int, default=10)
    ap.add_argument("--frame-limit", type=int, default=24)
    ap.add_argument("--vlm-limit", type=int, default=3, help="VLM calls per video (person-hit frames)")
    ap.add_argument("--vlm-max-edge", type=int, default=600)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    videos = sorted(args.videos_dir.glob("*.mp4"))
    if not videos:
        print(f"ERROR: no mp4 in {args.videos_dir}", file=sys.stderr)
        return 2

    det = OnnxYoloPersonDetector(
        model_path=Path(args.onnx),
        score_threshold=float(args.score_threshold),
        input_size=320,
    )
    det.load()
    client = VLMClient(
        args.vlm_url,
        PROMPT + LIVE_PROMPT_SUFFIX,
        384,
        900.0,
        chat_template_kwargs={"enable_thinking": False},
    )

    results = []
    for video in videos:
        print(f"=== {video.name} ===", flush=True)
        frames = extract_frames(video, args.every_n, args.frame_limit)
        det_rows = []
        person_frames: list[tuple[int, bytes]] = []
        for fidx, jpeg in frames:
            t0 = time.perf_counter()
            boxes = det.detect_jpeg(jpeg)
            ms = (time.perf_counter() - t0) * 1000.0
            kept = list(boxes or [])
            hit = len(kept) > 0
            det_rows.append({"frame": fidx, "n_boxes": len(kept), "det_ms": round(ms, 2), "hit": hit})
            if hit:
                person_frames.append((fidx, jpeg))
            print(
                json.dumps({"video": video.name, "frame": fidx, "hit": hit, "n": len(kept), "det_ms": round(ms, 2)}),
                flush=True,
            )

        vlm_rows = []
        for fidx, jpeg in person_frames[: args.vlm_limit]:
            send, wh = fit_long_edge_jpeg(jpeg, args.vlm_max_edge)
            t0 = time.perf_counter()
            result = client.describe(send)
            wall = time.perf_counter() - t0
            resp = result.get("response") if isinstance(result, dict) else None
            err = result.get("error") if isinstance(result, dict) else None
            content = ""
            if isinstance(resp, dict):
                try:
                    content = resp["choices"][0]["message"]["content"] or ""
                except (KeyError, IndexError, TypeError):
                    content = str(resp.get("content") or "")
            people = parse_people_json(content) or []
            usage = (resp or {}).get("usage") if isinstance(resp, dict) else {}
            timings = (resp or {}).get("timings") if isinstance(resp, dict) else {}
            row = {
                "frame": fidx,
                "send_wh": list(wh),
                "wall_s": round(wall, 3),
                "error": err,
                "n_people": len(people),
                "people": people,
                "prompt_tokens": (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n"),
                "completion_tokens": (usage or {}).get("completion_tokens") or (timings or {}).get("predicted_n"),
                "raw_head": content[:240],
            }
            vlm_rows.append(row)
            print(json.dumps({"video": video.name, "vlm_frame": fidx, "n_people": len(people), "wall_s": row["wall_s"]}), flush=True)

        n = len(det_rows) or 1
        hits = sum(1 for r in det_rows if r["hit"])
        summary = {
            "video": video.name,
            "n_frames_sampled": len(det_rows),
            "person_hit_frames": hits,
            "person_frame_rate": round(hits / n, 4),
            "detector_mean_ms": round(sum(r["det_ms"] for r in det_rows) / n, 2),
            "vlm_n": len(vlm_rows),
            "vlm_people_ok": sum(1 for r in vlm_rows if r["n_people"] > 0),
            "vlm_mean_wall_s": round(sum(r["wall_s"] for r in vlm_rows) / max(1, len(vlm_rows)), 3) if vlm_rows else None,
            "detector_rows": det_rows,
            "vlm_rows": vlm_rows,
        }
        results.append(summary)

    doc = {
        "schema": "edgelog_demo_passage_video_bench_v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "score_threshold": args.score_threshold,
        "vlm_max_edge": args.vlm_max_edge,
        "onnx": str(args.onnx),
        "videos": results,
        "benchmarks": {
            "detector_person_frame_rate_target": ">=0.5 on passage clips",
            "vlm_json_people_ok_target": "all sampled person frames yield people[]",
            "vlm_wall_s_tip_ballpark": "~35-45s @ edge 600 on Pi Q4",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    for r in results:
        print(
            f"SUMMARY {r['video']}: hit_rate={r['person_frame_rate']} "
            f"det_ms={r['detector_mean_ms']} vlm_ok={r['vlm_people_ok']}/{r['vlm_n']} "
            f"vlm_wall={r['vlm_mean_wall_s']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
