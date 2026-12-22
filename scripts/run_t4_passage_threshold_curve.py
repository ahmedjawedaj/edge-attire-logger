#!/usr/bin/env python3
"""T4: gate threshold operating curve on frozen stream passage events.

For each threshold, walk stream frames (strided) through YOLO@320 and count:
  - passages with ≥1 person detection inside [entry_t, exit_t]
  - frames that would offer a VLM job (detection above thr during a passage)
  - hard-negative window detections (optional: outside any passage ±margin)

This is the passage-level curve the lead asked for (not 120-still P/R).
Full power/energy + live ID A→B→A still need a tip replay; those land in T8.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402


def _data_root(hint: Path | None) -> Path:
    if hint and hint.is_dir():
        return hint
    for cand in (Path.home() / "data", REPO / "data", Path("/data")):
        if cand.is_dir():
            return cand
    return Path.home() / "data"


def load_stream(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_frame(data_root: Path, rel: str) -> Path | None:
    p = data_root / rel
    if p.is_file():
        return p
    # repo-relative fallback
    p2 = REPO / "data" / rel
    return p2 if p2.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--thresholds", default="0.25,0.40,0.55")
    ap.add_argument("--input-size", type=int, default=320)
    ap.add_argument("--stride", type=int, default=5, help="evaluate every Nth frame")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    stream = load_stream(args.stream)
    events = list(stream.get("events") or [])
    frames = list(stream.get("frames") or [])
    if not events or not frames:
        print("ERROR: stream missing events/frames", file=sys.stderr)
        return 2

    data_root = _data_root(args.data_root)
    thrs = [float(x) for x in args.thresholds.split(",") if x.strip()]
    # Pre-index frames by time for stride walk
    indexed = []
    for i, fr in enumerate(frames):
        if i % max(1, args.stride) != 0:
            continue
        path = resolve_frame(data_root, fr["path"])
        if path is None:
            continue
        indexed.append({"i": i, "t": float(fr["t"]), "path": path})

    points = []
    for thr in thrs:
        det = OnnxYoloPersonDetector(
            Path(args.model), input_size=args.input_size, score_threshold=thr
        )
        det.load()
        t0 = time.perf_counter()
        passage_hits: dict[str, int] = {e["passage_id"]: 0 for e in events}
        vlm_offer_frames = 0
        det_ms = []
        outside_hits = 0
        for fr in indexed:
            jpeg = fr["path"].read_bytes()
            t_det0 = time.perf_counter()
            boxes = det.detect_jpeg(jpeg)
            det_ms.append((time.perf_counter() - t_det0) * 1000.0)
            if not boxes:
                continue
            in_passage = False
            for e in events:
                if float(e["entry_t"]) <= fr["t"] <= float(e["exit_t"]):
                    passage_hits[e["passage_id"]] += 1
                    in_passage = True
            if in_passage:
                vlm_offer_frames += 1
            else:
                outside_hits += 1

        hit_n = sum(1 for v in passage_hits.values() if v > 0)
        miss_n = len(events) - hit_n
        mean_ms = sum(det_ms) / len(det_ms) if det_ms else None
        # Duplicate-offer proxy: extra detections beyond 1 per hit passage.
        dup_extra = sum(max(0, v - 1) for v in passage_hits.values())
        false_rate = (
            round(outside_hits / max(1, outside_hits + vlm_offer_frames), 4)
            if (outside_hits + vlm_offer_frames)
            else 0.0
        )
        points.append(
            {
                "threshold": thr,
                "passages_total": len(events),
                "passages_hit": hit_n,
                "passages_missed": miss_n,
                "passage_recall": round(hit_n / len(events), 4) if events else None,
                "vlm_offer_frames_proxy": vlm_offer_frames,
                "outside_passage_det_frames": outside_hits,
                "hard_negative_false_record_frames": outside_hits,
                "false_record_frame_rate": false_rate,
                "duplicate_offer_extra_frames": dup_extra,
                "frames_evaluated": len(indexed),
                "detector_mean_ms": round(mean_ms, 2) if mean_ms is not None else None,
                "wall_s": round(time.perf_counter() - t0, 2),
                "passage_hit_counts": passage_hits,
            }
        )
        print(json.dumps(points[-1], indent=2), flush=True)

    doc = {
        "schema": "edgelog_t4_passage_threshold_curve_v1",
        "stream": str(args.stream),
        "stream_id": stream.get("stream_id") or args.stream.stem,
        "model": str(args.model),
        "input_size": args.input_size,
        "stride": args.stride,
        "points": points,
        "claim_level": (
            "passage_detection_curve_with_false_record_and_duplicate_proxies"
        ),
        "note": (
            "vlm_offer_frames_proxy counts strided frames with a person box during a "
            "passage window. outside_passage_det_frames = hard-negative / false-record "
            "proxy. duplicate_offer_extra_frames = detections beyond first hit per passage."
        ),
        "keep_discard_hint": (
            "Prefer tip 0.40 if recall matches 0.25 within a small gap and "
            "vlm_offer_frames_proxy drops; confirm on tip replay before claiming."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
