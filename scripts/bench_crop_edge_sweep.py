#!/usr/bin/env python3
"""Crop-only person-bbox VLM sweep at fixed long edges (default 160/180/200).

Tip stack assumption: llama-server already running with tip LoRA Q4 + Q8 mmproj
and ``--no-cache-prompt``. This client also keeps ``cache_prompt=False``.

For each demo video:
  - sample frames → INT8 YOLO person boxes
  - padded person-bbox crop (not full frame)
  - fit long edge to each edge in --edges
  - describe (thinking OFF) → people[] + wall_s + attribute fill

  PYTHONPATH=src python3 scripts/bench_crop_edge_sweep.py \\
    --videos-dir evidence/demo_passage_videos \\
    --onnx models/detectors/yolov8n_int8_320.onnx \\
    --vlm-url http://127.0.0.1:8080 \\
    --edges 160,180,200 \\
    --out evidence/crop_edge_sweep_<UTC>/summary.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from gate.detector import Detection  # noqa: E402
from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402
from gate.presence import PresenceBox, crop_presence_jpeg  # noqa: E402
from live_clothing_bridge import LIVE_PROMPT_SUFFIX, parse_people_json  # noqa: E402
from clothing_schema import SCHEMA_FIELDS  # noqa: E402
from vlm_client import VLMClient  # noqa: E402
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402

PROMPT = (REPO / "configs/prompts/b0_people_v1.txt").read_text(encoding="utf-8").rstrip()
UNKNOWNISH = frozenset({"", "unknown", "not_visible", "none", "null", "n/a", "?"})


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


def _frame_wh(jpeg: bytes) -> tuple[int, int]:
    from PIL import Image

    with Image.open(BytesIO(jpeg)) as img:
        return img.size


def tallest_box(boxes: list[Detection]) -> Detection:
    return max(boxes, key=lambda b: (b.y1 - b.y0) * (b.x1 - b.x0))


def detection_to_presence(box: Detection, frame_wh: tuple[int, int]) -> PresenceBox:
    fw, fh = frame_wh
    bw = max(0.0, box.x1 - box.x0)
    bh = max(0.0, box.y1 - box.y0)
    return PresenceBox(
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


def attr_fill(people: list[dict[str, Any]]) -> dict[str, Any]:
    """Quality proxy without GT: fraction of schema fields that are known."""
    if not people:
        return {
            "n_people": 0,
            "known_fields": 0,
            "total_fields": 0,
            "known_frac": 0.0,
            "fields": {},
        }
    known = 0
    total = 0
    field_hits: dict[str, int] = {f: 0 for f in SCHEMA_FIELDS}
    for p in people:
        if not isinstance(p, dict):
            continue
        for f in SCHEMA_FIELDS:
            total += 1
            val = str(p.get(f) or "").strip().lower()
            if val and val not in UNKNOWNISH:
                known += 1
                field_hits[f] += 1
    return {
        "n_people": len(people),
        "known_fields": known,
        "total_fields": total,
        "known_frac": round(known / total, 4) if total else 0.0,
        "fields": field_hits,
    }


def _content(resp: dict | None) -> str:
    if not isinstance(resp, dict):
        return ""
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return str(resp.get("content") or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=REPO / "models/detectors/yolov8n_int8_320.onnx")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--score-threshold", type=float, default=0.40)
    ap.add_argument("--every-n", type=int, default=8)
    ap.add_argument("--frame-limit", type=int, default=20)
    ap.add_argument("--vlm-limit", type=int, default=2, help="person crops per video per edge")
    ap.add_argument("--edges", default="160,180,200", help="comma long-edge sizes after crop")
    ap.add_argument("--pad-frac", type=float, default=0.12)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument(
        "--cache-prompt",
        action="store_true",
        help="Safe tip cache: schema in text-only system; image stays in user turn",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    edges = [int(x.strip()) for x in str(args.edges).split(",") if x.strip()]
    if not edges:
        print("ERROR: empty --edges", file=sys.stderr)
        return 2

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
    if args.cache_prompt:
        # Match run_cache_quality_ab --safe-system: cacheable text system, image in user.
        system = PROMPT + LIVE_PROMPT_SUFFIX
        user = "Describe the person(s) in this image. Output the JSON object only."
        client = VLMClient(
            args.vlm_url,
            user,
            int(args.max_tokens),
            float(args.timeout_s),
            chat_template_kwargs={"enable_thinking": False},
            cache_prompt=True,
            system_prompt=system,
        )
    else:
        client = VLMClient(
            args.vlm_url,
            PROMPT + LIVE_PROMPT_SUFFIX,
            int(args.max_tokens),
            float(args.timeout_s),
            chat_template_kwargs={"enable_thinking": False},
            cache_prompt=False,
            system_prompt=None,
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run.log"
    log_f = log_path.open("a", encoding="utf-8")

    def log(obj: Any) -> None:
        line = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    log(
        {
            "event": "start",
            "stamp": stamp,
            "edges": edges,
            "cache_prompt_client": bool(args.cache_prompt),
            "safe_system_cache": bool(args.cache_prompt),
            "videos": [v.name for v in videos],
        }
    )

    by_edge: dict[int, list[dict[str, Any]]] = {e: [] for e in edges}
    video_summaries: list[dict[str, Any]] = []

    for video in videos:
        log({"event": "video", "name": video.name})
        frames = extract_frames(video, args.every_n, args.frame_limit)
        person_crops: list[dict[str, Any]] = []
        for fidx, jpeg in frames:
            t0 = time.perf_counter()
            boxes = list(det.detect_jpeg(jpeg) or [])
            det_ms = (time.perf_counter() - t0) * 1000.0
            hit = len(boxes) > 0
            log(
                {
                    "video": video.name,
                    "frame": fidx,
                    "hit": hit,
                    "n_boxes": len(boxes),
                    "det_ms": round(det_ms, 2),
                }
            )
            if not hit:
                continue
            fw, fh = _frame_wh(jpeg)
            best = tallest_box(boxes)
            pbox = detection_to_presence(best, (fw, fh))
            crop_jpeg, crop_meta = crop_presence_jpeg(jpeg, pbox, pad_frac=float(args.pad_frac))
            person_crops.append(
                {
                    "frame": fidx,
                    "box": [best.x0, best.y0, best.x1, best.y1],
                    "score": best.score,
                    "det_ms": round(det_ms, 2),
                    "crop_meta": crop_meta,
                    "crop_jpeg": crop_jpeg,
                }
            )
            if len(person_crops) >= args.vlm_limit:
                break

        edge_rows: dict[str, Any] = {}
        for edge in edges:
            rows = []
            for crop in person_crops[: args.vlm_limit]:
                send, wh = fit_long_edge_jpeg(crop["crop_jpeg"], edge)
                t0 = time.perf_counter()
                result = client.describe(send)
                wall = time.perf_counter() - t0
                resp = result.get("response") if isinstance(result, dict) else None
                err = result.get("error") if isinstance(result, dict) else None
                content = _content(resp if isinstance(resp, dict) else None)
                people = parse_people_json(content) or []
                fill = attr_fill(people)
                usage = (resp or {}).get("usage") if isinstance(resp, dict) else {}
                timings = (resp or {}).get("timings") if isinstance(resp, dict) else {}
                row = {
                    "video": video.name,
                    "frame": crop["frame"],
                    "edge": edge,
                    "box": crop["box"],
                    "score": crop["score"],
                    "crop_wh": (crop.get("crop_meta") or {}).get("crop_wh"),
                    "send_wh": list(wh),
                    "send_bytes": len(send),
                    "wall_s": round(wall, 3),
                    "error": err,
                    "n_people": len(people),
                    "people": people,
                    "attr_fill": fill,
                    "prompt_tokens": (usage or {}).get("prompt_tokens") or (timings or {}).get("prompt_n"),
                    "completion_tokens": (usage or {}).get("completion_tokens")
                    or (timings or {}).get("predicted_n"),
                    "prompt_ms": (timings or {}).get("prompt_ms"),
                    "predicted_ms": (timings or {}).get("predicted_ms"),
                    "cache_n": (timings or {}).get("cache_n") or (timings or {}).get("prompt_n_cached"),
                    "raw_head": content[:320],
                }
                rows.append(row)
                by_edge[edge].append(row)
                log(
                    {
                        "video": video.name,
                        "vlm_frame": crop["frame"],
                        "edge": edge,
                        "wall_s": row["wall_s"],
                        "n_people": row["n_people"],
                        "known_frac": fill["known_frac"],
                        "send_wh": row["send_wh"],
                        "error": err,
                    }
                )
            walls = [r["wall_s"] for r in rows]
            fills = [r["attr_fill"]["known_frac"] for r in rows]
            edge_rows[str(edge)] = {
                "n": len(rows),
                "people_ok": sum(1 for r in rows if r["n_people"] > 0),
                "mean_wall_s": round(sum(walls) / len(walls), 3) if walls else None,
                "mean_known_frac": round(sum(fills) / len(fills), 4) if fills else None,
                "rows": rows,
            }
        video_summaries.append(
            {
                "video": video.name,
                "n_person_crops": len(person_crops),
                "by_edge": {k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in edge_rows.items()},
                "detail": edge_rows,
            }
        )

    edge_rollup = {}
    for edge, rows in by_edge.items():
        walls = [r["wall_s"] for r in rows]
        fills = [r["attr_fill"]["known_frac"] for r in rows]
        edge_rollup[str(edge)] = {
            "n": len(rows),
            "people_ok": sum(1 for r in rows if r["n_people"] > 0),
            "mean_wall_s": round(sum(walls) / len(walls), 3) if walls else None,
            "p50_wall_s": round(sorted(walls)[len(walls) // 2], 3) if walls else None,
            "mean_known_frac": round(sum(fills) / len(fills), 4) if fills else None,
            "errors": sum(1 for r in rows if r.get("error")),
        }

    doc = {
        "schema": "edgelog_crop_edge_sweep_v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "mode": "person_bbox_crop_then_fit_long_edge",
        "cache": {
            "client_cache_prompt": bool(args.cache_prompt),
            "safe_system_cache": bool(args.cache_prompt),
            "server_note": (
                "llama without --no-cache-prompt"
                if args.cache_prompt
                else "expect llama --no-cache-prompt"
            ),
        },
        "score_threshold": args.score_threshold,
        "edges": edges,
        "pad_frac": args.pad_frac,
        "onnx": str(args.onnx),
        "vlm_url": args.vlm_url,
        "every_n": args.every_n,
        "frame_limit": args.frame_limit,
        "vlm_limit": args.vlm_limit,
        "target_wall_s_ballpark": 12.0,
        "edge_rollup": edge_rollup,
        "videos": video_summaries,
        "notes": [
            "Quality proxy = known_frac of schema fields (unknown/not_visible do not count).",
            "Cache stays OFF for this pack; enable later only after 1-by-1 trade check.",
            "Competitor reference ~11s with ~160px crop + cache; this pack isolates crop size only.",
        ],
    }
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    scoreboard = out_dir / "SCOREBOARD.md"
    lines = [
        f"# Crop edge sweep ({stamp})",
        "",
        (
            "Cache: **ON** (safe system prefix + llama without `--no-cache-prompt`)"
            if args.cache_prompt
            else "Cache: **OFF** (client + tip server `--no-cache-prompt`)"
        ),
        "Mode: person-bbox crop → fit long edge",
        "",
        "| edge | n | people_ok | mean_wall_s | p50_wall_s | mean_known_frac | errors |",
        "|------|---|-----------|-------------|------------|-----------------|--------|",
    ]
    for edge in edges:
        r = edge_rollup[str(edge)]
        lines.append(
            f"| {edge} | {r['n']} | {r['people_ok']} | {r['mean_wall_s']} | "
            f"{r['p50_wall_s']} | {r['mean_known_frac']} | {r['errors']} |"
        )
    lines.extend(["", f"summary: `{args.out.name}`", f"log: `{log_path.name}`", ""])
    scoreboard.write_text("\n".join(lines), encoding="utf-8")
    log({"event": "done", "out": str(args.out), "edge_rollup": edge_rollup})
    log_f.close()
    print(f"wrote {args.out}")
    print(f"wrote {scoreboard}")
    for edge in edges:
        r = edge_rollup[str(edge)]
        print(
            f"EDGE {edge}: wall={r['mean_wall_s']}s known_frac={r['mean_known_frac']} "
            f"ok={r['people_ok']}/{r['n']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
