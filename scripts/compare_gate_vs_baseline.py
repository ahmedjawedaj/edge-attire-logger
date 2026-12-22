#!/usr/bin/env python3
"""Compare baseline (ungated VLM / saved B0+AB) vs gated pipeline on disk frames.

Measures per-component latency on a frame folder, gate filter rates, and optionally
a small VLM sample (gated crop vs full-frame) for tokens + wall time.

Does NOT re-score full B0 quality unless --vlm-url is set and --vlm-limit is large.

Usage (Pi):
  source .venv/bin/activate
  PYTHONPATH=src python3 scripts/compare_gate_vs_baseline.py \\
    --frames ~/data/chokepoint/frames/P1E_S1_C1 \\
    --onnx models/detectors/yolov8n.onnx \\
    --limit 200 --stride 2 \\
    --vlm-url http://127.0.0.1:8080 --vlm-limit 3
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402
from gate.reid import IdentityStore, crop_embedding  # noqa: E402
from gate.tracker import MockTracker  # noqa: E402
from live_gate_pipeline import LiveGatePipeline  # noqa: E402
from live_motion_gate import MotionGate  # noqa: E402
from opt_queue import BoundedDescriptionQueue  # noqa: E402


def _pct(xs: list[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * p / 100.0
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return float(s[f])
    return float(s[f] + (s[c] - s[f]) * (k - f))


def _mean(xs: list[float]) -> float:
    return float(statistics.mean(xs)) if xs else 0.0


def load_saved_baseline(repo: Path) -> dict:
    """Pull numbers from saved B0 quality + AB Q4/BF16 benches (no re-run)."""
    out: dict = {"b0_quality": [], "ab_q4_bf16": None}
    for qp in sorted((repo / "results").glob("b0_*/quality_report.json")):
        report = json.loads(qp.read_text())
        qs = report.get("quality_summary_fields") or {}
        out["b0_quality"].append(
            {
                "run": qp.parent.name,
                "entry_recall": qs.get("entry_recall"),
                "duplicate_records": qs.get("duplicate_records"),
                "false_records": qs.get("false_records"),
                "attribute_accuracy": qs.get("attribute_accuracy"),
                "hallucination_rate": qs.get("hallucination_rate"),
                "time_to_post_p50_ms": qs.get("time_to_post_p50_ms"),
            }
        )
    ab_csv = repo / "results" / "ab_dataset_bench" / "bench_table.csv"
    if ab_csv.is_file():
        rows = list(csv.DictReader(ab_csv.open()))
        by_cfg: dict[str, list[dict]] = {}
        for r in rows:
            by_cfg.setdefault(r.get("config_id") or r.get("config") or "?", []).append(r)

        def _agg(cfg_rows: list[dict]) -> dict:
            walls, pt, ct = [], [], []
            people = 0
            for r in cfg_rows:
                try:
                    walls.append(float(r.get("wall_s") or r.get("wall_ms", 0) / 1000.0))
                except (TypeError, ValueError):
                    pass
                for key, bucket in (("prompt_tokens", pt), ("completion_tokens", ct)):
                    try:
                        if r.get(key) not in (None, ""):
                            bucket.append(float(r[key]))
                    except (TypeError, ValueError):
                        pass
                try:
                    if int(float(r.get("n_people") or r.get("people") or 0)) > 0:
                        people += 1
                except (TypeError, ValueError):
                    pass
            return {
                "n": len(cfg_rows),
                "mean_wall_s": round(_mean(walls), 3),
                "mean_prompt_tokens": round(_mean(pt), 1) if pt else None,
                "mean_completion_tokens": round(_mean(ct), 1) if ct else None,
                "frames_with_person": people,
            }

        out["ab_q4_bf16"] = {k: _agg(v) for k, v in by_cfg.items()}
    md = repo / "results" / "ab_dataset_bench" / "FINAL_Q4_vs_BF16_10.md"
    if md.is_file():
        out["ab_summary_md"] = str(md)
    return out


def list_frames(root: Path, limit: int, stride: int, skip: int) -> list[Path]:
    files = sorted(root.glob("*.jpg"))
    if not files:
        files = sorted(root.glob("*.jpeg"))
    files = files[skip:]
    if stride > 1:
        files = files[::stride]
    return files[:limit]


def measure_gate(
    frames: list[Path],
    det: OnnxYoloPersonDetector,
    *,
    use_motion: bool = True,
) -> dict:
    """Single-pass gate timing (no double detect). Mirrors LiveGatePipeline short-circuit."""
    from io import BytesIO

    from PIL import Image

    from gate.presence import PresenceBox, crop_presence_jpeg

    motion = MotionGate(threshold=40.0, cooldown_s=0.0, streak=1)
    tracker = MockTracker(iou_threshold=0.3)
    identities = IdentityStore(embed_threshold=0.82)
    queue = BoundedDescriptionQueue(bound=8, drop_policy="keep_best_per_track")
    # Pipeline object only for snapshot-compatible counters
    pipe = LiveGatePipeline(
        motion=motion,
        tracker=tracker,
        identities=identities,
        queue=queue,
        detector=det,
        use_motion_prefilter=use_motion,
    )

    motion_ms: list[float] = []
    detect_ms: list[float] = []
    track_reid_ms: list[float] = []
    total_ms: list[float] = []
    offered_jobs = 0
    frames_with_person = 0
    motion_skip = 0

    t0_all = time.perf_counter()
    for i, path in enumerate(frames):
        jpeg = path.read_bytes()
        t0 = time.perf_counter()
        pipe.stats.frames += 1

        tm0 = time.perf_counter()
        md = motion.observe(jpeg, mono=time.monotonic())
        motion_ms.append((time.perf_counter() - tm0) * 1000.0)

        if use_motion and (not md.moved) and i > 0 and not tracker.active_tracks():
            motion_skip += 1
            total_ms.append((time.perf_counter() - t0) * 1000.0)
            continue
        if md.moved:
            pipe.stats.motion_fires += 1

        td0 = time.perf_counter()
        dets = det.detect_jpeg(jpeg)
        detect_ms.append((time.perf_counter() - td0) * 1000.0)
        pipe.stats.detect_calls += 1
        pipe.stats.detector_name = type(det).__name__
        if dets:
            frames_with_person += 1

        tr0 = time.perf_counter()
        tracks = tracker.update(dets)
        if not tracks:
            pipe.stats.skipped_no_person += 1
            track_reid_ms.append((time.perf_counter() - tr0) * 1000.0)
            total_ms.append((time.perf_counter() - t0) * 1000.0)
            continue

        ow, oh = Image.open(BytesIO(jpeg)).size
        for tr in tracks:
            box = tr.box
            h = box[3] - box[1]
            if h < 64.0:
                continue
            pbox = PresenceBox(
                x0=int(box[0]),
                y0=int(box[1]),
                x1=int(box[2]),
                y1=int(box[3]),
                width=ow,
                height=oh,
                area_frac=max(0.0, (box[2] - box[0]) * (box[3] - box[1]))
                / float(max(1, ow * oh)),
                height_frac=max(0.0, box[3] - box[1]) / float(max(1, oh)),
                width_frac=max(0.0, box[2] - box[0]) / float(max(1, ow)),
                edge_touch=False,
                source="det",
            )
            try:
                crop, _ = crop_presence_jpeg(jpeg, pbox)
            except Exception:  # noqa: BLE001
                crop = jpeg
            decision = identities.decide(
                track_id=tr.track_id, embedding=crop_embedding(crop)
            )
            if decision.action == "reuse_no_vlm":
                pipe.stats.skipped_no_vlm += 1
                continue
            quality = float(tr.score) * (h / 1000.0)
            from live_gate_pipeline import CandidateJob

            job = CandidateJob(
                track_id=tr.track_id,
                person_id=str(decision.person_id),
                jpeg=crop,
                box=box,
                quality=quality,
                det_score=float(tr.score),
                frame_index=i,
                need_vlm=True,
            )
            qd = queue.offer(job)
            if qd.accepted:
                pipe.stats.queued += 1
                offered_jobs += 1
        track_reid_ms.append((time.perf_counter() - tr0) * 1000.0)
        total_ms.append((time.perf_counter() - t0) * 1000.0)

    wall_s = time.perf_counter() - t0_all
    return {
        "n_frames": len(frames),
        "wall_s": round(wall_s, 3),
        "motion_skip_frames": motion_skip,
        "frames_with_person_detect": frames_with_person,
        "jobs_offered": offered_jobs,
        "pipeline": pipe.stats.snapshot(),
        "reid": identities.snapshot(),
        "queue": queue.snapshot(),
        "latency_ms": {
            "motion_mean": round(_mean(motion_ms), 3),
            "motion_p50": round(_pct(motion_ms, 50), 3),
            "detect_mean": round(_mean(detect_ms), 3),
            "detect_p50": round(_pct(detect_ms, 50), 3),
            "detect_p95": round(_pct(detect_ms, 95), 3),
            "track_reid_mean": round(_mean(track_reid_ms), 3),
            "track_reid_p50": round(_pct(track_reid_ms, 50), 3),
            "gate_total_mean": round(_mean(total_ms), 3),
            "gate_total_p50": round(_pct(total_ms, 50), 3),
            "gate_total_p95": round(_pct(total_ms, 95), 3),
            "budget_detect_ms": 100.0,
            "detect_pass_budget": (_mean(detect_ms) < 100.0) if detect_ms else None,
        },
        "filter_rates": {
            "pct_motion_skip": round(100.0 * motion_skip / max(1, len(frames)), 2),
            "pct_frames_with_person": round(
                100.0 * frames_with_person / max(1, len(detect_ms) or 1), 2
            ),
            "vlm_jobs_per_frame": round(offered_jobs / max(1, len(frames)), 4),
            "est_vlm_calls_if_ungated": len(frames),
            "est_vlm_calls_gated": offered_jobs,
            "est_vlm_reduction_pct": round(
                100.0 * (1.0 - offered_jobs / max(1, len(frames))), 2
            ),
        },
    }


def optional_vlm_sample(
    frames: list[Path],
    det: OnnxYoloPersonDetector,
    vlm_url: str,
    limit: int,
    max_edge: int,
) -> dict:
    from live_clothing_bridge import describe_with_vlm
    from gate.presence import PresenceBox, crop_presence_jpeg
    from io import BytesIO
    from PIL import Image

    prompt_path = REPO / "configs" / "prompts" / "b0_people_v1.txt"
    prompt = (
        prompt_path.read_text(encoding="utf-8")
        if prompt_path.is_file()
        else "Describe each visible person's clothing as JSON with people[]."
    )

    def resize(jpeg: bytes) -> bytes:
        from vlm_image_prep import fit_long_edge_jpeg

        out, _ = fit_long_edge_jpeg(jpeg, max_edge)
        return out

    full_rows = []
    crop_rows = []
    for path in frames:
        if len(full_rows) >= limit:
            break
        jpeg = path.read_bytes()
        dets = det.detect_jpeg(jpeg)
        if not dets:
            continue
        d0 = dets[0]
        with Image.open(BytesIO(jpeg)) as im:
            ow, oh = im.size
        pbox = PresenceBox(
            x0=int(d0.x0),
            y0=int(d0.y0),
            x1=int(d0.x1),
            y1=int(d0.y1),
            width=ow,
            height=oh,
            area_frac=0.1,
            height_frac=0.5,
            width_frac=0.3,
            edge_touch=False,
            source="det",
        )
        try:
            crop, _ = crop_presence_jpeg(jpeg, pbox)
        except Exception:  # noqa: BLE001
            crop = jpeg

        for label, blob, bucket in (
            ("full_ungated", jpeg, full_rows),
            ("crop_gated", crop, crop_rows),
        ):
            payload = resize(blob)
            t0 = time.perf_counter()
            people, raw = describe_with_vlm(
                payload,
                prompt=prompt,
                server=vlm_url.rstrip("/"),
                max_tokens=384,
                timeout_s=1200.0,
                enable_thinking=False,
            )
            wall = time.perf_counter() - t0
            usage = {}
            if isinstance(raw, dict):
                usage = raw.get("usage") or {}
            bucket.append(
                {
                    "frame": path.name,
                    "mode": label,
                    "wall_s": round(wall, 3),
                    "n_people": len(people) if people else 0,
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                }
            )

    def _summ(rows: list[dict]) -> dict:
        return {
            "n": len(rows),
            "mean_wall_s": round(_mean([r["wall_s"] for r in rows]), 3),
            "mean_prompt_tokens": round(
                _mean([float(r["prompt_tokens"]) for r in rows if r.get("prompt_tokens") is not None]),
                1,
            )
            if any(r.get("prompt_tokens") is not None for r in rows)
            else None,
            "mean_completion_tokens": round(
                _mean(
                    [
                        float(r["completion_tokens"])
                        for r in rows
                        if r.get("completion_tokens") is not None
                    ]
                ),
                1,
            )
            if any(r.get("completion_tokens") is not None for r in rows)
            else None,
            "rows": rows,
        }

    return {"full_ungated": _summ(full_rows), "crop_gated": _summ(crop_rows)}


def render_md(report: dict) -> str:
    g = report["gate"]
    lat = g["latency_ms"]
    fr = g["filter_rates"]
    lines = [
        "# Gate vs baseline comparison",
        "",
        f"Generated: `{report['generated_utc']}`",
        f"Frames: `{report['frames_root']}` (n={g['n_frames']}, stride/skip applied)",
        f"ONNX: `{report['onnx']}` input_size={report['input_size']}",
        "",
        "## Component latency (gated path, this run)",
        "",
        "| Component | mean ms | p50 ms | p95 ms | notes |",
        "|-----------|--------:|-------:|-------:|-------|",
        f"| Motion prefilter | {lat['motion_mean']} | {lat['motion_p50']} | — | skip when static |",
        f"| ONNX detect | {lat['detect_mean']} | {lat['detect_p50']} | {lat['detect_p95']} | budget 100 ms; pass={lat['detect_pass_budget']} |",
        f"| Track + re-id | {lat['track_reid_mean']} | {lat['track_reid_p50']} | — | IoU track + HSV embed |",
        f"| **Gate total / frame** | **{lat['gate_total_mean']}** | **{lat['gate_total_p50']}** | **{lat['gate_total_p95']}** | includes short-circuits |",
        "",
        "## Gate filter / VLM load",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| Motion-skip frames | {g['motion_skip_frames']} ({fr['pct_motion_skip']}%) |",
        f"| Detect frames with person | {g['frames_with_person_detect']} |",
        f"| VLM jobs offered (gated) | {fr['est_vlm_calls_gated']} |",
        f"| If ungated (1 VLM / frame) | {fr['est_vlm_calls_if_ungated']} |",
        f"| Est. VLM call reduction | {fr['est_vlm_reduction_pct']}% |",
        "",
        "## Saved baseline accuracy (B0 harness — not re-run)",
        "",
    ]
    if report["saved_baseline"]["b0_quality"]:
        lines += [
            "| Run | entry_recall | dup | false | attr | hall | t_post_p50_ms |",
            "|-----|-------------:|----:|------:|-----:|-----:|--------------:|",
        ]
        for r in report["saved_baseline"]["b0_quality"]:
            lines.append(
                f"| {r['run'][:40]} | {r.get('entry_recall')} | {r.get('duplicate_records')} | "
                f"{r.get('false_records')} | {r.get('attribute_accuracy')} | "
                f"{r.get('hallucination_rate')} | {r.get('time_to_post_p50_ms')} |"
            )
    else:
        lines.append("_No `results/b0_*/quality_report.json` on this machine._")

    lines += ["", "## Saved VLM latency/tokens (AB Q4 vs BF16 — not re-run)", ""]
    ab = report["saved_baseline"].get("ab_q4_bf16")
    if ab:
        lines += [
            "| Config | n | mean wall s | mean prompt tok | mean compl tok | frames w/ person |",
            "|--------|--:|------------:|----------------:|---------------:|-----------------:|",
        ]
        for cfg, a in sorted(ab.items()):
            lines.append(
                f"| {cfg} | {a['n']} | {a['mean_wall_s']} | {a['mean_prompt_tokens']} | "
                f"{a['mean_completion_tokens']} | {a['frames_with_person']} |"
            )
    else:
        lines.append("_No `results/ab_dataset_bench/bench_table.csv`._")

    vlm = report.get("vlm_sample")
    if vlm:
        lines += [
            "",
            "## Live VLM sample (this run)",
            "",
            "| Mode | n | mean wall s | mean prompt tok | mean compl tok |",
            "|------|--:|------------:|----------------:|---------------:|",
        ]
        for key in ("full_ungated", "crop_gated"):
            a = vlm[key]
            lines.append(
                f"| {key} | {a['n']} | {a['mean_wall_s']} | {a['mean_prompt_tokens']} | "
                f"{a['mean_completion_tokens']} |"
            )
        lines += [
            "",
            "Ungated ≈ baseline every-frame cost; gated crop ≈ our path when a person is kept.",
        ]

    lines += [
        "",
        "## Overall (how to read)",
        "",
        "- **Baseline overall latency** ≈ AB mean wall (Q4 or BF16) × frames sent to VLM.",
        "- **Gated overall latency** ≈ Σ gate_total_ms + (VLM jobs × mean VLM wall).",
        "- Detector is currently **above** 100 ms at 640² on Pi; tune imgsz/INT8 after live check.",
        "",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument(
        "--onnx",
        type=Path,
        default=REPO / "models" / "detectors" / "yolov8n_int8_320.onnx",
        help="ONNX tip (prefer yolov8n_int8_320 / yolov8n_320 for D04 <100 ms)",
    )
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--skip", type=int, default=100, help="skip early empty corridor frames")
    ap.add_argument("--score-threshold", type=float, default=0.4)
    ap.add_argument(
        "--no-motion-prefilter",
        action="store_true",
        help="Always run detect (use for disk-frame benches; motion starves strided stills)",
    )
    ap.add_argument("--vlm-url", default="")
    ap.add_argument("--vlm-limit", type=int, default=0)
    ap.add_argument("--vlm-max-edge", type=int, default=600)
    ap.add_argument(
        "--out-root",
        type=Path,
        default=REPO / "results" / "gate_vs_baseline",
    )
    args = ap.parse_args()

    frames = list_frames(args.frames, args.limit, args.stride, args.skip)
    if not frames:
        print(f"no frames in {args.frames}", file=sys.stderr)
        return 2
    if not args.onnx.is_file():
        print(f"missing onnx: {args.onnx}", file=sys.stderr)
        return 2

    det = OnnxYoloPersonDetector(
        model_path=args.onnx,
        score_threshold=args.score_threshold,
        input_size=320,
    )
    det.load()

    gate = measure_gate(frames, det, use_motion=not args.no_motion_prefilter)
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "frames_root": str(args.frames),
        "onnx": str(args.onnx),
        "input_size": det.input_size,
        "limit": args.limit,
        "stride": args.stride,
        "skip": args.skip,
        "saved_baseline": load_saved_baseline(REPO),
        "gate": gate,
        "detector_stats": det.stats.snapshot(),
    }
    if args.vlm_url and args.vlm_limit > 0:
        report["vlm_sample"] = optional_vlm_sample(
            frames, det, args.vlm_url, args.vlm_limit, args.vlm_max_edge
        )

    stamp = report["generated_utc"]
    out = args.out_root / stamp
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = render_md(report)
    (out / "SUMMARY.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
