#!/usr/bin/env python3
"""T3: queue-length series during tip-like stream replay (gate path, no live camera).

Walks a frozen stream through LiveGatePipeline at a processing FPS, drains the
bounded queue with a fixed mock service time (or real VLM if --vlm-url set),
and writes a queue-length time series + drop/arrival summary for P3/T3 evidence.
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
from gate.reid import IdentityStore  # noqa: E402
from gate.tracker import MockTracker  # noqa: E402
from in_flight_guard import InFlightGuard  # noqa: E402
from live_gate_pipeline import LiveGatePipeline  # noqa: E402
from live_motion_gate import MotionGate  # noqa: E402
from opt_queue import BoundedDescriptionQueue  # noqa: E402


def _data_root(hint: Path | None) -> Path:
    if hint and hint.is_dir():
        return hint
    for cand in (Path.home() / "data", Path("/data")):
        if cand.is_dir():
            return cand
    return Path.home() / "data"


def resolve_frame(data_root: Path, rel: str) -> Path | None:
    p = data_root / rel
    return p if p.is_file() else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--score-threshold", type=float, default=0.40)
    ap.add_argument("--input-size", type=int, default=320)
    ap.add_argument("--process-fps", type=float, default=3.0)
    ap.add_argument("--queue-bound", type=int, default=8)
    ap.add_argument("--service-s", type=float, default=0.05, help="mock drain time per job")
    ap.add_argument(
        "--vlm-url",
        default="",
        help="if set, drain each queued job with a real VLM describe (overrides mock service_s)",
    )
    ap.add_argument("--vlm-max-edge", type=int, default=600)
    ap.add_argument("--vlm-max-tokens", type=int, default=384)
    ap.add_argument("--vlm-job-limit", type=int, default=0, help="0=unlimited real VLM drains")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument(
        "--motion-prefilter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="default off for strided stream replay (motion needs dense frames)",
    )
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    stream = json.loads(args.stream.read_text(encoding="utf-8"))
    frames = list(stream.get("frames") or [])
    data_root = _data_root(args.data_root)

    det = OnnxYoloPersonDetector(
        Path(args.model), input_size=args.input_size, score_threshold=args.score_threshold
    )
    det.load()
    queue = BoundedDescriptionQueue(bound=args.queue_bound, drop_policy="keep_best_per_track")
    pipe = LiveGatePipeline(
        motion=MotionGate(),
        tracker=MockTracker(),
        identities=IdentityStore(),
        queue=queue,
        detector=det,
        in_flight=InFlightGuard(max_retries=1),
        use_motion_prefilter=bool(args.motion_prefilter),
    )

    vlm_client = None
    vlm_rows: list[dict] = []
    if args.vlm_url.strip():
        from live_clothing_bridge import LIVE_PROMPT_SUFFIX, parse_people_json  # noqa: WPS433
        from vlm_client import VLMClient  # noqa: WPS433
        from vlm_image_prep import fit_long_edge_jpeg  # noqa: WPS433

        prompt = (REPO / "configs/prompts/b0_people_v1.txt").read_text(encoding="utf-8").rstrip()
        vlm_client = VLMClient(
            args.vlm_url.strip(),
            prompt + LIVE_PROMPT_SUFFIX,
            args.vlm_max_tokens,
            900.0,
            chat_template_kwargs={"enable_thinking": False},
        )

    def _drain_one(job_jpeg: bytes | None, *, phase: str) -> float:
        """Return wall seconds spent draining one job."""
        nonlocal served
        if vlm_client is None or job_jpeg is None:
            time.sleep(max(0.0, args.service_s))
            served += 1
            return float(args.service_s)
        if args.vlm_job_limit > 0 and len(vlm_rows) >= args.vlm_job_limit:
            # Cap real VLM calls; remaining jobs mock-drain so queue empties.
            time.sleep(0.01)
            served += 1
            return 0.01
        send, wh = fit_long_edge_jpeg(job_jpeg, args.vlm_max_edge)
        t0 = time.perf_counter()
        result = vlm_client.describe(send)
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
        vlm_rows.append(
            {
                "phase": phase,
                "wall_s": round(wall, 3),
                "send_wh": list(wh),
                "n_people": len(people),
                "people": people,
                "error": err,
            }
        )
        served += 1
        print(
            json.dumps(
                {
                    "vlm_drain": True,
                    "phase": phase,
                    "n_people": len(people),
                    "wall_s": round(wall, 3),
                    "served": served,
                }
            ),
            flush=True,
        )
        return wall

    series = []
    arrivals = 0
    served = 0
    t_wall0 = time.perf_counter()
    next_service = 0.0
    dt = 1.0 / max(0.1, args.process_fps)
    # Remember last jpeg that caused an enqueue for real-VLM drain payload.
    last_queued_jpeg: bytes | None = None

    limit = len(frames) if args.max_frames <= 0 else min(len(frames), args.max_frames)
    for i in range(0, limit, max(1, args.stride)):
        fr = frames[i]
        path = resolve_frame(data_root, fr["path"])
        if path is None:
            continue
        jpeg = path.read_bytes()
        before = len(queue)
        mono = time.monotonic()
        pipe.process_jpeg(jpeg, mono=mono, frame_index=i)
        after = len(queue)
        if after > before:
            arrivals += after - before
            last_queued_jpeg = jpeg
        now = time.perf_counter() - t_wall0
        if vlm_client is not None:
            # Real VLM: drain as soon as queue non-empty (serial tip).
            while len(queue) > 0:
                job = queue.pop()
                # Prefer jpeg attached to job if present; else last enqueue frame.
                payload = last_queued_jpeg
                if isinstance(job, dict):
                    payload = job.get("jpeg") or job.get("image_jpeg") or payload
                elif hasattr(job, "jpeg"):
                    payload = getattr(job, "jpeg") or payload
                _drain_one(payload if isinstance(payload, (bytes, bytearray)) else last_queued_jpeg, phase="online")
                now = time.perf_counter() - t_wall0
        else:
            while len(queue) > 0 and now >= next_service:
                queue.pop()
                served += 1
                next_service = now + args.service_s
                now = time.perf_counter() - t_wall0
        depth = len(queue)
        pipe.stats.note_queue_depth(depth, mono=now)
        if i % 30 == 0 or depth > 0:
            series.append(
                {
                    "frame_i": i,
                    "stream_t": fr.get("t"),
                    "wall_s": round(now, 3),
                    "queue_len": depth,
                    "queued_cum": pipe.stats.queued,
                }
            )
        # pace to process-fps in wall time lightly (skip sleep if behind)
        target = (i / max(1, args.stride)) * dt
        lag = target - (time.perf_counter() - t_wall0)
        if lag > 0.002:
            time.sleep(min(lag, dt))

    # end-of-stream drain
    drain_steps = 0
    while len(queue) > 0:
        depth = len(queue)
        queue.pop()
        wall = _drain_one(last_queued_jpeg, phase="eos_drain") if vlm_client is not None else 0.0
        if vlm_client is None:
            served += 1
        drain_steps += 1
        now = time.perf_counter() - t_wall0
        series.append(
            {
                "frame_i": None,
                "phase": "drain",
                "wall_s": round(now, 3),
                "queue_len": depth - 1,
                "vlm_wall_s": round(wall, 3) if vlm_client is not None else None,
            }
        )
        if drain_steps > 10_000:
            break

    snap = pipe.stats.snapshot()
    qstats = queue.snapshot()
    drops = int(qstats.get("dropped_jobs") or qstats.get("rejected_incoming") or 0)
    missed_people_proxy = max(0, arrivals - served) if vlm_client is None else max(0, arrivals - len(vlm_rows))

    doc = {
        "schema": "edgelog_t3_queue_series_v1",
        "stream": str(args.stream),
        "stream_id": stream.get("stream_id") or args.stream.stem,
        "process_fps": args.process_fps,
        "queue_bound": args.queue_bound,
        "score_threshold": args.score_threshold,
        "service_s_mock": None if vlm_client is not None else args.service_s,
        "vlm_url": args.vlm_url.strip() or None,
        "vlm_max_edge": args.vlm_max_edge if vlm_client is not None else None,
        "vlm_jobs": vlm_rows,
        "vlm_jobs_n": len(vlm_rows),
        "vlm_mean_wall_s": (
            round(sum(r["wall_s"] for r in vlm_rows) / len(vlm_rows), 3) if vlm_rows else None
        ),
        "arrivals_proxy": arrivals,
        "served": served,
        "missed_people_proxy": missed_people_proxy,
        "drops_from_queue_stats": drops,
        "pipeline_stats": snap,
        "queue_stats": qstats,
        "series": series,
        "claim_level": (
            "tip_gate_queue_series_real_vlm_drain"
            if vlm_client is not None
            else "tip_gate_queue_series_mock_service_not_full_vlm_1x"
        ),
        "keep_discard": {
            "affinity_split_2_3": "keep_tip_measured",
            "cache_prompt": "keep_off_until_reuse_proven_safe",
            "bounded_queue": "keep",
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    # also CSV-ish plot input
    plot = args.out.with_suffix(".series.jsonl")
    with plot.open("w", encoding="utf-8") as fh:
        for row in series:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {args.out} series_n={len(series)} peak={snap.get('queue_peak')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
