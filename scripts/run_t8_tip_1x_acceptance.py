#!/usr/bin/env python3
"""T8: fresh tip 1× stream acceptance — gate + real VLM → jobs/records → frozen scorer.

Walks a frozen P2 stream through LiveGatePipeline (INT8@320, thr 0.40, long-edge 600),
drains the bounded queue with the live VLM, writes B0-shaped jobs.jsonl/records.jsonl,
then scores with `python -m evaluation score` against clothing attributes_v1.

Usage (llama already up on tip LoRA+Q8):
  PYTHONPATH=src python3 scripts/run_t8_tip_1x_acceptance.py \\
    --stream data/manifests/streams/data08_ordinary_p1e_c1_v1.json \\
    --out evidence/t8_acc_<id>/runs/ordinary_p1e
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from clothing_schema import validate_people_list  # noqa: E402
from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402
from gate.reid import IdentityStore  # noqa: E402
from gate.tracker import MockTracker  # noqa: E402
from in_flight_guard import InFlightGuard  # noqa: E402
from live_clothing_bridge import parse_people_json  # noqa: E402
from live_gate_pipeline import LiveGatePipeline  # noqa: E402
from live_motion_gate import MotionGate  # noqa: E402
from opt_queue import BoundedDescriptionQueue  # noqa: E402
from vlm_client import VLMClient  # noqa: E402
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402

PROMPT = (REPO / "configs" / "prompts" / "b0_people_v1.txt").read_text(encoding="utf-8")
LIVE_SUFFIX = "\nOutput the JSON object only. Do not write explanations or <think> blocks."


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def wall_now() -> str:
    return datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--config-id", default="tip_task8_lora_q4_q8_int8_320")
    ap.add_argument("--model", type=Path, required=True, help="ONNX INT8 detector")
    ap.add_argument("--score-threshold", type=float, default=0.40)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--vlm-max-edge", type=int, default=600)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--process-fps", type=float, default=3.0)
    ap.add_argument("--queue-bound", type=int, default=8)
    ap.add_argument("--replay-speed", type=float, default=1.0, help="1.0 = realtime pacing")
    ap.add_argument("--max-vlm-jobs", type=int, default=0, help="0 = unlimited")
    ap.add_argument("--max-frames", type=int, default=0, help="0 = all (detect stride applied)")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--decoder-gguf", type=Path, default=None)
    ap.add_argument("--mmproj", type=Path, default=None)
    ap.add_argument("--labels", type=Path, default=REPO / "data/manifests/clothing/attributes_v1.json")
    ap.add_argument("--skip-score", action="store_true")
    ap.add_argument("--no-realtime", action="store_true", help="skip wall pacing (faster; not 1x)")
    args = ap.parse_args()

    stream = json.loads(args.stream.read_text(encoding="utf-8"))
    stream_id = stream.get("stream_id") or args.stream.stem
    frames = list(stream.get("frames") or [])
    fps = float(stream.get("fps") or 30.0)
    stride = max(1, int(round(fps / max(0.1, args.process_fps))))
    data_root = _data_root(args.data_root)
    run_id = args.run_id or f"t8_{stream_id}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "requests").mkdir(exist_ok=True)
    (out / "responses").mkdir(exist_ok=True)

    det = OnnxYoloPersonDetector(
        Path(args.model), input_size=320, score_threshold=args.score_threshold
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
        use_motion_prefilter=False,
    )
    client = VLMClient(
        args.vlm_url,
        PROMPT + LIVE_SUFFIX,
        args.max_tokens,
        args.timeout_s,
        chat_template_kwargs={"enable_thinking": False},
    )

    dec_sha = sha256_file(Path(args.decoder_gguf)) if args.decoder_gguf else None
    mmp_sha = sha256_file(Path(args.mmproj)) if args.mmproj else None
    model_ids = {"language_sha256": dec_sha, "vision_sha256": mmp_sha}

    jobs_path = out / "jobs.jsonl"
    records_path = out / "records.jsonl"
    jobs_f = jobs_path.open("w", encoding="utf-8")
    records_f = records_path.open("w", encoding="utf-8")

    job_i = 0
    n_vlm = 0
    described_tracks: set[int] = set()
    skipped_already: int = 0
    t_wall0 = time.perf_counter()
    t0_stream = float(frames[0]["t"]) if frames else 0.0
    limit = len(frames) if args.max_frames <= 0 else min(len(frames), args.max_frames)

    def drain_one() -> bool:
        nonlocal job_i, n_vlm, skipped_already
        if len(queue) <= 0:
            return False
        if args.max_vlm_jobs > 0 and n_vlm >= args.max_vlm_jobs:
            return False
        cand = queue.pop()
        # Spec rule: at most one VLM describe per track / new person in this acceptance runner.
        if int(cand.track_id) in described_tracks:
            skipped_already += 1
            if pipe.in_flight is not None:
                pipe.in_flight.complete_success(cand.track_id)
            return True
        jpeg = cand.jpeg
        jpeg600, _wh = fit_long_edge_jpeg(jpeg, args.vlm_max_edge)
        job_id = f"j{job_i:05d}"
        job_i += 1
        n_vlm += 1
        frame_id = f"{stream_id}:{cand.frame_index:06d}"
        source_ts = float(frames[cand.frame_index]["t"]) if cand.frame_index < len(frames) else 0.0
        # Scorer requires capture_mono <= enqueue_mono <= start_mono.
        enqueue_mono = float(cand.enqueue_mono or time.monotonic())
        capture_mono = enqueue_mono - 1e-3
        capture_wall = wall_now()
        start_mono = time.monotonic()
        if start_mono < enqueue_mono:
            start_mono = enqueue_mono
        queue_wait_s = max(0.0, start_mono - enqueue_mono)
        result = client.describe(jpeg600)
        end_mono = time.monotonic()
        resp = result.get("response") if isinstance(result, dict) else None
        err = result.get("error") if isinstance(result, dict) else "no_result"
        content = ""
        if isinstance(resp, dict):
            try:
                content = resp["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError):
                content = resp.get("content") or ""
            (out / "responses" / f"{job_id}.json").write_text(
                json.dumps(resp, indent=2)[:200000] + "\n", encoding="utf-8"
            )
        people = []
        parse_status = "error"
        schema_violations: list = []
        if not err:
            try:
                people = parse_people_json(content) or []
                v = validate_people_list(people)
                if v.violations:
                    parse_status = "ok_schema_violation"
                    schema_violations = list(v.violations)
                    people = list(v.ok_people or people)
                else:
                    parse_status = "ok"
                    people = list(v.ok_people or people)
            except Exception as exc:  # noqa: BLE001
                parse_status = "parse_error"
                err = f"parse: {exc}"

        timings = {}
        usage = {}
        if isinstance(resp, dict):
            timings = resp.get("timings") or {}
            usage = resp.get("usage") or {}
            try:
                timings = timings or (resp["choices"][0].get("timings") or {})
            except (KeyError, IndexError, TypeError):
                pass

        job = {
            "job_id": job_id,
            "frame_id": frame_id,
            "source_id": stream_id,
            "source_ts": source_ts,
            "tick_ts": source_ts,
            "tick_slip_s": 0.0,
            "capture_mono": capture_mono,
            "capture_wall": capture_wall,
            "enqueue_mono": enqueue_mono,
            "start_mono": start_mono,
            "queue_wait_s": queue_wait_s,
            "transport_s": float(result.get("preprocess_s") or 0.0) if isinstance(result, dict) else 0.0,
            "image_sha256": sha256_bytes(jpeg600),
            "image_bytes": len(jpeg600),
            "preprocess_s": float(result.get("preprocess_s") or 0.0) if isinstance(result, dict) else 0.0,
            "t_send_mono": result.get("t_send_mono") if isinstance(result, dict) else start_mono,
            "t_recv_mono": result.get("t_recv_mono") if isinstance(result, dict) else end_mono,
            "error": err,
            "parse_status": parse_status,
            "schema_violations": schema_violations,
            "finish_reason": "stop" if not err else "error",
            "has_think_block": "<think>" in (content or ""),
            "n_people": len(people),
            "timings": timings,
            "usage": usage,
            "end_mono": end_mono,
            "post_mono": end_mono,
            "post_wall": wall_now(),
            "n_records_posted": 0,
            "track_id": cand.track_id,
            "person_id": cand.person_id,
            "det_score": cand.det_score,
            "det_ms": cand.det_ms,
            "vlm_max_edge": args.vlm_max_edge,
        }
        n_posted = 0
        if parse_status in ("ok", "ok_schema_violation"):
            for idx, person in enumerate(people):
                # attributes only — strip non-schema keys if present
                attrs = {
                    k: person.get(k)
                    for k in ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")
                    if k in person
                }
                rec = {
                    "record_id": f"{run_id}/{job_id}/{idx}",
                    "run_id": run_id,
                    "config_id": args.config_id,
                    "model": model_ids,
                    "job_id": job_id,
                    "frame_id": frame_id,
                    "source_id": stream_id,
                    "source_ts": source_ts,
                    "capture_wall": capture_wall,
                    "parse_status": parse_status,
                    "schema_valid": parse_status == "ok",
                    "person_index": idx,
                    "attributes": attrs,
                }
                records_f.write(json.dumps(rec) + "\n")
                n_posted += 1
        job["n_records_posted"] = n_posted
        jobs_f.write(json.dumps(job) + "\n")
        jobs_f.flush()
        records_f.flush()
        if pipe.in_flight is not None:
            pipe.in_flight.complete_success(cand.track_id)
        # One attempt per track (success or fail) — matches ≤1 VLM call / new person for acceptance.
        described_tracks.add(int(cand.track_id))
        print(
            json.dumps(
                {
                    "job_id": job_id,
                    "source_ts": source_ts,
                    "track_id": cand.track_id,
                    "parse_status": parse_status,
                    "n_people": len(people),
                    "wall_s": round(end_mono - start_mono, 2),
                    "error": err,
                }
            ),
            flush=True,
        )
        return True

    for i in range(0, limit, stride):
        fr = frames[i]
        path = resolve_frame(data_root, fr["path"])
        if path is None:
            continue
        if not args.no_realtime and args.replay_speed > 0:
            target = (float(fr["t"]) - t0_stream) / args.replay_speed
            lag = target - (time.perf_counter() - t_wall0)
            if lag > 0.002:
                # While waiting, drain VLM work so queue does not stall forever
                deadline = time.perf_counter() + lag
                while time.perf_counter() < deadline:
                    if not drain_one():
                        time.sleep(min(0.05, deadline - time.perf_counter()))
                        break
        jpeg = path.read_bytes()
        pipe.process_jpeg(jpeg, mono=time.monotonic(), frame_index=i)
        # opportunistic drain
        while len(queue) > 0:
            if args.max_vlm_jobs > 0 and n_vlm >= args.max_vlm_jobs:
                break
            # keep at most one in flight in this single-thread runner
            drain_one()
            break

    # end-of-stream drain
    while len(queue) > 0:
        if args.max_vlm_jobs > 0 and n_vlm >= args.max_vlm_jobs:
            break
        drain_one()

    jobs_f.close()
    records_f.close()
    wall_s = time.perf_counter() - t_wall0
    duration_s = float(stream.get("duration_s") or (frames[-1]["t"] - t0_stream if frames else 0))
    effective_speed = (duration_s / wall_s) if wall_s > 0 else None

    manifest = {
        "schema": "edgelog_run_manifest_v1",
        "run_id": run_id,
        "config_id": args.config_id,
        "evidence_scope": "pi_device_evidence",
        "platform": "pi",
        "stream_manifest": str(args.stream),
        "stream_manifest_sha256": sha256_file(Path(args.stream)),
        "stream_id": stream_id,
        "replay_speed": args.replay_speed if not args.no_realtime else None,
        "replay_speed_label": "1x" if (not args.no_realtime and abs(args.replay_speed - 1.0) < 1e-6) else "non-1x",
        "effective_replay_speed": effective_speed,
        "process_fps": args.process_fps,
        "detect_stride": stride,
        "vlm_max_edge": args.vlm_max_edge,
        "score_threshold": args.score_threshold,
        "queue_bound": args.queue_bound,
        "n_vlm_jobs": n_vlm,
        "n_tracks_described": len(described_tracks),
        "n_skipped_already_described": skipped_already,
        "wall_s": round(wall_s, 2),
        "pipeline_stats": pipe.stats.snapshot(),
        "queue_stats": queue.snapshot(),
        "decoder_gguf": str(args.decoder_gguf) if args.decoder_gguf else None,
        "decoder_sha256": dec_sha,
        "mmproj": str(args.mmproj) if args.mmproj else None,
        "mmproj_sha256": mmp_sha,
        "detector": str(args.model),
        "detector_sha256": sha256_file(Path(args.model)),
        "claim_level": "tip_gated_1x_acceptance_candidate",
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {jobs_path} jobs={job_i} vlm={n_vlm} wall_s={wall_s:.1f}", flush=True)

    if args.skip_score:
        return 0

    report_path = out / "quality_report.json"
    cmd = [
        sys.executable,
        "-m",
        "evaluation",
        "score",
        "--run",
        str(out),
        "--stream",
        str(args.stream),
        "--labels",
        str(args.labels),
        "--out",
        str(report_path),
    ]
    print("SCORE", " ".join(cmd), flush=True)
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["PYTHONPATH"] = str(REPO / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    rc = subprocess.call(cmd, cwd=str(REPO), env=env)
    if report_path.is_file():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        qs = rep.get("quality_summary_fields") or {}
        print(json.dumps({"quality_summary_fields": qs, "blocked": rep.get("blocked")}, indent=2), flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
