#!/usr/bin/env python3
"""EdgeLog LIVE gate monitor v2 (Tasks 4/5/9) — stream → detect → track → re-id → VLM.

Replaces the HOG-only path when ONNX weights are present; falls back to HOG/blob
and logs the detector name in pipeline_stats.json for lineage.

  # Laptop mock
  PYTHONPATH=src python3 scripts/live_gate_monitor.py --mock --duration 20

  # Pi live (C930e)
  PYTHONPATH=src python3 scripts/live_gate_monitor.py \\
    --camera --device /dev/video0 --consent-confirmed \\
    --vlm-url http://127.0.0.1:8080 --max-fps 3 --duration 300 \\
    --onnx-model models/detectors/yolov8n.onnx \\
    --affinity 0,1

Dashboard reads results/live_dashboard/ (events, people, pipeline_stats, frame.jpg).
Frame-pass inbox: drop JPEGs into results/live_dashboard/inbox/ or POST /api/describe-frame.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from affinity import pin_process, snapshot as affinity_snapshot  # noqa: E402
from frame_quality import assess_jpeg  # noqa: E402
from gate.onnx_detector import load_detector_or_none  # noqa: E402
from gate.reid import IdentityStore, crop_embedding  # noqa: E402
from gate.tracker import MockTracker  # noqa: E402
from live_clothing_bridge import (  # noqa: E402
    ClothingEvent,
    append_event,
    describe_with_vlm,
    finish_describe,
    finish_describe_separate_people,
    mock_describe,
    note_reid_reuse,
    now_iso,
    persist_last_vlm_stats,
    record_describe_details,
    save_frame,
    LAST_VLM_STATS,
)
from in_flight_guard import InFlightGuard  # noqa: E402
from live_cctv_preview import CameraCaptureThread, FrameHub, MjpegPreviewServer  # noqa: E402
from live_gate_pipeline import CandidateJob, LiveGatePipeline  # noqa: E402
from live_motion_gate import MotionGate  # noqa: E402
from opt_queue import BoundedDescriptionQueue  # noqa: E402

DEFAULT_OUT = REPO / "results" / "live_dashboard"
PROMPT_PATH = REPO / "configs" / "prompts" / "live_people_v1.txt"


def load_prompt() -> str:
    if PROMPT_PATH.is_file():
        return PROMPT_PATH.read_text(encoding="utf-8")
    return "Describe each visible person's clothing as JSON with people[]."


def write_stats(out: Path, payload: dict) -> None:
    path = out / "pipeline_stats.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def resize_long_edge(jpeg: bytes, edge: int) -> bytes:
    """Fit long edge to ``edge`` (downscale or upscale). Crop padding unchanged upstream."""
    from vlm_image_prep import fit_long_edge_jpeg

    out, _dims = fit_long_edge_jpeg(jpeg, edge)
    return out


def print_run_metrics(
    *,
    person_id: str | None,
    detail: str,
    metrics: dict,
    det_ms: float | None = None,
) -> None:
    """Print latency / tokens / accuracy proxies to the gate terminal (demo-visible)."""
    wall = metrics.get("wall_s")
    e2e = metrics.get("e2e_job_s")
    prompt_ms = metrics.get("prompt_ms")
    pred_ms = metrics.get("predicted_ms")
    pt = metrics.get("prompt_tokens")
    ct = metrics.get("completion_tokens")
    tt = metrics.get("total_tokens")
    tok_gen = metrics.get("tok_s_gen")
    tok_wall = metrics.get("tok_s_wall")
    n_ppl = metrics.get("n_people_parsed")
    posted = metrics.get("posted")
    mode = metrics.get("mode") or "describe"
    err = metrics.get("error")
    acc = "posted" if posted else ("empty/miss" if (n_ppl == 0 or not posted) else "check")
    if err:
        acc = f"error:{err}"
    print("-------- VLM METRICS --------", flush=True)
    print(f"person={person_id or '-'}  mode={mode}  accuracy={acc}", flush=True)
    if det_ms is not None:
        print(f"detector_ms={det_ms:.1f}  (YOLO tip budget <100ms)", flush=True)
    print(
        f"latency: wall_s={wall}  e2e_job_s={e2e}  "
        f"prompt_ms={prompt_ms}  predicted_ms={pred_ms}",
        flush=True,
    )
    print(
        f"tokens: prompt={pt}  completion={ct}  total={tt}  "
        f"tok/s_gen={tok_gen}  tok/s_wall={tok_wall}",
        flush=True,
    )
    print(f"people_parsed={n_ppl}  des={(detail or '')[:120]}", flush=True)
    print("-----------------------------", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EdgeLog live gate monitor v2")
    ap.add_argument("--replay-manifest", type=Path, help="Group mode replay, JPEGs relative to manifest")
    ap.add_argument("--group", action="store_true", help="Use measured per-track camera path")
    ap.add_argument("--fast", action="store_true", help="With --group: read colours from pixels, no VLM call")
    ap.add_argument("--attrs", help="With --fast: folder holding the student model (models/attrs2): colours, glasses, bag")
    ap.add_argument("--max-wait", type=float, default=10., help="Group queue deadline from first detection")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument(
        "--inbox-only",
        action="store_true",
        help="Laptop demo: only drain dashboard inbox (video/still uploads); no synthetic mock frames",
    )
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--consent-confirmed", action="store_true")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--vlm-url", default="")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument(
        "--max-fps",
        type=float,
        default=3.0,
        help="detect/re-id/VLM process rate (doorway tip: 3 FPS)",
    )
    ap.add_argument(
        "--preview-fps",
        type=float,
        default=20.0,
        help="CCTV preview capture/stream rate (live camera only; independent of --max-fps)",
    )
    ap.add_argument(
        "--preview-port",
        type=int,
        default=8091,
        help="MJPEG CCTV preview HTTP port (live camera only)",
    )
    ap.add_argument("--queue-bound", type=int, default=8)
    ap.add_argument(
        "--vlm-max-edge",
        type=int,
        default=600,
        help="fit crop long edge to this size (upscale or downscale; default 600)",
    )
    ap.add_argument("--vlm-max-tokens", type=int, default=384)
    ap.add_argument("--vlm-timeout", type=float, default=1200.0)
    ap.add_argument("--onnx-model", type=Path, default=None)
    ap.add_argument("--motion-threshold", type=float, default=40.0)
    ap.add_argument("--motion-cooldown", type=float, default=15.0)
    ap.add_argument("--skip-quality-gate", action="store_true")
    ap.add_argument("--affinity", default="", help="comma CPUs e.g. 0,1 (Pi Task 4)")
    ap.add_argument(
        "--embed-threshold",
        type=float,
        default=0.85,
        help="re-id cosine threshold (stricter = fewer false merges)",
    )
    ap.add_argument(
        "--onnx-prefer-int8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="prefer 320² INT8 tip when present (D04 <100 ms); use --no-onnx-prefer-int8 to skip",
    )
    ap.add_argument(
        "--reuse-ttl-s",
        type=float,
        default=1200.0,
        help="Re-ID already-available window in seconds (clamped 60–1200; default 20 min)",
    )
    ap.add_argument(
        "--safe-prompt-cache",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="cache text-only system schema prefix (images stay in user turn; tip/live only)",
    )
    args = ap.parse_args(argv)

    if args.camera and not args.consent_confirmed:
        print("ERROR: --camera requires --consent-confirmed", file=sys.stderr)
        return 2
    if args.inbox_only:
        args.mock = True  # reuse mock path (no camera); skip synthetic frames below
    if args.replay_manifest and (not args.group or args.camera or args.inbox_only):
        ap.error("--replay-manifest requires --group without camera or inbox")
    if not args.mock and not args.camera and not args.inbox_only and not args.replay_manifest:
        print("ERROR: pass --mock, --inbox-only, or --camera", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "inbox").mkdir(parents=True, exist_ok=True)
    prompt = load_prompt()

    aff_report = affinity_snapshot()
    if args.affinity.strip():
        cpus = [int(x) for x in args.affinity.split(",") if x.strip() != ""]
        aff_report["pin"] = pin_process(cpus)

    if args.group:
        if not args.onnx_model or not (args.camera or args.replay_manifest):
            ap.error("--group requires --onnx-model and either --camera or --replay-manifest")
        if args.fast:
            if args.mock or args.vlm_url:
                ap.error("--fast cannot be combined with --mock or --vlm-url")
        elif args.camera and args.mock or args.inbox_only or bool(args.mock) == bool(args.vlm_url):
            ap.error("Use --vlm-url, --mock for group replay only, or --fast")
        sys.path.insert(0, str(REPO))
        from src.group_live import monitor
        return monitor(args)

    onnx_arg = args.onnx_model
    if onnx_arg is None and args.onnx_prefer_int8:
        det_dir = REPO / "models" / "detectors"
        for name in (
            "yolov8n_int8_320.onnx",
            "yolov8n_320.onnx",
            "yolov8n_int8.onnx",
            "yolov8n.onnx",
        ):
            cand = det_dir / name
            if cand.is_file():
                onnx_arg = cand
                break
    detector = load_detector_or_none(
        onnx_arg,
        repo_root=REPO,
        score_threshold=0.4,
        # Constructor default; OnnxYoloPersonDetector.load() overrides from ONNX shape.
        input_size=320,
    )
    if detector is None:
        print(
            "WARN: ONNX detector not loaded — DIAGNOSTIC HOG/blob fallback "
            "(must not claim INT8-YOLO latency).",
            flush=True,
        )
        det_name = "diagnostic_presence_hog_blob"
    else:
        det_name = f"onnx:{Path(detector.model_path).name}"
        print(f"ONNX detector ready: {detector.model_path} input_size={detector.input_size}")

    motion = MotionGate(threshold=args.motion_threshold, cooldown_s=args.motion_cooldown, streak=2)
    tracker = MockTracker(iou_threshold=0.3)
    identities = IdentityStore(
        embed_threshold=float(args.embed_threshold),
        reuse_ttl_s=float(args.reuse_ttl_s),
    )
    n_gal = identities.load_gallery_from_sqlite(args.out)
    if n_gal:
        print(f"Re-id gallery loaded from SQLite: {n_gal} people")
    print(
        f"Re-ID TTL={identities.reuse_ttl_s:.0f}s "
        f"({int(identities.reuse_ttl_s // 60)} min) — same person + same clothes → already available"
    )
    queue = BoundedDescriptionQueue(bound=int(args.queue_bound), drop_policy="keep_best_per_track")
    in_flight = InFlightGuard(max_retries=1)

    # Rate-limit "already available" feed spam (once per person per 8s).
    _last_reuse_note: dict[str, float] = {}
    _reuse_note_lock = threading.Lock()

    def on_reid_decision(payload: dict) -> None:
        if not payload.get("already_available"):
            return
        pid = str(payload.get("person_id") or "")
        if not pid:
            return
        now = time.monotonic()
        with _reuse_note_lock:
            last = _last_reuse_note.get(pid, 0.0)
            if now - last < 8.0:
                return
            _last_reuse_note[pid] = now
        try:
            note_reid_reuse(
                args.out,
                person_id=pid,
                reason=str(payload.get("reason") or "reuse_no_vlm"),
                age_s=payload.get("age_s"),
            )
            print(f"Re-ID: {pid} already available — no VLM ({payload.get('reason')})")
        except Exception as exc:  # noqa: BLE001
            print(f"WARN note_reid_reuse: {exc}", file=sys.stderr)

    pipe = LiveGatePipeline(
        motion=motion,
        tracker=tracker,
        identities=identities,
        queue=queue,
        detector=detector,
        in_flight=in_flight,
        diagnostic_detector=(detector is None),
        # Motion pre-filter on real camera; mock injects boxes so keep motion off.
        use_motion_prefilter=not bool(args.mock),
        on_decision=on_reid_decision,
    )

    frames_to_vlm = 0
    n_posts = 0
    describing = threading.Event()
    lock = threading.Lock()
    # P1.2: owned workers (non-daemon) so shutdown can join.
    worker_threads: list[threading.Thread] = []
    worker_lock = threading.Lock()
    stopping = threading.Event()
    job_terminal: list[dict] = []  # posted|failed|dropped|pending + reason

    # Safe prompt cache: schema in system (text-only); short user instruction + image.
    system_prompt = None
    user_prompt = prompt
    if args.safe_prompt_cache:
        from live_clothing_bridge import LIVE_PROMPT_SUFFIX as _LPS

        system_prompt = prompt.rstrip() + (
            "" if "Output the JSON object only" in prompt else _LPS
        )
        user_prompt = "Describe the person(s) in this image. Output the JSON object only."
        print("Safe prompt cache ON — system schema cached; images never cached")

    def describe_fn(jpeg: bytes | list[bytes]):
        if args.vlm_url:
            return describe_with_vlm(
                jpeg,
                prompt=user_prompt,
                server=args.vlm_url.rstrip("/"),
                max_tokens=args.vlm_max_tokens,
                timeout_s=args.vlm_timeout,
                enable_thinking=False,
                cache_prompt=bool(args.safe_prompt_cache),
                system_prompt=system_prompt,
            )
        if isinstance(jpeg, list):
            jpeg = jpeg[0]
        return mock_describe(jpeg)

    # Live-camera MJPEG only; Frame-pass inbox ignores this and describes immediately.
    preview_fps = float(args.preview_fps) if args.camera else float(args.max_fps)
    process_fps = float(args.max_fps)

    def refresh_stats(**extra):
        payload = {
            "detector_name": det_name,
            "sample_fps": preview_fps,
            "preview_fps": preview_fps,
            "process_fps": process_fps,
            "frames_to_vlm": frames_to_vlm,
            "queue_len": len(queue),
            "dropped_jobs": queue.dropped_jobs,
            "pipeline": pipe.stats.snapshot(),
            "reid": identities.snapshot(),
            "queue": queue.snapshot(),
            "affinity": aff_report,
            "detector_stats": detector.stats.snapshot() if detector else None,
            **extra,
        }
        write_stats(args.out, payload)

    def run_job(job: CandidateJob) -> None:
        nonlocal frames_to_vlm, n_posts
        describing.set()
        terminal = {"track_id": job.track_id, "person_id": job.person_id, "state": "pending"}
        # T1: queue wait ends when work starts — before VLM inference.
        start_mono = time.monotonic()
        queue_wait_s = None
        if getattr(job, "enqueue_mono", None) is not None:
            queue_wait_s = round(start_mono - float(job.enqueue_mono), 4)
        # Detector ms for this job (stamped at offer), not a later stats.last_ms.
        det_ms = getattr(job, "det_ms", None)
        try:
            jpeg = resize_long_edge(job.jpeg, int(args.vlm_max_edge))
            with lock:
                frames_to_vlm += 1
                refresh_stats()
            append_event(
                ClothingEvent(
                    time=now_iso(),
                    kind="system",
                    status="event",
                    detail=(
                        f"VLM describe track={job.track_id} person={job.person_id} "
                        f"quality={job.quality:.3f}"
                        + (" retry" if getattr(job, "is_retry", False) else "")
                    ),
                    person_id=job.person_id,
                ),
                args.out,
            )
            # One VLM call per crop; if JSON has N people (full-frame), store N cards.
            t_job0 = time.perf_counter()
            people, raw = describe_fn(jpeg)
            from live_clothing_bridge import clothing_signature
            from people_store import upsert_person

            events: list = []
            if len(people) > 1:
                print(
                    f"multi-person in one VLM reply: n={len(people)} — "
                    "writing separate IDs/descriptions to JSON+DB"
                )
                extra_ids = [job.person_id] + [
                    identities.allocate_person_id() for _ in people[1:]
                ]
                for pid in extra_ids[1:]:
                    from gate.reid import PersonIdentity

                    if pid not in identities.people:
                        identities.people[pid] = PersonIdentity(person_id=pid)
                events = finish_describe_separate_people(
                    jpeg,
                    people,
                    out_dir=args.out,
                    motion_score=job.det_score,
                    view_jpegs={"full": jpeg},
                    person_ids=extra_ids,
                )
            else:

                def _fixed(_j: bytes):
                    return people, raw

                events = [
                    finish_describe(
                        jpeg,
                        describe=_fixed,
                        out_dir=args.out,
                        motion_score=job.det_score,
                        view_jpegs={"full": jpeg},
                        person_id=job.person_id,
                    )
                ]

            e2e = round(time.perf_counter() - t_job0, 3)
            metrics_extra = {
                "mode": "queue_job",
                "person_id": job.person_id,
                "track_id": job.track_id,
                "e2e_job_s": e2e,
                "queue_wait_s": queue_wait_s,
                "start_mono": start_mono,
                "is_retry": bool(getattr(job, "is_retry", False)),
                "posted": any(bool(ev.people) for ev in events),
                "n_people_cards": len([ev for ev in events if ev.people]),
            }
            persist_last_vlm_stats(args.out, extra=metrics_extra)
            merged = {**dict(LAST_VLM_STATS), **metrics_extra}
            from entry_to_post import from_vlm_stats

            stages = from_vlm_stats(merged, det_ms=det_ms, queue_wait_s=queue_wait_s)
            metrics_extra["entry_to_post"] = stages
            merged["entry_to_post"] = stages
            for event in events:
                record_describe_details(
                    args.out,
                    person_id=str(event.person_id or job.person_id or ""),
                    description=event.detail or "",
                    metrics=merged,
                    posted=bool(event.people),
                    frame_rel=event.frame_rel,
                )
                if event.people:
                    emb = crop_embedding(jpeg)
                    sig = clothing_signature(event.people)
                    pid = str(event.person_id or job.person_id)
                    identities.mark_described(pid, embedding=emb, clothing_sig=sig)
                    try:
                        upsert_person(
                            args.out,
                            person_id=pid,
                            description=event.detail or "",
                            signature=list(sig) if sig else None,
                            last_seen=event.time,
                            embedding=emb,
                            frame_rels=[event.frame_rel] if event.frame_rel else None,
                            passed_to_vlm=True,
                            vlm_metrics=merged,
                        )
                    except Exception as db_exc:  # noqa: BLE001
                        print(f"WARN sqlite upsert: {db_exc}", file=sys.stderr)
                    n_posts += 1
                print(
                    f"[{event.time}] {event.person_id or '-'} {event.status}: "
                    f"{event.detail[:160]}",
                    flush=True,
                )
            print_run_metrics(
                person_id=job.person_id,
                detail=(events[0].detail if events else "") or "",
                metrics=merged,
                det_ms=det_ms,
            )
            refresh_stats(
                last_vlm=merged,
                last_detector_ms=det_ms,
                last_entry_to_post=stages,
                in_flight=in_flight.snapshot(),
                diagnostic_detector=pipe.diagnostic_detector,
                queue_peak=pipe.stats.queue_peak,
            )
            posted_any = any(bool(ev.people) for ev in events)
            terminal["state"] = "posted" if posted_any else "failed"
            terminal["reason"] = "ok" if posted_any else "empty_or_invalid_schema"
            in_flight.complete_success(job.track_id)
        except Exception as exc:  # noqa: BLE001
            print(f"WARN describe job: {exc}", file=sys.stderr)
            append_event(
                ClothingEvent(
                    time=now_iso(),
                    kind="system",
                    status="idle",
                    detail=f"describe error: {type(exc).__name__}: {exc}",
                ),
                args.out,
            )
            should_retry, pending, reason = in_flight.complete_failure(job.track_id)
            terminal["state"] = "failed"
            terminal["reason"] = f"{type(exc).__name__}:{reason}"
            if should_retry and not stopping.is_set():
                # Prefer pending better frame; else retry the same failed crop (T1).
                if pending is not None:
                    retry_job = CandidateJob(
                        track_id=job.track_id,
                        person_id=pending.person_id,
                        jpeg=pending.jpeg,
                        box=pending.box,
                        quality=pending.quality,
                        det_score=pending.det_score,
                        frame_index=pending.frame_index,
                        need_vlm=True,
                        enqueue_mono=time.monotonic(),
                        is_retry=True,
                        det_ms=getattr(job, "det_ms", None),
                    )
                else:
                    retry_job = CandidateJob(
                        track_id=job.track_id,
                        person_id=job.person_id,
                        jpeg=job.jpeg,
                        box=job.box,
                        quality=job.quality,
                        det_score=job.det_score,
                        frame_index=job.frame_index,
                        need_vlm=True,
                        enqueue_mono=time.monotonic(),
                        is_retry=True,
                        det_ms=getattr(job, "det_ms", None),
                    )
                print(f"P1.1 retry VLM track={job.track_id} reason={reason}", flush=True)
                qd = queue.offer(retry_job)
                if not qd.accepted:
                    # Queue rejected retry — must not leave track reserved forever.
                    in_flight.release(job.track_id)
                    terminal["reason"] = f"{terminal['reason']}:retry_queue_rejected:{qd.drop_reason}"
                    print(
                        f"P1.1 retry rejected track={job.track_id} reason={qd.drop_reason} — released",
                        flush=True,
                    )
            elif should_retry and stopping.is_set():
                in_flight.release(job.track_id)
                terminal["reason"] = f"{terminal['reason']}:stop_no_retry"
        finally:
            with lock:
                job_terminal.append(dict(terminal))
            describing.clear()
            refresh_stats(in_flight=in_flight.snapshot(), job_terminal_tail=job_terminal[-20:])

    def drain_queue_once() -> None:
        if stopping.is_set():
            return
        if describing.is_set():
            return
        if len(queue) == 0:
            return
        job = queue.pop()
        # P1.1 / T1: reserve at dequeue; retries reclaim awaiting_retry slot.
        if not in_flight.try_reserve(
            job.track_id,
            person_id=str(job.person_id),
            is_retry=bool(getattr(job, "is_retry", False)),
        ):
            # Already in flight: fold into best-pending and do not start another worker.
            in_flight.note_better_while_in_flight(
                job.track_id,
                jpeg=job.jpeg,
                quality=job.quality,
                box=job.box,
                det_score=job.det_score,
                frame_index=job.frame_index,
                person_id=str(job.person_id),
            )
            print(
                f"P1.1 skip second VLM track={job.track_id} (in-flight; updated pending)",
                flush=True,
            )
            with lock:
                job_terminal.append(
                    {
                        "track_id": job.track_id,
                        "person_id": job.person_id,
                        "state": "dropped",
                        "reason": "duplicate_while_in_flight",
                    }
                )
            return
        th = threading.Thread(target=run_job, args=(job,), daemon=False, name=f"vlm-{job.track_id}")
        with worker_lock:
            worker_threads.append(th)
        th.start()

    def handle_inbox_multi_batch(manifest: Path) -> None:
        """Same-person multi-frame upload → one VLM call with all images."""
        nonlocal n_posts
        try:
            meta = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"inbox batch manifest fail: {exc}", file=sys.stderr)
            return
        inbox = manifest.parent
        names = list(meta.get("files") or [])
        paths = [inbox / n for n in names]
        jpegs: list[bytes] = []
        for p in paths:
            try:
                if p.is_file():
                    jpegs.append(resize_long_edge(p.read_bytes(), int(args.vlm_max_edge)))
            except OSError as exc:
                print(f"inbox batch read fail {p.name}: {exc}", file=sys.stderr)
        if not jpegs:
            print("inbox batch empty — skip", file=sys.stderr)
            return

        from gate.reid import PersonIdentity

        primary = jpegs[0]
        save_frame(primary, args.out)
        fake_tid = 10_000 + identities.n_new + frame_i + 1
        dec = identities.decide(track_id=fake_tid, embedding=crop_embedding(primary))
        if dec.person_id and dec.person_id not in identities.people:
            identities.people[dec.person_id] = PersonIdentity(person_id=dec.person_id)
        person_id = str(dec.person_id or identities.allocate_person_id())

        describing.set()
        try:
            t_job0 = time.perf_counter()
            people, raw = describe_fn(jpegs if len(jpegs) > 1 else primary)
            if len(people) > 1:
                people = [people[0]]

            def _fixed(_j: bytes):
                return people, raw

            view_jpegs = {"full": primary}
            for i, blob in enumerate(jpegs):
                view_jpegs[f"frame_{i}"] = blob

            event = finish_describe(
                primary,
                describe=_fixed,
                out_dir=args.out,
                motion_score=1.0,
                view_jpegs=view_jpegs,
                person_id=person_id,
            )
            metrics_extra = {
                "mode": "multi_frame_inbox",
                "person_id": person_id,
                "n_frames": len(jpegs),
                "e2e_job_s": round(time.perf_counter() - t_job0, 3),
                "posted": bool(event.people),
            }
            persist_last_vlm_stats(args.out, extra=metrics_extra)
            record_describe_details(
                args.out,
                person_id=str(event.person_id or person_id),
                description=event.detail or "",
                metrics={**dict(LAST_VLM_STATS), **metrics_extra},
                posted=bool(event.people),
                frame_rel=event.frame_rel,
            )
            if event.people:
                emb = crop_embedding(primary)
                from live_clothing_bridge import clothing_signature
                from people_store import upsert_person

                sig = clothing_signature(event.people)
                identities.mark_described(person_id, embedding=emb, clothing_sig=sig)
                try:
                    upsert_person(
                        args.out,
                        person_id=person_id,
                        description=event.detail or "",
                        signature=list(sig) if sig else None,
                        last_seen=event.time,
                        embedding=emb,
                        frame_rels=[event.frame_rel] if event.frame_rel else None,
                        passed_to_vlm=True,
                        vlm_metrics={**dict(LAST_VLM_STATS), **metrics_extra},
                    )
                except Exception as db_exc:  # noqa: BLE001
                    print(f"WARN sqlite upsert: {db_exc}", file=sys.stderr)
                n_posts += 1
            merged = {**dict(LAST_VLM_STATS), **metrics_extra}
            print(
                f"[{event.time}] multi-frame n={len(jpegs)} {event.person_id or '-'} "
                f"{event.status}: {event.detail[:160]}",
                flush=True,
            )
            print_run_metrics(
                person_id=person_id,
                detail=event.detail or "",
                metrics=merged,
            )
            refresh_stats(last_vlm=merged)
        except Exception as exc:  # noqa: BLE001
            print(f"WARN multi-frame describe: {exc}", file=sys.stderr)
        finally:
            describing.clear()
            refresh_stats()
            for p in paths:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            try:
                manifest.unlink(missing_ok=True)
            except OSError:
                pass

    def handle_inbox_file(path: Path) -> None:
        """Frame-pass: one still → detect N people → N queue jobs (separate IDs/des)."""
        # Part of an unfinished multi batch — wait for __DONE.json
        if "__" in path.name and path.name.startswith("multi_") and not path.name.endswith("__DONE.json"):
            return
        try:
            jpeg = path.read_bytes()
        except OSError as exc:
            print(f"inbox read fail: {exc}", file=sys.stderr)
            return
        save_frame(jpeg, args.out)
        # Temporarily ignore motion pre-filter for inbox stills.
        prev = pipe.use_motion_prefilter
        pipe.use_motion_prefilter = False
        prev_thr = None
        if detector is not None:
            prev_thr = float(detector.score_threshold)
            detector.score_threshold = min(prev_thr, 0.30)
        offered = pipe.process_jpeg(jpeg, mono=time.monotonic(), frame_index=-1)
        if detector is not None and prev_thr is not None:
            detector.score_threshold = prev_thr
        pipe.use_motion_prefilter = prev
        if offered:
            print(
                f"frame-pass: detector queued {len(offered)} person job(s) "
                f"ids={[j.person_id for j in offered]} — separate VLM/des each"
            )
        elif len(queue) == 0:
            from gate.reid import PersonIdentity

            # Full-frame fallback: one VLM call; if JSON has 2+ people, run_job
            # splits them into separate cards via finish_describe_separate_people.
            fake_tid = 10_000 + identities.n_new + frame_i + 1
            dec = identities.decide(track_id=fake_tid, embedding=crop_embedding(jpeg))
            if dec.person_id and dec.person_id not in identities.people:
                identities.people[dec.person_id] = PersonIdentity(person_id=dec.person_id)
            if dec.action != "reuse_no_vlm":
                queue.offer(
                    CandidateJob(
                        track_id=fake_tid,
                        person_id=str(dec.person_id),
                        jpeg=jpeg,
                        box=(0.0, 0.0, 1.0, 1.0),
                        quality=1.0,
                        det_score=1.0,
                        frame_index=-1,
                        need_vlm=True,
                        enqueue_mono=time.monotonic(),
                    )
                )
                pipe.stats.note_queue_depth(len(queue), mono=time.monotonic())
                print(
                    "frame-pass: no boxes — full-frame VLM "
                    "(multi-person JSON → separate cards)"
                )
            else:
                print(f"frame-pass: {dec.person_id} already described — no VLM (R2)")
                try:
                    note_reid_reuse(
                        args.out,
                        person_id=str(dec.person_id),
                        reason=str(dec.reason or "reuse_no_vlm"),
                        age_s=dec.age_s,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"WARN note_reid_reuse: {exc}", file=sys.stderr)
        try:
            path.unlink()
        except OSError:
            pass
    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="idle",
            detail=(
                f"Gate monitor v2 started (mode={'mock' if args.mock else 'camera'}, "
                f"detector={det_name}, preview≤{preview_fps} process≤{process_fps}, "
                f"queue={args.queue_bound}, R2 re-id B, keep-best-per-track)."
            ),
        ),
        args.out,
    )
    refresh_stats(preview_fps=preview_fps, process_fps=process_fps)
    print(f"out={args.out}")
    print(
        f"detector={det_name} preview_fps={preview_fps} "
        f"process_fps={process_fps} queue_bound={args.queue_bound}"
    )
    print("R2: returning person reuses card, no second VLM. Multi-person = one job each.")
    print("Frame pass inbox:", args.out / "inbox")

    t0 = time.monotonic()
    frame_i = 0
    last_process_mono = 0.0
    process_dt = 1.0 / max(0.5, process_fps)
    last_process_idx = -1
    hub = FrameHub()
    capture: CameraCaptureThread | None = None
    preview_server: MjpegPreviewServer | None = None
    _preview_writes = {"n": 0}

    def _disk_preview(preview_jpeg: bytes) -> None:
        # Occasional still for /api/frame.jpg — not on the CCTV hot path.
        _preview_writes["n"] += 1
        if _preview_writes["n"] % 5 == 0:
            save_frame(preview_jpeg, args.out, sync=False)

    def mock_jpeg() -> bytes:
        from io import BytesIO
        from PIL import Image, ImageDraw

        # Bright enough to pass frame_quality defaults (mean ≥ 55).
        img = Image.new("RGB", (640, 480), (160, 165, 170))
        d = ImageDraw.Draw(img)
        x = int((time.monotonic() * 50) % 500)
        d.rectangle([x, 80, x + 100, 400], fill=(40, 40, 45))  # tall dark "person"
        if int(time.monotonic()) % 7 == 0:
            d.rectangle([x + 140, 100, x + 220, 380], fill=(50, 50, 80))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    try:
        if args.camera:
            # Dedicated capture thread + in-memory MJPEG (CCTV). Detect stays on main loop.
            capture = CameraCaptureThread(
                hub,
                device=args.device,
                target_fps=preview_fps,
                preview_width=640,
                preview_height=360,
                on_preview=_disk_preview,
            )
            capture.start()
            time.sleep(0.4)
            if capture.error:
                print(f"ERROR camera: {capture.error}", file=sys.stderr)
                return 2
            preview_server = MjpegPreviewServer(
                hub, host="0.0.0.0", port=int(args.preview_port), stream_fps=preview_fps
            )
            preview_server.start()
            print(
                f"CCTV preview: http://0.0.0.0:{args.preview_port}/stream.mjpg "
                f"@ ~{preview_fps} FPS (detect @ {process_fps} FPS)"
            )
            refresh_stats(
                preview_fps=preview_fps,
                process_fps=process_fps,
                stream_url=f"/cctv",
                preview_port=int(args.preview_port),
            )

        while time.monotonic() - t0 < args.duration:
            # Hot-reload Re-ID TTL (1–20 min) from dashboard control file.
            ttl_path = args.out / "reid_ttl_min.txt"
            if ttl_path.is_file():
                try:
                    want_min = int(float(ttl_path.read_text(encoding="utf-8").strip()))
                    want_s = max(60.0, min(1200.0, float(want_min) * 60.0))
                    if abs(want_s - float(identities.reuse_ttl_s)) >= 1.0:
                        identities.reuse_ttl_s = want_s
                        print(
                            f"Re-ID TTL updated → {want_s:.0f}s ({int(want_s // 60)} min)",
                            flush=True,
                        )
                except (OSError, ValueError):
                    pass

            # ----- Frame-pass uploads (unchanged): always process immediately -----
            inbox_dir = args.out / "inbox"
            if not describing.is_set():
                for manifest in sorted(inbox_dir.glob("multi_*__DONE.json")):
                    print(f"inbox multi-frame: {manifest.name}")
                    handle_inbox_multi_batch(manifest)
                    break  # one multi-batch at a time
            for p in sorted(inbox_dir.glob("*")):
                if p.name.endswith("__DONE.json"):
                    continue
                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    print(f"inbox frame-pass: {p.name}")
                    handle_inbox_file(p)
                    drain_queue_once()

            if args.mock and not args.inbox_only:
                jpeg = mock_jpeg()
                frame_i += 1
                save_frame(jpeg, args.out, sync=False)
                time.sleep(1.0 / max(0.5, float(args.max_fps)))
                pipe.process_jpeg(jpeg, mono=time.monotonic(), frame_index=frame_i)
                drain_queue_once()
                if frame_i % 10 == 0:
                    refresh_stats(preview_fps=preview_fps, process_fps=process_fps)
                continue

            if args.inbox_only:
                # Idle until the next upload; keep stats fresh for the dashboard.
                drain_queue_once()
                if frame_i % 30 == 0:
                    refresh_stats(preview_fps=preview_fps, process_fps=process_fps, inbox_only=True)
                frame_i += 1
                time.sleep(0.15)
                continue

            # ----- Live camera: sample latest frame for detect; preview is independent -----
            jpeg, idx, _ts = hub.get_process()
            if not jpeg:
                time.sleep(0.02)
                drain_queue_once()
                continue

            now = time.monotonic()
            if (now - last_process_mono) < process_dt or idx == last_process_idx:
                drain_queue_once()
                time.sleep(0.01)
                continue
            last_process_mono = now
            last_process_idx = idx
            frame_i = idx

            if not args.skip_quality_gate:
                q = assess_jpeg(jpeg)
                if not q.ok:
                    if frame_i % 25 == 0:
                        print(f"quality skip: {q.reason}")
                    drain_queue_once()
                    refresh_stats(last_quality=q.reason)
                    continue

            pipe.process_jpeg(jpeg, mono=now, frame_index=frame_i)
            drain_queue_once()
            if frame_i % 10 == 0:
                refresh_stats(
                    preview_fps=preview_fps,
                    process_fps=process_fps,
                    preview_port=int(args.preview_port),
                )

    except KeyboardInterrupt:
        print("interrupted")
    finally:
        stopping.set()
        if capture is not None:
            capture.stop()
            capture.join(timeout=2.0)
        if preview_server is not None:
            preview_server.stop()
        # P1.2: drain remaining briefly, then join owned workers (not daemon).
        wait_deadline = time.monotonic() + 30.0
        while len(queue) > 0 and time.monotonic() < wait_deadline and not describing.is_set():
            drain_queue_once()
            time.sleep(0.2)
        with worker_lock:
            threads = list(worker_threads)
        join_timeout = max(60.0, float(args.vlm_timeout))
        for th in threads:
            th.join(timeout=join_timeout)
            if th.is_alive():
                with lock:
                    job_terminal.append(
                        {
                            "track_id": None,
                            "person_id": None,
                            "state": "pending",
                            "reason": f"join_timeout:{th.name}",
                        }
                    )
                print(f"WARN worker still alive after join: {th.name}", flush=True)
        # Mark any leftover queued jobs as dropped on stop.
        while len(queue) > 0:
            leftover = queue.pop()
            with lock:
                job_terminal.append(
                    {
                        "track_id": leftover.track_id,
                        "person_id": leftover.person_id,
                        "state": "dropped",
                        "reason": "shutdown_queue_flush",
                    }
                )
        refresh_stats(
            finished=True,
            n_posts=n_posts,
            job_terminal_tail=job_terminal[-50:],
            in_flight=in_flight.snapshot(),
            diagnostic_detector=pipe.diagnostic_detector,
        )
        append_event(
            ClothingEvent(
                time=now_iso(),
                kind="system",
                status="idle",
                detail=f"Gate monitor finished ({n_posts} posts, frames={frame_i}).",
            ),
            args.out,
        )
        print(f"done posts={n_posts} frames={frame_i}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
