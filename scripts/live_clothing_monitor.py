#!/usr/bin/env python3
"""Live clothing monitor → dashboard events (Task 6 bridge after Task 5 accept).

Modes:
  --mock          laptop demo without camera/VLM (writes sample events)
  --camera        grab frames from UVC camera via ffmpeg (needs /dev/video*)
  --vlm-url URL   describe with llama-server (else mock describe)

Examples (on the Pi, after llama-server is up):

  PYTHONPATH=src python3 scripts/live_clothing_monitor.py \\
    --camera --device /dev/video0 --vlm-url http://127.0.0.1:8080 \\
    --consent-confirmed --duration 120

Laptop mock:

  PYTHONPATH=src python3 scripts/live_clothing_monitor.py --mock --duration 30

Then open the dashboard Live tab (python3 dashboard/app.py --port 8090).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from frame_quality import assess_jpeg  # noqa: E402
from gate.presence import crop_presence_jpeg  # noqa: E402
from live_capture_session import LiveCaptureSession  # noqa: E402
from live_clothing_bridge import (  # noqa: E402
    DEFAULT_OUT,
    append_event,
    ClothingEvent,
    describe_with_vlm,
    finish_describe,
    mock_describe,
    now_iso,
    save_frame,
)
from live_motion_gate import MotionGate  # noqa: E402
from live_visit_guard import VisitGuard  # noqa: E402


def jpeg_dims(jpeg: bytes) -> tuple[int, int] | None:
    """Return (width, height) of a JPEG without resizing it."""
    try:
        from io import BytesIO

        from PIL import Image

        with Image.open(BytesIO(jpeg)) as img:
            return int(img.size[0]), int(img.size[1])
    except Exception:  # noqa: BLE001 — best-effort logging only
        return None


# VLM long-edge ladder (same family as 360 / 720 / 1080 video heights).
# Sunday Pi walk (~35 s Q4): ~1000×620 → snap to 960 (→ 960×540 from 1280×720).
VLM_EDGE_LADDER = (360, 720, 960, 1080)
DEFAULT_VLM_MAX_EDGE = 960  # half-1080 width; nearest clean size to ~1000×620


def resize_jpeg_for_vlm(jpeg: bytes, *, max_long_edge: int) -> tuple[bytes, tuple[int, int]]:
    """Downscale for VLM only (keeps quality gate / archive on full capture).

    Qwen-VL ≈ 1 image token / 32×32 px. 1280×720 → ~920 tokens (~86–100 s on Q4);
    max_long_edge=960 → ~960×540 → ~505 tokens (Sunday Pi ~35 s path).
    Prefer ladder edges: 360, 720, 960, 1080.
    """
    from io import BytesIO

    from PIL import Image

    if max_long_edge <= 0:
        dims = jpeg_dims(jpeg) or (0, 0)
        return jpeg, dims

    with Image.open(BytesIO(jpeg)) as img:
        img = img.convert("RGB")
        w, h = img.size
        long_edge = max(w, h)
        if long_edge <= max_long_edge:
            return jpeg, (w, h)
        scale = max_long_edge / float(long_edge)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        out = img.resize((nw, nh), Image.Resampling.LANCZOS)
        buf = BytesIO()
        out.save(buf, format="JPEG", quality=90, optimize=True)
        return buf.getvalue(), (nw, nh)


def grab_jpeg_ffmpeg(device: str, size: str = "1280x720") -> bytes:
    """Single JPEG snapshot via ffmpeg (same stack as CameraSource).

    Bytes are returned as captured — live clothing path resizes for VLM separately.
    Prefer 1080 / 720 / 360 family UVC modes over odd 800x600.
    """
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "v4l2", "-input_format", "mjpeg",
        "-video_size", size, "-i", device,
        "-frames:v", "1", "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not proc.stdout:
        raise RuntimeError(
            f"ffmpeg capture failed size={size} ({proc.returncode}): "
            f"{proc.stderr.decode(errors='replace')[:400]}"
        )
    return proc.stdout


def grab_jpeg_with_fallback(device: str, preferred: str) -> tuple[bytes, str]:
    """Try preferred size, then 1080/720/360-family UVC MJPEG modes."""
    candidates: list[str] = []
    for s in (
        preferred,
        "1920x1080",
        "1280x720",
        "960x540",
        "640x360",
        "1024x576",
        "800x600",
    ):
        if s not in candidates:
            candidates.append(s)
    errors: list[str] = []
    for size in candidates:
        try:
            jpeg = grab_jpeg_ffmpeg(device, size)
            return jpeg, size
        except RuntimeError as exc:
            errors.append(str(exc)[:160])
    raise RuntimeError("ffmpeg capture failed all sizes: " + " | ".join(errors[:3]))


def load_prompt() -> str:
    path = REPO / "configs" / "prompts" / "b0_people_v1.txt"
    return path.read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Live clothing → dashboard bridge")
    ap.add_argument("--mock", action="store_true", help="no camera; synthetic motion events")
    ap.add_argument("--camera", action="store_true", help="capture from UVC device")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument(
        "--size",
        default="1280x720",
        help="UVC capture size WxH for preview + quality gate (prefer sharp/bright frames)",
    )
    ap.add_argument(
        "--vlm-max-edge",
        type=int,
        default=DEFAULT_VLM_MAX_EDGE,
        metavar="PX",
        help=(
            "longest side for the first (full) VLM image. "
            f"Ladder: {', '.join(str(x) for x in VLM_EDGE_LADDER)}. "
            "Default 960 → ~960×540 from 1280×720 (Sunday Pi ~35 s; near ~1000×620). "
            "360 / 720 / 1080 are the standard rungs; capture can stay 1280x720 for gate/preview"
        ),
    )
    ap.add_argument(
        "--describe-budget-s",
        type=float,
        default=40.0,
        help="max wall seconds for full describe + optional follow-up frames (1 image/call)",
    )
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between snapshots")
    ap.add_argument("--vlm-url", default="", help="llama-server base URL, e.g. http://127.0.0.1:8080")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--consent-confirmed", action="store_true",
                    help="required with --camera: everyone in view agreed to be recorded")
    ap.add_argument(
        "--motion-threshold",
        type=float,
        default=40.0,
        help="mean pixel change to count as motion (raise if idle sitting false-triggers)",
    )
    ap.add_argument(
        "--motion-cooldown",
        type=float,
        default=15.0,
        help="motion-gate ignore window after a fire; visit-once cooldown is the main anti-repeat",
    )
    ap.add_argument(
        "--motion-streak",
        type=int,
        default=2,
        help="consecutive above-threshold frames required (filters camera noise)",
    )
    ap.add_argument(
        "--burst-frames",
        type=int,
        default=8,
        help="clear frames to collect per person before one VLM describe (5–10 typical)",
    )
    ap.add_argument(
        "--burst-min",
        type=int,
        default=5,
        help="minimum clear frames before describe if burst timeout hits",
    )
    ap.add_argument(
        "--clear-streak",
        type=int,
        default=8,
        help="static snapshots required after a describe before the next person can arm",
    )
    ap.add_argument(
        "--revisit-cooldown",
        type=float,
        default=60.0,
        help="seconds after a describe before another burst may start (visit-once guard)",
    )
    ap.add_argument(
        "--min-person-height",
        type=float,
        default=0.22,
        help="reject presence shorter than this fraction of frame height (tiny/far people)",
    )
    ap.add_argument(
        "--min-person-area",
        type=float,
        default=0.04,
        help="reject presence smaller than this fraction of frame area",
    )
    ap.add_argument(
        "--presence-crop",
        action="store_true",
        default=True,
        help="crop padded person box for VLM (INPUT-01 style; default on)",
    )
    ap.add_argument(
        "--no-presence-crop",
        action="store_false",
        dest="presence_crop",
        help="send full frame to VLM instead of presence crop",
    )
    ap.add_argument(
        "--no-hog",
        action="store_true",
        help="disable optional OpenCV HOG person detector (blob-only presence)",
    )
    ap.add_argument(
        "--vlm-timeout",
        type=float,
        default=1200.0,
        help="seconds before client aborts a VLM call (Pi clothing needs >10 min if max_tokens high)",
    )
    ap.add_argument(
        "--vlm-max-tokens",
        type=int,
        default=384,
        help="generation cap for clothing JSON (384 avoids mid-object truncation; still short for Pi)",
    )
    ap.add_argument(
        "--vlm-thinking",
        action="store_true",
        help="allow model <think> blocks (default off: thinking burns tokens before JSON)",
    )
    ap.add_argument(
        "--skip-quality-gate",
        action="store_true",
        help="send motion frames to VLM even if blurry/dark (default: reject bad frames)",
    )
    args = ap.parse_args(argv)

    if args.camera and not args.consent_confirmed:
        print("ERROR: --camera requires --consent-confirmed", file=sys.stderr)
        return 2
    if not args.mock and not args.camera:
        print("ERROR: pass --mock or --camera", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    prompt = load_prompt()
    gate = MotionGate(
        threshold=args.motion_threshold,
        cooldown_s=args.motion_cooldown,
        streak=args.motion_streak,
    )
    session = LiveCaptureSession(
        burst_target=max(1, int(args.burst_frames)),
        burst_min=max(1, min(int(args.burst_min), int(args.burst_frames))),
        clear_streak_needed=max(1, int(args.clear_streak)),
        min_height_frac=float(args.min_person_height),
        min_area_frac=float(args.min_person_area),
        prefer_hog=not bool(args.no_hog),
    )
    visit = VisitGuard(revisit_cooldown_s=float(args.revisit_cooldown))

    if args.vlm_url:
        def describe(jpeg: bytes):
            return describe_with_vlm(
                jpeg,
                prompt=prompt,
                server=args.vlm_url.rstrip("/"),
                max_tokens=args.vlm_max_tokens,
                timeout_s=args.vlm_timeout,
                enable_thinking=args.vlm_thinking,
            )
    else:
        describe = mock_describe

    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="idle",
            detail=(
                f"Live clothing monitor started "
                f"(mode={'mock' if args.mock else 'camera'}, vlm={'on' if args.vlm_url else 'mock'})."
            ),
        ),
        args.out,
    )
    print(f"writing events to {args.out / 'events.jsonl'}")
    print(
        f"Motion gate: threshold={args.motion_threshold:g} cooldown={args.motion_cooldown:g}s "
        f"streak={args.motion_streak}."
    )
    print(
        f"Session: burst {session.burst_min}–{session.burst_target} clear frames → "
        f"1 image/VLM call within {args.describe_budget_s:g}s → "
        f"wait {session.clear_streak_needed} static + revisit {visit.revisit_cooldown_s:g}s."
    )
    print(
        f"Presence gate: min_height={session.min_height_frac:.2f} "
        f"min_area={session.min_area_frac:.2f} hog={'off' if args.no_hog else 'auto'} "
        f"crop={'on' if args.presence_crop else 'off'}."
    )
    print(
        f"Capture size request: {args.size} (fallback if unsupported); "
        f"VLM max long edge={args.vlm_max_edge or 'full'}."
    )
    print("Tiny/edge/partial people are skipped; empty people[] is not saved.")
    print("Same clothing inside revisit window is suppressed (no new person card).")
    print("Bridge: camera → presence → llama :8080 → events → dashboard :8090.")
    print("open dashboard Live mode to watch results")

    t0 = time.monotonic()
    n_fire = 0
    describing = threading.Event()
    last_status_log = 0.0

    def _describe_worker(
        jpeg_bytes: bytes,
        score: float | None,
        burst_jpegs: list[bytes] | None = None,
        presence_box=None,
    ) -> None:
        nonlocal n_fire
        had_people = False
        try:
            from live_multiview import (
                SINGLE_IMAGE_PROMPT,
                build_views,
                run_sequential_describe,
            )

            visit.note_describe_started(time.monotonic())
            vlm_source = jpeg_bytes
            crop_meta = None
            if args.presence_crop and presence_box is not None:
                try:
                    vlm_source, crop_meta = crop_presence_jpeg(jpeg_bytes, presence_box)
                    print(
                        f"Presence crop for VLM: {crop_meta.get('crop_wh')} "
                        f"from {crop_meta.get('frame_wh')} source={presence_box.source}"
                    )
                except Exception as crop_exc:  # noqa: BLE001
                    print(f"WARN presence crop failed ({crop_exc}); using full frame")
                    vlm_source = jpeg_bytes

            full_edge = int(args.vlm_max_edge) or DEFAULT_VLM_MAX_EDGE
            detail_edge = 720 if full_edge >= 960 else min(640, full_edge)
            # Prefer cropped full as the primary; still allow burst frames for follow-ups.
            view_inputs = [vlm_source]
            if burst_jpegs:
                view_inputs.extend(burst_jpegs)
            views = build_views(
                view_inputs,
                full_max_edge=full_edge,
                detail_max_edge=detail_edge,
            )
            print(
                f"VLM sequential describe started (score={score}) "
                f"budget={args.describe_budget_s:g}s; 1 image/call; "
                f"follow-ups only if fields unclear — preview keeps updating…"
            )

            def _one(jpeg: bytes, *, role: str, timeout_s: float):
                if not args.vlm_url:
                    return describe(jpeg)
                return describe_with_vlm(
                    jpeg,
                    prompt=SINGLE_IMAGE_PROMPT,
                    server=args.vlm_url.rstrip("/"),
                    max_tokens=args.vlm_max_tokens,
                    timeout_s=min(float(timeout_s), float(args.vlm_timeout)),
                    enable_thinking=args.vlm_thinking,
                )

            tmp_rels = {"full": "full", "upper": "upper", "lower": "lower"}
            pipe = run_sequential_describe(
                views,
                describe_one=_one,
                budget_s=float(args.describe_budget_s),
                frame_rel_by_role=tmp_rels,
            )

            action, _sig = visit.classify_result(pipe.people, mono=time.monotonic())
            if action == "suppress":
                had_people = True
                append_event(
                    ClothingEvent(
                        time=now_iso(),
                        kind="system",
                        status="suppressed",
                        detail=(
                            "Same clothing as last visit inside revisit window — "
                            "not creating a new person card (visit-once / novelty)."
                        ),
                        motion_score=score,
                        people=pipe.people,
                    ),
                    args.out,
                )
                print("[suppressed] same clothing — skipped new person archive")
            else:
                def _describe_fixed(_jpeg: bytes):
                    return pipe.people, pipe.raw

                event = finish_describe(
                    jpeg_bytes,  # archive/preview stays full capture
                    describe=_describe_fixed,
                    out_dir=args.out,
                    motion_score=score,
                    view_jpegs={"full": jpeg_bytes, **{
                        k: v for k, v in (pipe.view_jpegs or {}).items() if k != "full"
                    }},
                    evidence_by_field=pipe.evidence_by_field,
                )
                if event.person_id and event.evidence_by_field is not None:
                    try:
                        from live_clothing_bridge import load_people_index

                        row = (load_people_index(args.out).get("people") or {}).get(event.person_id) or {}
                        idx = row.get("evidence_by_field") or event.evidence_by_field
                    except Exception:  # noqa: BLE001
                        idx = event.evidence_by_field
                    print(
                        f"  pipeline: calls={pipe.calls} elapsed={pipe.elapsed_s:.1f}s "
                        f"stop={pipe.stopped_reason} evidence={idx}"
                    )
                had_people = bool(event.people)
                if had_people:
                    n_fire += 1
                print(f"[{event.time}] {event.status}: {event.detail}")
        except Exception as exc:  # noqa: BLE001
            append_event(
                ClothingEvent(
                    time=now_iso(),
                    kind="system",
                    status="idle",
                    detail=f"describe error: {type(exc).__name__}: {exc}",
                ),
                args.out,
            )
            print(f"WARN describe: {exc}", file=sys.stderr)
        finally:
            session.on_describe_finished(had_people=had_people)
            describing.clear()
    while time.monotonic() - t0 < args.duration:
        try:
            if args.mock:
                from io import BytesIO

                from PIL import Image, ImageDraw

                img = Image.new("RGB", (320, 240), (30, 36, 44))
                draw = ImageDraw.Draw(img)
                x = int((time.monotonic() * 40) % 260)
                draw.rectangle([x, 80, x + 40, 180], fill=(220, 220, 220))
                buf = BytesIO()
                img.save(buf, format="JPEG", quality=85)
                jpeg = buf.getvalue()
            else:
                jpeg, used_size = grab_jpeg_with_fallback(args.device, args.size)
                dims = jpeg_dims(jpeg)
                if not hasattr(main, "_logged_capture_size"):
                    main._logged_capture_size = True  # type: ignore[attr-defined]
                    print(
                        f"Capture OK: requested={args.size} used={used_size} "
                        f"jpeg_px={dims} bytes={len(jpeg)}; "
                        f"VLM long-edge cap={args.vlm_max_edge or 'none'}"
                    )

            # Preview always; observe motion once (session owns describe timing).
            save_frame(jpeg, args.out)
            mono = time.monotonic()
            decision = gate.observe(jpeg, mono=mono)
            if args.skip_quality_gate:
                q_ok, sharp, bright = True, 999.0, 128.0
                q_reason = "skipped"
            else:
                q = assess_jpeg(jpeg)
                q_ok, sharp, bright = q.ok, q.sharpness, q.mean_brightness
                q_reason = q.reason

            burst_ok, burst_why = visit.allow_new_burst(mono)
            action = session.observe(
                jpeg=jpeg,
                mono=mono,
                motion_score=decision.score,
                motion_fired=decision.moved,
                quality_ok=q_ok,
                sharpness=sharp,
                mean_brightness=bright,
                burst_allowed=burst_ok,
                burst_block_reason=burst_why,
            )

            if action.skip_reason:
                now = time.monotonic()
                if now - last_status_log >= 8.0:
                    last_status_log = now
                    print(f"SKIP: {action.detail}")
                    append_event(
                        ClothingEvent(
                            time=now_iso(),
                            kind="system",
                            status="idle",
                            detail=action.detail,
                            motion_score=round(decision.score, 2),
                        ),
                        args.out,
                    )
            elif action.detail and action.state.value == "burst" and "burst start" in action.detail:
                print(action.detail)
            elif action.detail == "scene clear — armed for next person":
                print(action.detail)
                append_event(
                    ClothingEvent(
                        time=now_iso(),
                        kind="system",
                        status="idle",
                        detail=action.detail,
                    ),
                    args.out,
                )

            if action.start_describe and action.best_jpeg is not None:
                if describing.is_set():
                    now = time.monotonic()
                    if now - last_status_log >= 30.0:
                        last_status_log = now
                        print("VLM still busy — holding burst result; preview updates.")
                else:
                    dims = jpeg_dims(action.best_jpeg)
                    dim_s = f"{dims[0]}x{dims[1]}" if dims else "unknown"
                    n_burst = len(action.burst_jpegs or [action.best_jpeg])
                    describing.set()
                    append_event(
                        ClothingEvent(
                            time=now_iso(),
                            kind="system",
                            status="event",
                            detail=(
                                f"{action.detail}. Capture {dim_s}; "
                                f"burst_frames={n_burst}; sequential 1-image VLM "
                                f"(budget {args.describe_budget_s:g}s)…"
                            ),
                            motion_score=round(decision.score, 2),
                        ),
                        args.out,
                    )
                    print(
                        f"VLM sequential queued: capture={dim_s} burst={n_burst} "
                        f"edge={args.vlm_max_edge} budget={args.describe_budget_s:g}s"
                    )
                    threading.Thread(
                        target=_describe_worker,
                        args=(
                            action.best_jpeg,
                            decision.score,
                            action.burst_jpegs,
                            action.presence_box,
                        ),
                        daemon=True,
                    ).start()
            elif not q_ok and decision.moved and session.state.value == "idle":
                now = time.monotonic()
                if now - last_status_log >= 8.0:
                    last_status_log = now
                    print(f"SKIP VLM: frame {q_reason} (bright={bright:.0f} sharp={sharp:.0f})")
        except Exception as exc:  # noqa: BLE001 — keep monitor alive; log and continue
            append_event(
                ClothingEvent(
                    time=now_iso(),
                    kind="system",
                    status="idle",
                    detail=f"capture/describe error: {type(exc).__name__}: {exc}",
                ),
                args.out,
            )
            print(f"WARN: {exc}", file=sys.stderr)
        time.sleep(max(0.2, args.interval))

    if describing.is_set():
        print("Waiting for in-flight VLM describe to finish…")
        describing.wait(timeout=max(620.0, args.vlm_timeout + 30.0))

    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="idle",
            detail=f"Live monitor finished after {args.duration:g}s ({n_fire} clothing posts).",
        ),
        args.out,
    )
    print(f"done — {n_fire} clothing posts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
