#!/usr/bin/env python3
"""EdgeLog local dashboard (delivery UI + live clothing bridge).

Claim level: demo / live bridge after Task 5 accept — not a measured Task 6 keep/discard.

  python dashboard/app.py --port 8090
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

DASH_DIR = Path(__file__).resolve().parent
STATIC = DASH_DIR / "static"
REPO = DASH_DIR.parent
LIVE_DIR = REPO / "results" / "live_dashboard"
MJPEG_BOUNDARY = "edgelogframe"


def iter_mjpeg_parts(*, fps: float = 12.0):
    """Yield multipart MJPEG parts from the latest live frame.jpg.

    Only re-reads when mtime/size change. Skips truncated/partial files (writers
    must use atomic replace) so the browser does not flash blank frames.
    """
    interval = 1.0 / max(1.0, float(fps))
    path = LIVE_DIR / "frame.jpg"
    last_key: tuple[int, int] | None = None
    last_data = b""
    while True:
        try:
            st = path.stat()
            key = (st.st_mtime_ns, st.st_size)
            if key != last_key:
                data = path.read_bytes()
                # Ignore empty / clearly truncated JPEGs mid-write.
                if len(data) >= 128 and data[:2] == b"\xff\xd8" and data[-2:] == b"\xff\xd9":
                    last_data = data
                    last_key = key
                # else keep last good frame (no blink)
        except OSError:
            pass
        if last_data:
            yield (
                f"--{MJPEG_BOUNDARY}\r\n"
                f"Content-Type: image/jpeg\r\n"
                f"Content-Length: {len(last_data)}\r\n\r\n"
            ).encode("ascii") + last_data + b"\r\n"
        time.sleep(interval)


def status_payload() -> dict:
    tip = "B0_teacher"
    lead_accepted = False
    ledger = REPO / "experiments" / "ledger.json"
    if ledger.is_file():
        try:
            data = json.loads(ledger.read_text())
            tip = data.get("accepted_tip", tip)
            for entry in data.get("entries") or []:
                if entry.get("entry_id") == "B0_teacher":
                    lead_accepted = bool(
                        (entry.get("metrics_summary") or {}).get("lead_accepted_task5")
                    )
        except (OSError, json.JSONDecodeError):
            pass
    accept_doc = REPO / "docs" / "TASK5_AHMED_ACCEPT_20261116.md"
    if accept_doc.is_file():
        lead_accepted = True
    return {
        "claim_banner": (
            "WORKING / CANDIDATE demo UI — not maintainer-accepted B0 certification "
            "and not a Task 6 keep/discard claim."
            if not lead_accepted
            else
            "Task 5 B0 accepted by the maintainer — live clothing bridge is demo/integration; "
            "measured Task 6 keep/discard still needs a scored Pi experiment in the ledger."
        ),
        "accepted_tip": tip,
        "lead_accepted_task5": lead_accepted,
        "passages_session": 0,
        "queue_len": 0,
        "dropped_jobs": 0,
        "feed": [],
        "claim_level": "demo_not_gate_b" if not lead_accepted else "live_bridge_after_task5",
    }


def live_payload(limit: int = 100) -> dict:
    events_path = LIVE_DIR / "events.jsonl"
    events = []
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    frame = LIVE_DIR / "frame.jpg"
    people = []
    try:
        sys.path.insert(0, str(REPO / "src"))
        from live_clothing_bridge import list_people_cards  # noqa: WPS433

        people = list_people_cards(LIVE_DIR)
    except Exception:  # noqa: BLE001 — dashboard must still serve without bridge import issues
        people = []
    # Newest events last in file; UI reverses for display. Keep chronological slice.
    recent = events[-limit:]
    pipe = {}
    pipe_path = LIVE_DIR / "pipeline_stats.json"
    if pipe_path.is_file():
        try:
            pipe = json.loads(pipe_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pipe = {}
    reid = pipe.get("reid") if isinstance(pipe.get("reid"), dict) else {}
    vlm_rows = _load_jsonl(LIVE_DIR / "vlm_calls.jsonl", limit=12)
    terminal_lines = _format_vlm_terminal(vlm_rows, events[-40:])
    ttl_file = LIVE_DIR / "reid_ttl_min.txt"
    ttl_min_override = None
    if ttl_file.is_file():
        try:
            ttl_min_override = int(float(ttl_file.read_text(encoding="utf-8").strip()))
        except (OSError, ValueError):
            ttl_min_override = None
    return {
        "events": recent,
        "n_events": len(events),
        "has_frame": frame.is_file(),
        "frame_url": "/api/frame.jpg" if frame.is_file() else None,
        # Prefer dedicated CCTV MJPEG on :8091 (in-memory); fall back to disk MJPEG.
        "stream_url": (
            (pipe.get("stream_url") if isinstance(pipe.get("stream_url"), str) else None)
            or (
                f":{pipe.get('preview_port', 8091)}/stream.mjpg"
                if pipe.get("preview_port") or frame.is_file()
                else None
            )
        ),
        "preview_port": pipe.get("preview_port") or 8091,
        # list_people_cards already sorts newest last_seen first
        "people": people,
        "n_people": len(people),
        "latest_person_id": (people[0].get("person_id") if people else None),
        "out_dir": str(LIVE_DIR),
        "claim_level": "live_bridge_after_task5",
        "pipeline": pipe,
        "reid": reid,
        "modes": ["live_video", "frame_pass"],
        "sample_fps": pipe.get("sample_fps"),
        "frames_to_vlm": pipe.get("frames_to_vlm"),
        "queue_len": pipe.get("queue_len"),
        "dropped_jobs": pipe.get("dropped_jobs"),
        "detector_name": pipe.get("detector_name"),
        "recent_vlm": vlm_rows,
        "terminal_lines": terminal_lines,
        "reid_ttl_min": ttl_min_override
        if ttl_min_override is not None
        else reid.get("reuse_ttl_min"),
    }


def _format_vlm_terminal(vlm_rows: list[dict], recent_events: list[dict]) -> list[str]:
    """Gate-style terminal blocks: latency / tokens / accuracy / quality."""
    quality_by_person: dict[str, str] = {}
    for e in recent_events:
        detail = str(e.get("detail") or "")
        if "quality=" in detail and "person=" in detail:
            # e.g. VLM describe track=… person=P2 quality=0.333
            pid = ""
            q = ""
            for tok in detail.split():
                if tok.startswith("person="):
                    pid = tok.split("=", 1)[1]
                if tok.startswith("quality="):
                    q = tok.split("=", 1)[1]
            if pid and q:
                quality_by_person[pid] = q
    lines: list[str] = []
    for r in vlm_rows[-8:]:
        pid = str(r.get("person_id") or "?")
        posted = r.get("posted")
        n_people = r.get("n_people_parsed")
        if r.get("error"):
            acc = "error"
        elif posted is True:
            acc = "posted"
        elif n_people == 0:
            acc = "empty/miss"
        elif posted is False:
            acc = "not posted"
        else:
            acc = "—"
        q = quality_by_person.get(pid) or r.get("quality") or "—"
        wall = r.get("wall_s")
        e2e = r.get("e2e_job_s")
        lines.append("-------- VLM METRICS --------")
        lines.append(
            f"person={pid}  mode={r.get('mode') or '—'}  accuracy={acc}  quality={q}"
        )
        lines.append(
            f"latency: wall_s={wall if wall is not None else '—'}  "
            f"e2e_job_s={e2e if e2e is not None else '—'}  "
            f"queue_wait_s={r.get('queue_wait_s') if r.get('queue_wait_s') is not None else '—'}  "
            f"prompt_ms={r.get('prompt_ms') if r.get('prompt_ms') is not None else '—'}  "
            f"predicted_ms={r.get('predicted_ms') if r.get('predicted_ms') is not None else '—'}"
        )
        lines.append(
            f"tokens: prompt={r.get('prompt_tokens') if r.get('prompt_tokens') is not None else '—'}  "
            f"completion={r.get('completion_tokens') if r.get('completion_tokens') is not None else '—'}  "
            f"total={r.get('total_tokens') if r.get('total_tokens') is not None else '—'}  "
            f"tok/s_gen={r.get('tok_s_gen') if r.get('tok_s_gen') is not None else '—'}  "
            f"tok/s_wall={r.get('tok_s_wall') if r.get('tok_s_wall') is not None else '—'}"
        )
        lines.append(
            f"people_parsed={n_people if n_people is not None else '—'}  "
            f"posted={posted}  time={r.get('time') or '—'}"
        )
        lines.append("-----------------------------")
    # Surface recent Re-ID skips in the same terminal.
    for e in recent_events:
        if e.get("kind") == "reid" and e.get("status") == "already_available":
            lines.append(
                f"Re-ID SKIP: {e.get('person_id') or '?'} — not sent: same person again "
                f"({e.get('detail') or 'already available'})"
            )
    return lines[-60:]


def _load_jsonl(path: Path, *, limit: int | None = None) -> list[dict]:
    if not path.is_file():
        return []
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if limit is not None and limit > 0:
        return rows[-limit:]
    return rows


def _mean(xs: list[float]) -> float | None:
    return round(sum(xs) / len(xs), 3) if xs else None


def demo_metrics_payload(*, recent: int = 40) -> dict:
    """Latency / tokens / accuracy proxies from live_dashboard logs (for demo tables)."""
    import statistics as st

    stats = {}
    sp = LIVE_DIR / "pipeline_stats.json"
    if sp.is_file():
        try:
            stats = json.loads(sp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stats = {}
    vlm_rows = _load_jsonl(LIVE_DIR / "vlm_calls.jsonl")
    details = _load_jsonl(LIVE_DIR / "describe_details.jsonl")
    events = _load_jsonl(LIVE_DIR / "events.jsonl")
    det = stats.get("detector_stats") or {}
    pipe = stats.get("pipeline") or {}
    reid = stats.get("reid") or {}
    queue = stats.get("queue") or {}

    walls = [float(r["wall_s"]) for r in vlm_rows if r.get("wall_s") is not None]
    prompt_ms = [float(r["prompt_ms"]) for r in vlm_rows if r.get("prompt_ms") is not None]
    pred_ms = [float(r["predicted_ms"]) for r in vlm_rows if r.get("predicted_ms") is not None]
    prompt_tok = [float(r["prompt_tokens"]) for r in vlm_rows if r.get("prompt_tokens") is not None]
    comp_tok = [float(r["completion_tokens"]) for r in vlm_rows if r.get("completion_tokens") is not None]
    total_tok = [float(r["total_tokens"]) for r in vlm_rows if r.get("total_tokens") is not None]
    tok_gen = [float(r["tok_s_gen"]) for r in vlm_rows if r.get("tok_s_gen") is not None]
    tok_wall = [float(r["tok_s_wall"]) for r in vlm_rows if r.get("tok_s_wall") is not None]
    e2e = [float(r["e2e_job_s"]) for r in vlm_rows if r.get("e2e_job_s") is not None]
    n_people = [int(r.get("n_people_parsed") or 0) for r in vlm_rows]
    posted = sum(1 for e in events if e.get("kind") == "description" and e.get("status") == "posted")
    empty = sum(1 for n in n_people if n == 0)
    nonempty = sum(1 for n in n_people if n > 0)

    def _pct(xs: list[float], p: float) -> float | None:
        if not xs:
            return None
        ys = sorted(xs)
        i = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
        return round(ys[i], 3)

    recent_vlm = vlm_rows[-recent:] if recent else vlm_rows
    recent_desc = [
        e
        for e in events
        if e.get("kind") == "description" and e.get("status") == "posted"
    ][-recent:]

    return {
        "out_dir": str(LIVE_DIR),
        "n_vlm_calls": len(vlm_rows),
        "n_describe_details": len(details),
        "stack": {
            "detector_name": stats.get("detector_name"),
            "preview_fps": stats.get("preview_fps") or stats.get("sample_fps"),
            "process_fps": stats.get("process_fps"),
            "preview_port": stats.get("preview_port"),
            "frames_to_vlm": stats.get("frames_to_vlm"),
            "queue_bound": queue.get("bound"),
        },
        "component_latency": {
            "detector_mean_ms": det.get("mean_ms"),
            "detector_last_ms": det.get("last_ms"),
            "detector_n_calls": det.get("n_calls"),
            "detector_budget_ms": det.get("budget_ms", 100.0),
            "detector_under_budget_last": det.get("under_budget_last"),
            "pipeline_frames": pipe.get("frames"),
            "pipeline_detect_calls": pipe.get("detect_calls"),
            "pipeline_queued": pipe.get("queued"),
            "pipeline_skipped_no_vlm": pipe.get("skipped_no_vlm"),
            "pipeline_skipped_no_person": pipe.get("skipped_no_person"),
            "pipeline_motion_fires": pipe.get("motion_fires"),
            "vlm_prompt_ms_mean": _mean(prompt_ms),
            "vlm_predicted_ms_mean": _mean(pred_ms),
            "vlm_wall_s_mean": _mean(walls),
            "vlm_wall_s_p50": _pct(walls, 50),
            "vlm_wall_s_p95": _pct(walls, 95),
            "e2e_job_s_mean": _mean(e2e),
            "e2e_job_s_p50": _pct(e2e, 50),
            "e2e_job_s_p95": _pct(e2e, 95),
        },
        "tokens": {
            "prompt_tokens_mean": _mean(prompt_tok),
            "completion_tokens_mean": _mean(comp_tok),
            "total_tokens_mean": _mean(total_tok),
            "prompt_tokens_sum": int(sum(prompt_tok)) if prompt_tok else 0,
            "completion_tokens_sum": int(sum(comp_tok)) if comp_tok else 0,
            "total_tokens_sum": int(sum(total_tok)) if total_tok else 0,
            "tok_s_gen_mean": _mean(tok_gen),
            "tok_s_wall_mean": _mean(tok_wall),
        },
        "accuracy_proxies": {
            "vlm_calls": len(vlm_rows),
            "calls_with_people": nonempty,
            "calls_empty_people": empty,
            "empty_rate": round(empty / len(vlm_rows), 3) if vlm_rows else None,
            "descriptions_posted": posted,
            "people_parsed_mean": _mean([float(x) for x in n_people]),
            "reid_n_people": reid.get("n_people"),
            "reid_n_described": reid.get("n_described"),
            "reid_n_reuse_no_vlm": reid.get("n_reuse_no_vlm"),
            "reid_n_new": reid.get("n_new"),
            "queue_offered": queue.get("offered"),
            "queue_accepted": queue.get("accepted"),
            "queue_dropped": queue.get("dropped_jobs"),
            "note": "No clothing GT on live demo — empty_rate + spot-check descriptions.",
        },
        "recent_vlm_calls": recent_vlm,
        "recent_descriptions": recent_desc,
        "recent_describe_details": details[-recent:] if details else [],
    }


def snapshot_live_results(*, run_id: str | None = None) -> dict:
    """Persist live_dashboard artifacts + stats under evidence/."""
    sys.path.insert(0, str(REPO / "scripts"))
    from snapshot_live_dashboard_results import snapshot  # noqa: WPS433

    dest = snapshot(LIVE_DIR, REPO / "evidence", run_id=run_id)
    summary_path = dest / "summary.json"
    summary = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            summary = {}
    return {
        "ok": True,
        "run_id": dest.name,
        "path": str(dest),
        "summary": str(summary_path),
        "stats_md": str(dest / "STATS.md"),
        "counts": summary.get("counts"),
        "latency": summary.get("latency"),
        "tokens": summary.get("tokens"),
        "reid": summary.get("reid"),
    }


def resolve_live_frame(rel: str) -> Path | None:
    """Resolve frames/… or vlm_frames/… under LIVE_DIR; reject path escape."""
    rel = (rel or "").lstrip("/")
    if ".." in rel.split("/"):
        return None
    if not (rel.startswith("frames/") or rel.startswith("vlm_frames/")):
        return None
    path = (LIVE_DIR / rel).resolve()
    try:
        path.relative_to(LIVE_DIR.resolve())
    except ValueError:
        return None
    if not path.is_file():
        return None
    return path


def _save_inbox_upload(data: bytes, suffix: str = ".jpg") -> Path:
    inbox = LIVE_DIR / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    name = f"upload_{int(__import__('time').time())}_{len(list(inbox.glob('*')))}{suffix}"
    path = inbox / name
    path.write_bytes(data)
    return path


def _extract_video_frames_to_inbox(
    video_bytes: bytes,
    *,
    every_n: int = 15,
    limit: int = 40,
    prefix: str = "uploadvid",
    filename: str = "upload.mp4",
) -> list[Path]:
    """Decode an uploaded video and drop JPEG frames into the gate inbox.

    Used when no camera is connected — same path as CLI ``run_part_a_frame_video``.
    """
    import subprocess
    import tempfile
    import time as _time

    if not video_bytes:
        raise ValueError("empty video")
    every_n = max(1, int(every_n))
    limit = max(1, min(200, int(limit)))
    inbox = LIVE_DIR / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    stamp = int(_time.time())
    written: list[Path] = []

    suffix = Path(filename or "upload.mp4").suffix.lower() or ".mp4"
    if suffix not in {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}:
        suffix = ".mp4"

    with tempfile.TemporaryDirectory(prefix="edgelog_vid_") as td:
        tmp = Path(td)
        src = tmp / f"in{suffix}"
        src.write_bytes(video_bytes)
        frames_dir = tmp / "frames"
        frames_dir.mkdir()

        try:
            import cv2  # type: ignore

            cap = cv2.VideoCapture(str(src))
            if not cap.isOpened():
                raise RuntimeError("opencv cannot open video")
            idx = 0
            kept = 0
            while kept < limit:
                ok, frame = cap.read()
                if not ok:
                    break
                if idx % every_n == 0:
                    out = inbox / f"{prefix}_{stamp}_{kept:04d}.jpg"
                    cv2.imwrite(str(out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    if out.is_file() and out.stat().st_size > 0:
                        written.append(out)
                        kept += 1
                idx += 1
            cap.release()
        except Exception:
            # ffmpeg fallback
            pattern = str(frames_dir / "f_%04d.jpg")
            vf = f"select=not(mod(n\\,{every_n})),setpts=N/TB"
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(src),
                "-vf",
                vf,
                "-frames:v",
                str(limit),
                "-q:v",
                "3",
                pattern,
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            for i, src_jpg in enumerate(sorted(frames_dir.glob("f_*.jpg"))[:limit]):
                dest = inbox / f"{prefix}_{stamp}_{i:04d}.jpg"
                dest.write_bytes(src_jpg.read_bytes())
                written.append(dest)

    if not written:
        raise ValueError("no frames extracted from video")
    return written


def _save_inbox_batch(blobs: list[bytes], *, suffix: str = ".jpg") -> tuple[str, list[Path]]:
    """Save multiple frames of the same person; gate treats them as one multi-view VLM job."""
    import time as _time

    inbox = LIVE_DIR / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    batch_id = f"multi_{int(_time.time())}_{len(list(inbox.glob('multi_*')))}"
    paths: list[Path] = []
    for i, data in enumerate(blobs):
        if not data:
            continue
        path = inbox / f"{batch_id}__{i:02d}{suffix}"
        path.write_bytes(data)
        paths.append(path)
    if not paths:
        raise ValueError("empty batch")
    manifest = inbox / f"{batch_id}__DONE.json"
    manifest.write_text(
        json.dumps(
            {
                "batch_id": batch_id,
                "n": len(paths),
                "files": [p.name for p in paths],
                "note": "same_person_multi_frame",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return batch_id, paths


def _extract_jpeg_parts(body: bytes) -> list[bytes]:
    """Pull every JPEG from a raw multipart body (stdlib fallback)."""
    out: list[bytes] = []
    start = 0
    while True:
        soi = body.find(b"\xff\xd8", start)
        if soi < 0:
            break
        eoi = body.find(b"\xff\xd9", soi + 2)
        if eoi < 0:
            break
        out.append(body[soi : eoi + 2])
        start = eoi + 2
    return out


def _parse_multipart(body: bytes, content_type: str) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    """Minimal multipart/form-data parser for stdlib dashboard mode.

    Returns (text_fields, files) where files maps field name → (filename, bytes).
    """
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    boundary = b""
    for part in content_type.split(";"):
        part = part.strip()
        if part.lower().startswith("boundary="):
            boundary = part.split("=", 1)[1].strip().strip('"').encode()
            break
    if not boundary:
        return fields, files
    marker = b"--" + boundary
    for raw in body.split(marker):
        chunk = raw.strip(b"\r\n")
        if not chunk or chunk == b"--":
            continue
        if b"\r\n\r\n" not in chunk:
            continue
        header_blob, payload = chunk.split(b"\r\n\r\n", 1)
        if payload.endswith(b"--"):
            payload = payload[:-2]
        payload = payload.rstrip(b"\r\n")
        headers = header_blob.decode("utf-8", errors="replace")
        name = ""
        filename = ""
        for line in headers.split("\r\n"):
            if line.lower().startswith("content-disposition:"):
                for token in line.split(";"):
                    token = token.strip()
                    if token.startswith("name="):
                        name = token.split("=", 1)[1].strip().strip('"')
                    elif token.startswith("filename="):
                        filename = token.split("=", 1)[1].strip().strip('"')
        if not name:
            continue
        if filename:
            files[name] = (filename, payload)
        else:
            fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


def build_fastapi_app():
    from fastapi import FastAPI, File, Form, UploadFile
    from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="EdgeLog dashboard", version="0.5.0-video-pipeline")

    @app.middleware("http")
    async def no_cache_html(request, call_next):
        response = await call_next(request)
        path = request.url.path or ""
        if path in ("/", "/index.html") or path.endswith(".html"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
            response.headers["Pragma"] = "no-cache"
        return response

    @app.get("/api/status")
    def api_status():
        base = status_payload()
        live = live_payload()
        base["queue_len"] = live.get("queue_len") or 0
        base["dropped_jobs"] = live.get("dropped_jobs") or 0
        base["pipeline"] = live.get("pipeline") or {}
        return JSONResponse(base)

    @app.get("/api/live")
    def api_live():
        return JSONResponse(live_payload())

    @app.get("/api/demo_metrics")
    def api_demo_metrics():
        return JSONResponse(demo_metrics_payload())

    @app.post("/api/snapshot-results")
    def api_snapshot_results():
        try:
            return JSONResponse(snapshot_live_results())
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                {"ok": False, "detail": f"snapshot failed: {type(exc).__name__}: {exc}"},
                status_code=500,
            )

    @app.get("/api/reid-ttl")
    def api_get_reid_ttl():
        live = live_payload()
        return JSONResponse(
            {
                "ok": True,
                "reid_ttl_min": live.get("reid_ttl_min") or 20,
                "min": 1,
                "max": 20,
                "detail": "Same person within TTL → not sent: same person again (skip VLM).",
            }
        )

    @app.post("/api/reid-ttl")
    async def api_set_reid_ttl(ttl_min: int = Form(20)):
        ttl_min = max(1, min(20, int(ttl_min)))
        path = LIVE_DIR / "reid_ttl_min.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(ttl_min), encoding="utf-8")
        return JSONResponse(
            {
                "ok": True,
                "reid_ttl_min": ttl_min,
                "detail": f"Re-ID TTL set to {ttl_min} min (gate hot-reloads).",
            }
        )

    @app.get("/api/frame.jpg")
    def api_frame():
        path = LIVE_DIR / "frame.jpg"
        if not path.is_file():
            return Response(status_code=404, content=b"no frame")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/stream.mjpg")
    def api_stream_mjpg():
        """Continuous multipart MJPEG preview (smooth live pane)."""
        return StreamingResponse(
            iter_mjpeg_parts(fps=12.0),
            media_type=f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate",
                "Pragma": "no-cache",
                "Connection": "close",
            },
        )

    @app.get("/api/frame/{frame_path:path}")
    def api_frame_archive(frame_path: str):
        path = resolve_live_frame(frame_path)
        if path is None:
            return Response(status_code=404, content=b"no frame")
        return FileResponse(path, media_type="image/jpeg")

    @app.post("/api/describe-frame")
    async def api_describe_frame(
        files: list[UploadFile] | None = File(None),
        file: UploadFile | None = File(None),
    ):
        """Frame-pass: one or more stills → inbox (multi = same-person multi-view VLM)."""
        uploads: list[UploadFile] = []
        if files:
            uploads.extend([u for u in files if u is not None])
        if file is not None:
            # Avoid duplicating the first file when UI sends both `files` and `file`.
            if not uploads or file.filename != uploads[0].filename:
                uploads.append(file)
        if not uploads:
            return JSONResponse({"ok": False, "detail": "empty upload"}, status_code=400)

        blobs: list[bytes] = []
        for up in uploads:
            raw = await up.read()
            if raw:
                blobs.append(raw)
        if not blobs:
            return JSONResponse({"ok": False, "detail": "empty upload"}, status_code=400)

        if len(blobs) == 1:
            path = _save_inbox_upload(blobs[0], suffix=".jpg")
            return JSONResponse(
                {
                    "ok": True,
                    "detail": f"Queued frame-pass {path.name} — gate monitor will describe when running.",
                    "inbox": str(path),
                    "n_frames": 1,
                }
            )

        batch_id, paths = _save_inbox_batch(blobs, suffix=".jpg")
        return JSONResponse(
            {
                "ok": True,
                "detail": (
                    f"Queued multi-frame batch {batch_id} ({len(paths)} frames) — "
                    "one VLM call for the same person when gate monitor is running."
                ),
                "batch_id": batch_id,
                "n_frames": len(paths),
                "files": [p.name for p in paths],
            }
        )

    @app.post("/api/describe-video")
    async def api_describe_video(
        file: UploadFile | None = File(None),
        every_n: int = Form(15),
        limit: int = Form(40),
        prefix: str = Form("uploadvid"),
    ):
        """No-camera path: upload MP4/WebM → sample frames → gate inbox."""
        if file is None:
            return JSONResponse({"ok": False, "detail": "empty video upload"}, status_code=400)
        raw = await file.read()
        if not raw:
            return JSONResponse({"ok": False, "detail": "empty video body"}, status_code=400)
        try:
            paths = _extract_video_frames_to_inbox(
                raw,
                every_n=int(every_n),
                limit=int(limit),
                prefix=(prefix or "uploadvid"),
                filename=file.filename or "upload.mp4",
            )
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(
                {"ok": False, "detail": f"video extract failed: {type(exc).__name__}: {exc}"},
                status_code=400,
            )
        return JSONResponse(
            {
                "ok": True,
                "detail": (
                    f"Queued {len(paths)} frames from video into inbox "
                    f"(every {every_n}, limit {limit}). "
                    "Gate will describe / Re-ID when running. "
                    "Upload the same video again within the TTL to test already-available."
                ),
                "n_frames": len(paths),
                "files": [p.name for p in paths],
                "every_n": int(every_n),
                "limit": int(limit),
            }
        )

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    return app


class _Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC), **kwargs)

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/status":
            base = status_payload()
            live = live_payload()
            base["queue_len"] = live.get("queue_len") or 0
            base["dropped_jobs"] = live.get("dropped_jobs") or 0
            return self._json(base)
        if path == "/api/live":
            return self._json(live_payload())
        if path == "/api/demo_metrics":
            return self._json(demo_metrics_payload())
        if path == "/api/reid-ttl":
            live = live_payload()
            return self._json(
                {
                    "ok": True,
                    "reid_ttl_min": live.get("reid_ttl_min") or 20,
                    "min": 1,
                    "max": 20,
                    "detail": "Same person within TTL → not sent: same person again (skip VLM).",
                }
            )
        if path == "/api/snapshot-results":
            # Prefer POST; allow GET for convenience from browser.
            try:
                return self._json(snapshot_live_results())
            except Exception as exc:  # noqa: BLE001
                return self._json(
                    {"ok": False, "detail": f"snapshot failed: {type(exc).__name__}: {exc}"},
                    code=500,
                )
        if path == "/api/frame.jpg":
            frame = LIVE_DIR / "frame.jpg"
            if not frame.is_file():
                self.send_error(404, "no frame")
                return
            data = frame.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path in ("/api/stream.mjpg", "/api/stream.mjpeg"):
            self.send_response(200)
            self.send_header(
                "Content-Type",
                f"multipart/x-mixed-replace; boundary={MJPEG_BOUNDARY}",
            )
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            try:
                for part in iter_mjpeg_parts(fps=12.0):
                    self.wfile.write(part)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            return
        if path.startswith("/api/frame/"):
            rel = path[len("/api/frame/") :]
            frame = resolve_live_frame(rel)
            if frame is None:
                self.send_error(404, "no frame")
                return
            data = frame.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        if path in ("/", "/index.html"):
            self.path = "/index.html"
            # Serve HTML with no-cache so Choose video / Run pipeline UI updates stick.
            try:
                data = (STATIC / "index.html").read_bytes()
            except OSError:
                self.send_error(404, "index.html missing")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            self.wfile.write(data)
            return
        return super().do_GET()

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length > 0 else b""
        ctype_raw = self.headers.get("Content-Type") or ""
        ctype = ctype_raw.lower()

        if path == "/api/reid-ttl":
            ttl_min = 20
            if "multipart/" in ctype:
                fields, _files = _parse_multipart(body, ctype_raw)
                ttl_min = int(fields.get("ttl_min") or ttl_min)
            elif body:
                try:
                    ttl_min = int(json.loads(body.decode("utf-8")).get("ttl_min", ttl_min))
                except (ValueError, json.JSONDecodeError):
                    try:
                        ttl_min = int(body.decode("utf-8").strip())
                    except ValueError:
                        ttl_min = 20
            ttl_min = max(1, min(20, ttl_min))
            path_ttl = LIVE_DIR / "reid_ttl_min.txt"
            path_ttl.parent.mkdir(parents=True, exist_ok=True)
            path_ttl.write_text(str(ttl_min), encoding="utf-8")
            return self._json(
                {
                    "ok": True,
                    "reid_ttl_min": ttl_min,
                    "detail": f"Re-ID TTL set to {ttl_min} min (gate hot-reloads).",
                }
            )

        if path == "/api/snapshot-results":
            try:
                return self._json(snapshot_live_results())
            except Exception as exc:  # noqa: BLE001
                return self._json(
                    {"ok": False, "detail": f"snapshot failed: {type(exc).__name__}: {exc}"},
                    code=500,
                )

        if path == "/api/describe-video":
            # Stdlib multipart: file + every_n / limit / prefix fields.
            # Keep original Content-Type for boundary case (do not lower the token).
            video = b""
            every_n, limit, prefix, filename = 15, 40, "uploadvid", "upload.mp4"
            if "multipart/" in ctype:
                fields, files = _parse_multipart(body, ctype_raw)
                every_n = int(fields.get("every_n") or every_n)
                limit = int(fields.get("limit") or limit)
                prefix = (fields.get("prefix") or prefix).strip() or "uploadvid"
                if files:
                    # Prefer the named "file" part; else largest binary.
                    if "file" in files:
                        filename, video = files["file"]
                    else:
                        filename, video = max(files.values(), key=lambda t: len(t[1]))
            else:
                video = body
            if not video:
                return self._json({"ok": False, "detail": "empty video body"}, code=400)
            try:
                paths = _extract_video_frames_to_inbox(
                    video,
                    every_n=every_n,
                    limit=limit,
                    prefix=prefix,
                    filename=filename,
                )
            except Exception as exc:  # noqa: BLE001
                return self._json(
                    {"ok": False, "detail": f"video extract failed: {type(exc).__name__}: {exc}"},
                    code=400,
                )
            return self._json(
                {
                    "ok": True,
                    "detail": (
                        f"Queued {len(paths)} frames from video into inbox "
                        f"(every {every_n}, limit {limit}). "
                        "Gate will describe / Re-ID when running. "
                        "Upload the same video again within the TTL to test already-available."
                    ),
                    "n_frames": len(paths),
                    "files": [p.name for p in paths],
                    "every_n": every_n,
                    "limit": limit,
                }
            )

        if path != "/api/describe-frame":
            self.send_error(404, "not found")
            return
        parts: list[bytes] = []
        if "multipart/" in ctype and b"\xff\xd8" in body:
            parts = _extract_jpeg_parts(body)
        elif b"\xff\xd8" in body:
            parts = _extract_jpeg_parts(body) or [body]
        if not parts:
            return self._json({"ok": False, "detail": "empty body"}, code=400)
        if len(parts) == 1:
            saved = _save_inbox_upload(parts[0], suffix=".jpg")
            return self._json(
                {
                    "ok": True,
                    "detail": f"Queued frame-pass {saved.name} — start live_gate_monitor to describe.",
                    "inbox": str(saved),
                    "n_frames": 1,
                }
            )
        batch_id, paths = _save_inbox_batch(parts, suffix=".jpg")
        return self._json(
            {
                "ok": True,
                "detail": (
                    f"Queued multi-frame batch {batch_id} ({len(paths)} frames) — "
                    "one VLM call for the same person when gate monitor is running."
                ),
                "batch_id": batch_id,
                "n_frames": len(paths),
                "files": [p.name for p in paths],
            }
        )

    def _json(self, payload: dict, code: int = 200):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EdgeLog doorway dashboard")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8090)
    p.add_argument("--live-dir", type=Path, default=None)
    p.add_argument("--fastapi", action="store_true")
    args = p.parse_args(argv)

    global LIVE_DIR
    if args.live_dir:
        LIVE_DIR = args.live_dir.resolve()
    if args.fastapi:
        try:
            import uvicorn
        except ImportError:
            print("Install fastapi uvicorn, or omit --fastapi.", file=sys.stderr)
            return 2
        uvicorn.run(build_fastapi_app(), host=args.host, port=args.port, log_level="info")
        return 0

    try:
        import uvicorn as uv

        print(f"FastAPI mode on http://{args.host}:{args.port}")
        uv.run(build_fastapi_app(), host=args.host, port=args.port, log_level="info")
        return 0
    except ImportError:
        print(f"stdlib mode on http://{args.host}:{args.port}")
        httpd = ThreadingHTTPServer((args.host, args.port), _Handler)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nstopped")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
