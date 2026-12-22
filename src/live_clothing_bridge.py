"""Task 6 live bridge: motion → clothing description events for the dashboard.

Writes JSONL + latest JPEG under results/live_dashboard/.
Does not change B0. Keep/discard vs B0 requires a separate measured ledger entry.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parent.parent
DEFAULT_OUT = REPO / "results" / "live_dashboard"

# Filled by describe_with_vlm for the last call (gate monitor persists to vlm_calls.jsonl).
LAST_VLM_STATS: dict[str, Any] = {}


@dataclass
class ClothingEvent:
    time: str
    kind: str
    status: str
    detail: str
    motion_score: float | None = None
    people: list[dict[str, Any]] = field(default_factory=list)
    claim_level: str = "live_demo_after_task5_accept"
    person_id: str | None = None
    frame_rel: str | None = None
    evidence_by_field: dict[str, list[str]] | None = None


def ensure_out(out_dir: Path | None = None) -> Path:
    out = Path(out_dir) if out_dir else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    return out


def append_event(event: ClothingEvent, out_dir: Path | None = None) -> Path:
    out = ensure_out(out_dir)
    path = out / "events.jsonl"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(asdict(event), ensure_ascii=False) + "\n")
    latest = out / "latest.json"
    latest.write_text(json.dumps(asdict(event), indent=2), encoding="utf-8")
    return path


def save_frame(jpeg: bytes, out_dir: Path | None = None, *, sync: bool = True) -> Path:
    """Write preview JPEG atomically so the dashboard never reads a half-written file.

    Non-atomic write_bytes can make Live mode show sliced/torn frames when /api/frame.jpg
    is polled mid-write (classic horizontal tiles / misaligned strips).

    ``sync=False`` skips fsync for high-rate MJPEG preview (still atomic via rename).
    """
    import os
    import tempfile

    out = ensure_out(out_dir)
    path = out / "frame.jpg"
    fd, tmp_name = tempfile.mkstemp(prefix=".frame_", suffix=".jpg", dir=out)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(jpeg)
            fh.flush()
            if sync:
                os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def clothing_signature(people: list[dict[str, Any]]) -> tuple[str, ...] | None:
    """Stable clothing key used to treat repeat sightings as the same person."""
    if not people:
        return None
    p = people[0]
    keys = ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")
    return tuple(str(p.get(k, "?")).strip().lower() for k in keys)


def _people_index_path(out_dir: Path) -> Path:
    return out_dir / "people.json"


def load_people_index(out_dir: Path | None = None) -> dict[str, Any]:
    out = ensure_out(out_dir)
    path = _people_index_path(out)
    if not path.is_file():
        return {"next_id": 1, "people": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"next_id": 1, "people": {}}
    if not isinstance(data, dict):
        return {"next_id": 1, "people": {}}
    data.setdefault("next_id", 1)
    data.setdefault("people", {})
    return data


def save_people_index(index: dict[str, Any], out_dir: Path | None = None) -> Path:
    out = ensure_out(out_dir)
    path = _people_index_path(out)
    path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return path


def assign_person_and_save_frame(
    jpeg: bytes,
    *,
    people: list[dict[str, Any]],
    detail: str,
    out_dir: Path | None = None,
    when: str | None = None,
    view_jpegs: dict[str, bytes] | None = None,
    evidence_by_field: dict[str, list[str]] | None = None,
    person_id: str | None = None,
    passed_to_vlm: bool = True,
    update_preview: bool = True,
) -> tuple[str, str, dict[str, list[str]] | None]:
    """Reuse person_id when clothing signature matches; archive JPEG under frames/P#/.

    Optional `person_id` forces the R2/re-id identity (preferred over clothing match).
    Frames that were sent to the VLM are also listed under `vlm_frames` for the dashboard.
    """
    out = ensure_out(out_dir)
    when = when or now_iso()
    sig = clothing_signature(people)
    index = load_people_index(out)
    forced_id = person_id
    person_id = forced_id
    if person_id is None and sig is not None:
        for pid, row in (index.get("people") or {}).items():
            if tuple(row.get("signature") or ()) == sig:
                person_id = str(pid)
                break
    if person_id is None:
        n = int(index.get("next_id") or 1)
        # If caller reserved P# via IdentityStore, honour numeric next_id sync.
        if forced_id and forced_id.startswith("P"):
            try:
                n = max(n, int(forced_id[1:]) + 1)
            except ValueError:
                pass
        person_id = forced_id or f"P{n}"
        index["next_id"] = max(n, int(str(person_id).lstrip("P") or n) + 1) if str(person_id)[1:].isdigit() else n + 1
        index.setdefault("people", {})[person_id] = {
            "person_id": person_id,
            "signature": list(sig) if sig else [],
            "description": detail,
            "frames": [],
            "vlm_frames": [],
            "first_seen": when,
            "last_seen": when,
            "last_reid_action": "described" if passed_to_vlm else "new",
            "n_reuse_hits": 0,
        }
    else:
        row = index["people"].setdefault(
            person_id,
            {
                "person_id": person_id,
                "signature": list(sig) if sig else [],
                "description": detail,
                "frames": [],
                "vlm_frames": [],
                "first_seen": when,
                "last_seen": when,
            },
        )
        row["description"] = detail  # one shared description; latest wins
        row["last_seen"] = when
        if passed_to_vlm:
            row["last_reid_action"] = "described"
        if sig is not None:
            row["signature"] = list(sig)

    stamp = re.sub(r"[^0-9]", "", when)[:14] or str(int(time.time()))
    frame_dir = out / "frames" / person_id
    frame_dir.mkdir(parents=True, exist_ok=True)
    n_existing = len(index["people"][person_id].setdefault("frames", []))
    frame_rels: dict[str, str] = {}
    views = view_jpegs or {"full": jpeg}
    for i, (role, blob) in enumerate(views.items()):
        frame_name = f"{stamp}_{n_existing + i + 1:03d}_{role}.jpg"
        frame_path = frame_dir / frame_name
        frame_path.write_bytes(blob)
        rel = f"frames/{person_id}/{frame_name}"
        frame_rels[role] = rel
        index["people"][person_id]["frames"].append(rel)
        if passed_to_vlm:
            index["people"][person_id].setdefault("vlm_frames", []).append(rel)

    if evidence_by_field is None and frame_rels:
        from live_multiview import evidence_by_field as _ev

        evidence_by_field = _ev(frame_rels)
    elif evidence_by_field is not None and frame_rels:
        # Remap role labels (full/upper/lower) → archived frame paths.
        remapped: dict[str, list[str]] = {}
        for field_name, paths in evidence_by_field.items():
            remapped[field_name] = []
            for p in paths or []:
                if p in frame_rels:
                    remapped[field_name].append(frame_rels[p])
                elif isinstance(p, str) and p.startswith("frames/"):
                    remapped[field_name].append(p)
                else:
                    remapped[field_name].append(frame_rels.get("full") or p)
        evidence_by_field = remapped
    if evidence_by_field is not None:
        index["people"][person_id]["evidence_by_field"] = evidence_by_field

    primary = frame_rels.get("full") or next(iter(frame_rels.values()))
    # Keep latest preview for Live camera strip.
    if update_preview:
        save_frame(views.get("full", jpeg), out)
    save_people_index(index, out)
    # Dual-write: same person/frames into local SQLite (JSON remains dashboard source).
    try:
        from people_store import sync_person_from_index_row

        sync_person_from_index_row(
            out,
            person_id,
            index["people"][person_id],
            new_frame_rels=list(frame_rels.values()),
            passed_to_vlm=passed_to_vlm,
        )
    except Exception:  # noqa: BLE001 — never block live path on DB errors
        pass
    return person_id, primary, evidence_by_field


def list_people_cards(out_dir: Path | None = None) -> list[dict[str, Any]]:
    """Dashboard-ready person cards (newest last_seen first)."""
    out = ensure_out(out_dir)
    index = load_people_index(out)
    cards = []
    for pid, row in (index.get("people") or {}).items():
        frames = list(row.get("frames") or [])
        vlm_frames = list(row.get("vlm_frames") or frames)
        cards.append(
            {
                "person_id": pid,
                "description": row.get("description") or "",
                "frames": frames,
                "vlm_frames": vlm_frames,
                "frame_urls": [f"/api/frame/{rel}" for rel in frames],
                "vlm_frame_urls": [f"/api/frame/{rel}" for rel in vlm_frames],
                "first_seen": row.get("first_seen"),
                "last_seen": row.get("last_seen"),
                "n_frames": len(frames),
                "n_vlm_frames": len(vlm_frames),
                "signature": list(row.get("signature") or []),
                "last_reid_action": row.get("last_reid_action"),
                "n_reuse_hits": int(row.get("n_reuse_hits") or 0),
                "status": row.get("last_reid_action") or (
                    "described" if row.get("description") else "pending"
                ),
            }
        )
    cards.sort(key=lambda c: c.get("last_seen") or "", reverse=True)
    return cards


def note_reid_reuse(
    out_dir: Path | None,
    *,
    person_id: str,
    reason: str,
    age_s: float | None = None,
) -> ClothingEvent:
    """Dashboard event when Re-ID skips VLM (already available within TTL)."""
    out = ensure_out(out_dir)
    detail = f"{person_id}: already available — skipped VLM ({reason})"
    if age_s is not None:
        detail += f" · last describe {age_s:.0f}s ago"
    event = ClothingEvent(
        time=now_iso(),
        kind="reid",
        status="already_available",
        detail=detail,
        person_id=person_id,
    )
    append_event(event, out)
    # Touch people.json so the card shows reuse status without a new VLM frame.
    index = load_people_index(out)
    row = index.setdefault("people", {}).setdefault(
        person_id,
        {
            "person_id": person_id,
            "signature": [],
            "description": "",
            "frames": [],
            "vlm_frames": [],
            "first_seen": event.time,
            "last_seen": event.time,
        },
    )
    row["last_seen"] = event.time
    row["last_reid_action"] = "reuse_no_vlm"
    row["n_reuse_hits"] = int(row.get("n_reuse_hits") or 0) + 1
    save_people_index(index, out)
    return event


def read_events(out_dir: Path | None = None, *, limit: int = 100) -> list[dict[str, Any]]:
    path = ensure_out(out_dir) / "events.jsonl"
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[-limit:]


def _strip_think_block(text: str) -> str:
    """Keep text after the last </think>, matching record_parser.final_answer."""
    if "</think>" in text:
        return text.split("</think>")[-1].strip()
    # Incomplete open think (common when max_tokens cuts mid-reasoning): no answer yet.
    if "<think>" in text:
        return ""
    return text.strip()


def parse_people_json(text: str) -> list[dict[str, Any]]:
    """Best-effort extract {"people":[...]} from a VLM reply (after any think block)."""
    from clothing_schema import canonicalize_person

    raw = _strip_think_block(text or "")
    if not raw:
        return []

    def _people_from(data: Any) -> list[dict[str, Any]] | None:
        if isinstance(data, dict) and isinstance(data.get("people"), list):
            return [canonicalize_person(p) if isinstance(p, dict) else p for p in data["people"]]
        if isinstance(data, list):
            return [canonicalize_person(p) if isinstance(p, dict) else p for p in data]
        return None

    try:
        got = _people_from(json.loads(raw))
        if got is not None:
            return got
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            got = _people_from(json.loads(m.group(0)))
            if got is not None:
                return got
        except json.JSONDecodeError:
            pass
    # Common slip: ``people: [{...}]`` without outer braces / with a leading label.
    m2 = re.search(r"people\s*[:=]\s*(\[[\s\S]*\])", raw, flags=re.IGNORECASE)
    if m2:
        try:
            got = _people_from(json.loads(m2.group(1)))
            if got is not None:
                return got
        except json.JSONDecodeError:
            pass
    return []


def format_people(people: list[dict[str, Any]]) -> str:
    if not people:
        return "No person visible."
    parts = []
    for i, p in enumerate(people, 1):
        bits = [
            f"upper {p.get('upper_colour', '?')}",
            f"lower {p.get('lower_colour', '?')}",
            f"outerwear {p.get('outerwear', '?')}",
            f"bag {p.get('bag', '?')}",
            f"glasses {p.get('glasses', '?')}",
        ]
        parts.append(f"P{i}: " + " · ".join(bits))
    return " | ".join(parts)


def mock_describe(jpeg: bytes) -> tuple[list[dict[str, Any]], str]:
    """Laptop mock when llama-server is not available.

    Uses coarse image colours so demo clips for different people look distinct
    on the dashboard (not a claim vs B0 / tip VLM quality).
    """
    from io import BytesIO

    from PIL import Image

    colour_bins = (
        ("black", (0, 0, 0)),
        ("white", (245, 245, 245)),
        ("grey", (128, 128, 128)),
        ("red", (200, 40, 40)),
        ("orange", (220, 120, 40)),
        ("yellow", (220, 200, 60)),
        ("green", (40, 160, 70)),
        ("blue", (40, 90, 200)),
        ("purple", (120, 60, 160)),
        ("brown", (120, 70, 40)),
        ("pink", (220, 120, 160)),
    )

    def nearest(rgb: tuple[float, float, float]) -> str:
        best, best_d = "other", 1e18
        for name, (r, g, b) in colour_bins:
            d = (rgb[0] - r) ** 2 + (rgb[1] - g) ** 2 + (rgb[2] - b) ** 2
            if d < best_d:
                best, best_d = name, d
        return best

    try:
        img = Image.open(BytesIO(jpeg)).convert("RGB")
        w, h = img.size
        # Upper / lower halves for clothing-ish colours.
        upper = img.crop((0, 0, w, max(1, h // 2))).resize((32, 32))
        lower = img.crop((0, h // 2, w, h)).resize((32, 32))
        def mean_rgb(im: Image.Image) -> tuple[float, float, float]:
            px = list(im.getdata())
            n = max(1, len(px))
            return (
                sum(p[0] for p in px) / n,
                sum(p[1] for p in px) / n,
                sum(p[2] for p in px) / n,
            )
        upper_c = nearest(mean_rgb(upper))
        lower_c = nearest(mean_rgb(lower))
    except Exception:  # noqa: BLE001 — mock must never break the gate
        upper_c, lower_c = "white", "grey"

    people = [
        {
            "upper_colour": upper_c,
            "lower_colour": lower_c,
            "outerwear": "none",
            "bag": "absent",
            "glasses": "absent",
        }
    ]
    return people, json.dumps({"people": people})


LIVE_PROMPT_SUFFIX = (
    "\nOutput the JSON object only. Do not write explanations or <think> blocks."
    "\n/no_think"
)


def describe_with_vlm(
    jpeg: bytes | list[bytes],
    *,
    prompt: str,
    server: str = "http://127.0.0.1:8080",
    max_tokens: int = 384,
    timeout_s: float = 1200.0,
    enable_thinking: bool = False,
    cache_prompt: bool = False,
    system_prompt: str | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Call llama-server via VLMClient (chat completions + one or more images).

    Live clothing JSON is short. Thinking burns the token budget on the Pi (~1 tok/s),
    so enable_thinking defaults False (chat_template_kwargs). Default max_tokens=384
    so fenced JSON is less likely to truncate mid-field on Q4 live.
    timeout_s is a safety net (default 20 min).
    Pass a list of JPEGs for multi-view live describe (full + upper + lower).

    ``cache_prompt`` + ``system_prompt``: tip/live only — caches a text-only system
    prefix (schema). Images stay in the user turn (no cross-image feature reuse).
    """
    from vlm_client import VLMClient

    live_prompt = prompt if "Output the JSON object only" in prompt else (prompt.rstrip() + LIVE_PROMPT_SUFFIX)
    kwargs = {"enable_thinking": bool(enable_thinking)}
    client = VLMClient(
        server,
        live_prompt,
        max_tokens,
        timeout_s,
        chat_template_kwargs=kwargs,
        cache_prompt=bool(cache_prompt),
        system_prompt=system_prompt,
    )
    result = client.describe(jpeg)
    wall_s = float(result.get("t_recv_mono", 0.0) or 0.0) - float(result.get("t_send_mono", 0.0) or 0.0)
    if result.get("error"):
        LAST_VLM_STATS.clear()
        LAST_VLM_STATS.update(
            {
                "error": result.get("error"),
                "wall_s": round(wall_s, 3),
                "n_images": result.get("n_images"),
                "time": now_iso(),
            }
        )
        return [], f"error: {result['error']}"
    response = result.get("response") or {}
    text = ""
    try:
        text = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        text = json.dumps(response)[:2000]
    people = parse_people_json(text)
    timings = response.get("timings") or {}
    usage = response.get("usage") or {}
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    predicted_ms = float(timings.get("predicted_ms") or 0.0)
    prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    predicted_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    tok_s_gen = (predicted_n / (predicted_ms / 1000.0)) if predicted_ms > 0 else None
    tok_s_wall = (predicted_n / wall_s) if wall_s > 0 and predicted_n else None
    LAST_VLM_STATS.clear()
    LAST_VLM_STATS.update(
        {
            "time": now_iso(),
            "n_images": result.get("n_images") or (len(jpeg) if isinstance(jpeg, list) else 1),
            "wall_s": round(wall_s, 3),
            "prompt_ms": round(prompt_ms, 3),
            "predicted_ms": round(predicted_ms, 3),
            "prompt_tokens": prompt_n,
            "completion_tokens": predicted_n,
            "total_tokens": prompt_n + predicted_n,
            "tok_s_gen": round(tok_s_gen, 3) if tok_s_gen is not None else None,
            "tok_s_wall": round(tok_s_wall, 3) if tok_s_wall is not None else None,
            "n_people_parsed": len(people),
            "error": None,
        }
    )
    return people, text


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def persist_last_vlm_stats(
    out_dir: Path | None = None,
    *,
    extra: dict[str, Any] | None = None,
) -> Path | None:
    """Append LAST_VLM_STATS to results/live_dashboard/vlm_calls.jsonl."""
    if not LAST_VLM_STATS:
        return None
    out = ensure_out(out_dir)
    path = out / "vlm_calls.jsonl"
    row = dict(LAST_VLM_STATS)
    if extra:
        row.update(extra)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def record_describe_details(
    out_dir: Path | None,
    *,
    person_id: str | None,
    description: str,
    metrics: dict[str, Any] | None = None,
    posted: bool = False,
    frame_rel: str | None = None,
) -> Path:
    """Store description + latency/tokens in JSONL, people.json, and SQLite."""
    out = ensure_out(out_dir)
    row = {
        "time": now_iso(),
        "person_id": person_id,
        "posted": bool(posted),
        "description": description or "",
        "frame_rel": frame_rel,
        "metrics": dict(metrics or LAST_VLM_STATS or {}),
    }
    details_path = out / "describe_details.jsonl"
    with details_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    if person_id:
        index = load_people_index(out)
        person = index.setdefault("people", {}).setdefault(
            person_id,
            {
                "person_id": person_id,
                "signature": [],
                "description": "",
                "frames": [],
                "vlm_frames": [],
                "first_seen": row["time"],
                "last_seen": row["time"],
            },
        )
        if description:
            person["description"] = description
        person["last_seen"] = row["time"]
        person["last_vlm"] = row["metrics"]
        hist = list(person.get("vlm_runs") or [])
        hist.append(
            {
                "time": row["time"],
                "posted": posted,
                "description": description or "",
                "metrics": row["metrics"],
            }
        )
        person["vlm_runs"] = hist[-20:]
        save_people_index(index, out)
        try:
            from people_store import upsert_person

            upsert_person(
                out,
                person_id=person_id,
                description=str(person.get("description") or description or ""),
                last_seen=row["time"],
                frame_rels=[frame_rel] if frame_rel else None,
                passed_to_vlm=True,
                vlm_metrics=row["metrics"] or None,
            )
        except Exception:  # noqa: BLE001
            pass
    return details_path


DescribeFn = Callable[[bytes], tuple[list[dict[str, Any]], str]]


def handle_frame(
    jpeg: bytes,
    *,
    mono: float | None = None,
    gate=None,
    describe: DescribeFn | None = None,
    out_dir: Path | None = None,
    force: bool = False,
    refresh_preview: bool = True,
    run_describe: bool = True,
) -> ClothingEvent | None:
    """Refresh preview every call; run clothing describe only on motion (or force).

    Preview updates even when the scene is static so Live mode does not freeze on
    an old JPEG. VLM describe is slow on the Pi — callers should run it off-thread
    (see live_clothing_monitor) so snapshots keep flowing while one describe runs.
    """
    from live_motion_gate import MotionGate

    gate = gate or MotionGate()
    describe = describe or mock_describe
    if refresh_preview:
        save_frame(jpeg, out_dir)
    t = mono if mono is not None else time.monotonic()
    decision = gate.observe(jpeg, mono=t)
    if not force and not decision.moved:
        return None
    if not run_describe:
        # Motion noted; caller owns the dashboard "describing…" event when a job is actually queued.
        return ClothingEvent(
            time=now_iso(),
            kind="system",
            status="event",
            detail="motion_queued_for_describe",
            motion_score=round(decision.score, 2),
        )

    # Visible progress: Pi VLM describe often takes many minutes; without this the UI looks idle.
    append_event(
        ClothingEvent(
            time=now_iso(),
            kind="system",
            status="event",
            detail=(
                f"Motion detected (score={decision.score:.1f}). "
                "Describing clothes with VLM — wait, this can take several minutes on the Pi…"
            ),
            motion_score=round(decision.score, 2),
        ),
        out_dir,
    )
    people, raw = describe(jpeg)
    detail = format_people(people)
    if not people and raw:
        detail = f"No parseable clothing JSON yet. Raw starts: {raw[:180]!r}"
    status = "posted" if people else "idle"
    kind = "description" if people else "system"
    person_id = None
    frame_rel = None
    evidence = None
    if people:
        person_id, frame_rel, evidence = assign_person_and_save_frame(
            jpeg, people=people, detail=detail, out_dir=out_dir
        )
        detail = f"{person_id}: " + format_people(people).replace("P1: ", "", 1)
    event = ClothingEvent(
        time=now_iso(),
        kind=kind,
        status=status,
        detail=detail,
        motion_score=round(decision.score, 2),
        people=people,
        person_id=person_id,
        frame_rel=frame_rel,
        evidence_by_field=evidence,
    )
    append_event(event, out_dir)
    return event


def _log_schema_violations(
    out_dir: Path | None,
    *,
    raw: str,
    violations: list[dict[str, Any]],
    person_id: str | None = None,
) -> None:
    """P1.3: persist schema violations + raw VLM text for audit (never silent repair)."""
    out = ensure_out(out_dir)
    path = out / "schema_violations.jsonl"
    row = {
        "time": now_iso(),
        "person_id": person_id,
        "violations": violations,
        "raw_head": (raw or "")[:2000],
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Always keep raw response for audit.
    raw_path = out / "vlm_raw_responses.jsonl"
    with raw_path.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {"time": now_iso(), "person_id": person_id, "raw": raw or ""},
                ensure_ascii=False,
            )
            + "\n"
        )


def finish_describe(
    jpeg: bytes,
    *,
    describe: DescribeFn,
    out_dir: Path | None = None,
    motion_score: float | None = None,
    view_jpegs: dict[str, bytes] | None = None,
    evidence_by_field: dict[str, list[str]] | None = None,
    person_id: str | None = None,
) -> ClothingEvent:
    """Complete a queued VLM describe and append the clothing result event.

    `view_jpegs` optional archive (full/upper/lower). `evidence_by_field` may use role
    names (full/upper/lower) which are remapped to saved paths on disk.
    Optional `person_id` forces R2/re-id identity for the card.

    P1.3: only schema-valid people[] objects are posted; violations are logged.
    """
    from clothing_schema import validate_people_list

    people, raw = describe(jpeg)
    raw_n = len(people) if isinstance(people, list) else 0
    schema_failed = False
    # Persist raw for every call (audit).
    try:
        _log_schema_violations(out_dir, raw=raw or "", violations=[], person_id=person_id)
    except Exception:  # noqa: BLE001
        pass

    if people:
        validated = validate_people_list(people)
        if validated.violations:
            schema_failed = True
            try:
                _log_schema_violations(
                    out_dir,
                    raw=raw or "",
                    violations=validated.violations,
                    person_id=person_id,
                )
            except Exception:  # noqa: BLE001
                pass
        people = list(validated.ok_people)

    detail = format_people(people)
    if not people:
        # Empty / invalid: do not create a person card or archive frame.
        if schema_failed and raw_n > 0:
            detail = "Schema validation failed — not posting card (see schema_violations.jsonl)."
        else:
            detail = (
                "No person in frame (empty people[]) — not saving a description."
                if (raw or "").strip()
                else "No person detected — not saving a description."
            )
            if raw and "people" not in (raw or ""):
                detail = f"No parseable clothing JSON yet. Raw starts: {raw[:180]!r}"
    status = "posted" if people else "idle"
    kind = "description" if people else "system"
    frame_rel = None
    evidence = evidence_by_field
    assigned_id = person_id
    if people:
        assigned_id, frame_rel, evidence = assign_person_and_save_frame(
            jpeg,
            people=people,
            detail=detail,
            out_dir=out_dir,
            view_jpegs=view_jpegs,
            evidence_by_field=evidence_by_field,
            person_id=person_id,
            passed_to_vlm=True,
        )
        person_id = assigned_id
        detail = f"{person_id}: " + format_people(people).replace("P1: ", "", 1)
    event = ClothingEvent(
        time=now_iso(),
        kind=kind,
        status=status,
        detail=detail,
        motion_score=motion_score,
        people=people,
        person_id=person_id,
        frame_rel=frame_rel,
        evidence_by_field=evidence,
    )
    append_event(event, out_dir)
    return event


def finish_describe_separate_people(
    jpeg: bytes,
    people: list[dict[str, Any]],
    *,
    out_dir: Path | None = None,
    motion_score: float | None = None,
    view_jpegs: dict[str, bytes] | None = None,
    person_ids: list[str | None] | None = None,
) -> list[ClothingEvent]:
    """One VLM JSON with N people → N separate cards (JSON + dual-write SQLite).

    Used when a full frame (or crop) returns multiple people so nobody is dropped.
    P1.3: each person is schema-validated; invalid people are not posted.
    """
    from clothing_schema import validate_people_list

    if not people:
        return [
            finish_describe(
                jpeg,
                describe=lambda _j: ([], ""),
                out_dir=out_dir,
                motion_score=motion_score,
                view_jpegs=view_jpegs,
            )
        ]
    validated = validate_people_list(people)
    if validated.violations:
        try:
            _log_schema_violations(
                out_dir,
                raw="",
                violations=validated.violations,
                person_id=None,
            )
        except Exception:  # noqa: BLE001
            pass
    events: list[ClothingEvent] = []
    # Preserve original indices for person_ids mapping when some fail schema.
    ok_by_index: dict[int, dict[str, Any]] = {}
    for i, obj in enumerate(people):
        from clothing_schema import validate_person

        res = validate_person(obj, index=i)
        if res.ok and res.person is not None:
            ok_by_index[i] = res.person
    if not ok_by_index:
        return [
            finish_describe(
                jpeg,
                describe=lambda _j: ([], "schema_failed_multi"),
                out_dir=out_dir,
                motion_score=motion_score,
                view_jpegs=view_jpegs,
            )
        ]
    for i, person in ok_by_index.items():
        one = [person]
        detail = format_people(one)
        forced = None
        if person_ids and i < len(person_ids):
            forced = person_ids[i]
        assigned_id, frame_rel, evidence = assign_person_and_save_frame(
            jpeg,
            people=one,
            detail=detail,
            out_dir=out_dir,
            view_jpegs=view_jpegs,
            person_id=forced,
            passed_to_vlm=True,
        )
        detail = f"{assigned_id}: " + format_people(one).replace("P1: ", "", 1)
        event = ClothingEvent(
            time=now_iso(),
            kind="description",
            status="posted",
            detail=detail,
            motion_score=motion_score,
            people=one,
            person_id=assigned_id,
            frame_rel=frame_rel,
            evidence_by_field=evidence,
        )
        append_event(event, out_dir)
        events.append(event)
    return events
