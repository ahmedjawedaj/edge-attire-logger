"""Sequential 1-image VLM calls with optional follow-up frames.

Keeps the system-prompt style: **one image per VLM call**.
Flow:
  1) describe best full frame
  2) if some fields are unknown/not_visible and time remains, describe upper crop
  3) if lower still unclear and time remains, describe lower crop
  4) merge answers (concrete values win) and record evidence_by_field

Latency: a hard wall-clock budget (default 40 s) caps the whole pipeline so
follow-ups are skipped when the first call already used the budget.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Callable

from PIL import Image

# Same single-image contract as configs/prompts/b0_people_v1.txt (+ live suffix).
SINGLE_IMAGE_PROMPT = """List every visible person in this image. Reply with JSON only, in the form {"people": [{"upper_colour": "...", "lower_colour": "...", "outerwear": "...", "bag": "...", "glasses": "..."}]}.
Allowed values:
- upper_colour, lower_colour: black, white, grey, brown, red, orange, yellow, green, blue, purple, pink, multicolour, other, unknown, not_visible
- outerwear: none, jacket, coat, hoodie, other, unknown, not_visible
- bag, glasses: present, absent, unknown, not_visible
Use unknown or not_visible instead of guessing. If nobody is visible, reply {"people": []}.
Output the JSON object only. Do not write explanations or <think> blocks."""

UNCLEAR = frozenset({"", "unknown", "not_visible", "?"})
SCHEMA_FIELDS = ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")
UPPER_FIELDS = frozenset({"upper_colour", "outerwear", "glasses"})
LOWER_FIELDS = frozenset({"lower_colour"})


@dataclass(frozen=True)
class ViewSet:
    full: bytes
    upper: bytes
    lower: bytes


@dataclass
class PipelineResult:
    people: list[dict[str, Any]]
    raw: str
    view_jpegs: dict[str, bytes]
    evidence_by_field: dict[str, list[str]]
    calls: int = 0
    elapsed_s: float = 0.0
    stopped_reason: str = "ok"
    call_log: list[str] = field(default_factory=list)


def _open_rgb(jpeg: bytes):
    return Image.open(BytesIO(jpeg)).convert("RGB")


def _jpeg_bytes(img, *, quality: int = 88) -> bytes:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def _sharpness_gray(img) -> float:
    from PIL import ImageFilter, ImageStat

    gray = img.convert("L")
    lap = gray.filter(
        ImageFilter.Kernel((3, 3), [0, 1, 0, 1, -4, 1, 0, 1, 0], scale=1, offset=0)
    )
    return float(ImageStat.Stat(lap).var[0] or 0.0)


def crop_upper(jpeg: bytes, *, frac: float = 0.55) -> bytes:
    img = _open_rgb(jpeg)
    w, h = img.size
    return _jpeg_bytes(img.crop((0, 0, w, max(1, int(h * frac)))))


def crop_lower(jpeg: bytes, *, frac: float = 0.55) -> bytes:
    img = _open_rgb(jpeg)
    w, h = img.size
    y0 = min(h - 1, int(h * (1.0 - frac)))
    return _jpeg_bytes(img.crop((0, y0, w, h)))


def resize_max_edge(jpeg: bytes, max_long_edge: int) -> bytes:
    from vlm_image_prep import fit_long_edge_jpeg

    out, _ = fit_long_edge_jpeg(jpeg, max_long_edge)
    return out


def build_views(
    candidates: list[bytes],
    *,
    full_max_edge: int = 600,
    detail_max_edge: int = 600,
) -> ViewSet:
    if not candidates:
        raise ValueError("build_views requires at least one JPEG")
    scored: list[tuple[float, float, float, bytes]] = []
    for jpeg in candidates:
        img = _open_rgb(jpeg)
        w, h = img.size
        full_s = _sharpness_gray(img)
        upper_s = _sharpness_gray(img.crop((0, 0, w, max(1, int(h * 0.55)))))
        lower_s = _sharpness_gray(img.crop((0, min(h - 1, int(h * 0.45)), w, h)))
        scored.append((full_s, upper_s, lower_s, jpeg))
    best_full = max(scored, key=lambda t: t[0])[3]
    best_upper_src = max(scored, key=lambda t: t[1])[3]
    best_lower_src = max(scored, key=lambda t: t[2])[3]
    return ViewSet(
        full=resize_max_edge(best_full, full_max_edge),
        upper=resize_max_edge(crop_upper(best_upper_src), detail_max_edge),
        lower=resize_max_edge(crop_lower(best_lower_src), detail_max_edge),
    )


def is_unclear(value: Any) -> bool:
    return str(value or "").strip().lower() in UNCLEAR


def unclear_fields(person: dict[str, Any]) -> list[str]:
    return [f for f in SCHEMA_FIELDS if is_unclear(person.get(f))]


def needs_upper_followup(person: dict[str, Any]) -> bool:
    return any(is_unclear(person.get(f)) for f in UPPER_FIELDS)


def needs_lower_followup(person: dict[str, Any]) -> bool:
    return any(is_unclear(person.get(f)) for f in LOWER_FIELDS)


def _better(old: Any, new: Any) -> Any:
    if is_unclear(new):
        return old
    if is_unclear(old):
        return new
    return old  # keep first clear value


def merge_person(
    base: dict[str, Any],
    patch: dict[str, Any],
    *,
    role: str,
    evidence: dict[str, list[str]],
    frame_rel_by_role: dict[str, str],
) -> dict[str, Any]:
    out = dict(base)
    rel = frame_rel_by_role.get(role, "")
    for f in SCHEMA_FIELDS:
        before = out.get(f)
        after = _better(before, patch.get(f))
        out[f] = after
        if not is_unclear(after) and is_unclear(before) and rel:
            evidence[f] = [rel]
        elif not is_unclear(after) and not evidence.get(f) and rel and role == "full":
            evidence[f] = [rel]
    return out


def merge_people_lists(
    base_people: list[dict[str, Any]],
    patch_people: list[dict[str, Any]],
    *,
    role: str,
    evidence: dict[str, list[str]],
    frame_rel_by_role: dict[str, str],
) -> list[dict[str, Any]]:
    if not patch_people:
        return base_people
    if not base_people:
        # First useful detection came from a follow-up crop.
        p = dict(patch_people[0])
        rel = frame_rel_by_role.get(role, "")
        for f in SCHEMA_FIELDS:
            if not is_unclear(p.get(f)) and rel:
                evidence[f] = [rel]
        return [p]
    # Live path uses people[0] as the main person.
    merged = merge_person(
        base_people[0],
        patch_people[0],
        role=role,
        evidence=evidence,
        frame_rel_by_role=frame_rel_by_role,
    )
    return [merged, *base_people[1:]]


DescribeFn = Callable[..., tuple[list[dict[str, Any]], str]]


def run_sequential_describe(
    views: ViewSet,
    *,
    describe_one: DescribeFn,
    budget_s: float = 40.0,
    min_followup_s: float = 8.0,
    frame_rel_by_role: dict[str, str] | None = None,
) -> PipelineResult:
    """One image per call; follow-ups only for unclear fields; stop at budget_s."""
    t0 = time.monotonic()
    deadline = t0 + max(5.0, float(budget_s))
    frame_rel_by_role = dict(frame_rel_by_role or {})
    evidence: dict[str, list[str]] = {f: [] for f in SCHEMA_FIELDS}
    view_jpegs = {"full": views.full, "upper": views.upper, "lower": views.lower}
    people: list[dict[str, Any]] = []
    raw_parts: list[str] = []
    calls = 0
    stopped = "ok"

    def remaining() -> float:
        return deadline - time.monotonic()

    def call(role: str, jpeg: bytes) -> tuple[list[dict[str, Any]], str]:
        nonlocal calls
        left = remaining()
        if left < min_followup_s and calls > 0:
            return [], "skipped_budget"
        calls += 1
        # Pass remaining budget hint via closure; describe_one should honor timeout.
        return describe_one(jpeg, role=role, timeout_s=max(5.0, left))

    # 1) Full frame — always first (single-image prompt).
    p, raw = call("full", views.full)
    raw_parts.append(f"[full] {raw[:240]}")
    if p:
        people = [dict(p[0])]
        rel = frame_rel_by_role.get("full", "full")
        for f in SCHEMA_FIELDS:
            if not is_unclear(people[0].get(f)):
                evidence[f] = [rel]
    else:
        # No person on full frame — try upper once if budget allows (closer face).
        if remaining() >= min_followup_s:
            p2, raw2 = call("upper", views.upper)
            raw_parts.append(f"[upper] {raw2[:240]}")
            if p2:
                people = merge_people_lists(
                    [], p2, role="upper", evidence=evidence, frame_rel_by_role=frame_rel_by_role or {"upper": "upper"}
                )
        if not people:
            stopped = "no_person"
            return PipelineResult(
                people=[],
                raw=" | ".join(raw_parts),
                view_jpegs=view_jpegs,
                evidence_by_field=evidence,
                calls=calls,
                elapsed_s=time.monotonic() - t0,
                stopped_reason=stopped,
                call_log=[f"calls={calls}"],
            )

    # 2) Upper follow-up only if glasses/upper/outerwear unclear.
    if needs_upper_followup(people[0]) and remaining() >= min_followup_s:
        p2, raw2 = call("upper", views.upper)
        if raw2 != "skipped_budget":
            raw_parts.append(f"[upper] {raw2[:240]}")
            people = merge_people_lists(
                people,
                p2,
                role="upper",
                evidence=evidence,
                frame_rel_by_role=frame_rel_by_role or {"upper": "upper"},
            )
    elif needs_upper_followup(people[0]):
        stopped = "budget_skip_upper"

    # 3) Lower follow-up only if lower_colour unclear.
    if needs_lower_followup(people[0]) and remaining() >= min_followup_s:
        p3, raw3 = call("lower", views.lower)
        if raw3 != "skipped_budget":
            raw_parts.append(f"[lower] {raw3[:240]}")
            people = merge_people_lists(
                people,
                p3,
                role="lower",
                evidence=evidence,
                frame_rel_by_role=frame_rel_by_role or {"lower": "lower"},
            )
    elif needs_lower_followup(people[0]) and stopped == "ok":
        stopped = "budget_skip_lower"

    # Fill any still-empty evidence with full as fallback path label.
    full_rel = frame_rel_by_role.get("full", "full")
    for f in SCHEMA_FIELDS:
        if not evidence.get(f) and not is_unclear(people[0].get(f)):
            evidence[f] = [full_rel]

    return PipelineResult(
        people=people,
        raw=" | ".join(raw_parts),
        view_jpegs=view_jpegs,
        evidence_by_field=evidence,
        calls=calls,
        elapsed_s=time.monotonic() - t0,
        stopped_reason=stopped,
        call_log=[f"calls={calls}", f"unclear_left={unclear_fields(people[0])}"],
    )


def evidence_by_field(frame_rels: dict[str, str]) -> dict[str, list[str]]:
    """Fallback static mapping when sequential merge did not run."""
    hint = {
        "upper_colour": "upper",
        "lower_colour": "lower",
        "outerwear": "upper",
        "bag": "full",
        "glasses": "upper",
    }
    out: dict[str, list[str]] = {}
    for field, role in hint.items():
        rel = frame_rels.get(role) or frame_rels.get("full")
        out[field] = [rel] if rel else []
    return out
