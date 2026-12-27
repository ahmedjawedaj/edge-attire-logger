"""Live person-presence estimate from background subtraction (no ONNX yet).

Interim GATE-01 stand-in for the live clothing path:
- Estimates a single foreground blob vs a learned empty background.
- Rejects tiny / edge-only changes that would waste a VLM call.
- Optional OpenCV HOG person detector when cv2 is installed (boost, not required).

Not a measured keep/discard vs B0. Tip remains B0_teacher.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any


@dataclass(frozen=True)
class PresenceBox:
    """Pixel box in the original JPEG coordinate system."""

    x0: int
    y0: int
    x1: int
    y1: int
    width: int
    height: int
    area_frac: float
    height_frac: float
    width_frac: float
    edge_touch: bool
    source: str  # "blob" | "hog"

    @property
    def ok_size(self) -> bool:
        return self.height_frac > 0 and self.area_frac > 0


def _open_rgb(jpeg: bytes):
    from PIL import Image

    return Image.open(BytesIO(jpeg)).convert("RGB")


def _gray_small(jpeg: bytes, size: int) -> tuple[list[int], tuple[int, int]]:
    from PIL import Image

    img = Image.open(BytesIO(jpeg)).convert("L")
    ow, oh = img.size
    small = img.resize((size, size), Image.Resampling.BILINEAR)
    return list(small.getdata()), (ow, oh)


def estimate_blob_presence(
    jpeg: bytes,
    background: list[int] | None,
    *,
    downscale: int = 64,
    diff_thresh: int = 28,
) -> PresenceBox | None:
    """Largest connected-ish changed region vs background (row/col projection)."""
    if background is None:
        return None
    cur, (ow, oh) = _gray_small(jpeg, downscale)
    n = min(len(cur), len(background), downscale * downscale)
    if n <= 0:
        return None
    mask = [abs(cur[i] - background[i]) >= diff_thresh for i in range(n)]
    if not any(mask):
        return None

    # Projection extents (fast pseudo-blob without scipy).
    rows = [False] * downscale
    cols = [False] * downscale
    for i, bit in enumerate(mask):
        if not bit:
            continue
        rows[i // downscale] = True
        cols[i % downscale] = True
    if not any(rows) or not any(cols):
        return None
    y0s = next(i for i, v in enumerate(rows) if v)
    y1s = downscale - next(i for i, v in enumerate(reversed(rows)) if v)
    x0s = next(i for i, v in enumerate(cols) if v)
    x1s = downscale - next(i for i, v in enumerate(reversed(cols)) if v)
    if x1s <= x0s or y1s <= y0s:
        return None

    scale_x = ow / float(downscale)
    scale_y = oh / float(downscale)
    x0 = max(0, int(x0s * scale_x))
    y0 = max(0, int(y0s * scale_y))
    x1 = min(ow, int(x1s * scale_x))
    y1 = min(oh, int(y1s * scale_y))
    bw, bh = max(0, x1 - x0), max(0, y1 - y0)
    area_frac = (bw * bh) / float(max(1, ow * oh))
    height_frac = bh / float(max(1, oh))
    width_frac = bw / float(max(1, ow))
    margin = 0.04
    edge_touch = (
        x0 <= ow * margin
        or y0 <= oh * margin
        or x1 >= ow * (1.0 - margin)
        or y1 >= oh * (1.0 - margin)
    )
    return PresenceBox(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        width=ow,
        height=oh,
        area_frac=area_frac,
        height_frac=height_frac,
        width_frac=width_frac,
        edge_touch=edge_touch,
        source="blob",
    )


def try_hog_presence(jpeg: bytes) -> PresenceBox | None:
    """Optional OpenCV HOG person detector (CPU). Returns None if cv2 is missing or has no HOG (OpenCV 5)."""
    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        return None
    if not hasattr(cv2, "HOGDescriptor"):
        return None  # the caller falls back to the blob
    arr = np.frombuffer(jpeg, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    oh, ow = img.shape[:2]
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    # Smaller winStride = slower; keep light for Pi.
    boxes, weights = hog.detectMultiScale(img, winStride=(8, 8), padding=(8, 8), scale=1.05)
    if len(boxes) == 0:
        return None
    # Pick tallest person-like box.
    best = None
    best_h = -1
    best_w = 0.0
    for (x, y, w, h), wt in zip(boxes, weights.reshape(-1)):
        if h > best_h:
            best = (int(x), int(y), int(x + w), int(y + h))
            best_h = int(h)
            best_w = float(wt)
    if best is None:
        return None
    x0, y0, x1, y1 = best
    bw, bh = x1 - x0, y1 - y0
    del best_w
    area_frac = (bw * bh) / float(max(1, ow * oh))
    height_frac = bh / float(max(1, oh))
    width_frac = bw / float(max(1, ow))
    margin = 0.04
    edge_touch = (
        x0 <= ow * margin
        or y0 <= oh * margin
        or x1 >= ow * (1.0 - margin)
        or y1 >= oh * (1.0 - margin)
    )
    return PresenceBox(
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
        width=ow,
        height=oh,
        area_frac=area_frac,
        height_frac=height_frac,
        width_frac=width_frac,
        edge_touch=edge_touch,
        source="hog",
    )


@dataclass
class PresenceDecision:
    ok: bool
    reason: str
    box: PresenceBox | None
    score: float  # higher = better candidate for VLM


def evaluate_presence(
    jpeg: bytes,
    background: list[int] | None,
    *,
    min_height_frac: float = 0.22,
    min_area_frac: float = 0.04,
    max_edge_only_height: float = 0.35,
    prefer_hog: bool = True,
    downscale: int = 64,
) -> PresenceDecision:
    """Accept only person-sized presence; prefer HOG when available."""
    hog = try_hog_presence(jpeg) if prefer_hog else None
    blob = estimate_blob_presence(jpeg, background, downscale=downscale)
    box = hog or blob
    if box is None:
        return PresenceDecision(False, "no_presence_box", None, 0.0)

    if box.height_frac < min_height_frac:
        return PresenceDecision(
            False,
            f"person_too_short(h={box.height_frac:.3f}<{min_height_frac})",
            box,
            box.height_frac,
        )
    if box.area_frac < min_area_frac:
        return PresenceDecision(
            False,
            f"person_too_small(area={box.area_frac:.3f}<{min_area_frac})",
            box,
            box.area_frac,
        )
    if box.edge_touch and box.height_frac < max_edge_only_height:
        return PresenceDecision(
            False,
            f"edge_only_partial(h={box.height_frac:.3f})",
            box,
            box.height_frac * 0.5,
        )

    score = box.height_frac * 2.0 + box.area_frac
    if box.edge_touch:
        score *= 0.7
    if box.source == "hog":
        score *= 1.15
    return PresenceDecision(True, f"ok_{box.source}", box, score)


def crop_presence_jpeg(
    jpeg: bytes,
    box: PresenceBox,
    *,
    pad_frac: float = 0.12,
    min_side: int = 128,
) -> tuple[bytes, dict[str, Any]]:
    """INPUT-01-style padded crop around the presence box for the VLM."""
    from PIL import Image

    from input_crop import CropBox, crop_rgb_bytes

    img = _open_rgb(jpeg)
    w, h = img.size
    pw = int((box.x1 - box.x0) * pad_frac)
    ph = int((box.y1 - box.y0) * pad_frac)
    c = CropBox(box.x0 - pw, box.y0 - ph, box.x1 + pw, box.y1 + ph).clamped(w, h)
    cw, ch = c.size
    # Enforce a usable minimum crop by expanding toward image center if needed.
    if cw < min_side or ch < min_side:
        cx = (c.x0 + c.x1) // 2
        cy = (c.y0 + c.y1) // 2
        half_w = max(min_side // 2, cw // 2)
        half_h = max(min_side // 2, ch // 2)
        c = CropBox(cx - half_w, cy - half_h, cx + half_w, cy + half_h).clamped(w, h)
    cropped, meta = crop_rgb_bytes(img, c)
    buf = BytesIO()
    cropped.save(buf, format="JPEG", quality=90, optimize=True)
    meta = dict(meta)
    meta["presence_source"] = box.source
    meta["claim_level"] = "live_presence_crop_not_vs_b0"
    return buf.getvalue(), meta
