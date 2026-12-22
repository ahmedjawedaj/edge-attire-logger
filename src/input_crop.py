"""INPUT-01 prep: person-crop vs full-frame helpers (offline / laptop).

Uses Pillow when available. Does not claim token or attribute wins vs B0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CropBox:
    x0: int
    y0: int
    x1: int
    y1: int

    def clamped(self, width: int, height: int) -> "CropBox":
        x0 = max(0, min(self.x0, width))
        y0 = max(0, min(self.y0, height))
        x1 = max(x0, min(self.x1, width))
        y1 = max(y0, min(self.y1, height))
        return CropBox(x0, y0, x1, y1)

    @property
    def size(self) -> tuple[int, int]:
        return max(0, self.x1 - self.x0), max(0, self.y1 - self.y0)


def estimate_image_tokens(width: int, height: int, *, patch: int = 28) -> int:
    """Rough vision-token estimate used for offline notes (not runtime truth)."""
    if width <= 0 or height <= 0:
        return 0
    return max(1, (width + patch - 1) // patch) * max(1, (height + patch - 1) // patch)


def compare_full_vs_crop(
    frame_wh: tuple[int, int],
    crop: CropBox,
    *,
    patch: int = 28,
) -> dict[str, Any]:
    """Offline comparison table for INPUT-01 notes."""
    fw, fh = frame_wh
    c = crop.clamped(fw, fh)
    cw, ch = c.size
    full_tokens = estimate_image_tokens(fw, fh, patch=patch)
    crop_tokens = estimate_image_tokens(cw, ch, patch=patch)
    return {
        "frame_wh": [fw, fh],
        "crop_box": [c.x0, c.y0, c.x1, c.y1],
        "crop_wh": [cw, ch],
        "full_frame_tokens_est": full_tokens,
        "crop_tokens_est": crop_tokens,
        "token_ratio_crop_over_full": round(crop_tokens / full_tokens, 4) if full_tokens else None,
        "claim_level": "offline_estimate_not_vs_b0",
        "patch": patch,
    }


def crop_rgb_bytes(image, box: CropBox):
    """Crop a Pillow Image; returns (cropped_image, meta)."""
    w, h = image.size
    c = box.clamped(w, h)
    cropped = image.crop((c.x0, c.y0, c.x1, c.y1))
    meta = compare_full_vs_crop((w, h), c)
    return cropped, meta
