"""Reject blurry / too-dark / low-contrast frames before spending Pi VLM time.

Uses PIL only (no OpenCV). Heuristic thresholds are tunable; defaults target
UVC doorway JPEGs (~800x600) for EdgeLog live + quant benches.
"""
from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO


@dataclass(frozen=True)
class FrameQuality:
    ok: bool
    reason: str
    mean_brightness: float
    contrast: float
    sharpness: float


# Tuned for typical Pi UVC stills; override via assess_frame / CLI.
# Doorway cam is often backlit: mean≈35–45 can still "pass" while shirt colours
# are unreadable — keep the floor high enough to SKIP those before VLM.
DEFAULT_MIN_BRIGHTNESS = 55.0   # 0–255 gray mean; below → too dark / backlit
DEFAULT_MAX_BRIGHTNESS = 240.0  # near-white washout
DEFAULT_MIN_CONTRAST = 12.0     # stddev of gray; flat/foggy → reject
DEFAULT_MIN_SHARPNESS = 55.0    # variance of Laplacian; motion blur → reject


def assess_jpeg(
    jpeg: bytes,
    *,
    min_brightness: float = DEFAULT_MIN_BRIGHTNESS,
    max_brightness: float = DEFAULT_MAX_BRIGHTNESS,
    min_contrast: float = DEFAULT_MIN_CONTRAST,
    min_sharpness: float = DEFAULT_MIN_SHARPNESS,
) -> FrameQuality:
    """Return whether a JPEG is clear enough to send to the clothing VLM."""
    from PIL import Image, ImageFilter, ImageStat

    if not jpeg:
        return FrameQuality(False, "empty", 0.0, 0.0, 0.0)

    img = Image.open(BytesIO(jpeg)).convert("L")
    # Modest downscale keeps metrics stable across camera sizes.
    w, h = img.size
    if max(w, h) > 640:
        scale = 640 / max(w, h)
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)

    stats = ImageStat.Stat(img)
    mean_b = float(stats.mean[0])
    contrast = float(stats.stddev[0])

    # Variance of Laplacian (classic blur proxy).
    lap = img.filter(
        ImageFilter.Kernel(
            (3, 3),
            [0, 1, 0, 1, -4, 1, 0, 1, 0],
            scale=1,
            offset=0,
        )
    )
    lap_stats = ImageStat.Stat(lap)
    # ImageStat.Stat.var is mean of squared values; use that as sharpness.
    sharpness = float(lap_stats.var[0]) if lap_stats.var else 0.0

    if mean_b < min_brightness:
        return FrameQuality(False, "too_dark", mean_b, contrast, sharpness)
    if mean_b > max_brightness:
        return FrameQuality(False, "too_bright", mean_b, contrast, sharpness)
    if contrast < min_contrast:
        return FrameQuality(False, "low_contrast", mean_b, contrast, sharpness)
    if sharpness < min_sharpness:
        return FrameQuality(False, "too_blurry", mean_b, contrast, sharpness)
    return FrameQuality(True, "ok", mean_b, contrast, sharpness)
