"""Simple motion gate for live clothing demos (Task 6 bridge).

Compares grayscale downscaled frames. Not a person detector (GATE-01 ONNX comes later).
Used to avoid sending every camera frame to the VLM when the scene is static.

Defaults are tuned for noisy UVC cameras: a person sitting still should NOT fire.
Real walk-ins / large pose changes still should.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MotionDecision:
    moved: bool
    score: float
    reason: str


class MotionGate:
    def __init__(
        self,
        *,
        threshold: float = 40.0,
        cooldown_s: float = 45.0,
        streak: int = 2,
        downscale: int = 48,
    ) -> None:
        self.threshold = float(threshold)
        self.cooldown_s = float(cooldown_s)
        self.streak_needed = max(1, int(streak))
        self.downscale = max(16, int(downscale))
        self._prev: list[int] | None = None
        self._last_fire_mono: float | None = None
        self._above_streak = 0

    @staticmethod
    def _downscale_gray(jpeg: bytes, size: int = 48) -> list[int]:
        from io import BytesIO

        from PIL import Image, ImageFilter

        # Soft blur before shrink so sensor noise / compression grain does not look like motion.
        img = (
            Image.open(BytesIO(jpeg))
            .convert("L")
            .resize((size * 2, size * 2), Image.Resampling.BILINEAR)
            .filter(ImageFilter.BoxBlur(1))
            .resize((size, size), Image.Resampling.BILINEAR)
        )
        return list(img.getdata())

    def observe(self, jpeg: bytes, *, mono: float) -> MotionDecision:
        cur = self._downscale_gray(jpeg, size=self.downscale)
        if self._prev is None:
            self._prev = cur
            self._above_streak = 0
            return MotionDecision(False, 0.0, "first_frame")

        n = len(cur)
        score = sum(abs(a - b) for a, b in zip(cur, self._prev)) / max(1, n)
        self._prev = cur

        if self._last_fire_mono is not None and (mono - self._last_fire_mono) < self.cooldown_s:
            self._above_streak = 0
            return MotionDecision(False, score, "cooldown")

        if score >= self.threshold:
            self._above_streak += 1
        else:
            self._above_streak = 0
            return MotionDecision(False, score, "static")

        if self._above_streak < self.streak_needed:
            return MotionDecision(False, score, "streak")

        self._last_fire_mono = mono
        self._above_streak = 0
        return MotionDecision(True, score, "motion")
