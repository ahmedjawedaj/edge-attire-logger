"""Visit-once + same-clothing suppress for the live clothing path.

Limits (does not fully prevent) repeat VLM spends on the same person:
- After a describe with people, block new bursts until revisit_cooldown_s.
- If a describe still happens and clothing signature matches the last one inside
  the cooldown window, mark the result as suppressed (reuse ID / no new card spam).

Complements LiveCaptureSession WAIT_CLEAR. Not GATE-02 tracker IDs (those come later).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from live_clothing_bridge import clothing_signature


@dataclass
class VisitGuard:
    revisit_cooldown_s: float = 60.0
    last_describe_mono: float | None = None
    last_signature: tuple[str, ...] | None = None
    last_had_people: bool = False
    suppressed_count: int = 0
    described_count: int = 0
    _history: list[tuple[float, tuple[str, ...]]] = field(default_factory=list)

    def allow_new_burst(self, mono: float) -> tuple[bool, str]:
        if self.last_describe_mono is None:
            return True, "ok"
        elapsed = mono - self.last_describe_mono
        if elapsed < self.revisit_cooldown_s:
            left = self.revisit_cooldown_s - elapsed
            return False, f"revisit_cooldown ({left:.0f}s left)"
        return True, "ok"

    def note_describe_started(self, mono: float) -> None:
        # Start cooldown when we spend the VLM call (even before parse).
        self.last_describe_mono = mono

    def classify_result(
        self,
        people: list[dict[str, Any]],
        *,
        mono: float,
    ) -> tuple[str, tuple[str, ...] | None]:
        """Return (action, signature) where action is post|suppress|empty."""
        sig = clothing_signature(people)
        if not people or sig is None:
            self.last_had_people = False
            return "empty", None

        # Same clothing within cooldown → suppress duplicate spend artifact.
        if (
            self.last_signature is not None
            and sig == self.last_signature
            and self.last_describe_mono is not None
            and (mono - self.last_describe_mono) <= self.revisit_cooldown_s * 1.5
        ):
            self.suppressed_count += 1
            self.last_had_people = True
            return "suppress", sig

        self.last_signature = sig
        self.last_had_people = True
        self.described_count += 1
        self._history.append((mono, sig))
        if len(self._history) > 32:
            self._history = self._history[-32:]
        return "post", sig
