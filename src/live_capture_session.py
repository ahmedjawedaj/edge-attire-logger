"""Live capture session: burst clear frames → one VLM call → wait for clear scene.

Stops the live path from describing the same moving person every cooldown window.
Adds person-presence size checks (interim GATE-01) so tiny/edge figures are skipped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from io import BytesIO
from typing import Any

from gate.presence import PresenceBox, PresenceDecision, evaluate_presence


class SessionState(str, Enum):
    IDLE = "idle"  # armed: motion can start a burst
    BURST = "burst"  # collecting clear frames for one describe
    WAIT_CLEAR = "wait_clear"  # person already described; wait until scene settles


@dataclass
class BurstCandidate:
    jpeg: bytes
    sharpness: float
    mean_brightness: float
    foreground_frac: float
    presence_score: float = 0.0
    presence_box: PresenceBox | None = None


@dataclass
class SessionAction:
    """What the monitor should do after observing one snapshot."""

    state: SessionState
    start_describe: bool = False
    best_jpeg: bytes | None = None
    burst_jpegs: list[bytes] | None = None
    presence_box: PresenceBox | None = None
    skip_reason: str | None = None
    detail: str = ""


@dataclass
class LiveCaptureSession:
    """One clothing describe per visit: collect N clear frames, pick best, then wait.

    Flow:
      IDLE --motion+quality+presence--> BURST
      BURST --enough clear frames--> emit start_describe(best) --> WAIT_CLEAR
      WAIT_CLEAR --static streak--> IDLE  (next person can arm)
    """

    burst_target: int = 8
    burst_min: int = 5
    burst_max_seconds: float = 18.0
    clear_streak_needed: int = 8
    static_score_max: float = 18.0
    min_foreground_frac: float = 0.04
    max_foreground_frac: float = 0.75
    min_height_frac: float = 0.22
    min_area_frac: float = 0.04
    prefer_hog: bool = True
    downscale: int = 64

    state: SessionState = SessionState.IDLE
    candidates: list[BurstCandidate] = field(default_factory=list)
    burst_started_mono: float | None = None
    clear_streak: int = 0
    _background: list[int] | None = None
    last_presence: PresenceDecision | None = None

    def reset_burst(self) -> None:
        self.candidates.clear()
        self.burst_started_mono = None

    def _gray(self, jpeg: bytes) -> list[int]:
        from PIL import Image

        img = (
            Image.open(BytesIO(jpeg))
            .convert("L")
            .resize((self.downscale, self.downscale), Image.Resampling.BILINEAR)
        )
        return list(img.getdata())

    def update_background(self, jpeg: bytes) -> None:
        """Learn empty-ish scene while idle/static."""
        self._background = self._gray(jpeg)

    def foreground_frac(self, jpeg: bytes) -> float:
        if self._background is None:
            return 1.0
        cur = self._gray(jpeg)
        n = min(len(cur), len(self._background))
        if n <= 0:
            return 0.0
        changed = sum(1 for i in range(n) if abs(cur[i] - self._background[i]) >= 28)
        return changed / float(n)

    def foreground_ok(self, jpeg: bytes) -> tuple[bool, float, str]:
        frac = self.foreground_frac(jpeg)
        if self._background is None:
            return True, frac, "no_background_yet"
        if frac < self.min_foreground_frac:
            return False, frac, "empty_or_tiny_change"
        if frac > self.max_foreground_frac:
            return False, frac, "global_lighting_or_camera_shift"
        return True, frac, "ok"

    def presence_ok(self, jpeg: bytes) -> PresenceDecision:
        decision = evaluate_presence(
            jpeg,
            self._background,
            min_height_frac=self.min_height_frac,
            min_area_frac=self.min_area_frac,
            prefer_hog=self.prefer_hog,
            downscale=self.downscale,
        )
        self.last_presence = decision
        return decision

    def _pick_best(self) -> BurstCandidate | None:
        if not self.candidates:
            return None
        return max(
            self.candidates,
            key=lambda c: (c.presence_score, c.sharpness, c.foreground_frac),
        )

    def observe(
        self,
        *,
        jpeg: bytes,
        mono: float,
        motion_score: float,
        motion_fired: bool,
        quality_ok: bool,
        sharpness: float,
        mean_brightness: float,
        burst_allowed: bool = True,
        burst_block_reason: str = "",
    ) -> SessionAction:
        # Keep a background estimate while the scene looks empty/static.
        if self.state in (SessionState.IDLE, SessionState.WAIT_CLEAR):
            if motion_score <= self.static_score_max:
                self.update_background(jpeg)

        if self.state == SessionState.WAIT_CLEAR:
            if motion_score <= self.static_score_max:
                self.clear_streak += 1
            else:
                self.clear_streak = 0
            if self.clear_streak >= self.clear_streak_needed:
                self.state = SessionState.IDLE
                self.clear_streak = 0
                return SessionAction(
                    SessionState.IDLE,
                    detail="scene clear — armed for next person",
                )
            return SessionAction(
                SessionState.WAIT_CLEAR,
                detail=f"waiting for clear scene ({self.clear_streak}/{self.clear_streak_needed})",
            )

        if self.state == SessionState.IDLE:
            if not motion_fired:
                return SessionAction(SessionState.IDLE, detail="idle")
            if not burst_allowed:
                return SessionAction(
                    SessionState.IDLE,
                    skip_reason="revisit_cooldown",
                    detail=f"motion ignored ({burst_block_reason}) — visit-once guard",
                )
            fg_ok, frac, fg_reason = self.foreground_ok(jpeg)
            if not fg_ok:
                return SessionAction(
                    SessionState.IDLE,
                    skip_reason=fg_reason,
                    detail=f"motion ignored ({fg_reason}, fg={frac:.3f}) — not sending to VLM",
                )
            if not quality_ok:
                return SessionAction(
                    SessionState.IDLE,
                    skip_reason="quality",
                    detail="motion but frame quality rejected — stay idle",
                )
            pres = self.presence_ok(jpeg)
            if not pres.ok:
                return SessionAction(
                    SessionState.IDLE,
                    skip_reason=pres.reason,
                    detail=(
                        f"motion ignored ({pres.reason}) — person too small/partial; "
                        "waiting for a better frame"
                    ),
                    presence_box=pres.box,
                )
            self.state = SessionState.BURST
            self.reset_burst()
            self.burst_started_mono = mono
            self.candidates.append(
                BurstCandidate(
                    jpeg,
                    sharpness,
                    mean_brightness,
                    frac,
                    presence_score=pres.score,
                    presence_box=pres.box,
                )
            )
            return SessionAction(
                SessionState.BURST,
                detail=f"burst start 1/{self.burst_target} (fg={frac:.3f} h={pres.box.height_frac if pres.box else 0:.2f})",
                presence_box=pres.box,
            )

        # BURST
        assert self.state == SessionState.BURST
        fg_ok, frac, fg_reason = self.foreground_ok(jpeg)
        pres = self.presence_ok(jpeg) if (quality_ok and fg_ok) else None
        if quality_ok and fg_ok and (pres is None or pres.ok):
            self.candidates.append(
                BurstCandidate(
                    jpeg,
                    sharpness,
                    mean_brightness,
                    frac,
                    presence_score=(pres.score if pres else 0.0),
                    presence_box=(pres.box if pres else None),
                )
            )
        elapsed = 0.0 if self.burst_started_mono is None else (mono - self.burst_started_mono)
        have = len(self.candidates)
        ready = have >= self.burst_target or (
            have >= self.burst_min and elapsed >= self.burst_max_seconds
        )
        if not ready:
            return SessionAction(
                SessionState.BURST,
                detail=f"burst {have}/{self.burst_target} clear frames",
            )

        best = self._pick_best()
        burst_jpegs = [c.jpeg for c in self.candidates]
        best_box = best.presence_box if best else None
        self.reset_burst()
        if best is None or not burst_jpegs:
            self.state = SessionState.IDLE
            return SessionAction(
                SessionState.IDLE,
                skip_reason="no_clear_frames",
                detail="burst ended with no clear frames — not sending to VLM",
            )
        self.state = SessionState.WAIT_CLEAR
        self.clear_streak = 0
        h = best_box.height_frac if best_box else 0.0
        return SessionAction(
            SessionState.WAIT_CLEAR,
            start_describe=True,
            best_jpeg=best.jpeg,
            burst_jpegs=burst_jpegs,
            presence_box=best_box,
            detail=(
                f"burst done ({have} clear) — describe once; best sharp={best.sharpness:.0f} "
                f"fg={best.foreground_frac:.3f} h={h:.2f}"
            ),
        )

    def on_describe_finished(self, *, had_people: bool) -> None:
        """After VLM returns: always wait for a clear scene before the next person."""
        del had_people
        self.state = SessionState.WAIT_CLEAR
        self.clear_streak = 0
        self.reset_burst()

    def debug_snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "n_candidates": len(self.candidates),
            "clear_streak": self.clear_streak,
            "min_height_frac": self.min_height_frac,
            "min_area_frac": self.min_area_frac,
            "last_presence": None
            if self.last_presence is None
            else {
                "ok": self.last_presence.ok,
                "reason": self.last_presence.reason,
                "score": self.last_presence.score,
            },
        }
