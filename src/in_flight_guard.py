"""P1.1 / T1: reserve a person/track while its VLM job is in flight.

Newer frames may update a best-candidate buffer but must not start a second
VLM invocation for the same track/person until the in-flight job finishes
(success / failure / explicit retry policy).

T1: a failed job may keep the reservation only for an explicit retry handoff
(`awaiting_retry`). The retry dequeue must reclaim that slot via
`try_reserve(..., is_retry=True)`. Always release on success, exhaustion,
queue rejection, or shutdown.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PendingCandidate:
    jpeg: bytes
    quality: float
    box: tuple[float, float, float, float]
    det_score: float
    frame_index: int
    person_id: str
    updated_mono: float


@dataclass
class InFlightGuard:
    """Track-level VLM reservation + optional best-candidate refresh."""

    lock: threading.Lock = field(default_factory=threading.Lock)
    _in_flight: dict[int, dict[str, Any]] = field(default_factory=dict)
    _pending: dict[int, PendingCandidate] = field(default_factory=dict)
    max_retries: int = 1

    def is_in_flight(self, track_id: int) -> bool:
        with self.lock:
            return int(track_id) in self._in_flight

    def try_reserve(self, track_id: int, *, person_id: str, is_retry: bool = False) -> bool:
        """Return True if this caller owns the in-flight slot for track_id.

        Retries reclaim an existing `awaiting_retry` reservation instead of
        opening a second slot (which would strand the person).
        """
        tid = int(track_id)
        with self.lock:
            meta = self._in_flight.get(tid)
            if meta is not None:
                if is_retry and bool(meta.get("awaiting_retry")):
                    meta["awaiting_retry"] = False
                    meta["person_id"] = person_id
                    return True
                return False
            if is_retry:
                # No reservation to reclaim — treat as fresh start.
                pass
            self._in_flight[tid] = {
                "person_id": person_id,
                "t0": time.monotonic(),
                "retries": 0,
                "awaiting_retry": False,
            }
            return True

    def release(self, track_id: int) -> PendingCandidate | None:
        """Unconditionally clear reservation + pending (reject / shutdown / strand fix)."""
        tid = int(track_id)
        with self.lock:
            self._in_flight.pop(tid, None)
            return self._pending.pop(tid, None)

    def note_better_while_in_flight(
        self,
        track_id: int,
        *,
        jpeg: bytes,
        quality: float,
        box: tuple[float, float, float, float],
        det_score: float,
        frame_index: int,
        person_id: str,
    ) -> bool:
        """Update best pending crop for an in-flight track. Does not start VLM."""
        tid = int(track_id)
        with self.lock:
            if tid not in self._in_flight:
                return False
            cur = self._pending.get(tid)
            if cur is None or quality >= cur.quality:
                self._pending[tid] = PendingCandidate(
                    jpeg=jpeg,
                    quality=float(quality),
                    box=box,
                    det_score=float(det_score),
                    frame_index=int(frame_index),
                    person_id=person_id,
                    updated_mono=time.monotonic(),
                )
            return True

    def complete_success(self, track_id: int) -> PendingCandidate | None:
        """Clear reservation; return leftover pending candidate (caller may drop)."""
        tid = int(track_id)
        with self.lock:
            self._in_flight.pop(tid, None)
            return self._pending.pop(tid, None)

    def complete_failure(self, track_id: int) -> tuple[bool, PendingCandidate | None, str]:
        """On failure: allow one explicit retry handoff, else clear.

        Returns (should_retry, pending_or_none, reason).
        When should_retry is True the reservation stays with awaiting_retry=True
        so the retry job can reclaim it; caller must queue a retry or call release().
        """
        tid = int(track_id)
        with self.lock:
            meta = self._in_flight.get(tid)
            if meta is None:
                return False, self._pending.pop(tid, None), "not_in_flight"
            retries = int(meta.get("retries") or 0)
            pending = self._pending.pop(tid, None)
            if retries < self.max_retries:
                meta["retries"] = retries + 1
                meta["awaiting_retry"] = True
                return True, pending, f"retry_{retries + 1}"
            self._in_flight.pop(tid, None)
            return False, pending, "retry_exhausted"

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return {
                "in_flight": {str(k): dict(v) for k, v in self._in_flight.items()},
                "pending_tracks": sorted(self._pending.keys()),
                "max_retries": self.max_retries,
            }
