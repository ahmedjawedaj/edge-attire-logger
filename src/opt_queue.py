"""OPT-02: bounded description-job queue with explicit drop policies.

Policies:
  - drop_newest_when_full
  - drop_oldest_when_full
  - keep_best_per_track  (Task 4 default for EdgeLog live path)

P1.4: distinguish accepted-new vs same-track replacement vs rejected-incoming
vs evicted-from-queue. Replacements must NOT increment both accepted and dropped.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

DropPolicy = Literal[
    "drop_newest_when_full",
    "drop_oldest_when_full",
    "keep_best_per_track",
]

OutcomeKind = Literal[
    "accept_new",
    "replace_same_track",
    "reject_kept_better_same_track",
    "reject_full_drop_newest",
    "accept_after_evict_oldest",
    "accept_after_evict_worst",
    "reject_full_worse_new",
]


@dataclass
class QueueDecision:
    accepted: bool
    dropped: bool
    drop_reason: str | None
    queue_len: int
    kind: OutcomeKind = "accept_new"
    # P1.4 refined flags
    replaced: bool = False
    rejected_incoming: bool = False
    evicted: bool = False


def _job_track_id(job: Any) -> int | None:
    if isinstance(job, dict):
        v = job.get("track_id")
        return int(v) if v is not None else None
    v = getattr(job, "track_id", None)
    return int(v) if v is not None else None


def _job_quality(job: Any) -> float:
    if isinstance(job, dict):
        return float(job.get("quality", 0.0) or 0.0)
    return float(getattr(job, "quality", 0.0) or 0.0)


@dataclass
class BoundedDescriptionQueue:
    """Bounded description queue with a hard bound and named drop policy."""

    bound: int
    drop_policy: DropPolicy = "keep_best_per_track"
    _items: list[Any] = field(default_factory=list)
    offered: int = 0
    # P1.4 counters (mutually exclusive per offer for the three "incoming" outcomes)
    accepted_new: int = 0
    replaced_same_track: int = 0
    rejected_incoming: int = 0
    evicted_from_queue: int = 0
    # Legacy aliases kept for dashboard (derived / updated carefully)
    accepted: int = 0
    dropped_jobs: int = 0
    _trace: list[dict[str, Any]] = field(default_factory=list)
    trace_limit: int = 200

    def __post_init__(self) -> None:
        if self.bound is None or int(self.bound) < 1:
            raise ValueError("bound must be a positive integer for OPT-02")
        self.bound = int(self.bound)
        allowed = (
            "drop_newest_when_full",
            "drop_oldest_when_full",
            "keep_best_per_track",
        )
        if self.drop_policy not in allowed:
            raise ValueError(f"unsupported drop_policy: {self.drop_policy}")

    def __len__(self) -> int:
        return len(self._items)

    def _record(self, decision: QueueDecision, *, track_id: int | None = None) -> QueueDecision:
        row = {
            "t_mono": round(time.monotonic(), 3),
            "kind": decision.kind,
            "accepted": decision.accepted,
            "replaced": decision.replaced,
            "rejected_incoming": decision.rejected_incoming,
            "evicted": decision.evicted,
            "drop_reason": decision.drop_reason,
            "queue_len": decision.queue_len,
            "track_id": track_id,
        }
        self._trace.append(row)
        if len(self._trace) > self.trace_limit:
            self._trace = self._trace[-self.trace_limit :]
        return decision

    def offer(self, job: Any) -> QueueDecision:
        """Offer one description job. Returns accept/drop accounting for this offer."""
        self.offered += 1
        tid = _job_track_id(job)

        if self.drop_policy == "keep_best_per_track":
            return self._offer_keep_best(job)

        if len(self._items) < self.bound:
            self._items.append(job)
            self.accepted_new += 1
            self.accepted += 1
            return self._record(
                QueueDecision(True, False, None, len(self._items), kind="accept_new"),
                track_id=tid,
            )

        if self.drop_policy == "drop_newest_when_full":
            self.rejected_incoming += 1
            self.dropped_jobs += 1
            return self._record(
                QueueDecision(
                    False,
                    True,
                    "queue_full_drop_newest",
                    len(self._items),
                    kind="reject_full_drop_newest",
                    rejected_incoming=True,
                ),
                track_id=tid,
            )

        # drop_oldest_when_full: evict head, then accept the new job
        self._items.pop(0)
        self._items.append(job)
        self.accepted_new += 1
        self.accepted += 1
        self.evicted_from_queue += 1
        self.dropped_jobs += 1  # legacy: eviction counted as a drop event
        return self._record(
            QueueDecision(
                True,
                True,
                "queue_full_drop_oldest",
                len(self._items),
                kind="accept_after_evict_oldest",
                evicted=True,
            ),
            track_id=tid,
        )

    def _offer_keep_best(self, job: Any) -> QueueDecision:
        tid = _job_track_id(job)
        q_new = _job_quality(job)

        # Replace same-track job if this candidate is better (does not consume extra slot).
        if tid is not None:
            for idx, existing in enumerate(self._items):
                if _job_track_id(existing) == tid:
                    if q_new >= _job_quality(existing):
                        self._items[idx] = job
                        self.replaced_same_track += 1
                        # P1.4: replacement is NOT accepted_new and NOT rejected_incoming.
                        return self._record(
                            QueueDecision(
                                True,
                                True,
                                "replaced_worse_same_track",
                                len(self._items),
                                kind="replace_same_track",
                                replaced=True,
                            ),
                            track_id=tid,
                        )
                    self.rejected_incoming += 1
                    self.dropped_jobs += 1
                    return self._record(
                        QueueDecision(
                            False,
                            True,
                            "kept_better_same_track",
                            len(self._items),
                            kind="reject_kept_better_same_track",
                            rejected_incoming=True,
                        ),
                        track_id=tid,
                    )

        if len(self._items) < self.bound:
            self._items.append(job)
            self.accepted_new += 1
            self.accepted += 1
            return self._record(
                QueueDecision(True, False, None, len(self._items), kind="accept_new"),
                track_id=tid,
            )

        # Full: drop the globally worst job if new is better; else drop new.
        worst_i = min(range(len(self._items)), key=lambda i: _job_quality(self._items[i]))
        if q_new > _job_quality(self._items[worst_i]):
            del self._items[worst_i]
            self._items.append(job)
            self.accepted_new += 1
            self.accepted += 1
            self.evicted_from_queue += 1
            self.dropped_jobs += 1
            return self._record(
                QueueDecision(
                    True,
                    True,
                    "evicted_worst_for_better",
                    len(self._items),
                    kind="accept_after_evict_worst",
                    evicted=True,
                ),
                track_id=tid,
            )

        self.rejected_incoming += 1
        self.dropped_jobs += 1
        return self._record(
            QueueDecision(
                False,
                True,
                "queue_full_drop_worse_new",
                len(self._items),
                kind="reject_full_worse_new",
                rejected_incoming=True,
            ),
            track_id=tid,
        )

    def pop(self) -> Any:
        return self._items.pop(0)

    def snapshot(self) -> dict[str, Any]:
        # Incoming outcomes partition offers (replacement counted once, not accept+drop).
        incoming_ok = self.accepted_new + self.replaced_same_track + self.rejected_incoming
        return {
            "bound": self.bound,
            "drop_policy": self.drop_policy,
            "queue_len": len(self._items),
            "offered": self.offered,
            "accepted_new": self.accepted_new,
            "replaced_same_track": self.replaced_same_track,
            "rejected_incoming": self.rejected_incoming,
            "evicted_from_queue": self.evicted_from_queue,
            # Legacy fields (dashboard): accepted ~= newly queued; dropped ~= rejects+evicts
            "accepted": self.accepted,
            "dropped_jobs": self.dropped_jobs,
            "identity": (
                "offered == accepted_new + replaced_same_track + rejected_incoming; "
                "evicted_from_queue is separate (paired with accept_after_evict_*)"
            ),
            "identity_holds": incoming_ok == self.offered,
            "trace_tail": list(self._trace[-20:]),
        }
