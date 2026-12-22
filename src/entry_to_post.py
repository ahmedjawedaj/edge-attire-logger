"""P6: decompose entry-to-post latency into named stages."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


STAGES = (
    "capture_transport",
    "gate_detector",
    "queue_wait",
    "encoder",
    "prefill",
    "decode",
    "write",
)


@dataclass
class StageTimer:
    """Accumulate monotonic stage durations for one describe job."""

    marks: dict[str, float] = field(default_factory=dict)
    durations_s: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self.marks[name] = time.perf_counter()

    def end_stage(self, name: str, *, start_mark: str | None = None) -> float:
        now = time.perf_counter()
        t0 = self.marks.get(start_mark or name)
        if t0 is None:
            self.durations_s[name] = 0.0
            return 0.0
        dt = now - t0
        self.durations_s[name] = round(dt, 4)
        return dt

    def snapshot(self) -> dict[str, Any]:
        total = round(sum(self.durations_s.values()), 4)
        return {
            "stages_s": dict(self.durations_s),
            "total_known_s": total,
            "stage_order": list(STAGES),
        }


def from_vlm_stats(vlm: dict[str, Any], *, det_ms: float | None = None, queue_wait_s: float | None = None) -> dict[str, Any]:
    """Build a stage table from existing VLM/detector metrics when fine marks are missing."""
    prompt_ms = float(vlm.get("prompt_ms") or 0.0)
    pred_ms = float(vlm.get("predicted_ms") or 0.0)
    wall_s = float(vlm.get("wall_s") or 0.0)
    e2e = float(vlm.get("e2e_job_s") or wall_s or 0.0)
    stages = {
        "capture_transport": None,  # unknown unless capture stamps
        "gate_detector": round((det_ms or 0.0) / 1000.0, 4) if det_ms is not None else None,
        "queue_wait": queue_wait_s,
        "encoder": None,  # folded into prompt on many llama builds
        "prefill": round(prompt_ms / 1000.0, 4) if prompt_ms else None,
        "decode": round(pred_ms / 1000.0, 4) if pred_ms else None,
        "write": round(max(0.0, e2e - wall_s), 4) if e2e and wall_s else None,
    }
    return {
        "stages_s": stages,
        "vlm_wall_s": wall_s or None,
        "e2e_job_s": e2e or None,
        "note": "capture/encoder may be unavailable without extra stamps",
    }
