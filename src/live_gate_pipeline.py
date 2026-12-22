"""Live gate pipeline core: motion → detect → track → re-id → bounded queue.

Used by the live monitor / demo. Detector may be None (HOG fallback) until
ONNX weights are present — decisions are logged for lineage.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from gate.detector import Detection
from gate.presence import PresenceBox, crop_presence_jpeg, evaluate_presence
from gate.reid import IdentityStore, crop_embedding
from gate.tracker import MockTracker
from in_flight_guard import InFlightGuard
from live_motion_gate import MotionGate
from opt_queue import BoundedDescriptionQueue


@dataclass
class CandidateJob:
    track_id: int
    person_id: str
    jpeg: bytes
    box: tuple[float, float, float, float]
    quality: float
    det_score: float
    frame_index: int
    need_vlm: bool
    enqueue_mono: float | None = None
    # T1: retry handoff must reclaim the same in-flight reservation without stranding.
    is_retry: bool = False
    # Detector timing for *this* job (not a later detector.stats.last_ms).
    det_ms: float | None = None


@dataclass
class PipelineStats:
    frames: int = 0
    motion_fires: int = 0
    detect_calls: int = 0
    queued: int = 0
    skipped_no_vlm: int = 0
    skipped_no_person: int = 0
    detector_name: str = "none"
    # P3 backlog observability (filled by monitor / offer path)
    queue_peak: int = 0
    backlog_samples: list = field(default_factory=list)

    def note_queue_depth(self, depth: int, *, mono: float | None = None) -> None:
        if depth > self.queue_peak:
            self.queue_peak = int(depth)
        if mono is not None:
            self.backlog_samples.append({"t_mono": round(mono, 3), "queue_len": int(depth)})
            if len(self.backlog_samples) > 500:
                self.backlog_samples = self.backlog_samples[-500:]

    def snapshot(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["backlog_samples_tail"] = list(self.backlog_samples[-40:])
        d.pop("backlog_samples", None)
        return d


@dataclass
class LiveGatePipeline:
    """One-shot process of a JPEG frame into zero-or-more queue offers."""

    motion: MotionGate
    tracker: MockTracker
    identities: IdentityStore
    queue: BoundedDescriptionQueue
    detector: Any | None = None  # OnnxYoloPersonDetector or None
    in_flight: InFlightGuard | None = None  # P1.1
    use_motion_prefilter: bool = True
    min_box_height_px: float = 64.0
    stats: PipelineStats = field(default_factory=PipelineStats)
    on_decision: Callable[[dict[str, Any]], None] | None = None
    diagnostic_detector: bool = False  # P1.5 HOG/blob fallback

    def process_jpeg(self, jpeg: bytes, *, mono: float, frame_index: int = 0) -> list[CandidateJob]:
        self.stats.frames += 1
        if self.use_motion_prefilter:
            md = self.motion.observe(jpeg, mono=mono)
            if not md.moved and self.stats.frames > 1:
                # Still run detector occasionally? No — motion is pre-filter.
                # Exception: if tracks already active, keep updating.
                if not self.tracker.active_tracks():
                    return []
            if md.moved:
                self.stats.motion_fires += 1

        dets, boxes_src = self._detect(jpeg)
        self.stats.detect_calls += 1
        tracks = self.tracker.update(dets)
        if not tracks:
            self.stats.skipped_no_person += 1
            return []

        offered: list[CandidateJob] = []
        for tr in tracks:
            box = tr.box
            h = box[3] - box[1]
            if h < self.min_box_height_px:
                continue
            # Build PresenceBox for shared crop helper (needs frame size).
            from PIL import Image
            from io import BytesIO

            ow, oh = Image.open(BytesIO(jpeg)).size
            pbox = PresenceBox(
                x0=int(box[0]),
                y0=int(box[1]),
                x1=int(box[2]),
                y1=int(box[3]),
                width=ow,
                height=oh,
                area_frac=max(0.0, (box[2] - box[0]) * (box[3] - box[1])) / float(max(1, ow * oh)),
                height_frac=max(0.0, box[3] - box[1]) / float(max(1, oh)),
                width_frac=max(0.0, box[2] - box[0]) / float(max(1, ow)),
                edge_touch=False,
                source="det",
            )
            try:
                crop, _meta = crop_presence_jpeg(jpeg, pbox)
            except Exception:  # noqa: BLE001
                crop = jpeg
            emb = crop_embedding(crop)
            decision = self.identities.decide(track_id=tr.track_id, embedding=emb)
            if self.on_decision:
                self.on_decision(
                    {
                        "frame_index": frame_index,
                        "track_id": tr.track_id,
                        "reid": decision.action,
                        "person_id": decision.person_id,
                        "reason": decision.reason,
                        "age_s": decision.age_s,
                        "already_available": decision.action == "reuse_no_vlm",
                        "boxes_src": boxes_src,
                    }
                )
            if decision.action == "reuse_no_vlm":
                self.stats.skipped_no_vlm += 1
                continue
            quality = float(tr.score) * (h / 1000.0)
            # P1.1: if VLM already in flight for this track, only refresh best crop.
            if self.in_flight is not None and self.in_flight.is_in_flight(tr.track_id):
                self.in_flight.note_better_while_in_flight(
                    tr.track_id,
                    jpeg=crop,
                    quality=quality,
                    box=box,
                    det_score=float(tr.score),
                    frame_index=frame_index,
                    person_id=str(decision.person_id),
                )
                continue
            det_ms = None
            if self.detector is not None and getattr(self.detector, "stats", None) is not None:
                try:
                    det_ms = float(self.detector.stats.last_ms or 0.0) or None
                except (TypeError, ValueError):
                    det_ms = None
            job = CandidateJob(
                track_id=tr.track_id,
                person_id=str(decision.person_id),
                jpeg=crop,
                box=box,
                quality=quality,
                det_score=float(tr.score),
                frame_index=frame_index,
                need_vlm=True,
                enqueue_mono=time.monotonic(),
                det_ms=det_ms,
            )
            qd = self.queue.offer(job)
            self.stats.note_queue_depth(len(self.queue), mono=time.monotonic())
            if qd.accepted:
                self.stats.queued += 1
                offered.append(job)
        return offered

    def _detect(self, jpeg: bytes) -> tuple[list[Detection], str]:
        if self.detector is not None and not self.diagnostic_detector:
            self.stats.detector_name = type(self.detector).__name__
            try:
                return list(self.detector.detect_jpeg(jpeg)), "onnx"
            except Exception:  # noqa: BLE001
                pass
        # HOG/blob fallback — P1.5: mark diagnostic (must not inherit INT8-YOLO claims)
        self.diagnostic_detector = True
        self.stats.detector_name = "diagnostic_presence_hog_blob"
        pr = evaluate_presence(jpeg, background=None, prefer_hog=True)
        if pr.ok and pr.box is not None:
            b = pr.box
            det = Detection(
                float(b.x0), float(b.y0), float(b.x1), float(b.y1), float(pr.score), "person"
            )
            return [det], "presence_diagnostic"
        # Last-resort mock-friendly synthetic box (dark blob on bright bg).
        synth = self._synthetic_box(jpeg)
        if synth is not None:
            self.stats.detector_name = "diagnostic_synthetic_blob"
            return [synth], "synthetic_diagnostic"
        return [], "presence_diagnostic"

    @staticmethod
    def _synthetic_box(jpeg: bytes) -> Detection | None:
        """Very light dark-region finder for laptop --mock without ONNX/HOG hits."""
        try:
            from io import BytesIO
            from PIL import Image

            full = Image.open(BytesIO(jpeg)).convert("L")
            ow, oh = full.size
            img = full.resize((64, 48))
            pix = list(img.getdata())
            mean = sum(pix) / max(1, len(pix))
            thr = mean - 15.0
            xs = [i % 64 for i, v in enumerate(pix) if v < thr]
            ys = [i // 64 for i, v in enumerate(pix) if v < thr]
            if not xs:
                return None
            x0, x1 = min(xs), max(xs) + 1
            y0, y1 = min(ys), max(ys) + 1
            sx, sy = ow / 64.0, oh / 48.0
            return Detection(x0 * sx, y0 * sy, x1 * sx, y1 * sy, 0.55, "person")
        except Exception:  # noqa: BLE001
            return None
