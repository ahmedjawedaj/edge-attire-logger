"""GATE-01: ONNX Runtime person detector (YOLO-family).

Primary path for Task 5. Target: p95 latency < 100 ms/frame on Pi 5.
Falls back cleanly if model/runtime missing — never silently invents boxes.

Claim level: implementation scaffold until Pi latency + P/R are measured.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .detector import Detection, filter_person_only


@dataclass
class DetectStats:
    n_calls: int = 0
    total_ms: float = 0.0
    last_ms: float = 0.0
    n_persons: int = 0

    def record(self, ms: float, n: int) -> None:
        self.n_calls += 1
        self.total_ms += ms
        self.last_ms = ms
        self.n_persons += n

    def snapshot(self) -> dict[str, Any]:
        mean = self.total_ms / self.n_calls if self.n_calls else 0.0
        return {
            "n_calls": self.n_calls,
            "mean_ms": round(mean, 3),
            "last_ms": round(self.last_ms, 3),
            "n_persons_total": self.n_persons,
            "budget_ms": 100.0,
            "under_budget_last": self.last_ms < 100.0 if self.n_calls else None,
        }


@dataclass
class OnnxYoloPersonDetector:
    """YOLOv8/v10-style ONNX person detector (COCO class 0 = person)."""

    model_path: Path
    score_threshold: float = 0.4
    nms_threshold: float = 0.45
    input_size: int = 320  # 320 keeps Pi under budget more often than 640
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    person_class_ids: tuple[int, ...] = (0,)
    stats: DetectStats = field(default_factory=DetectStats)
    _session: Any = field(default=None, repr=False)
    _input_name: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        self.model_path = Path(self.model_path)
        self.score_threshold = float(self.score_threshold)
        self.nms_threshold = float(self.nms_threshold)
        self.input_size = int(self.input_size)

    @property
    def ready(self) -> bool:
        return self._session is not None

    def load(self) -> None:
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {self.model_path}. "
                "Place yolo*.onnx there or run scripts/fetch_yolo_onnx.py"
            )
        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for OnnxYoloPersonDetector. "
                "pip install onnxruntime"
            ) from exc
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        # Idle threads must not spin. They would take the cores from the VLM that runs right after, or at the same time.
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self._session = ort.InferenceSession(
            str(self.model_path), sess_options=so, providers=list(self.providers)
        )
        inp = self._session.get_inputs()[0]
        self._input_name = inp.name
        # Prefer model’s fixed HxW when present (e.g. Kalray yolov8n = 640).
        try:
            shape = list(inp.shape)
            if len(shape) >= 4:
                h, w = shape[2], shape[3]
                if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
                    if h == w:
                        self.input_size = int(h)
                    else:
                        self.input_size = int(max(h, w))
        except Exception:  # noqa: BLE001 — keep constructor input_size
            pass

    def detect_bgr(self, bgr: Any) -> list[Detection]:
        """Run detector on an OpenCV BGR uint8 image (H,W,3)."""
        if self._session is None:
            self.load()
        import numpy as np

        t0 = time.perf_counter()
        h0, w0 = int(bgr.shape[0]), int(bgr.shape[1])
        inp, ratio, pad = self._letterbox(bgr, self.input_size)
        # NCHW float32 0..1 RGB
        tensor = inp[:, :, ::-1].transpose(2, 0, 1).astype("float32") / 255.0
        tensor = np.expand_dims(tensor, 0)
        out = self._session.run(None, {self._input_name: tensor})[0]
        dets = self._decode(out, ratio=ratio, pad=pad, orig_wh=(w0, h0))
        dets = filter_person_only(dets)
        ms = (time.perf_counter() - t0) * 1000.0
        self.stats.record(ms, len(dets))
        return dets

    def detect_jpeg(self, jpeg: bytes) -> list[Detection]:
        import cv2
        import numpy as np

        arr = np.frombuffer(jpeg, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return []
        return self.detect_bgr(bgr)

    # --- preprocess / decode -------------------------------------------------

    @staticmethod
    def _letterbox(bgr: Any, size: int) -> tuple[Any, float, tuple[float, float]]:
        import cv2
        import numpy as np

        h, w = bgr.shape[:2]
        r = min(size / h, size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((size, size, 3), 114, dtype=resized.dtype)
        dw, dh = (size - nw) / 2.0, (size - nh) / 2.0
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        canvas[top : top + nh, left : left + nw] = resized
        return canvas, r, (dw, dh)

    def _decode(
        self,
        raw: Any,
        *,
        ratio: float,
        pad: tuple[float, float],
        orig_wh: tuple[int, int],
    ) -> list[Detection]:
        import numpy as np

        pred = np.asarray(raw)
        # YOLOv8 export often [1, 84, N] → transpose to [N, 84]
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 128:
            pred = pred.T
        if pred.shape[1] < 6:
            return []

        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:]
        cls_ids = cls_scores.argmax(axis=1)
        scores = cls_scores.max(axis=1)

        keep = []
        for i, cid in enumerate(cls_ids):
            if int(cid) not in self.person_class_ids:
                continue
            sc = float(scores[i])
            if sc < self.score_threshold:
                continue
            keep.append(i)
        if not keep:
            return []

        boxes_xywh = boxes_xywh[keep]
        scores = scores[keep]

        # xywh (center) → xyxy in letterbox space, then undo pad/scale
        dw, dh = pad
        w0, h0 = orig_wh
        xyxy = []
        sc_list = []
        for (cx, cy, bw, bh), sc in zip(boxes_xywh, scores):
            x0 = (cx - bw / 2.0 - dw) / ratio
            y0 = (cy - bh / 2.0 - dh) / ratio
            x1 = (cx + bw / 2.0 - dw) / ratio
            y1 = (cy + bh / 2.0 - dh) / ratio
            x0 = float(max(0.0, min(w0 - 1.0, x0)))
            y0 = float(max(0.0, min(h0 - 1.0, y0)))
            x1 = float(max(0.0, min(w0 - 1.0, x1)))
            y1 = float(max(0.0, min(h0 - 1.0, y1)))
            if x1 <= x0 or y1 <= y0:
                continue
            xyxy.append([x0, y0, x1, y1])
            sc_list.append(float(sc))
        if not xyxy:
            return []

        idxs = self._nms(xyxy, sc_list, self.nms_threshold)
        return [
            Detection(xyxy[i][0], xyxy[i][1], xyxy[i][2], xyxy[i][3], sc_list[i], "person")
            for i in idxs
        ]

    @staticmethod
    def _nms(boxes: list[list[float]], scores: list[float], iou_thr: float) -> list[int]:
        import numpy as np

        if not boxes:
            return []
        b = np.asarray(boxes, dtype=float)
        s = np.asarray(scores, dtype=float)
        x0, y0, x1, y1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        areas = (x1 - x0).clip(min=0) * (y1 - y0).clip(min=0)
        order = s.argsort()[::-1]
        keep: list[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            if order.size == 1:
                break
            rest = order[1:]
            xx0 = np.maximum(x0[i], x0[rest])
            yy0 = np.maximum(y0[i], y0[rest])
            xx1 = np.minimum(x1[i], x1[rest])
            yy1 = np.minimum(y1[i], y1[rest])
            inter = (xx1 - xx0).clip(min=0) * (yy1 - yy0).clip(min=0)
            union = areas[i] + areas[rest] - inter
            iou = np.where(union > 0, inter / union, 0.0)
            order = rest[iou < iou_thr]
        return keep


def default_model_candidates(repo_root: Path | None = None) -> list[Path]:
    """Search common local locations for a YOLO ONNX file."""
    roots = []
    if repo_root:
        roots.append(Path(repo_root))
    roots.append(Path.home() / "models")
    roots.append(Path.home() / "edgelog" / "models")
    # Prefer 320² tip for D04 (<100 ms on Pi); INT8 first, then FP, then 640.
    names = (
        "yolov8n_int8_320.onnx",
        "yolov8n_320.onnx",
        "yolov8n_int8.onnx",
        "yolov8n.onnx",
        "yolov10n.onnx",
        "yolo11n.onnx",
        "person_yolov8n.onnx",
    )
    out: list[Path] = []
    for root in roots:
        for name in names:
            out.append(root / name)
            out.append(root / "detectors" / name)
    return out


def load_detector_or_none(
    model_path: str | Path | None = None,
    *,
    repo_root: Path | None = None,
    **kwargs: Any,
) -> OnnxYoloPersonDetector | None:
    """Try to construct+load a detector; return None if unavailable."""
    paths: list[Path] = []
    if model_path:
        paths.append(Path(model_path))
    paths.extend(default_model_candidates(repo_root))
    last_err: Exception | None = None
    for p in paths:
        if not p.is_file():
            continue
        det = OnnxYoloPersonDetector(model_path=p, **kwargs)
        try:
            det.load()
            return det
        except Exception as exc:  # noqa: BLE001 — probe several paths
            last_err = exc
            continue
    if last_err:
        return None
    return None
