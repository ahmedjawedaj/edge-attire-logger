#!/usr/bin/env python3
"""T6 scaffold: record available quant/vision/detector artifacts + optional still timings.

Full teacher matrix (attribute accuracy / hallucination on held-out) remains pending
until frozen labels + scorer are applied — this script inventories and component-times.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path


def _sha(p: Path) -> str | None:
    import hashlib

    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda: f.read(8 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _det_mean_ms(model: Path, frames: list[Path], thr: float, input_size: int) -> dict:
    import sys

    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "src"))
    from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: WPS433

    det = OnnxYoloPersonDetector(model_path=Path(model), score_threshold=thr, input_size=input_size)
    det.load()
    times = []
    n_pos = 0
    for fp in frames:
        jpeg = fp.read_bytes()
        t0 = time.perf_counter()
        boxes = det.detect_jpeg(jpeg)
        times.append((time.perf_counter() - t0) * 1000.0)
        if boxes:
            n_pos += 1
    return {
        "n": len(times),
        "mean_ms": round(sum(times) / len(times), 2) if times else None,
        "frames_with_det": n_pos,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames-root", default="")
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--tip-gguf", type=Path)
    ap.add_argument("--mmproj-q8", type=Path)
    ap.add_argument("--mmproj-f16", type=Path)
    ap.add_argument("--onnx-int8", type=Path)
    ap.add_argument("--onnx-fp", type=Path)
    ap.add_argument("--max-stills", type=int, default=5)
    args = ap.parse_args()

    report = {
        "schema": "edgelog_t6_quant_sensitivity_v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "claim_level": "inventory_plus_component_timing_not_heldout_quality_matrix",
        "need": [
            "second_decoder_gguf_format_beyond_q4",
            "f16_vs_q8_on_person_passages_with_attribute_accuracy",
            "fp_vs_int8_on_passage_events_not_only_stills",
        ],
        "artifacts": {},
        "detector_still_timing": {},
        "server_health": None,
    }

    for key, path in (
        ("tip_q4_decoder", args.tip_gguf),
        ("mmproj_q8", args.mmproj_q8),
        ("mmproj_f16", args.mmproj_f16),
        ("onnx_int8_320", args.onnx_int8),
        ("onnx_fp_320", args.onnx_fp),
    ):
        if path is None:
            continue
        p = Path(path)
        report["artifacts"][key] = {
            "path": str(p),
            "exists": p.is_file(),
            "bytes": p.stat().st_size if p.is_file() else None,
            "sha256": _sha(p),
        }

    try:
        import urllib.request

        with urllib.request.urlopen(args.server.rstrip("/") + "/health", timeout=5) as r:
            report["server_health"] = json.loads(r.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        report["server_health"] = {"ok": False, "error": str(exc)}

    frames: list[Path] = []
    root = Path(args.frames_root) if args.frames_root else None
    if root and root.is_dir():
        frames = sorted(root.rglob("*.jpg"))[: args.max_stills]

    if frames and args.onnx_int8 and Path(args.onnx_int8).is_file():
        try:
            report["detector_still_timing"]["int8"] = _det_mean_ms(
                Path(args.onnx_int8), frames, 0.4, 320
            )
        except Exception as exc:  # noqa: BLE001
            report["detector_still_timing"]["int8"] = {"error": str(exc)}
    if frames and args.onnx_fp and Path(args.onnx_fp).is_file():
        try:
            report["detector_still_timing"]["fp"] = _det_mean_ms(
                Path(args.onnx_fp), frames, 0.4, 320
            )
        except Exception as exc:  # noqa: BLE001
            report["detector_still_timing"]["fp"] = {"error": str(exc)}

    # BF16 present?
    bf16 = Path.home() / "models" / "qwen3.5-2b-bf16.gguf"
    report["artifacts"]["bf16_decoder"] = {
        "path": str(bf16),
        "exists": bf16.is_file(),
        "bytes": bf16.stat().st_size if bf16.is_file() else None,
        "sha256": _sha(bf16) if bf16.is_file() else None,
        "note": "present_on_pi_for_matrix_but_not_auto_benched_here_due_to_wall_time",
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
