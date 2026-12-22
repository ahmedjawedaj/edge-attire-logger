#!/usr/bin/env python3
"""Fetch or export a tiny YOLO ONNX person detector for EdgeLog GATE-01.

Tries, in order:
  1) Copy from ~/models if already present (same imgsz tip only)
  2) ultralytics export yolov8n.onnx (if package installed)
  3) HF Kalray 640 download (only when --imgsz 640)
  4) Print manual instructions

Usage:
  python3 scripts/fetch_yolo_onnx.py --imgsz 320
  python3 scripts/fetch_yolo_onnx.py --imgsz 640 --out models/detectors/yolov8n.onnx
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--imgsz",
        type=int,
        default=320,
        help="export / tip size (320 preferred for Pi <100 ms; HF mirror is 640)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output path (default: yolov8n_320.onnx or yolov8n.onnx)",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="re-export even if out already exists",
    )
    args = ap.parse_args()
    imgsz = int(args.imgsz)
    out: Path = args.out or (
        REPO / "models" / "detectors" / ("yolov8n_320.onnx" if imgsz == 320 else "yolov8n.onnx")
    )
    out.parent.mkdir(parents=True, exist_ok=True)

    if out.is_file() and not args.force:
        print(f"already present: {out}")
        return 0

    # Same-imgsz local copies only (do not copy a 640 tip onto a 320 path).
    if imgsz == 640:
        candidates = [
            Path.home() / "models" / "yolov8n.onnx",
            Path.home() / "models" / "detectors" / "yolov8n.onnx",
            REPO / "models" / "yolov8n.onnx",
        ]
        for src in candidates:
            if src.is_file() and src.resolve() != out.resolve():
                shutil.copy2(src, out)
                print(f"copied {src} -> {out}")
                return 0

    if imgsz == 320:
        for src in (
            Path.home() / "models" / "detectors" / "yolov8n_320.onnx",
            Path.home() / "models" / "yolov8n_320.onnx",
        ):
            if src.is_file() and src.resolve() != out.resolve():
                shutil.copy2(src, out)
                print(f"copied {src} -> {out}")
                return 0

    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:  # ImportError or broken torch/.so
        if imgsz == 640:
            hf_url = "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
            try:
                import urllib.request

                print(f"downloading {hf_url} …")
                req = urllib.request.Request(hf_url, headers={"User-Agent": "EdgeLog-fetch/1.0"})
                with urllib.request.urlopen(req, timeout=120) as resp, open(out, "wb") as fh:
                    shutil.copyfileobj(resp, fh)
                if out.stat().st_size > 1_000_000:
                    print(f"wrote {out} ({out.stat().st_size} bytes)")
                    return 0
                out.unlink(missing_ok=True)
            except Exception as dl_exc:
                print(f"download failed ({dl_exc})", file=sys.stderr)
        print(
            f"cannot import ultralytics ({type(exc).__name__}: {exc})\n"
            "Diagnose:  python -c 'import torch; from ultralytics import YOLO'\n"
            f"Or export on a laptop: YOLO('yolov8n.pt').export(format='onnx', imgsz={imgsz})",
            file=sys.stderr,
        )
        return 2

    print(f"exporting yolov8n.onnx via ultralytics imgsz={imgsz}…")
    model = YOLO("yolov8n.pt")
    exported = model.export(format="onnx", imgsz=imgsz, simplify=True)
    exported_path = Path(str(exported))
    shutil.move(str(exported_path), str(out))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    if imgsz == 320:
        print(
            "Next: python3 scripts/quantize_detector_onnx_int8.py "
            f"--model {out} --out models/detectors/yolov8n_int8_320.onnx"
        )
    print("Next: pip install onnxruntime && measure with scripts/bench_detector_onnx.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
