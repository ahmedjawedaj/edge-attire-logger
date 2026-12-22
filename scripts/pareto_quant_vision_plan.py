#!/usr/bin/env python3
"""P4: print / init the quant + vision sensitivity matrix (measure on Pi later).

Code scaffold only — does not download models or run VLM.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

MATRIX = {
    "long_edges": [960, 720, 600, 512, 384],  # tip uses 600; need ≥4 measured
    "decoder_quants": ["bf16", "q8_0", "q4_k_m"],  # ≥2 GGUF + BF16
    "vision_mmproj": ["f16", "q8"],  # below-F16 sensitivity required
    "detector": ["fp32_or_fp16_onnx", "int8_320"],
    "note": (
        "Tip pick (600 / Q4 / F16 / INT8@320) is one operating point. "
        "P4 acceptance needs the sweeps above on the same held-out set."
    ),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", action="store_true")
    ap.add_argument("--init-run", type=Path, default=None)
    args = ap.parse_args()
    if args.print or args.init_run is None:
        print(json.dumps(MATRIX, indent=2))
        if args.init_run is None and not args.print:
            print("also pass --init-run DIR to create folder", flush=True)
            return 0 if args.print else 2
    if args.init_run is not None:
        root = args.init_run
        for sub in ("raw", "telemetry", "score", "plots"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        (root / "RUN.md").write_text(
            "# P4 Pareto / quant / vision sensitivity\n\n"
            "Fill one cell at a time; keep tip as reference row.\n",
            encoding="utf-8",
        )
        manifest = {
            "schema": "edgelog_evidence_v1",
            "purpose": "p4_pareto_quant_vision_scaffold",
            "created": datetime.now(timezone.utc).isoformat(),
            "matrix": MATRIX,
            "status": "scaffold_only",
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"initialized {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
