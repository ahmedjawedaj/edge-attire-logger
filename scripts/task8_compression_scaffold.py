#!/usr/bin/env python3
"""P5 / Task 8 scaffold: evidence folder + plan (does not train a model)."""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


PLAN = """# Task 8 compression run

## Method candidates
1. LoRA → merge → GGUF quant (recommended)
2. AWQ / activation-aware
3. Structured prune + recovery

## Required evidence (completion PDF)
- method + data provenance
- train/val subject IDs disjoint from held-out
- exact train/merge/convert/quantize commands
- final model SHA-256 + size
- Pi load proof
- same-stream accuracy & hallucination vs plain quant tip
- power/energy/thermal
- negative results

## Status
scaffold_only — no compressed artifact yet
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--print-plan", action="store_true")
    ap.add_argument("--init-run", type=Path, default=None)
    args = ap.parse_args()
    if args.print_plan:
        print(PLAN)
        return 0
    if args.init_run is None:
        print("pass --print-plan or --init-run DIR", flush=True)
        return 2
    root = args.init_run
    for sub in ("raw", "telemetry", "score", "plots", "models"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    (root / "RUN.md").write_text(PLAN, encoding="utf-8")
    tip_sha = "unknown"
    try:
        import subprocess

        tip_sha = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # noqa: BLE001
        pass
    manifest = {
        "schema": "edgelog_evidence_v1",
        "purpose": "task8_compression_scaffold",
        "created": datetime.now(timezone.utc).isoformat(),
        "git_sha": tip_sha,
        "status": "scaffold_only",
        "claim_level": "incomplete_until_artifact",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text(
        "task: 8\nmethod: TBD\ndecoder_base: qwen3.5-2b-q4_k_m\n",
        encoding="utf-8",
    )
    # checksums placeholder
    files = sorted(p for p in root.rglob("*") if p.is_file())
    lines = []
    for p in files:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.relative_to(root)}")
    (root / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"initialized {root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
