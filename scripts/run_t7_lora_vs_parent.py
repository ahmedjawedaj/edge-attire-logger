#!/usr/bin/env python3
"""T7: compare Task8 LoRA Q4 GGUF vs parent Q4 — load proof + optional still smoke.

Does not claim clothing accuracy win without frozen held-out scorer.
"""
from __future__ import annotations

import argparse
import json
import subprocess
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


def _health(server: str, timeout: float = 5.0) -> dict:
    import urllib.request

    with urllib.request.urlopen(server.rstrip("/") + "/health", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--llama-bin", type=Path, required=True)
    ap.add_argument("--parent-gguf", type=Path, required=True)
    ap.add_argument("--task8-gguf", type=Path, required=True)
    ap.add_argument("--mmproj", type=Path, required=True)
    ap.add_argument("--frames-root", default="")
    ap.add_argument("--max-stills", type=int, default=3)
    ap.add_argument("--port", type=int, default=8099)
    args = ap.parse_args()

    parent = Path(args.parent_gguf)
    task8 = Path(args.task8_gguf)
    mmproj = Path(args.mmproj)

    report: dict = {
        "schema": "edgelog_t7_lora_vs_parent_v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "claim_level": "load_and_size_compare_smoke_not_heldout_quality",
        "keep_discard": "pending_owner",
        "need": [
            "matched_heldout_attribute_accuracy",
            "hallucination_score",
            "latency_memory_power_thermal_delta",
            "confirm_21_train_rows_no_holdout_leak",
        ],
        "parent": {
            "path": str(parent),
            "exists": parent.is_file(),
            "bytes": parent.stat().st_size if parent.is_file() else None,
            "sha256": _sha(parent),
        },
        "task8": {
            "path": str(task8),
            "exists": task8.is_file(),
            "bytes": task8.stat().st_size if task8.is_file() else None,
            "sha256": _sha(task8),
        },
        "mmproj": {
            "path": str(mmproj),
            "sha256": _sha(mmproj),
        },
    }
    if parent.is_file() and task8.is_file():
        report["size_delta_pct_vs_parent"] = round(
            100.0 * (task8.stat().st_size - parent.stat().st_size) / parent.stat().st_size, 2
        )

    # Smoke-load Task8 on alternate port (parent tip may already own :8080)
    load = {"ok": False}
    if task8.is_file() and mmproj.is_file() and args.llama_bin.is_file():
        log = args.out.parent / "t7_task8_load.log"
        proc = subprocess.Popen(
            [
                str(args.llama_bin),
                "-m",
                str(task8),
                "--mmproj",
                str(mmproj),
                "--host",
                "127.0.0.1",
                "--port",
                str(args.port),
                "-t",
                "2",
                "-c",
                "4096",
                "--n-gpu-layers",
                "0",
                "--no-mmproj-offload",
                "--no-cache-prompt",
            ],
            stdout=log.open("w"),
            stderr=subprocess.STDOUT,
        )
        t0 = time.time()
        ok = False
        while time.time() - t0 < 120:
            if proc.poll() is not None:
                break
            try:
                _health(f"http://127.0.0.1:{args.port}")
                ok = True
                break
            except Exception:
                time.sleep(2)
        load = {
            "ok": ok,
            "port": args.port,
            "pid": proc.pid,
            "ready_s": round(time.time() - t0, 1) if ok else None,
            "log": str(log),
        }
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    report["task8_load_smoke"] = load

    # Parent server already expected on --server; just note health
    try:
        report["parent_server_health"] = _health(args.server)
    except Exception as exc:  # noqa: BLE001
        report["parent_server_health"] = {"ok": False, "error": str(exc)}

    report["recommendation"] = (
        "Keep live tip on parent Q4 until held-out quality/perf delta is measured and the maintainer accepts."
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
