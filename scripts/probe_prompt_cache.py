#!/usr/bin/env python3
"""P3: probe llama.cpp prompt-cache on/off with two identical requests.

Reports whether prompt_n / timings suggest reuse. B0 must keep cache off;
this is an optimized-variant diagnostic only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from opt_prompt_cache import build_b0_request, build_opt03_cached_request  # noqa: E402


def _post(server: str, body: dict, timeout: float) -> dict:
    import urllib.request

    req = urllib.request.Request(
        server.rstrip("/") + "/completion",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract(timings_usage: dict) -> dict:
    timings = timings_usage.get("timings") or {}
    usage = timings_usage.get("usage") or {}
    return {
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "prompt_n": timings.get("prompt_n") or usage.get("prompt_tokens"),
        "predicted_n": timings.get("predicted_n") or usage.get("completion_tokens"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--prompt", default="Reply with the single word OK.")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    results = {"server": args.server, "calls": []}
    # 1) B0 cache off
    for label, builder in (
        ("b0_cache_off_1", lambda: build_b0_request(prompt=args.prompt)),
        ("b0_cache_off_2", lambda: build_b0_request(prompt=args.prompt)),
        ("opt_cache_on_1", lambda: build_opt03_cached_request(prompt=args.prompt, reuse_cache=True)),
        ("opt_cache_on_2", lambda: build_opt03_cached_request(prompt=args.prompt, reuse_cache=True)),
    ):
        body = builder()
        t0 = time.perf_counter()
        try:
            resp = _post(args.server, body, args.timeout)
            err = None
        except Exception as exc:  # noqa: BLE001
            resp = {}
            err = f"{type(exc).__name__}: {exc}"
        wall = round(time.perf_counter() - t0, 3)
        row = {"label": label, "wall_s": wall, "error": err, **_extract(resp)}
        results["calls"].append(row)
        print(json.dumps(row), flush=True)

    # Heuristic: second cache-on call with much lower prompt_ms may indicate reuse.
    on_calls = [c for c in results["calls"] if c["label"].startswith("opt_cache_on") and not c["error"]]
    if len(on_calls) == 2 and on_calls[0].get("prompt_ms") and on_calls[1].get("prompt_ms"):
        r = on_calls[1]["prompt_ms"] / max(1e-6, on_calls[0]["prompt_ms"])
        results["cache_reuse_hint"] = {
            "prompt_ms_ratio_2nd_over_1st": round(r, 3),
            "likely_reuse": r < 0.5,
            "note": "Image requests often do not reuse prompt cache; report negative honestly.",
        }
        print("cache_reuse_hint", results["cache_reuse_hint"], flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
