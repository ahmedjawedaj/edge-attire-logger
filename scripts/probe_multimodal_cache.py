#!/usr/bin/env python3
"""T3: multimodal prompt-cache probe — two identical image+text requests.

Note: text-only probes against --no-cache-prompt cannot prove OPT-03.
This sends the same JPEG twice and records prompt_ms / tokens for reuse hints.
Also sends a *different* second image to check cross-image contamination risk.
"""
from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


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


def _extract(resp: dict) -> dict:
    timings = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    return {
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "prompt_n": timings.get("prompt_n") or usage.get("prompt_tokens"),
        "predicted_n": timings.get("predicted_n") or usage.get("completion_tokens"),
        "content_head": (resp.get("content") or "")[:120],
    }


def _body(image_b64: str, prompt: str, *, cache_prompt: bool) -> dict:
    # llama.cpp multimodal completion shape varies; use image_data + prompt.
    return {
        "prompt": prompt,
        "n_predict": 32,
        "temperature": 0.0,
        "cache_prompt": bool(cache_prompt),
        "image_data": [{"data": image_b64, "id": 1}],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--image-b", type=Path, default=None, help="optional different image")
    ap.add_argument("--prompt", default="Describe clothing as short JSON people array only.")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    img_a = _b64(args.image)
    results = {
        "schema": "edgelog_multimodal_cache_probe_v1",
        "server": args.server,
        "image": str(args.image),
        "calls": [],
    }

    for label, cache_flag in (
        ("same_image_1", True),
        ("same_image_2", True),
    ):
        t0 = time.perf_counter()
        err = None
        resp: dict = {}
        try:
            resp = _post(args.server, _body(img_a, args.prompt, cache_prompt=cache_flag), args.timeout)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        row = {
            "label": label,
            "cache_prompt_flag": cache_flag,
            "wall_s": round(time.perf_counter() - t0, 3),
            "error": err,
            **(_extract(resp) if not err else {}),
        }
        results["calls"].append(row)
        print(json.dumps(row), flush=True)

    same = [c for c in results["calls"] if c["label"].startswith("same_image") and not c.get("error")]
    if len(same) == 2 and same[0].get("prompt_ms") and same[1].get("prompt_ms"):
        r = same[1]["prompt_ms"] / max(1e-6, same[0]["prompt_ms"])
        results["same_image_reuse_hint"] = {
            "prompt_ms_ratio_2nd_over_1st": round(r, 3),
            "likely_reuse": r < 0.5,
        }

    # Different image: should not inherit prior answer if cache is safe
    img_b_path = args.image_b
    if img_b_path is None:
        # pick sibling jpg if any
        sibs = [p for p in args.image.parent.glob("*.jpg") if p != args.image][:1]
        img_b_path = sibs[0] if sibs else None
    if img_b_path and img_b_path.is_file():
        img_b = _b64(img_b_path)
        t0 = time.perf_counter()
        err = None
        resp = {}
        try:
            resp = _post(args.server, _body(img_b, args.prompt, cache_prompt=True), args.timeout)
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        row = {
            "label": "different_image",
            "image": str(img_b_path),
            "cache_prompt_flag": True,
            "wall_s": round(time.perf_counter() - t0, 3),
            "error": err,
            **(_extract(resp) if not err else {}),
        }
        results["calls"].append(row)
        results["cross_image_note"] = (
            "Inspect content_head vs same_image answers; different scenes must not copy prior clothing."
        )
        print(json.dumps(row), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
