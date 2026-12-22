#!/usr/bin/env python3
"""Item 2: prompt-cache OFF vs ON with fixed prompt order + clothing quality.

A reviewer's lesson: do not change message order while testing cache. This script
keeps system (optional) + user(image+text) order identical across arms; only
``cache_prompt`` flips.

Safe tip mode: text-only system schema + user image (``--safe-system``).
Default: single user turn (legacy tip body) for apples-to-apples with prior probes.

  PYTHONPATH=src python3 scripts/run_cache_quality_ab.py \
    --vlm-url http://127.0.0.1:8080 --data-root ~/data \
    --out evidence/cache_quality_ab_*/cache_quality_ab.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from live_clothing_bridge import parse_people_json  # noqa: E402
from run_t5_token_accuracy_pareto import (  # noqa: E402
    extract_tokens,
    pick_labelled_stills,
    score_attrs,
    _data_root,
)
from vlm_client import VLMClient  # noqa: E402
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402

PROMPT = (REPO / "configs/prompts/b0_people_v1.txt").read_text(encoding="utf-8").rstrip()
LIVE_SUFFIX = "\nOutput the JSON object only. Do not write explanations or <think> blocks."


def _content(resp: dict | None) -> str:
    if not isinstance(resp, dict):
        return ""
    try:
        return resp["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return str(resp.get("content") or "")


def run_arm(
    *,
    stills: list[dict],
    edge: int,
    vlm_url: str,
    max_tokens: int,
    timeout_s: float,
    cache_prompt: bool,
    safe_system: bool,
) -> list[dict]:
    if safe_system:
        system = PROMPT + LIVE_SUFFIX
        user = "Describe the person(s) in this image. Output the JSON object only."
        client = VLMClient(
            vlm_url,
            user,
            max_tokens,
            timeout_s,
            chat_template_kwargs={"enable_thinking": False},
            cache_prompt=cache_prompt,
            system_prompt=system,
        )
    else:
        # Fixed single-user order (same as tip clothing describe without system split).
        client = VLMClient(
            vlm_url,
            PROMPT + LIVE_SUFFIX,
            max_tokens,
            timeout_s,
            chat_template_kwargs={"enable_thinking": False},
            cache_prompt=cache_prompt,
            system_prompt=None,
        )
    rows = []
    for i, still in enumerate(stills):
        raw = Path(still["path"]).read_bytes()
        jpeg, wh = fit_long_edge_jpeg(raw, edge)
        t0 = time.perf_counter()
        result = client.describe(jpeg)
        wall = time.perf_counter() - t0
        resp = result.get("response") if isinstance(result, dict) else None
        err = result.get("error") if isinstance(result, dict) else None
        content = _content(resp if isinstance(resp, dict) else None)
        people = parse_people_json(content) or []
        sc = score_attrs(people, still["attributes"])
        tok = extract_tokens(resp if isinstance(resp, dict) else None)
        # llama.cpp sometimes exposes cache_n / cached tokens in timings
        timings = (resp or {}).get("timings") if isinstance(resp, dict) else {}
        cached_n = None
        if isinstance(timings, dict):
            cached_n = timings.get("cache_n") or timings.get("prompt_n_cached")
        row = {
            "i": i,
            "cache_prompt": cache_prompt,
            "subject_id": still["subject_id"],
            "recording": still["recording"],
            "frame": still["frame"],
            "send_wh": wh,
            "wall_s": round(wall, 3),
            "error": err,
            "attribute_accuracy": sc["accuracy"],
            "pred": sc["pred"],
            "gt": still["attributes"],
            "cached_n": cached_n,
            **tok,
        }
        rows.append(row)
        print(
            json.dumps(
                {
                    "cache_prompt": cache_prompt,
                    "i": i,
                    "prompt_ms": tok.get("prompt_ms"),
                    "cached_n": cached_n,
                    "acc": sc["accuracy"],
                    "wall_s": round(wall, 3),
                    "error": err,
                }
            ),
            flush=True,
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    acc = [float(r["attribute_accuracy"]) for r in rows if not r.get("error")]
    pms = [float(r["prompt_ms"]) for r in rows if r.get("prompt_ms") is not None]
    wall = [float(r["wall_s"]) for r in rows if not r.get("error")]
    # Prefill speedup hint: 2nd call vs 1st within arm (same image order)
    ratio = None
    if len(pms) >= 2 and pms[0] > 0:
        ratio = round(pms[1] / pms[0], 3)
    return {
        "n": len(rows),
        "mean_attribute_accuracy": round(sum(acc) / len(acc), 4) if acc else None,
        "mean_prompt_ms": round(sum(pms) / len(pms), 3) if pms else None,
        "prompt_ms_2nd_over_1st": ratio,
        "likely_prefix_reuse": bool(ratio is not None and ratio < 0.5),
        "mean_wall_s": round(sum(wall) / len(wall), 3) if wall else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=REPO / "data/manifests/clothing/attributes_suite_agreed41_v1.json")
    ap.add_argument("--edge", type=int, default=600)
    ap.add_argument("--max-stills", type=int, default=4)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument(
        "--safe-system",
        action="store_true",
        help="put schema in text-only system message (safe cache); keep order fixed across arms",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    stills = pick_labelled_stills(labels, _data_root(args.data_root), args.max_stills)
    if not stills:
        print("ERROR: no labelled stills", file=sys.stderr)
        return 2

    # Fixed still order; OFF then ON — only cache_prompt changes.
    off = run_arm(
        stills=stills,
        edge=args.edge,
        vlm_url=args.vlm_url,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        cache_prompt=False,
        safe_system=args.safe_system,
    )
    on = run_arm(
        stills=stills,
        edge=args.edge,
        vlm_url=args.vlm_url,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        cache_prompt=True,
        safe_system=args.safe_system,
    )
    so, sn = summarize(off), summarize(on)
    doc = {
        "schema": "edgelog_cache_quality_ab_v1",
        "claim_level": "single_axis_cache_ab_labelled_stills",
        "safe_system": bool(args.safe_system),
        "held_fixed": [
            "message_order",
            "prompt_text",
            f"long_edge={args.edge}",
            f"max_tokens={args.max_tokens}",
            "thinking=False",
            "same_stills_same_order",
        ],
        "varied": ["cache_prompt"],
        "stills": [{k: s[k] for k in ("subject_id", "recording", "frame", "path")} for s in stills],
        "cache_off": {"rows": off, "summary": so},
        "cache_on": {"rows": on, "summary": sn},
        "delta": {
            "accuracy_on_minus_off": (
                round(sn["mean_attribute_accuracy"] - so["mean_attribute_accuracy"], 4)
                if so.get("mean_attribute_accuracy") is not None
                and sn.get("mean_attribute_accuracy") is not None
                else None
            ),
            "prompt_ms_on_minus_off": (
                round(sn["mean_prompt_ms"] - so["mean_prompt_ms"], 3)
                if so.get("mean_prompt_ms") is not None and sn.get("mean_prompt_ms") is not None
                else None
            ),
        },
        "recommendation_hint": (
            "keep_off_until_quality_non_worse_and_prefill_speedup_proven"
            if (sn.get("mean_attribute_accuracy") or 0) < (so.get("mean_attribute_accuracy") or 0) - 0.02
            else "revisit_if_quality_flat_and_prefill_faster"
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"off": so, "on": sn, "delta": doc["delta"]}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
