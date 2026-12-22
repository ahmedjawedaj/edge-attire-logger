#!/usr/bin/env python3
"""Item 3: thinking ON vs OFF on frozen labelled stills (single-axis A/B).

Holds prompt, max_tokens, image prep, and server fixed. Only chat_template
enable_thinking / presence of <think> changes.

  PYTHONPATH=src python3 scripts/run_thinking_ab_frozen.py \
    --vlm-url http://127.0.0.1:8080 \
    --data-root ~/data \
    --out evidence/thinking_ab_*/thinking_ab.json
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

PROMPT = (REPO / "configs/prompts/b0_people_v1.txt").read_text(encoding="utf-8")
# Same user prompt for both arms — do NOT add "no think" suffix on the ON arm.
USER_PROMPT = PROMPT.rstrip()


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
    thinking: bool,
) -> list[dict]:
    # ON: leave thinking to model default (enable_thinking True).
    # OFF: force false + short "JSON only" suffix (matches live tip).
    prompt = USER_PROMPT
    if not thinking:
        # Qwen3.5: enable_thinking=false + /no_think keeps empty <think> noise down.
        prompt = (
            USER_PROMPT
            + "\nOutput the JSON object only. Do not write explanations or <think> blocks."
            + "\n/no_think"
        )
    client = VLMClient(
        vlm_url,
        prompt,
        max_tokens,
        timeout_s,
        chat_template_kwargs={"enable_thinking": bool(thinking)},
    )
    rows = []
    for still in stills:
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
        rows.append(
            {
                "thinking": thinking,
                "subject_id": still["subject_id"],
                "recording": still["recording"],
                "frame": still["frame"],
                "send_wh": wh,
                "wall_s": round(wall, 3),
                "error": err,
                "had_think_block": "<think>" in content or "</think>" in content,
                "attribute_accuracy": sc["accuracy"],
                "attr_ok": sc["ok"],
                "attr_total": sc["total"],
                "pred": sc["pred"],
                "gt": still["attributes"],
                "raw_head": content[:400],
                **tok,
            }
        )
        print(
            json.dumps(
                {
                    "thinking": thinking,
                    "subject_id": still["subject_id"],
                    "acc": sc["accuracy"],
                    "completion_tokens": tok.get("completion_tokens"),
                    "wall_s": round(wall, 3),
                    "error": err,
                }
            ),
            flush=True,
        )
    return rows


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    acc = [float(r["attribute_accuracy"]) for r in rows if not r.get("error")]
    comp = [float(r["completion_tokens"]) for r in rows if r.get("completion_tokens") is not None]
    wall = [float(r["wall_s"]) for r in rows if not r.get("error")]
    return {
        "n": len(rows),
        "n_ok": len(acc),
        "mean_attribute_accuracy": round(sum(acc) / len(acc), 4) if acc else None,
        "mean_completion_tokens": round(sum(comp) / len(comp), 2) if comp else None,
        "mean_wall_s": round(sum(wall) / len(wall), 3) if wall else None,
        "n_with_think_block": sum(1 for r in rows if r.get("had_think_block")),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Thinking ON vs OFF on frozen labelled stills")
    ap.add_argument("--labels", type=Path, default=REPO / "data/manifests/clothing/attributes_suite_agreed41_v1.json")
    ap.add_argument("--edge", type=int, default=600)
    ap.add_argument("--max-stills", type=int, default=6)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    stills = pick_labelled_stills(labels, _data_root(args.data_root), args.max_stills)
    if not stills:
        print("ERROR: no labelled stills under data-root", file=sys.stderr)
        return 2

    # Fixed order: OFF first then ON (or reverse) — record order; do not change prompt layout mid-arm.
    off_rows = run_arm(
        stills=stills,
        edge=args.edge,
        vlm_url=args.vlm_url,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        thinking=False,
    )
    on_rows = run_arm(
        stills=stills,
        edge=args.edge,
        vlm_url=args.vlm_url,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
        thinking=True,
    )
    doc = {
        "schema": "edgelog_thinking_ab_v1",
        "claim_level": "single_axis_ab_labelled_stills_not_full_passage",
        "held_fixed": [
            "prompt_base=b0_people_v1",
            f"long_edge={args.edge}",
            f"max_tokens={args.max_tokens}",
            "same_stills_same_order",
            "server",
        ],
        "varied": ["enable_thinking", "JSON-only suffix on OFF arm only"],
        "stills": [{k: s[k] for k in ("subject_id", "recording", "frame", "path")} for s in stills],
        "thinking_off": {"rows": off_rows, "summary": summarize(off_rows)},
        "thinking_on": {"rows": on_rows, "summary": summarize(on_rows)},
        "delta": {
            "accuracy_off_minus_on": None,
            "completion_tokens_off_minus_on": None,
            "wall_s_off_minus_on": None,
        },
    }
    so, sn = doc["thinking_off"]["summary"], doc["thinking_on"]["summary"]
    if so.get("mean_attribute_accuracy") is not None and sn.get("mean_attribute_accuracy") is not None:
        doc["delta"]["accuracy_off_minus_on"] = round(
            so["mean_attribute_accuracy"] - sn["mean_attribute_accuracy"], 4
        )
    if so.get("mean_completion_tokens") is not None and sn.get("mean_completion_tokens") is not None:
        doc["delta"]["completion_tokens_off_minus_on"] = round(
            so["mean_completion_tokens"] - sn["mean_completion_tokens"], 2
        )
    if so.get("mean_wall_s") is not None and sn.get("mean_wall_s") is not None:
        doc["delta"]["wall_s_off_minus_on"] = round(so["mean_wall_s"] - sn["mean_wall_s"], 3)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"off": so, "on": sn, "delta": doc["delta"]}, indent=2))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
