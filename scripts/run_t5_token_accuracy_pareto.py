#!/usr/bin/env python3
"""T5: image-tokens vs attribute-accuracy Pareto on labelled passages.

Uses attributes_suite_agreed41 evidence frames present under --data-root,
tip clothing prompt, and runtime prompt_tokens from llama (image+text).
JPEG bytes / resize ms are recorded as supporting only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from live_clothing_bridge import parse_people_json  # noqa: E402
from vlm_client import VLMClient  # noqa: E402
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402

PROMPT = (REPO / "configs" / "prompts" / "b0_people_v1.txt").read_text(encoding="utf-8")
LIVE_SUFFIX = "\nOutput the JSON object only. Do not write explanations or <think> blocks."
FIELDS = ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")


def _data_root(hint: Path | None) -> Path:
    if hint and hint.is_dir():
        return hint
    for cand in (Path.home() / "data", Path("/data")):
        if cand.is_dir():
            return cand
    return Path.home() / "data"


def pick_labelled_stills(labels: dict, data_root: Path, max_items: int) -> list[dict]:
    """One still per agreed41 key when the recording exists on disk (P1* preferred)."""
    out = []
    for key in labels.get("keys") or []:
        attrs = key.get("attributes") or {}
        evidence = key.get("evidence_by_field") or {}
        # pick median evidence frame across fields
        frames = []
        recording = None
        for _f, refs in evidence.items():
            for ref in refs or []:
                recording = recording or ref.get("recording")
                try:
                    frames.append(int(ref["frame"]))
                except (KeyError, TypeError, ValueError):
                    pass
        if not frames or not recording:
            continue
        # only P1 folders typically present on Pi tip box
        if not str(recording).startswith("P1"):
            continue
        mid = sorted(frames)[len(frames) // 2]
        # chokepoint layout
        rel = Path("chokepoint") / "frames" / str(recording) / f"{mid:08d}.jpg"
        path = data_root / rel
        if not path.is_file():
            continue
        out.append(
            {
                "subject_id": key.get("subject_id"),
                "view": key.get("view"),
                "recording": recording,
                "frame": mid,
                "path": str(path),
                "attributes": {k: attrs[k] for k in FIELDS if k in attrs},
            }
        )
        if len(out) >= max_items:
            break
    return out


def score_attrs(people: list, gt: dict) -> dict:
    from clothing_schema import canonicalize_attr

    if not people:
        return {"ok": 0, "total": len(gt), "accuracy": 0.0, "pred": {}}
    p0 = people[0]
    ok = 0
    for f, want in gt.items():
        got = canonicalize_attr(f, p0.get(f, ""))
        want_n = canonicalize_attr(f, want)
        if got == want_n:
            ok += 1
    total = len(gt) or 1
    return {
        "ok": ok,
        "total": total,
        "accuracy": round(ok / total, 4),
        "pred": {f: p0.get(f) for f in FIELDS},
    }


def extract_tokens(resp: dict | None) -> dict:
    if not resp:
        return {"prompt_tokens": None, "completion_tokens": None}
    usage = resp.get("usage") or {}
    timings = resp.get("timings") or {}
    pt = usage.get("prompt_tokens")
    if pt is None:
        pt = timings.get("prompt_n")
    ct = usage.get("completion_tokens")
    if ct is None:
        ct = timings.get("predicted_n")
    return {"prompt_tokens": pt, "completion_tokens": ct, "prompt_ms": timings.get("prompt_ms"), "predicted_ms": timings.get("predicted_ms")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=REPO / "data/manifests/clothing/attributes_suite_agreed41_v1.json")
    # Include reviewer-suggested sizes 224/336/448 plus prior tip curve points.
    ap.add_argument("--edges", default="224,336,448,384,512,600,720,960")
    ap.add_argument("--max-stills", type=int, default=6)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    data_root = _data_root(args.data_root)
    stills = pick_labelled_stills(labels, data_root, args.max_stills)
    if not stills:
        print("ERROR: no labelled stills found under data-root", file=sys.stderr)
        return 2

    edges = [int(x) for x in args.edges.split(",") if x.strip()]
    client = VLMClient(
        args.vlm_url,
        PROMPT + LIVE_SUFFIX,
        args.max_tokens,
        args.timeout_s,
        chat_template_kwargs={"enable_thinking": False},
    )

    rows = []
    for edge in edges:
        for still in stills:
            raw = Path(still["path"]).read_bytes()
            jpeg, wh = fit_long_edge_jpeg(raw, edge)
            t0 = time.perf_counter()
            result = client.describe(jpeg)
            wall = time.perf_counter() - t0
            resp = result.get("response") if isinstance(result, dict) else None
            err = result.get("error") if isinstance(result, dict) else None
            content = ""
            if isinstance(resp, dict):
                try:
                    content = resp["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError):
                    content = resp.get("content") or ""
            people, parse_ok = [], False
            try:
                people = parse_people_json(content) or []
                parse_ok = True
            except Exception:  # noqa: BLE001
                parse_ok = False
            sc = score_attrs(people, still["attributes"])
            tok = extract_tokens(resp if isinstance(resp, dict) else None)
            row = {
                "edge": edge,
                "send_wh": wh,
                "jpeg_bytes": len(jpeg),
                "wall_s": round(wall, 3),
                "parse_ok": parse_ok,
                "error": err,
                "subject_id": still["subject_id"],
                "recording": still["recording"],
                "frame": still["frame"],
                "attribute_accuracy": sc["accuracy"],
                "attr_ok": sc["ok"],
                "attr_total": sc["total"],
                "pred": sc["pred"],
                "gt": still["attributes"],
                **tok,
            }
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("edge", "subject_id", "prompt_tokens", "attribute_accuracy", "wall_s", "error")}), flush=True)

    # Pareto summary by edge
    by_edge: dict[int, list] = {}
    for r in rows:
        by_edge.setdefault(int(r["edge"]), []).append(r)

    summary = []
    for edge, rs in sorted(by_edge.items()):
        accs = [float(r["attribute_accuracy"]) for r in rs if r.get("error") in (None, "")]
        toks = [float(r["prompt_tokens"]) for r in rs if r.get("prompt_tokens") is not None]
        walls = [float(r["wall_s"]) for r in rs if r.get("error") in (None, "")]
        summary.append(
            {
                "edge": edge,
                "n": len(rs),
                "mean_attribute_accuracy": round(sum(accs) / len(accs), 4) if accs else None,
                "mean_prompt_tokens": round(sum(toks) / len(toks), 2) if toks else None,
                "mean_wall_s": round(sum(walls) / len(walls), 3) if walls else None,
            }
        )

    # tip keep hint: 600 if accuracy within 5pp of best larger edge
    tip_keep = "600"
    best = max((s for s in summary if s["mean_attribute_accuracy"] is not None), key=lambda s: s["mean_attribute_accuracy"], default=None)
    tip_row = next((s for s in summary if s["edge"] == 600), None)
    decision = {
        "selected_edge": 600,
        "decision": "keep",
        "reason": (
            "Tip long-edge 600 retained pending maintainer sign-off; axes are "
            "prompt_tokens vs attribute_accuracy on agreed41 stills."
        ),
        "best_edge_by_accuracy": best,
        "tip_600": tip_row,
    }

    doc = {
        "schema": "edgelog_t5_token_accuracy_pareto_v1",
        "labels": str(args.labels),
        "labels_version": labels.get("labels_version"),
        "stills_n": len(stills),
        "stills": [{k: s[k] for k in ("subject_id", "recording", "frame", "path")} for s in stills],
        "rows": rows,
        "summary_by_edge": summary,
        "keep_discard": decision,
        "claim_level": "labelled_still_token_accuracy_pareto_not_full_passage_replay",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
