#!/usr/bin/env python3
"""T6/T7: matched still quality matrix — tip parent vs LoRA; Q8 vs F16 vision.

Runs the same labelled stills (agreed41 P1*) through the currently loaded
llama-server. Restart server between mmproj/decoder variants externally;
this script records attribute accuracy + prompt tokens + wall for one live config.

Also compares INT8 vs FP detector timing on the same stills (component).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from gate.onnx_detector import OnnxYoloPersonDetector  # noqa: E402
from live_clothing_bridge import parse_people_json  # noqa: E402
from vlm_client import VLMClient  # noqa: E402
from vlm_image_prep import fit_long_edge_jpeg  # noqa: E402

# Reuse T5 still picker
sys.path.insert(0, str(REPO / "scripts"))
from run_t5_token_accuracy_pareto import (  # noqa: E402
    FIELDS,
    PROMPT,
    LIVE_SUFFIX,
    _data_root,
    extract_tokens,
    pick_labelled_stills,
    score_attrs,
)


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config-id", required=True, help="e.g. tip_q4_q8_600 or task8_lora_q4_q8_600")
    ap.add_argument("--decoder-gguf", type=Path, required=True)
    ap.add_argument("--mmproj", type=Path, required=True)
    ap.add_argument("--edge", type=int, default=600)
    ap.add_argument("--max-stills", type=int, default=6)
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument("--labels", type=Path, default=REPO / "data/manifests/clothing/attributes_suite_agreed41_v1.json")
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--onnx-int8", type=Path, default=REPO / "models/detectors/yolov8n_int8_320.onnx")
    ap.add_argument("--onnx-fp", type=Path, default=REPO / "models/detectors/yolov8n_320.onnx")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    labels = json.loads(args.labels.read_text(encoding="utf-8"))
    data_root = _data_root(args.data_root)
    stills = pick_labelled_stills(labels, data_root, args.max_stills)
    if not stills:
        print("ERROR: no stills", file=sys.stderr)
        return 2

    client = VLMClient(
        args.vlm_url,
        PROMPT + LIVE_SUFFIX,
        args.max_tokens,
        args.timeout_s,
        chat_template_kwargs={"enable_thinking": False},
    )

    rows = []
    for still in stills:
        raw = Path(still["path"]).read_bytes()
        jpeg, wh = fit_long_edge_jpeg(raw, args.edge)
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
        rows.append(
            {
                "subject_id": still["subject_id"],
                "recording": still["recording"],
                "frame": still["frame"],
                "send_wh": wh,
                "wall_s": round(wall, 3),
                "parse_ok": parse_ok,
                "error": err,
                "attribute_accuracy": sc["accuracy"],
                "pred": sc["pred"],
                "gt": still["attributes"],
                **tok,
            }
        )
        print(json.dumps({k: rows[-1][k] for k in ("subject_id", "attribute_accuracy", "prompt_tokens", "wall_s", "error")}), flush=True)

    # Detector component on same stills
    det_cmp = {}
    for tag, path in (("int8", args.onnx_int8), ("fp", args.onnx_fp)):
        if not path.is_file():
            det_cmp[tag] = {"error": "missing"}
            continue
        det = OnnxYoloPersonDetector(Path(path), input_size=320, score_threshold=0.40)
        det.load()
        ms = []
        hits = 0
        for still in stills:
            jpeg = Path(still["path"]).read_bytes()
            t0 = time.perf_counter()
            boxes = det.detect_jpeg(jpeg)
            ms.append((time.perf_counter() - t0) * 1000.0)
            if boxes:
                hits += 1
        det_cmp[tag] = {
            "sha256": sha256_file(Path(path)),
            "n": len(ms),
            "mean_ms": round(sum(ms) / len(ms), 2) if ms else None,
            "frames_with_det": hits,
        }

    accs = [float(r["attribute_accuracy"]) for r in rows if not r.get("error")]
    walls = [float(r["wall_s"]) for r in rows if not r.get("error")]
    toks = [float(r["prompt_tokens"]) for r in rows if r.get("prompt_tokens") is not None]

    doc = {
        "schema": "edgelog_t6_t7_quality_matrix_row_v1",
        "config_id": args.config_id,
        "decoder_gguf": str(args.decoder_gguf),
        "decoder_sha256": sha256_file(Path(args.decoder_gguf)),
        "mmproj": str(args.mmproj),
        "mmproj_sha256": sha256_file(Path(args.mmproj)),
        "edge": args.edge,
        "stills_n": len(stills),
        "rows": rows,
        "summary": {
            "mean_attribute_accuracy": round(sum(accs) / len(accs), 4) if accs else None,
            "mean_wall_s": round(sum(walls) / len(walls), 3) if walls else None,
            "mean_prompt_tokens": round(sum(toks) / len(toks), 2) if toks else None,
            "n_ok": len(accs),
        },
        "detector_same_stills": det_cmp,
        "claim_level": "matched_labelled_stills_not_full_heldout_1x_stream_scorer",
        "keep_discard_note": (
            "the maintainer signs tip keep; LoRA tip only if accuracy/hallucination beat parent "
            "on held-out without latency regression."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
