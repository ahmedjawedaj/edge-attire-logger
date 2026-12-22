#!/usr/bin/env python3
"""P5 / Task 8: export clothing JSONL for LoRA (schema five-field replies).

Uses agreed-41 attributes + evidence frames. Excludes subject IDs listed in
--holdout-subjects (default: empty → caller must pass held-out IDs from P2 freeze).

Each line: {"messages":[{"role":"user","content":[{"type":"text"...},{"type":"image"...}]},
            {"role":"assistant","content":"<json people>"}]}
Image paths are absolute or relative to --frames-root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCHEMA_FIELDS = ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--labels",
        type=Path,
        default=REPO / "data/manifests/clothing/attributes_suite_agreed41_v1.json",
    )
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--holdout-subjects", default="", help="comma subject_ids never used for train")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompt-file", type=Path, default=REPO / "configs/prompts/b0_people_v1.txt")
    args = ap.parse_args()

    holdout = {x.strip() for x in args.holdout_subjects.split(",") if x.strip()}

    data = json.loads(args.labels.read_text(encoding="utf-8"))
    prompt = args.prompt_file.read_text(encoding="utf-8") if args.prompt_file.is_file() else (
        "Describe each visible person's clothing as JSON with people[]."
    )

    rows_out = []
    skipped_holdout = 0
    missing_frames = 0
    for key in data.get("keys") or []:
        sid = str(key.get("subject_id") or "")
        if sid in holdout:
            skipped_holdout += 1
            continue
        attrs = key.get("attributes") or {}
        if not all(f in attrs for f in SCHEMA_FIELDS):
            continue
        # pick first evidence frame for upper_colour (or any field)
        ev = None
        ebf = key.get("evidence_by_field") or {}
        for f in SCHEMA_FIELDS:
            lst = ebf.get(f) or []
            if lst:
                ev = lst[0]
                break
        if not ev:
            missing_frames += 1
            continue
        rec = ev.get("recording")
        frame = ev.get("frame")
        img = args.frames_root / str(rec) / f"{int(frame):08d}.jpg"
        if not img.is_file():
            # try without zero pad
            alt = args.frames_root / str(rec) / f"{frame}.jpg"
            img = alt if alt.is_file() else img
        if not img.is_file():
            missing_frames += 1
            continue
        people = [{f: attrs[f] for f in SCHEMA_FIELDS}]
        assistant = json.dumps({"people": people}, ensure_ascii=False)
        rows_out.append(
            {
                "subject_id": sid,
                "view": key.get("view"),
                "recording_day": key.get("recording_day"),
                "image": str(img),
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image", "image": str(img)},
                        ],
                    },
                    {"role": "assistant", "content": assistant},
                ],
                "split": "train",
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {
        "n_train_rows": len(rows_out),
        "skipped_holdout": skipped_holdout,
        "missing_frames": missing_frames,
        "holdout_subjects": sorted(holdout),
        "labels": str(args.labels),
        "note": "Train-only export for Task8 LoRA; do not use held-out subjects",
    }
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print(f"wrote {args.out}")
    return 0 if rows_out else 2


if __name__ == "__main__":
    raise SystemExit(main())
