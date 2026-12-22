#!/usr/bin/env python3
"""Timed clothing describes for BF16 / Q8 mmproj / Q4 decoder comparison.

Saves per-still JSON + appends CSV + refreshes COMPARISON.md under
results/quant_live_bench/. Tip stays B0 until the maintainer accepts a measured tip change.

Examples (on Pi, llama-server already on the config under test):

  PYTHONPATH=src python3 scripts/quant_live_bench.py \\
    --config-id A_bf16_f16 --vlm-url http://127.0.0.1:8080

  PYTHONPATH=src python3 scripts/quant_live_bench.py \\
    --config-id B_bf16_q8_mmproj --vlm-url http://127.0.0.1:8080

  PYTHONPATH=src python3 scripts/quant_live_bench.py \\
    --config-id C_q4km_f16 --vlm-url http://127.0.0.1:8080
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

from frame_quality import assess_jpeg  # noqa: E402
from live_clothing_bridge import (  # noqa: E402
    describe_with_vlm,
    format_people,
    parse_people_json,
)

DEFAULT_OUT = REPO / "results" / "quant_live_bench"
PROMPT = (REPO / "configs" / "prompts" / "b0_people_v1.txt").read_text(encoding="utf-8")
CSV_FIELDS = [
    "config_id",
    "still",
    "wall_s",
    "n_people",
    "description",
    "parse_ok",
    "error",
    "decoder",
    "mmproj",
    "finished_at",
    "quality_ok",
    "quality_reason",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def grab_still(device: str, out_path: Path, size: str = "800x600") -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "v4l2", "-input_format", "mjpeg",
        "-video_size", size, "-i", device,
        "-frames:v", "1", str(out_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(proc.stderr.decode(errors="replace")[:400])


def write_comparison_md(out_dir: Path, rows: list[dict]) -> None:
    path = out_dir / "COMPARISON.md"
    lines = [
        "# Quant live bench comparison",
        "",
        f"Updated: {now_iso()}",
        "",
        "Claim level: diagnostic — tip stays `B0_teacher` until the maintainer accepts a measured change.",
        "",
        "| Config | Still | Wall (s) | #people | Description (quality) | Parse OK |",
        "|--------|-------|----------|---------|----------------------|----------|",
    ]
    for r in rows:
        desc = (r.get("description") or "").replace("|", "/")
        lines.append(
            f"| {r.get('config_id','')} | {r.get('still','')} | {r.get('wall_s','')} | "
            f"{r.get('n_people','')} | {desc} | {r.get('parse_ok','')} |"
        )
    lines.extend(
        [
            "",
            "## Quantity summary (mean wall_s by config)",
            "",
        ]
    )
    by: dict[str, list[float]] = {}
    for r in rows:
        try:
            by.setdefault(r["config_id"], []).append(float(r["wall_s"]))
        except (KeyError, TypeError, ValueError):
            continue
    lines.append("| Config | N | Mean wall (s) | Min | Max |")
    lines.append("|--------|---|---------------|-----|-----|")
    for cfg, vals in sorted(by.items()):
        mean = sum(vals) / len(vals)
        lines.append(
            f"| {cfg} | {len(vals)} | {mean:.1f} | {min(vals):.1f} | {max(vals):.1f} |"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if not exists:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Quant live clothing bench")
    ap.add_argument("--config-id", required=True, help="e.g. A_bf16_f16, B_bf16_q8_mmproj, C_q4km_f16")
    ap.add_argument("--vlm-url", default="http://127.0.0.1:8080")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--stills-dir", type=Path, default=None)
    ap.add_argument("--capture", type=int, default=0, help="grab N new stills from camera first")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--size", default="800x600")
    ap.add_argument("--decoder", default="", help="label only, e.g. bf16 or q4_k_m")
    ap.add_argument("--mmproj", default="", help="label only, e.g. f16 or q8_0")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout-s", type=float, default=900.0)
    ap.add_argument(
        "--capture-attempts",
        type=int,
        default=8,
        help="per still: retake until frame quality passes (blur/dark reject)",
    )
    ap.add_argument("--skip-quality-gate", action="store_true", help="send every JPEG to VLM")
    args = ap.parse_args(argv)

    stills_dir = args.stills_dir or (args.out / "stills")
    stills_dir.mkdir(parents=True, exist_ok=True)
    run_dir = args.out / "runs" / args.config_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if args.capture > 0:
        for i in range(1, args.capture + 1):
            path = stills_dir / f"still_{i:02d}.jpg"
            accepted = False
            for attempt in range(1, max(1, args.capture_attempts) + 1):
                print(f"capturing {path} (attempt {attempt}/{args.capture_attempts}) …")
                grab_still(args.device, path, args.size)
                q = assess_jpeg(path.read_bytes())
                print(
                    f"  quality: ok={q.ok} reason={q.reason} "
                    f"bright={q.mean_brightness:.1f} contrast={q.contrast:.1f} sharp={q.sharpness:.1f}"
                )
                if args.skip_quality_gate or q.ok:
                    accepted = True
                    break
                print(f"  rejected ({q.reason}) — retake")
                time.sleep(0.8)
            if not accepted:
                print(
                    f"WARN: kept last capture for {path.name} after failed quality retries",
                    file=sys.stderr,
                )
            time.sleep(0.5)

    stills = sorted(stills_dir.glob("*.jpg"))
    if not stills:
        print(f"ERROR: no JPEGs in {stills_dir}", file=sys.stderr)
        return 2

    meta = {
        "config_id": args.config_id,
        "decoder": args.decoder,
        "mmproj": args.mmproj,
        "vlm_url": args.vlm_url,
        "started_at": now_iso(),
        "stills": [p.name for p in stills],
        "quality_gate": not args.skip_quality_gate,
    }
    (run_dir / "run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    csv_path = args.out / "bench_table.csv"
    for still in stills:
        jpeg = still.read_bytes()
        q = assess_jpeg(jpeg)
        print(
            f"[{args.config_id}] {still.name}: quality ok={q.ok} reason={q.reason} "
            f"(bright={q.mean_brightness:.1f} contrast={q.contrast:.1f} sharp={q.sharpness:.1f})"
        )
        if not args.skip_quality_gate and not q.ok:
            row = {
                "config_id": args.config_id,
                "still": still.name,
                "wall_s": 0.0,
                "n_people": 0,
                "description": f"skipped_vlm: {q.reason}",
                "parse_ok": False,
                "error": f"quality_reject:{q.reason}",
                "decoder": args.decoder,
                "mmproj": args.mmproj,
                "finished_at": now_iso(),
                "quality_ok": False,
                "quality_reason": q.reason,
            }
            (run_dir / f"{still.stem}_result.json").write_text(
                json.dumps({**row, "people": [], "raw_preview": ""}, indent=2),
                encoding="utf-8",
            )
            append_csv(csv_path, row)
            print(f"  SKIP VLM — {q.reason}")
            continue

        print(f"[{args.config_id}] describing {still.name} ({len(jpeg)} bytes) …")
        t0 = time.monotonic()
        people, raw = describe_with_vlm(
            jpeg,
            prompt=PROMPT,
            server=args.vlm_url.rstrip("/"),
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
        )
        wall = round(time.monotonic() - t0, 2)
        # describe_with_vlm already parses; re-parse raw if needed
        if not people and raw and not raw.startswith("error:"):
            people = parse_people_json(raw)
        err = raw if (isinstance(raw, str) and raw.startswith("error:")) else ""
        desc = format_people(people) if people else (err or "no people / no parse")
        row = {
            "config_id": args.config_id,
            "still": still.name,
            "wall_s": wall,
            "n_people": len(people),
            "description": desc,
            "parse_ok": bool(people),
            "error": err,
            "decoder": args.decoder,
            "mmproj": args.mmproj,
            "finished_at": now_iso(),
            "quality_ok": True,
            "quality_reason": q.reason,
        }
        detail = {
            **row,
            "raw_preview": (raw or "")[:2000],
            "people": people,
            "quality": {
                "mean_brightness": q.mean_brightness,
                "contrast": q.contrast,
                "sharpness": q.sharpness,
            },
        }
        (run_dir / f"{still.stem}_result.json").write_text(
            json.dumps(detail, indent=2), encoding="utf-8"
        )
        append_csv(csv_path, row)
        print(f"  wall={wall}s n_people={len(people)} desc={desc}")

    all_rows = load_csv(csv_path)
    write_comparison_md(args.out, all_rows)
    print(f"wrote {csv_path}")
    print(f"wrote {args.out / 'COMPARISON.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
