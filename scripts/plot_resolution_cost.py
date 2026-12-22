#!/usr/bin/env python3
"""Plot a BASE-04 resolution sweep: measured per-request cost by stage, with its limits on the figure.

Optional reporting tool. It reads only text evidence a sweep already produced - the exported
`results.csv` and (optionally) the reviewed thermal breakdown JSON - and writes a static PNG and SVG. It
measures nothing, calls nothing, needs no model, no camera and no network, and it is not imported by
`run.py`, the runtime or any test.

    python3 scripts/plot_resolution_cost.py \
        --results-csv docs/validation_2026_10_24/base04_results.csv \
        --thermal-json docs/validation_2026_10_24/base04_thermal_review.json \
        --out-dir docs/validation_2026_10_24

matplotlib is **not** a project dependency: install it in a separate environment and run this script with
that interpreter. Nothing else in the repository needs it, and `requirements-host.txt` is unchanged.

What the figure deliberately states, because the numbers alone would mislead:

* decode was capped (`max_tokens`), so the bars are not the latency of a complete answer and the totals
  are not a real-time claim;
* the field-of-view policy keeps the whole scene and pads, so image tokens follow the padded canvas: the
  1280x720 point is a 960x720 upscale of an 800x600 source with 160 px padding on each side, and only
  800x600 is the original JPEG bytes;
* the thermal state differs per resolution, up to actively sampled throttling, so higher-resolution bars
  were not measured under the same conditions as lower ones;
* two repetitions of one frame is a cost observation, not a performance or quality result.
"""
import argparse
import csv
import json
import textwrap
from pathlib import Path

#: stacked measured stages, bottom to top, with the CSV column each comes from
STAGES = (
    ("encoder_s", "Vision encoder", "#2c6fbb"),
    ("image_token_prefill_s", "Image-token prefill", "#6aa6e0"),
    ("text_prefill_s", "Text prefill", "#f0a93b"),
    ("decode_s", "Decode (capped)", "#b0b0b0"),
)
PNG_NAME = "base04_resolution_cost.png"
SVG_NAME = "base04_resolution_cost.svg"


def read_rows(path):
    """Successful sweep rows, grouped by resolution in the order they appear."""
    grouped, order = {}, []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("status") or "").strip() != "ok":
                continue
            key = row["resolution"]
            if key not in grouped:
                grouped[key] = []
                order.append(key)
            grouped[key].append(row)
    if not grouped:
        raise SystemExit(f"{path} has no rows with status=ok: nothing measured to plot")
    return [(key, grouped[key]) for key in order]


def number(row, column):
    try:
        return float(row[column])
    except (KeyError, TypeError, ValueError):
        return None


def summarise(rows):
    """Per-stage means plus the observed total range over the repetitions of one resolution."""
    stages, missing = {}, []
    for column, _, _ in STAGES:
        values = [number(row, column) for row in rows]
        values = [v for v in values if v is not None]
        if len(values) != len(rows):
            missing.append(column)
        stages[column] = {"mean": sum(values) / len(values) if values else None,
                          "min": min(values) if values else None,
                          "max": max(values) if values else None,
                          "n": len(values)}
    totals = []
    for row in rows:
        parts = [number(row, column) for column, _, _ in STAGES]
        if all(p is not None for p in parts):
            totals.append(sum(parts))
    tokens = {int(t) for t in (number(row, "n_img_tokens") for row in rows) if t is not None}
    generated = {int(g) for g in (number(row, "generated_tokens") for row in rows) if g is not None}
    temps = [number(row, "max_temp_c") for row in rows]
    temps = [t for t in temps if t is not None]
    return {
        "stages": stages, "repeats": len(rows), "missing_stage_columns": missing,
        "total_mean": sum(totals) / len(totals) if totals else None,
        "total_min": min(totals) if totals else None, "total_max": max(totals) if totals else None,
        "n_img_tokens": sorted(tokens), "generated_tokens": sorted(generated),
        "max_temp_c": max(temps) if temps else None,
        "policies": sorted({(row.get("fov_policy") or "").strip() for row in rows} - {""}),
        "child_runs": [row.get("child_run_id") for row in rows],
        "throttle_flag": any((row.get("throttled_or_undervoltage") or "").strip().lower() == "true"
                             for row in rows),
    }


def thermal_by_run(path):
    """{child run id: reviewed throttle breakdown} from the reviewed thermal JSON, or {}."""
    if not path:
        return {}
    entries = json.loads(Path(path).read_text())
    if isinstance(entries, dict):
        entries = entries.get("runs") or entries.get("entries") or []
    return {entry.get("run_id"): entry for entry in entries if isinstance(entry, dict)}


def native_size(measured):
    """(width, height) of the resolution whose bytes are the untouched source, or None."""
    for _, rows in measured:
        policy = (rows[0].get("fov_policy") or "").strip()
        width, height = number(rows[0], "actual_width"), number(rows[0], "actual_height")
        if ("native" in policy or "exact" in policy) and width and height:
            return int(width), int(height)
    return None


def geometry_label(rows, native):
    """What the model actually saw: the scene inside the canvas, and the padding around it.

    Reconstructed from the declared fit-and-pad policy (one scale for both axes, centred), so the
    figure states that image tokens follow the padded canvas rather than the scene.
    """
    width, height = number(rows[0], "actual_width"), number(rows[0], "actual_height")
    policy = (rows[0].get("fov_policy") or "").strip()
    if not width or not height:
        return ""
    width, height = int(width), int(height)
    if "native" in policy or "exact" in policy:
        return f"{width}x{height} original JPEG bytes"
    if not native:
        return f"{width}x{height} canvas"
    scale = min(width / native[0], height / native[1])
    scene = (round(native[0] * scale), round(native[1] * scale))
    pad_x, pad_y = (width - scene[0]) // 2, (height - scene[1]) // 2
    direction = "upscale" if scale > 1 else ("downscale" if scale < 1 else "same size")
    padding = []
    if pad_x:
        padding.append(f"{pad_x} px left/right")
    if pad_y:
        padding.append(f"{pad_y} px top/bottom")
    pad_text = " + " + " and ".join(padding) + " padding" if padding else ", no padding"
    return f"{scene[0]}x{scene[1]} scene ({direction} x{scale:g}){pad_text}"


def per_repeat(counts):
    """`r1:4, r2:10` — never `4/10`, which reads as a fraction rather than two repetitions."""
    return ", ".join(f"r{index}:{value}" for index, value in enumerate(counts, start=1))


def thermal_label(summary, thermal):
    """One honest short phrase for the thermal state of a resolution's repetitions."""
    entries = [thermal.get(run) for run in summary["child_runs"] if thermal.get(run)]
    if not entries:
        return "thermal review not supplied" if not thermal else "no reviewed thermal samples"
    active_throttle = [e.get("active_throttle_samples") or 0 for e in entries]
    active_soft = [e.get("active_soft_temp_limit_samples") or 0 for e in entries]
    history = [e.get("history_only_samples") or 0 for e in entries]
    if any(active_throttle):
        return f"actively throttled samples {per_repeat(active_throttle)}"
    if any(active_soft):
        return f"active soft temp limit samples {per_repeat(active_soft)}"
    if any(history):
        return "soft-limit history flag only (no active sample)"
    return "no throttle flag in any sample"


def build_figure(measured, thermal, source_note):
    import matplotlib
    matplotlib.use("Agg")
    # Fixed salt: matplotlib otherwise randomises the internal SVG element ids, so re-rendering the same
    # evidence would produce a different file. With it, the output is byte-stable and easy to diff.
    matplotlib.rcParams["svg.hashsalt"] = "base04-resolution-cost"
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    labels = [key for key, _ in measured]
    summaries = [summarise(rows) for _, rows in measured]
    figure, axes = plt.subplots(figsize=(10.5, 7.4))
    positions = range(len(labels))
    bottoms = [0.0] * len(labels)
    for column, name, colour in STAGES:
        heights = [s["stages"][column]["mean"] or 0.0 for s in summaries]
        axes.bar(positions, heights, bottom=bottoms, width=0.58, color=colour, edgecolor="#333333",
                 linewidth=0.6, label=name)
        bottoms = [b + h for b, h in zip(bottoms, heights)]

    # Observed range over the repetitions, on the total: with two repeats this is min..max, not a CI.
    lows = [max(0.0, (s["total_mean"] or 0) - (s["total_min"] or 0)) for s in summaries]
    highs = [max(0.0, (s["total_max"] or 0) - (s["total_mean"] or 0)) for s in summaries]
    axes.errorbar(list(positions), [s["total_mean"] or 0 for s in summaries], yerr=[lows, highs],
                  fmt="none", ecolor="#222222", elinewidth=1.4, capsize=7, capthick=1.4,
                  label="observed range over repeats")

    native = native_size(measured)
    tick_labels = []
    for index, (summary, (label, rows)) in enumerate(zip(summaries, measured)):
        total = summary["total_mean"] or 0
        tokens = "/".join(str(t) for t in summary["n_img_tokens"]) or "?"
        axes.text(index, total + max(bottoms) * 0.015,
                  f"{total:,.0f} s\n{tokens} image tokens", ha="center", va="bottom", fontsize=9.5)
        geometry = "\n".join(textwrap.wrap(geometry_label(rows, native), 34)) or ""
        thermals = "\n".join(textwrap.wrap(thermal_label(summary, thermal), 34))
        tick_labels.append(f"{label}\n{geometry}\nn={summary['repeats']} · {thermals}")

    axes.set_xticks(list(positions))
    axes.set_xticklabels(tick_labels, fontsize=8.6)
    axes.set_xlabel("requested full-frame resolution (whole field of view kept, remainder padded)",
                    labelpad=14)
    axes.set_ylabel("measured time per request (s)")
    axes.set_title("BASE-04 diagnostic: measured per-request cost by stage on the Raspberry Pi 5 (CPU)")
    axes.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.6)
    axes.set_axisbelow(True)
    axes.margins(y=0.16)
    handles, names = axes.get_legend_handles_labels()
    handles.append(Patch(facecolor="none", edgecolor="none"))
    names.append("")
    axes.legend(handles, names, loc="upper left", fontsize=9, framealpha=0.95)

    generated = sorted({g for s in summaries for g in s["generated_tokens"]})
    cap = f"{generated[0]}" if len(generated) == 1 else "/".join(str(g) for g in generated) or "capped"
    repeats = sorted({s["repeats"] for s in summaries})
    caption = (
        f"Decode was capped at {cap} generated tokens, so no bar is the latency of a complete answer, "
        "and nothing here is a real-time claim. " + source_note + " "
        f"n={'/'.join(str(r) for r in repeats)} repetitions of a single frame: a cost observation, not a "
        "speed-up, throughput, sustainable-rate or quality result. The higher resolutions ran hotter "
        "(per-bar thermal note), so the bars were not all measured under the same conditions."
    )
    figure.text(0.012, 0.012, "\n".join(textwrap.wrap(caption, 152)),
                fontsize=8.4, va="bottom", color="#222222")
    figure.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.30)
    return figure, dict(zip(labels, summaries))


def source_note_from(rows_by_resolution, results_csv):
    """A factual one-line note about what the images were, derived from the CSV itself."""
    native = [key for key, rows in rows_by_resolution
              if "native" in (rows[0].get("fov_policy") or "") or "exact" in (rows[0].get("fov_policy") or "")]
    return ("Image tokens follow the padded canvas, not the scene: only "
            + (", ".join(native) if native else "no listed resolution")
            + " is the original JPEG bytes, the others are a rescaled copy of that same frame, and a "
              "requested size above the source is an upscale. "
            + f"Source evidence: {Path(results_csv).name}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-csv", required=True, type=Path,
                        help="exported sweep results.csv (one row per repetition)")
    parser.add_argument("--thermal-json", type=Path,
                        help="reviewed thermal breakdown JSON keyed by child run id (optional)")
    parser.add_argument("--out-dir", required=True, type=Path, help="directory for the PNG and SVG")
    parser.add_argument("--summary-json", type=Path,
                        help="also write the plotted means/ranges as JSON (optional)")
    args = parser.parse_args()

    measured = read_rows(args.results_csv)
    thermal = thermal_by_run(args.thermal_json)
    try:
        figure, plotted = build_figure(measured, thermal, source_note_from(measured, args.results_csv))
    except ImportError as exc:
        raise SystemExit("matplotlib is needed for this optional plot and is not a project dependency: "
                         f"run this script with an interpreter that has it installed ({exc})")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in (PNG_NAME, SVG_NAME):
        path = args.out_dir / name
        # No creation date in the SVG metadata: the same evidence then renders to the same bytes.
        figure.savefig(path, dpi=200, **({"metadata": {"Date": None}} if path.suffix == ".svg" else {}))
        print(f"wrote {path}")
    if args.summary_json:
        args.summary_json.write_text(json.dumps(
            {"source_csv": str(args.results_csv), "thermal_json": str(args.thermal_json or ""),
             "plotted": plotted}, indent=2, default=str))
        print(f"wrote {args.summary_json}")
    for label, summary in plotted.items():
        if summary["missing_stage_columns"]:
            print(f"note: {label} has no usable value for {summary['missing_stage_columns']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
