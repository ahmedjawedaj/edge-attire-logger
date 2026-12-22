"""DATA-07: compare two independent clothing drafts (no label is decided here).

Pairs subject×view×day keys from two draft JSON files, reports per-attribute
agreement, and writes an adjudication worksheet with empty adjudicated_* cells
for the maintainer / the label owner.

Does not overwrite either draft, does not publish a release hash, and does not
change board status.

    PYTHONPATH=src python -m data.compare_clothing_reviews \\
        --primary data/manifests/clothing/attributes_annotator_a.draft.json \\
        --blind data/manifests/clothing/attributes_annotator_b.draft.json \\
        --out data/manifests/clothing/data07_adjudication_worksheet_v1.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from data.clothing_labels import ATTRIBUTES, KEY_FIELDS

REPO = Path(__file__).resolve().parents[2]

STATUS_ORDER = ("missing_in_primary", "missing_in_blind", "attribute_conflict", "agree")
DECIDABLE_FLAGS = ("missing_in_primary", "missing_in_blind", "attribute_conflict")

WORKSHEET_FIELDS = [
    "subject_id", "view", "recording_day", "status", "all_flags", "conflict_fields",
]
for field in ATTRIBUTES:
    WORKSHEET_FIELDS.extend([f"primary_{field}", f"blind_{field}"])
WORKSHEET_FIELDS.extend([
    "primary_annotator", "blind_annotator", "primary_note", "blind_note",
    "adjudicated_upper_colour", "adjudicated_lower_colour", "adjudicated_outerwear",
    "adjudicated_bag", "adjudicated_glasses",
    "adjudicator", "adjudicated_at", "decision_note",
])
ADJUDICATION_FIELDS = tuple(WORKSHEET_FIELDS[WORKSHEET_FIELDS.index("adjudicated_upper_colour"):])


class ComparisonError(Exception):
    """Inputs cannot be compared, or an output would overwrite evidence."""


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key_id(row):
    return tuple(row[field] for field in KEY_FIELDS)


def key_str(key):
    return "|".join(key)


def read_draft(path, label):
    path = Path(path)
    if not path.exists():
        raise ComparisonError(f"{label} draft does not exist: {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    keys = doc.get("keys") or []
    table = {}
    for row in keys:
        key = key_id(row)
        if key in table:
            raise ComparisonError(f"{label} draft has duplicate key {key_str(key)}: {path}")
        table[key] = row
    if not table:
        raise ComparisonError(f"{label} draft has no keys: {path}")
    return doc, table


def read_sample_keys(path):
    path = Path(path)
    if not path.exists():
        raise ComparisonError(f"sample key list does not exist: {path}")
    seen, keys = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        parts = text.split("|")
        if len(parts) != 3:
            raise ComparisonError(f"sample key must be subject|view|day, got {text!r}")
        key = tuple(parts)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
    if not keys:
        raise ComparisonError(f"sample key list is empty: {path}")
    return keys


def compare_pair(key, primary, blind):
    row = {name: "" for name in WORKSHEET_FIELDS}
    row["subject_id"], row["view"], row["recording_day"] = key
    flags, conflicts = [], []
    if primary is None:
        flags.append("missing_in_primary")
    if blind is None:
        flags.append("missing_in_blind")

    for side, source in (("primary", primary), ("blind", blind)):
        if source is None:
            continue
        attrs = source.get("attributes") or {}
        for field in ATTRIBUTES:
            row[f"{side}_{field}"] = str(attrs.get(field) or "").strip()
        row[f"{side}_annotator"] = str(source.get("annotator") or "").strip()
        row[f"{side}_note"] = " ".join(str(source.get("note") or "").split())

    if primary is not None and blind is not None:
        for field in ATTRIBUTES:
            a = row[f"primary_{field}"]
            b = row[f"blind_{field}"]
            # Empty on either side is NOT agreement (missing label ≠ matched label).
            if not a or not b:
                conflicts.append(field)
            elif a != b:
                conflicts.append(field)
        if conflicts:
            flags.append("attribute_conflict")
            row["conflict_fields"] = ";".join(conflicts)

    if not flags:
        flags.append("agree")
    ordered = [status for status in STATUS_ORDER if status in flags]
    row["status"] = ordered[0]
    row["all_flags"] = ";".join(ordered)
    for field in ADJUDICATION_FIELDS:
        row[field] = ""
    return row


def compare_reviews(primary, blind, sample_keys=None):
    if sample_keys is None:
        keys = sorted(set(primary) | set(blind))
    else:
        keys = sorted(set(sample_keys))
    rows = [compare_pair(key, primary.get(key), blind.get(key)) for key in keys]
    counts = {status: 0 for status in STATUS_ORDER}
    for row in rows:
        for flag in row["all_flags"].split(";"):
            counts[flag] += 1
    summary = {
        "compared": len(rows),
        "flag_counts": counts,
        "needs_decision": [key_str((r["subject_id"], r["view"], r["recording_day"]))
                           for r in rows
                           if any(flag in DECIDABLE_FLAGS for flag in r["all_flags"].split(";"))],
        "attribute_cells": len(rows) * len(ATTRIBUTES),
        "attribute_agreements": sum(
            1 for r in rows for field in ATTRIBUTES
            if r["status"] == "agree" or (
                r.get(f"primary_{field}") and r.get(f"primary_{field}") == r.get(f"blind_{field}")
                and "missing_in_primary" not in r["all_flags"]
                and "missing_in_blind" not in r["all_flags"])
        ),
    }
    return rows, summary


def format_report(rows, summary, primary_path, blind_path, primary_sha, blind_sha):
    def source_name(path):
        path = Path(path)
        try:
            return str(path.resolve().relative_to(REPO))
        except ValueError:
            return str(path)

    out = [
        "DATA-07 clothing review comparison (no label is decided here)",
        f"  primary  {source_name(primary_path)}  sha256 {primary_sha[:12]}",
        f"  blind    {source_name(blind_path)}  sha256 {blind_sha[:12]}",
        f"  {summary['compared']} key(s) compared",
        "",
        f"{'key':<36} {'conflicts':<28} {'status'}",
        "-" * 80,
    ]
    for row in rows:
        key = key_str((row["subject_id"], row["view"], row["recording_day"]))
        conflicts = row["conflict_fields"] or "-"
        out.append(f"{key:<36} {conflicts:<28} {row['all_flags']}")
    out += ["", "Flags:"]
    for status in STATUS_ORDER:
        if summary["flag_counts"][status]:
            out.append(f"  {status:<22} {summary['flag_counts'][status]}")
    listed = [row for row in rows if "attribute_conflict" in row["all_flags"].split(";")]
    if listed:
        out += ["", f"Attribute disagreements ({len(listed)}):"]
        for row in listed:
            key = key_str((row["subject_id"], row["view"], row["recording_day"]))
            bits = []
            for field in row["conflict_fields"].split(";"):
                bits.append(f"{field}: {row[f'primary_{field}']!r} vs {row[f'blind_{field}']!r}")
            out.append(f"  {key}: " + "; ".join(bits))
    out += [
        "",
        f"{len(summary['needs_decision'])} of {summary['compared']} key(s) need a decision: "
        + (", ".join(summary["needs_decision"]) or "none"),
        "Fill adjudicated_* columns by eye against frames. This tool does not resolve "
        "disagreements, and neither draft is modified.",
    ]
    return "\n".join(out) + "\n"


def check_output_path(out_path, inputs, force=False):
    out_path = Path(out_path)
    resolved = out_path.resolve()
    for label, path in inputs:
        if resolved == Path(path).resolve():
            raise ComparisonError(
                f"--out would overwrite the {label} draft ({path}); keep drafts unchanged")
    if out_path.exists() and not force:
        raise ComparisonError(f"--out already exists: {out_path} (pass --force to replace it)")
    return out_path


def write_worksheet(out_path, rows):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=WORKSHEET_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in WORKSHEET_FIELDS})
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--primary",
                    default=str(REPO / "data/manifests/clothing/attributes_annotator_a.draft.json"))
    ap.add_argument("--blind",
                    default=str(REPO / "data/manifests/clothing/attributes_annotator_b.draft.json"))
    ap.add_argument("--ids", default="none",
                    help="optional subject|view|day list; 'none' compares the union of both drafts")
    ap.add_argument("--out",
                    default=str(REPO / "data/manifests/clothing/data07_adjudication_worksheet_v1.csv"))
    ap.add_argument("--report", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--fail-on-conflict", action="store_true")
    args = ap.parse_args(argv)

    try:
        primary_doc, primary = read_draft(args.primary, "primary")
        blind_doc, blind = read_draft(args.blind, "blind")
        sample = None if str(args.ids).lower() == "none" else read_sample_keys(args.ids)
        out_path = check_output_path(args.out, [("primary", args.primary), ("blind", args.blind)],
                                     force=args.force)
        rows, summary = compare_reviews(primary, blind, sample)
        report = format_report(rows, summary, args.primary, args.blind,
                               sha256_file(args.primary), sha256_file(args.blind))
        print(report, end="")
        write_worksheet(out_path, rows)
    except ComparisonError as exc:
        raise SystemExit(f"NOT WRITTEN: {exc}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(report, encoding="utf-8")
        print(f"report    -> {args.report}")
    print(f"worksheet -> {out_path} ({len(rows)} row(s), adjudicated_* columns left empty)")
    if args.fail_on_conflict and summary["needs_decision"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
