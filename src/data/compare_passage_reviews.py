"""DATA-11: compare the primary passage review with an independent blind review (CONTRIBUTING step 4).

Two people inspected the same passages without seeing each other's answers. This command pairs their
saved rows and reports, for every passage in the sample, what each of them decided and where they
differ: usability, the second-person check, and each visibility boundary in frames. It then writes an
**adjudication worksheet** - the same pairs with empty `adjudicated_*` columns - for the label lead and
the maintainer to fill in.

What it deliberately does not do:

* **It never decides a disputed label.** Every `adjudicated_*` cell is written empty, including on rows
  where both reviewers agree; a decision needs a person, and an agreement is still not an approval.
* **It never writes over either input.** Both reviewed files stay byte-identical (CONTRIBUTING: "keep
  each independent file unchanged until disagreement review"), and an existing worksheet is only
  replaced with `--force`.
* **It adds no release, version or approval.** The worksheet is working material for DATA-11, not a
  frozen passage release.

The output is deterministic: rows are sorted by passage ID and nothing is stamped with the current time,
so the same two inputs always produce the same worksheet and the same report. Provenance is the SHA-256
of each input instead of a clock reading.

    PYTHONPATH=src python -m data.compare_passage_reviews \\
        --primary data/manifests/passages_inspection_v1.csv \\
        --blind data/manifests/data11_blind_review/passages_reviewer_b.csv \\
        --ids data/manifests/data11_blind_review/data11_passage_ids.txt \\
        --out data/manifests/data11_blind_review/data11_adjudication_worksheet_v1.csv
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

from data.passage_validation import problem_messages, validate_passage_row

REPO = Path(__file__).resolve().parents[2]
FPS = 30

#: Boundaries closer than this are a reading difference, not a disagreement: the inspection filmstrip
#: shows every 6th frame, so two reviewers who picked the same thumbnail and then stepped to slightly
#: different exact frames land within one step (6 frames = 0.2 s at 30 FPS). Anything wider means they
#: disagreed about where the person becomes visible, which is what DATA-11 has to resolve.
DEFAULT_BOUNDARY_TOLERANCE = 6

BOUNDARY_FIELDS = ("first_visible_frame", "last_visible_frame")
COMPARED_FIELDS = ("usable", "second_person") + BOUNDARY_FIELDS

#: Statuses, worst first. A pair can carry several; the first one is its headline status.
STATUS_ORDER = ("row_invalid", "missing_in_primary", "missing_in_blind", "usable_conflict",
                "second_person_conflict", "boundary_gap", "boundary_delta", "agree")
#: The flags a person has to resolve. `boundary_delta` is not one of them: it is a difference inside the
#: declared tolerance, reported per row so it stays visible, but not a disagreement about the passage.
#: `--boundary-tolerance 0` moves every boundary difference into this set.
DECIDABLE_FLAGS = ("row_invalid", "missing_in_primary", "missing_in_blind", "usable_conflict",
                   "second_person_conflict", "boundary_gap")

WORKSHEET_FIELDS = [
    "passage_id", "status", "all_flags",
    "primary_usable", "blind_usable",
    "primary_second_person", "blind_second_person",
    "primary_first_visible_frame", "blind_first_visible_frame", "first_delta_frames",
    "primary_last_visible_frame", "blind_last_visible_frame", "last_delta_frames",
    "max_boundary_delta_frames", "span_delta_frames", "max_boundary_delta_s",
    "primary_inspector", "blind_inspector", "primary_note", "blind_note", "problems",
    # Filled in by the label owner and the maintainer during the disagreement review. Never written by this tool.
    "adjudicated_usable", "adjudicated_second_person",
    "adjudicated_first_visible_frame", "adjudicated_last_visible_frame",
    "adjudicator", "adjudicated_at", "decision_note",
]
#: The columns a human fills in. Written empty, always.
ADJUDICATION_FIELDS = tuple(WORKSHEET_FIELDS[WORKSHEET_FIELDS.index("adjudicated_usable"):])


class ComparisonError(Exception):
    """The inputs cannot be compared, or an output would overwrite evidence; nothing is written."""


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path, label):
    """{passage_id: row} for one reviewer's saved CSV, refusing a duplicated passage."""
    path = Path(path)
    if not path.exists():
        raise ComparisonError(f"{label} review file does not exist: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    table = {}
    for row in rows:
        passage_id = (row.get("passage_id") or "").strip()
        if not passage_id:
            raise ComparisonError(f"{label} review has a row without a passage_id: {path}")
        if passage_id in table:
            raise ComparisonError(f"{label} review saved {passage_id} twice: {path}")
        table[passage_id] = row
    if not table:
        raise ComparisonError(f"{label} review file has no rows: {path}")
    return table


def read_sample_ids(path):
    """The passage IDs the blind reviewer was asked for, in file order, de-duplicated."""
    path = Path(path)
    if not path.exists():
        raise ComparisonError(f"sample id list does not exist: {path}")
    seen, ids = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        passage_id = line.strip()
        if not passage_id or passage_id.startswith("#") or passage_id in seen:
            continue
        seen.add(passage_id)
        ids.append(passage_id)
    if not ids:
        raise ComparisonError(f"sample id list is empty: {path}")
    return ids


def _frame(row, field):
    """(number, None) or (None, reason) - a boundary that is not an integer is reported, not guessed."""
    raw = (row.get(field) or "").strip() if row else ""
    if not raw:
        return None, "empty"
    try:
        return int(raw), None
    except ValueError:
        return None, f"not an integer ({raw!r})"


def compare_pair(passage_id, primary, blind, boundary_tolerance=DEFAULT_BOUNDARY_TOLERANCE,
                 candidates=None, frames_root=None):
    """One worksheet row for one passage: both answers, the deltas, and the flags. Decides nothing.

    `candidates` (passage_id -> candidate row) turns on the shared structural validator, so a malformed
    row from either side is reported as `row_invalid` instead of being silently differenced.
    """
    row = {name: "" for name in WORKSHEET_FIELDS}
    row["passage_id"] = passage_id
    flags, problems = [], []
    if primary is None:
        flags.append("missing_in_primary")
    if blind is None:
        flags.append("missing_in_blind")

    for side, source in (("primary", primary), ("blind", blind)):
        if source is None:
            continue
        row[f"{side}_usable"] = (source.get("usable") or "").strip()
        row[f"{side}_second_person"] = (source.get("second_person") or "").strip()
        row[f"{side}_inspector"] = (source.get("inspector") or "").strip()
        row[f"{side}_note"] = " ".join((source.get("note") or "").split())
        for field in BOUNDARY_FIELDS:
            number, reason = _frame(source, field)
            row[f"{side}_{field}"] = "" if number is None else str(number)
            if reason and reason != "empty":
                problems.append(f"{side} {field} is {reason}")
        candidate = (candidates or {}).get(passage_id)
        if candidates is not None and candidate is None:
            problems.append(f"{side}: {passage_id} is not a candidate passage")
        elif candidate is not None:
            for message in problem_messages(validate_passage_row(source, candidate,
                                                                 frames_root=frames_root,
                                                                 expect_passage_id=passage_id)):
                problems.append(f"{side}: {message}")

    if primary is not None and blind is not None:
        if row["primary_usable"] != row["blind_usable"]:
            flags.append("usable_conflict")
        if row["primary_second_person"] != row["blind_second_person"]:
            flags.append("second_person_conflict")
        deltas = {}
        for field in BOUNDARY_FIELDS:
            a, _ = _frame(primary, field)
            b, _ = _frame(blind, field)
            key = "first_delta_frames" if field == BOUNDARY_FIELDS[0] else "last_delta_frames"
            if a is None or b is None:
                row[key] = ""
                continue
            deltas[field] = b - a
            row[key] = str(b - a)          # blind minus primary: positive = the blind reviewer went later
        if len(deltas) == len(BOUNDARY_FIELDS):
            widest = max(abs(value) for value in deltas.values())
            row["max_boundary_delta_frames"] = str(widest)
            row["max_boundary_delta_s"] = f"{widest / FPS:.3f}"
            row["span_delta_frames"] = str(deltas[BOUNDARY_FIELDS[1]] - deltas[BOUNDARY_FIELDS[0]])
            if widest > boundary_tolerance:
                flags.append("boundary_gap")
            elif widest:
                flags.append("boundary_delta")

    if problems:
        flags.append("row_invalid")
        row["problems"] = "; ".join(problems)
    if not flags:
        flags.append("agree")
    ordered = [status for status in STATUS_ORDER if status in flags]
    row["status"] = ordered[0]
    row["all_flags"] = ";".join(ordered)
    for field in ADJUDICATION_FIELDS:
        row[field] = ""                    # a person fills these in; this tool never does
    return row


def compare_reviews(primary, blind, sample_ids=None, boundary_tolerance=DEFAULT_BOUNDARY_TOLERANCE,
                    candidates=None, frames_root=None):
    """(rows, summary) for every passage in the sample, sorted by passage ID.

    With no `sample_ids`, every passage either reviewer saved is paired, so an extra row on one side is
    visible as `missing_in_*` rather than being dropped.
    """
    if sample_ids is None:
        passage_ids = sorted(set(primary) | set(blind))
    else:
        passage_ids = sorted(set(sample_ids))
    rows = [compare_pair(passage_id, primary.get(passage_id), blind.get(passage_id),
                         boundary_tolerance=boundary_tolerance, candidates=candidates,
                         frames_root=frames_root)
            for passage_id in passage_ids]
    counts = {status: 0 for status in STATUS_ORDER}
    for row in rows:
        for flag in row["all_flags"].split(";"):
            counts[flag] += 1
    widest = [int(row["max_boundary_delta_frames"]) for row in rows
              if row["max_boundary_delta_frames"]]
    sampled = set(passage_ids)
    summary = {
        "compared": len(rows),
        "paired": sum(1 for row in rows
                      if "missing_in_primary" not in row["all_flags"].split(";")
                      and "missing_in_blind" not in row["all_flags"].split(";")),
        "flag_counts": counts,
        "boundary_tolerance_frames": boundary_tolerance,
        "widest_boundary_delta_frames": max(widest) if widest else None,
        "needs_decision": sorted(row["passage_id"] for row in rows
                                 if any(flag in DECIDABLE_FLAGS
                                        for flag in row["all_flags"].split(";"))),
        "within_tolerance": sorted(row["passage_id"] for row in rows
                                   if row["status"] == "boundary_delta"),
        # An independent reviewer who answered a passage outside the declared sample is worth naming;
        # the primary review covering more passages than the sample is expected, so it is only counted.
        "blind_outside_sample": sorted(set(blind) - sampled),
        "primary_outside_sample": len(set(primary) - sampled),
    }
    return rows, summary


def format_report(rows, summary, primary_path, blind_path, primary_sha, blind_sha):
    """The whole comparison as text: one line per paired decision, then what still needs a person."""
    def source_name(path):
        path = Path(path)
        try:
            return str(path.resolve().relative_to(REPO))
        except ValueError:
            return str(path)

    out = ["DATA-11 passage review comparison (no label is decided here)",
           f"  primary  {source_name(primary_path)}  sha256 {primary_sha[:12]}",
           f"  blind    {source_name(blind_path)}  sha256 {blind_sha[:12]}",
           f"  {summary['compared']} passage(s) compared, boundary tolerance "
           f"{summary['boundary_tolerance_frames']} frame(s) "
           f"({summary['boundary_tolerance_frames'] / FPS:.2f} s at {FPS} FPS)",
           ""]
    header = (f"{'passage_id':<20} {'usable':<9} {'2nd person':<11} "
              f"{'first':<15} {'last':<15} {'status'}")
    out += [header, "-" * len(header)]
    for row in rows:
        usable = f"{row['primary_usable'] or '-'}/{row['blind_usable'] or '-'}"
        second = f"{row['primary_second_person'] or '-'}/{row['blind_second_person'] or '-'}"
        first = (f"{row['primary_first_visible_frame'] or '-'}/"
                 f"{row['blind_first_visible_frame'] or '-'}"
                 + (f" ({int(row['first_delta_frames']):+d})" if row["first_delta_frames"] else ""))
        last = (f"{row['primary_last_visible_frame'] or '-'}/"
                f"{row['blind_last_visible_frame'] or '-'}"
                + (f" ({int(row['last_delta_frames']):+d})" if row["last_delta_frames"] else ""))
        out.append(f"{row['passage_id']:<20} {usable:<9} {second:<11} {first:<15} {last:<15} "
                   f"{row['all_flags']}")
        if row["problems"]:
            out.append(f"{'':<20} problems: {row['problems']}")
    counts = summary["flag_counts"]
    out += ["", "Flags:"]
    for status in STATUS_ORDER:
        if counts[status]:
            out.append(f"  {status:<22} {counts[status]}")
    for status, title in (("usable_conflict", "Usability disagreements"),
                          ("second_person_conflict", "Second-person disagreements"),
                          ("boundary_gap", "Boundary gaps wider than the tolerance")):
        listed = [row for row in rows if status in row["all_flags"].split(";")]
        if not listed:
            continue
        out += ["", f"{title} ({len(listed)}):"]
        for row in listed:
            if status == "boundary_gap":
                first_delta = int(row["first_delta_frames"] or 0)
                last_delta = int(row["last_delta_frames"] or 0)
                out.append(f"  {row['passage_id']}: first {row['primary_first_visible_frame']} vs "
                           f"{row['blind_first_visible_frame']} ({first_delta:+d} frames), "
                           f"last {row['primary_last_visible_frame']} vs "
                           f"{row['blind_last_visible_frame']} ({last_delta:+d} frames), "
                           f"widest {row['max_boundary_delta_frames']} frames "
                           f"({row['max_boundary_delta_s']} s)")
            else:
                field = "usable" if status == "usable_conflict" else "second_person"
                out.append(f"  {row['passage_id']}: primary {row[f'primary_{field}']!r} vs "
                           f"blind {row[f'blind_{field}']!r}"
                           + (f" - blind note: {row['blind_note']}" if row["blind_note"] else ""))
    if summary["blind_outside_sample"]:
        out += ["", "Answered by the independent reviewer outside the declared sample, not compared: "
                    f"{', '.join(summary['blind_outside_sample'])}"]
    if summary["primary_outside_sample"]:
        out += ["", f"{summary['primary_outside_sample']} primary row(s) are outside this "
                    f"{summary['compared']}-passage sample and are not compared here"]
    out += ["",
            f"{len(summary['needs_decision'])} of {summary['compared']} passage(s) need a decision: "
            + (", ".join(summary["needs_decision"]) or "none"),
            f"{len(summary['within_tolerance'])} differ only within the "
            f"{summary['boundary_tolerance_frames']}-frame tolerance (reported above, no decision "
            f"needed; use --boundary-tolerance 0 to review every boundary difference)",
            "Fill the adjudicated_* columns of the worksheet by eye against the frames. This tool does "
            "not resolve a disagreement, and neither file is modified."]
    return "\n".join(out) + "\n"


def check_output_path(out_path, inputs, force=False):
    """Refuse to write over a reviewed file, or over an existing worksheet unless asked."""
    out_path = Path(out_path)
    resolved = out_path.resolve()
    for label, path in inputs:
        if resolved == Path(path).resolve():
            raise ComparisonError(f"--out would overwrite the {label} review ({path}); both reviewed "
                                  f"files must stay unchanged until the disagreement review")
    if out_path.exists() and not force:
        raise ComparisonError(f"--out already exists: {out_path} (pass --force to replace it)")
    return out_path


def write_worksheet(out_path, rows):
    """The worksheet, with a stable column order, LF endings and empty adjudication columns."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=WORKSHEET_FIELDS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in WORKSHEET_FIELDS})
    return out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--primary", default=str(REPO / "data" / "manifests" / "passages_inspection_v1.csv"),
                    help="the primary reviewer's saved inspection CSV (read only)")
    ap.add_argument("--blind", default=str(REPO / "data" / "manifests" / "data11_blind_review"
                                          / "passages_reviewer_b.csv"),
                    help="the independent reviewer's saved CSV (read only)")
    ap.add_argument("--ids", default=str(REPO / "data" / "manifests" / "data11_blind_review"
                                        / "data11_passage_ids.txt"),
                    help="the declared sample of passage ids; pass 'none' to pair every saved row")
    ap.add_argument("--out", default=str(REPO / "data" / "manifests" / "data11_blind_review"
                                        / "data11_adjudication_worksheet_v1.csv"),
                    help="adjudication worksheet to write (never one of the inputs)")
    ap.add_argument("--report", default=None, help="also save the printed comparison to this file")
    ap.add_argument("--candidates", default=str(REPO / "data" / "manifests"
                                                / "passages_candidates_v1.csv"),
                    help="candidate passages, for the shared structural check; 'none' to skip it")
    ap.add_argument("--frames", default=None,
                    help="ChokePoint frames root, to check that each boundary frame file exists")
    ap.add_argument("--boundary-tolerance", type=int, default=DEFAULT_BOUNDARY_TOLERANCE,
                    help=f"boundary difference, in frames, treated as a reading difference rather than a "
                         f"disagreement (default: {DEFAULT_BOUNDARY_TOLERANCE})")
    ap.add_argument("--force", action="store_true", help="replace an existing worksheet")
    ap.add_argument("--fail-on-conflict", action="store_true",
                    help="exit non-zero while any passage still needs a decision (for a check job); "
                         "boundary differences inside the tolerance do not count")
    args = ap.parse_args(argv)

    try:
        if args.boundary_tolerance < 0:
            raise ComparisonError(f"--boundary-tolerance must not be negative, got "
                                  f"{args.boundary_tolerance}")
        primary = read_rows(args.primary, "primary")
        blind = read_rows(args.blind, "blind")
        sample_ids = None if str(args.ids).lower() == "none" else read_sample_ids(args.ids)
        candidates = None
        if str(args.candidates).lower() != "none":
            candidates = {row["passage_id"]: row
                          for row in csv.DictReader(open(args.candidates, newline="",
                                                         encoding="utf-8"))}
        out_path = check_output_path(args.out, [("primary", args.primary), ("blind", args.blind)],
                                     force=args.force)
        rows, summary = compare_reviews(primary, blind, sample_ids,
                                        boundary_tolerance=args.boundary_tolerance,
                                        candidates=candidates, frames_root=args.frames)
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
