"""Candidate passages from the ChokePoint ground truth (spec section 6.1, step 2).

The ground truth labels only the nearest face per frame (subject id + eye positions). A passage is a run
of labelled frames of one subject in one recording with no gap longer than GAP_FRAMES. These are
*candidates*: the first/last frame where the person is actually visible (body, not just face), a second
person, and usability are decided in the manual passage inspection.

Recordings: one ground-truth file per <sequence>_<camera>[.<part>]; Portal 2 has two parts recorded on
different days (.1 = 2010-05-14, .2 = 2010-05-31), Portal 1 one (2010-04-16). Clothing may differ between days.

Usage: python -m data.chokepoint_index --gt D:/EdgeLog_data/chokepoint/groundtruth/groundtruth \
           --out data/manifests/passages_candidates_v1.csv
"""
import argparse
import csv
import re
import xml.etree.ElementTree as ET
from pathlib import Path

GAP_FRAMES = 30  # a subject unseen for more than 1 s starts a new passage
DAYS = {"P1": {"": "2010-04-16"}, "P2": {"1": "2010-05-14", "2": "2010-05-31"}}
NAME_RE = re.compile(r"^(P(\d)([EL]))_S(\d)_C(\d)(?:\.(\d))?$")


def parse_recording(xml_path):
    """Return (labelled_frames: {frame: [subject ids]}, first_frame, last_frame) for one ground-truth file."""
    root = ET.parse(xml_path).getroot()
    frames, numbers = {}, []
    for fr in root.findall("frame"):
        n = int(fr.get("number"))
        numbers.append(n)
        ids = [p.get("id") for p in fr.findall("person")]
        if ids:
            frames[n] = ids
    return frames, min(numbers), max(numbers)


def passages_for(xml_path):
    stem = Path(xml_path).name[:-len(".xml")]
    m = NAME_RE.match(stem)
    if not m:
        raise ValueError(f"unexpected ground-truth name {stem}")
    seq_type, portal, direction, session, camera, part = m.groups()
    part = part or ""
    frames, first, last = parse_recording(xml_path)
    # Flatten to (frame, subject) and group into passages per subject with a gap tolerance.
    events = sorted((n, sid) for n, ids in frames.items() for sid in ids)
    open_runs, done = {}, []
    for n, sid in events:
        run = open_runs.get(sid)
        if run and n - run["last"] <= GAP_FRAMES:
            run["last"], run["n"] = n, run["n"] + 1
        else:
            if run:
                done.append(run)
            open_runs[sid] = {"subject": sid, "first": n, "last": n, "n": 1}
    done += open_runs.values()
    done.sort(key=lambda r: r["first"])
    rows, prev_last = [], None
    for i, r in enumerate(done):
        overlap = [o["subject"] for o in done if o is not r and o["first"] <= r["last"] and o["last"] >= r["first"]]
        rows.append({
            "passage_id": f"{stem}#{i:03d}", "recording": stem, "sequence": f"{seq_type}_S{session}",
            "portal": f"P{portal}", "direction": direction, "session": int(session), "camera": int(camera),
            "part": part, "recording_day": DAYS[f"P{portal}"].get(part, ""),
            "subject_id": r["subject"], "gt_first_frame": r["first"], "gt_last_frame": r["last"],
            "gt_labelled_frames": r["n"], "gt_span_s": round((r["last"] - r["first"] + 1) / 30, 2),
            "gap_from_previous_s": "" if prev_last is None else round((r["first"] - prev_last) / 30, 2),
            "overlapping_subjects": ";".join(overlap),
            "recording_first_frame": first, "recording_last_frame": last,
        })
        prev_last = r["last"]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", required=True, type=Path, help="folder with the ground-truth XML files")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    rows = []
    for xml_path in sorted(args.gt.glob("*.xml")):
        rows += passages_for(xml_path)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} candidate passages from {len(list(args.gt.glob('*.xml')))} recordings -> {args.out}")


if __name__ == "__main__":
    main()
