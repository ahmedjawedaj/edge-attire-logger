"""Compose replay streams from ChokePoint passages (spec section 6.1).

One stream = one portal/direction + one fixed camera, test-split subjects only. Passages are separated by
empty-doorway gaps (that recording's own background frames, looped forward/backward), so the arrival rate is
controlled. Repeats: A->A uses another passage of the same subject on the same recording day (same clothing),
falling back to replaying the same passage (recorded); A->B->A is also inserted. Optional synthetic hard
negatives (brightness ramp, moving shadow; no person) are generated on the PC and labelled synthetic.

Passage windows come from the manual inspection (first/last visible frame, usable). Without inspection a
stream can only be built with --provisional (ground-truth face span +-1 s); provisional streams are diagnostic
and must never be tagged data-v1.

Output: data/manifests/streams/<stream_id>.json with frames [{t, path, sha256}], events (ground truth
entries) and every composition parameter. Paths are relative to the data root (EDGELOG_DATA_ROOT).
"""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from data.passage_validation import (INSPECTED_WINDOW_SOURCE, PROVISIONAL_WINDOW_SOURCE, problem_messages,
                                     validate_inspection_rows, validate_passage_row)

REPO = Path(__file__).resolve().parents[2]
FPS = 30
PROVISIONAL_PAD = 30  # frames each side of the ground-truth face span when uninspected


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CompositionError(Exception):
    """The inputs cannot form a valid official stream; nothing is written."""


def inspection_problems(row, candidate, frames_root=None):
    """Reasons an inspection row is not valid (empty list = valid), as messages.

    Thin adapter over the shared validator (src/data/passage_validation.py), which the annotation page calls
    with the same arguments: usable rows need both boundaries, in order, inside the recording and (with
    frames_root) backed by real frame files. Boundaries are never replaced by ground-truth face frames.
    """
    return problem_messages(validate_passage_row(row, candidate, frames_root=frames_root))


def audit_inspection(inspection, candidates, frames_root=None):
    """{passage_id: [problems]} for every invalid inspection row (unknown passage ids included)."""
    return {pid: problem_messages(problems)
            for pid, problems in validate_inspection_rows(inspection, candidates, frames_root).items()}


# Why a candidate passage is not used in an ordinary stream. These are stream-policy exclusions of valid
# labels, reported in the manifest, not invalid data: crowded passages belong to the separate crowded stress
# evaluation (spec 6.1), and uninspected passages may only be replayed in a diagnostic provisional stream.
EXCLUSION_REASONS = {
    "overlapping_subjects": "ground truth marks overlapping subjects (crowded stress stream, not an ordinary one)",
    "second_person": "inspection saw a second person (crowded stress stream, not an ordinary one)",
    "marked_unusable": "inspected and marked unusable",
    "invalid_inspection": "inspection row is invalid (blocks composition, never repaired with face frames)",
    "not_inspected": "not inspected yet (official streams need the manual passage check)",
    "not_stress_crowded": "single-person passage left out of the crowded stress stream",
}


def select_passages(portal_dir, camera, test_subjects, inspection, provisional,
                    candidates_path=None, frames_root=None, stress=False):
    """(passages, exclusions) for one portal/direction and camera.

    exclusions is an ordered list of {"passage_id", "reason", "detail"} so no candidate row disappears
    silently: the caller records why each one is not in the stream. Invalid inspection rows raise
    CompositionError (nothing is written) instead of being skipped.

    Ordinary mode (default): usable inspected single-person passages only; second_person and
    overlapping_subjects are excluded (they belong to DATA-09 crowded stress).

    Stress mode (--stress): usable inspected crowded passages only (second_person=yes and/or
    overlapping_subjects). Single-person passages are excluded as not_stress_crowded.
    """
    path = Path(candidates_path) if candidates_path else REPO / "data" / "manifests" / "passages_candidates_v1.csv"
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    bad = audit_inspection(inspection, rows, frames_root=frames_root)
    out, exclusions = [], []

    def exclude(passage_id, reason, detail=None):
        # Only the reason (and validation problems) are recorded; annotator notes stay in the inspection file.
        text = EXCLUSION_REASONS[reason]
        exclusions.append({"passage_id": passage_id, "reason": reason,
                           "detail": f"{text}: {detail}" if detail else text})

    for r in rows:
        if r["portal"] + r["direction"] != portal_dir or int(r["camera"]) != camera:
            continue
        if r["subject_id"] not in test_subjects:
            continue       # another split's subject: not a candidate for this stream at all
        crowded_gt = bool(r["overlapping_subjects"])
        ins = inspection.get(r["passage_id"])
        if not stress and crowded_gt:
            exclude(r["passage_id"], "overlapping_subjects")
            continue
        if ins:
            if r["passage_id"] in bad:
                exclude(r["passage_id"], "invalid_inspection", "; ".join(bad[r["passage_id"]]))
                continue   # reported below; never repaired with face frames
            if ins["usable"] != "yes":
                exclude(r["passage_id"], "marked_unusable")
                continue
            crowded_label = ins["second_person"] == "yes" or crowded_gt
            if stress:
                if not crowded_label:
                    exclude(r["passage_id"], "not_stress_crowded")
                    continue
            elif ins["second_person"] == "yes":
                exclude(r["passage_id"], "second_person")
                continue
            first, last = int(ins["first_visible_frame"]), int(ins["last_visible_frame"])
            source = INSPECTED_WINDOW_SOURCE
        elif provisional and not stress:
            first = max(int(r["recording_first_frame"]), int(r["gt_first_frame"]) - PROVISIONAL_PAD)
            last = min(int(r["recording_last_frame"]), int(r["gt_last_frame"]) + PROVISIONAL_PAD)
            source = PROVISIONAL_WINDOW_SOURCE
        else:
            exclude(r["passage_id"], "not_inspected")
            continue
        out.append({**r, "first": first, "last": last, "window_source": source})
    relevant_bad = {pid: v for pid, v in bad.items()
                    if pid.startswith(f"{portal_dir}_") and f"_C{camera}" in pid}
    if relevant_bad:
        lines = "\n  ".join(f"{pid}: {'; '.join(v)}" for pid, v in sorted(relevant_bad.items()))
        raise CompositionError(f"invalid inspection rows for {portal_dir} C{camera} (fix them in the passage page):\n  {lines}")
    return out, exclusions


def load_passages(portal_dir, camera, test_subjects, inspection, provisional,
                  candidates_path=None, frames_root=None, stress=False):
    """The usable passages only (compatibility wrapper around select_passages)."""
    return select_passages(portal_dir, camera, test_subjects, inspection, provisional,
                           candidates_path=candidates_path, frames_root=frames_root, stress=stress)[0]


def frames_of(rec_dir, first, last):
    """All frame names first..last; a missing frame is an error (passages are never silently shortened)."""
    names = [f"{n:08d}.jpg" for n in range(first, last + 1)]
    missing = [n for n in names if not (rec_dir / n).is_file()]
    if missing:
        raise CompositionError(f"{rec_dir.name}: {len(missing)} frame(s) missing in {first}-{last}, e.g. {missing[:3]}")
    if not names:
        raise CompositionError(f"{rec_dir.name}: empty passage {first}-{last}")
    return names


def background_frames(rec_dir):
    listing = rec_dir / "bg_img.txt"
    if not listing.exists():
        raise CompositionError(f"{rec_dir.name}: no bg_img.txt (background frame list)")
    names = [x.strip() for x in listing.read_text().splitlines() if x.strip()]
    missing = [n for n in names if not (rec_dir / n).is_file()]
    if missing or not names:
        raise CompositionError(f"{rec_dir.name}: background frames missing ({len(missing)} of {len(names)})")
    return names + names[-2:0:-1]  # forward then backward: a seamless loop without a visible jump


def make_hard_negative(rec_dir, bg_names, kind, out_dir, n_frames, rng):
    """Synthetic no-person segment from background frames (needs Pillow). Returns relative frame names."""
    from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
    out_dir.mkdir(parents=True, exist_ok=True)
    names = []
    for i in range(n_frames):
        img = Image.open(rec_dir / bg_names[i % len(bg_names)]).convert("RGB")
        phase = i / max(1, n_frames - 1)
        if kind == "brightness_ramp":  # lights dim to 45 % and come back
            factor = 1.0 - 0.55 * (1 - abs(2 * phase - 1))
            img = ImageEnhance.Brightness(img).enhance(factor)
        elif kind == "moving_shadow":  # a soft dark blob crossing the doorway, no person
            overlay = Image.new("L", img.size, 0)
            x = int(-200 + phase * (img.width + 400))
            ImageDraw.Draw(overlay).ellipse([x - 120, 250, x + 120, 600], fill=110)
            overlay = overlay.filter(ImageFilter.GaussianBlur(45))  # soft edge, like a real shadow
            img = Image.composite(Image.new("RGB", img.size, (0, 0, 0)), img, overlay)
        name = f"{kind}_{i:05d}.jpg"
        img.save(out_dir / name, quality=92)
        names.append(name)
    return names


def compose(args):
    rng = random.Random(args.seed)
    data_root = Path(args.data_root)
    frames_rel = Path("chokepoint") / "frames"
    split = json.loads(Path(args.split).read_text())
    test_subjects = set(split["test_subjects"])
    inspection = {}
    ins_arg = getattr(args, "inspection", None)
    ins_path = Path(ins_arg) if ins_arg else (REPO / "data" / "manifests" / "passages_inspection_v1.csv")
    if ins_path.exists():
        with open(ins_path, newline="") as f:
            inspection = {r["passage_id"]: r for r in csv.DictReader(f)}
    stress = bool(getattr(args, "stress", False))
    if stress and args.provisional:
        raise SystemExit("NOT WRITTEN: --stress cannot be combined with --provisional")
    passages, exclusions = select_passages(args.portal_dir, args.camera, test_subjects, inspection,
                                           args.provisional, frames_root=data_root / frames_rel,
                                           stress=stress)
    excluded_counts = {}
    for x in exclusions:
        excluded_counts[x["reason"]] = excluded_counts.get(x["reason"], 0) + 1
    if not passages:
        raise SystemExit(
            ("no usable crowded passages for --stress (need inspected second_person=yes or overlapping_subjects); "
             if stress else
             "no usable passages (inspect them first, or use --provisional for a diagnostic stream); ")
            + f"excluded candidates: {excluded_counts or 'none'}")
    by_subject_day = {}
    for p in passages:
        by_subject_day.setdefault((p["subject_id"], p["recording_day"]), []).append(p)

    frames, events, segments = [], [], []
    t_frame = 0

    def add(rel_paths, kind, meta=None):
        nonlocal t_frame
        start = t_frame
        for rel in rel_paths:
            frames.append({"t": round(t_frame / FPS, 4), "path": str(rel).replace("\\", "/")})
            t_frame += 1
        segments.append({"kind": kind, "t_start": round(start / FPS, 3), "t_end": round(t_frame / FPS, 3), **(meta or {})})
        return start / FPS, t_frame / FPS

    def add_gap(rec, seconds):
        bg = background_frames(data_root / frames_rel / rec)
        n = int(seconds * FPS)
        add([frames_rel / rec / bg[i % len(bg)] for i in range(n)], "gap_background", {"recording": rec})

    def add_passage(p, label):
        names = frames_of(data_root / frames_rel / p["recording"], p["first"], p["last"])
        entry, exit_ = add([frames_rel / p["recording"] / n for n in names], "passage",
                           {"passage_id": p["passage_id"], "subject_id": p["subject_id"]})
        events.append({"event_id": f"e{len(events):03d}", "subject_id": p["subject_id"], "passage_id": p["passage_id"],
                       "recording_day": p["recording_day"], "entry_t": round(entry, 3), "exit_t": round(exit_, 3),
                       "pattern": label, "window_source": p["window_source"]})

    order = passages[:]
    rng.shuffle(order)
    target_s = args.duration_min * 60
    i = 0
    while t_frame / FPS < target_s and i < len(order):
        p = order[i]
        i += 1
        add_gap(p["recording"], rng.uniform(args.gap_min, args.gap_max))
        add_passage(p, "crowded" if stress else "single")
        roll = rng.random()
        same = [q for q in by_subject_day[(p["subject_id"], p["recording_day"])] if q is not p]
        # Ordinary streams may insert A→A / A→B→A repeats. Stress streams keep one crowded event
        # per selected passage so overlap semantics stay explicit (DATA-09).
        if not stress and roll < args.repeat_aa:  # A -> A (same clothing)
            q = rng.choice(same) if same else p
            add_gap(q["recording"], rng.uniform(args.gap_min, args.gap_max))
            add_passage(q, "A->A" if same else "A->A (same passage replayed)")
        elif not stress and roll < args.repeat_aa + args.repeat_aba and same:  # A -> B -> A
            others = [q for q in passages if q["subject_id"] != p["subject_id"]]
            b = rng.choice(others)
            add_gap(b["recording"], rng.uniform(args.gap_min, args.gap_max))
            add_passage(b, "A->B->A (B)")
            a2 = rng.choice(same)
            add_gap(a2["recording"], rng.uniform(args.gap_min, args.gap_max))
            add_passage(a2, "A->B->A (second A)")
        if (not stress) and args.hard_negatives and len(events) % 6 == 3:
            kind = rng.choice(["brightness_ramp", "moving_shadow"])
            rec = p["recording"]
            syn_dir = Path("synthetic") / args.stream_id / kind / f"{len(segments):03d}"
            names = make_hard_negative(data_root / frames_rel / rec, background_frames(data_root / frames_rel / rec),
                                       kind, data_root / syn_dir, int(5 * FPS), rng)
            add([syn_dir / n for n in names], "hard_negative_synthetic", {"type": kind, "recording": rec})
    add_gap(order[(i - 1) % len(order)]["recording"], rng.uniform(args.gap_min, args.gap_max))

    ts = [f["t"] for f in frames]
    if not frames or any(b <= a for a, b in zip(ts, ts[1:])):
        raise CompositionError("composed timestamps are empty or not strictly increasing")
    for e in events:
        if not 0 <= e["entry_t"] < e["exit_t"] <= ts[-1] + 1 / FPS:
            raise CompositionError(f"event {e['event_id']} has an invalid window {e['entry_t']}..{e['exit_t']}")
    for f in frames:
        f["sha256"] = sha256_file(data_root / f["path"])
    provisional_events = any(e["window_source"] != INSPECTED_WINDOW_SOURCE for e in events)
    if stress:
        purpose = "crowded stress evaluation stream (DATA-09; keep scores separate from ordinary)"
        stream_class = "crowded_stress"
    elif provisional_events:
        purpose = "DIAGNOSTIC provisional stream (uninspected passages)"
        stream_class = "diagnostic"
    else:
        purpose = "evaluation stream"
        stream_class = "ordinary"
    stream = {
        "stream_id": args.stream_id,
        "purpose": purpose,
        "stream_class": stream_class,
        # Until every visible person is listed per frame (DATA-09 phase 2, see the labelling guide), count is not exact.
        "people_count_exact": False if stress else True,
        "dataset": "ChokePoint (CC BY-NC 4.0, cite Wong et al. CVPRW 2011)",
        "portal_direction": args.portal_dir, "camera": f"C{args.camera}", "fps": FPS, "width": 800, "height": 600,
        "duration_s": round(t_frame / FPS, 3), "n_events": len(events),
        "composition": {"seed": args.seed, "split": split["split_id"], "split_sha256": sha256_file(args.split),
                        "gap_s": [args.gap_min, args.gap_max], "repeat_aa": args.repeat_aa,
                        "repeat_aba": args.repeat_aba, "hard_negatives": args.hard_negatives,
                        "stress": stress,
                        "inspection_file_sha256": sha256_file(ins_path) if ins_path.exists() else None,
                        "passages_file_sha256": sha256_file(REPO / "data" / "manifests" / "passages_candidates_v1.csv"),
                        "n_passages_used": len(passages), "excluded_counts": excluded_counts,
                        "excluded_passages": exclusions},
        "events": events, "segments": segments, "frames": frames,
    }
    out = REPO / "data" / "manifests" / "streams" / f"{args.stream_id}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stream, indent=1))
    patterns = {}
    for e in events:
        patterns[e["pattern"]] = patterns.get(e["pattern"], 0) + 1
    print(f"{args.stream_id}: {stream['duration_s'] / 60:.1f} min, {len(frames)} frames, {len(events)} entry events "
          f"{patterns}, {sum(1 for s in segments if s['kind'] == 'hard_negative_synthetic')} hard negatives -> {out}")
    print(f"  {len(passages)} passage(s) used; excluded candidates: {excluded_counts or 'none'} "
          f"(listed in composition.excluded_passages)")
    return stream


def audit_main():
    """python -m data.compose --audit : list invalid inspection rows and the label tally (exit 1 if any invalid)."""
    ins_path = REPO / "data" / "manifests" / "passages_inspection_v1.csv"
    inspection = {}
    if ins_path.exists():
        with open(ins_path, newline="") as f:
            inspection = {r["passage_id"]: r for r in csv.DictReader(f)}
    with open(REPO / "data" / "manifests" / "passages_candidates_v1.csv", newline="") as f:
        candidates = list(csv.DictReader(f))
    bad = audit_inspection(inspection, candidates)
    print(f"{len(inspection)} inspection rows, {len(bad)} invalid")
    for pid, problems in sorted(bad.items()):
        print(f"  {pid}: {'; '.join(problems)}")
    # Valid labels that an ordinary stream still leaves out are counted here, so they are visible rather than
    # silently dropped during composition (crowded passages belong to the separate crowded stress stream).
    tally = {"usable_single_person": 0, "usable_second_person": 0, "unusable": 0, "invalid": len(bad)}
    for pid, row in inspection.items():
        if pid in bad:
            continue
        if row.get("usable") != "yes":
            tally["unusable"] += 1
        elif row.get("second_person") == "yes":
            tally["usable_second_person"] += 1
        else:
            tally["usable_single_person"] += 1
    print(f"  labels: {tally}")
    raise SystemExit(1 if bad else 0)


def main():
    import sys
    if "--audit" in sys.argv:
        return audit_main()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stream-id", required=True)
    ap.add_argument("--portal-dir", required=True, help="P1E, P1L, P2E or P2L")
    ap.add_argument("--camera", type=int, required=True)
    ap.add_argument("--split", default=str(REPO / "data" / "manifests" / "split_v1.json"))
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--duration-min", type=float, default=12)
    ap.add_argument("--gap-min", type=float, default=20)
    ap.add_argument("--gap-max", type=float, default=60)
    ap.add_argument("--repeat-aa", type=float, default=0.2)
    ap.add_argument("--repeat-aba", type=float, default=0.1)
    ap.add_argument("--hard-negatives", action="store_true")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--inspection", default=None,
                    help="passage inspection CSV (default: data/manifests/passages_inspection_v1.csv)")
    ap.add_argument("--provisional", action="store_true", help="allow uninspected passages (diagnostic only)")
    ap.add_argument("--stress", action="store_true",
                    help="DATA-09 crowded stress: use inspected second_person/overlapping passages only")
    args = ap.parse_args()
    try:
        compose(args)
    except CompositionError as exc:
        raise SystemExit(f"NOT WRITTEN: {exc}")


if __name__ == "__main__":
    main()
