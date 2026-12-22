"""One shared validator for passage-inspection rows (IF-02), used by the annotation page and the composer.

The inspection page (`scripts/inspect_passages.py`) and the stream composer (`src/data/compose.py`) must accept
exactly the same rows, so both call `validate_passage_row()` here instead of repeating narrower checks:

- `usable` and `second_person` are the guide's yes/no enums (the labelling guide decision rules).
  `second_person = yes` is a *valid* label, not a rejected row: a crowded passage is kept and excluded from
  ordinary streams by the composer's documented stream policy, never dropped as invalid data.
- A usable passage needs both visible-frame boundaries, as integers, in order, inside the recording's own frame
  range, and (when a frame root is given) pointing at frame files that really exist. Ground-truth face spans are
  never substituted for a missing boundary.
- The submitted passage ID must be the one the selected candidate row describes.

Result shape: a list of `Problem(code, field, message)`; empty means the row may be saved and composed. Callers
never get a bare `False`, an unhandled exception for ordinary bad input, or a silently repaired row.
`message` keeps the wording the composer audit already reports, so saved evidence stays comparable.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

USABILITY_VALUES = ("yes", "no")      # row["usable"]
OVERLAP_VALUES = ("yes", "no")        # row["second_person"]: anyone else in view, anywhere in the filmstrip
BOUNDARY_FIELDS = ("first_visible_frame", "last_visible_frame")
FRAME_NAME = "{:08d}.jpg"             # ChokePoint frame files, as laid out under <frames_root>/<recording>/
# Where a composed event's visibility window came from (stream manifest `events[].window_source`).
INSPECTED_WINDOW_SOURCE = "inspected"              # human-checked first/last visible frame: the only official one
PROVISIONAL_WINDOW_SOURCE = "provisional_gt_span"  # ground-truth face span +- padding: diagnostic streams only


@dataclass(frozen=True)
class Problem:
    """One reason a row is invalid: a stable code, the offending field and a human message."""

    code: str
    field: str
    message: str

    def __str__(self):
        return self.message


def frame_path(frames_root, recording, frame_number):
    """Path of one recorded frame file (the layout the inspection page and the composer both read)."""
    return Path(frames_root) / str(recording) / FRAME_NAME.format(int(frame_number))


def _as_frame_number(raw):
    """(number, None) if raw is an integer frame number, else (None, reason) with 'missing' or 'not_integer'."""
    if raw is None:
        return None, "missing"
    if isinstance(raw, bool):           # True/False are ints in Python; they are not frame numbers
        return None, "not_integer"
    if isinstance(raw, int):
        return raw, None
    text = str(raw).strip()
    if not text:
        return None, "missing"
    try:
        return int(text), None
    except ValueError:
        return None, "not_integer"


def _recording_bounds(candidate):
    """(first, last) frame numbers of the recording, or None when the candidate row cannot supply them."""
    try:
        return int(candidate["recording_first_frame"]), int(candidate["recording_last_frame"])
    except (KeyError, TypeError, ValueError):
        return None


def validate_passage_row(row, candidate, frames_root=None, expect_passage_id=None):
    """Return the problems with one inspection row (empty list = valid, may be saved and composed).

    row:          the submitted/saved inspection fields (usable, second_person, first/last_visible_frame, ...).
    candidate:    the candidate passage row this inspection belongs to (passages_candidates_v1.csv).
    frames_root:  root holding <recording>/<frame>.jpg; when given, both boundaries must exist as files.
    expect_passage_id: passage ID the caller submitted; must match the candidate row.
    """
    problems = []

    def add(code, field, message):
        problems.append(Problem(code, field, message))

    if not isinstance(row, Mapping):
        add("row_not_a_mapping", "row", f"inspection row must be a mapping, got {type(row).__name__}")
        return problems
    if not isinstance(candidate, Mapping):
        add("candidate_not_a_mapping", "candidate",
            f"candidate passage row must be a mapping, got {type(candidate).__name__}")
        return problems

    candidate_id = candidate.get("passage_id")
    submitted_ids = {x for x in (expect_passage_id, row.get("passage_id")) if x is not None}
    for submitted in sorted(submitted_ids, key=str):
        if submitted != candidate_id:
            add("passage_id_mismatch", "passage_id",
                f"passage id {submitted!r} does not match the selected passage {candidate_id!r}")

    if row.get("usable") not in USABILITY_VALUES:
        add("usable_invalid", "usable", f"usable must be yes/no, got {row.get('usable')!r}")
    if row.get("second_person") not in OVERLAP_VALUES:
        add("second_person_invalid", "second_person",
            f"second_person must be yes/no, got {row.get('second_person')!r}")
    if row.get("usable") != "yes":
        return problems          # an unusable passage needs no visible-frame boundaries (guide, Task 1)

    bounds = _recording_bounds(candidate)
    if bounds is None:
        add("candidate_bounds_invalid", "candidate",
            f"candidate {candidate_id!r} has no integer recording_first_frame/recording_last_frame "
            f"({candidate.get('recording_first_frame')!r}..{candidate.get('recording_last_frame')!r})")
    values = {}
    for key in BOUNDARY_FIELDS:
        number, reason = _as_frame_number(row.get(key))
        if reason == "missing":
            add("boundary_missing", key, f"{key} missing")
            continue
        if reason == "not_integer":
            add("boundary_not_integer", key, f"{key} not an integer: {row.get(key)!r}")
            continue
        if bounds is not None and not bounds[0] <= number <= bounds[1]:
            add("boundary_out_of_range", key,
                f"{key} {number} outside the recording ({bounds[0]}-{bounds[1]})")
            continue
        values[key] = number
    if len(values) == 2 and values["first_visible_frame"] > values["last_visible_frame"]:
        add("boundary_order", "first_visible_frame",
            f"first {values['first_visible_frame']} is after last {values['last_visible_frame']}")
    if frames_root is not None:
        recording = candidate.get("recording")
        if not recording:
            add("candidate_recording_missing", "candidate",
                f"candidate {candidate_id!r} has no recording folder, so frame files cannot be checked")
        else:
            for key, number in values.items():
                path = frame_path(frames_root, recording, number)
                if not path.is_file():
                    add("frame_file_missing", key,
                        f"{key} {number} has no frame file ({recording}/{path.name})")
    return problems


def validate_inspection_rows(inspection, candidates, frames_root=None):
    """{passage_id: [Problem, ...]} for every invalid row of an inspection table (unknown IDs included)."""
    by_id = {}
    for c in candidates:
        if isinstance(c, Mapping) and c.get("passage_id") is not None:
            by_id[c["passage_id"]] = c
    bad = {}
    for pid, row in inspection.items():
        candidate = by_id.get(pid)
        if candidate is None:
            bad[pid] = [Problem("passage_id_unknown", "passage_id", "unknown passage id")]
            continue
        problems = validate_passage_row(row, candidate, frames_root=frames_root, expect_passage_id=pid)
        if problems:
            bad[pid] = problems
    return bad


def problem_messages(problems):
    """The human messages of a problem list, in order (the composer audit's reporting format)."""
    return [p.message for p in problems]
