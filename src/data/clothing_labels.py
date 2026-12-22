"""Blind clothing-label drafts keyed by subject, camera view and recording day.

Only human-accepted passage boundaries supply evidence frames. This module never
opens model output or invents labels; a draft remains unofficial until separate
human review and release (DATA-07).
"""
import csv
import datetime
import json
import os
from pathlib import Path

from data.passage_validation import validate_inspection_rows
from evaluation.policy import label_vocabulary
from evaluation.validate import blocking, validate_labels

KEY_FIELDS = ("subject_id", "view", "recording_day")
ATTRIBUTES = ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")
SCHEMA_VERSION = "description-schema-v1"


def _csv_rows(path, key):
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    for row in rows:
        value = row.get(key)
        if not value or value in seen:
            raise ValueError(f"{path}: missing or repeated {key} {value!r}")
        seen.add(value)
    return rows


def key_tuple(row):
    return tuple(row[field] for field in KEY_FIELDS)


def eligible_keys(candidates_path, inspection_path, frames_root):
    """Group usable, validated passages; never substitute face-GT boundaries."""
    candidates = _csv_rows(candidates_path, "passage_id")
    inspection = _csv_rows(inspection_path, "passage_id")
    by_candidate = {row["passage_id"]: row for row in candidates}
    bad = validate_inspection_rows({row["passage_id"]: row for row in inspection}, candidates,
                                   frames_root=frames_root)
    if bad:
        first = next(iter(sorted(bad)))
        raise ValueError(f"passage decisions are invalid ({len(bad)} row(s)); {first}: "
                         + "; ".join(p.message for p in bad[first]))
    grouped = {}
    for row in inspection:
        if row["usable"] != "yes":
            continue
        candidate = by_candidate[row["passage_id"]]
        key = (candidate["subject_id"],
               f"{candidate['portal']}{candidate['direction']}_C{candidate['camera']}",
               candidate["recording_day"])
        if not all(isinstance(value, str) and value.strip() for value in key):
            raise ValueError(f"{row['passage_id']}: subject, view and recording day are required")
        passage = {"passage_id": row["passage_id"], "recording": candidate["recording"],
                   "first_frame": int(row["first_visible_frame"]),
                   "last_frame": int(row["last_visible_frame"]),
                   "second_person": row["second_person"] == "yes"}
        grouped.setdefault(key, []).append(passage)
    result = []
    for key, passages in sorted(grouped.items()):
        result.append(dict(zip(KEY_FIELDS, key), passages=sorted(passages,
                                                                  key=lambda p: p["passage_id"])))
    return result


def validate_answer(key, attributes, evidence_by_field, note, frames_root):
    """Reject incomplete/out-of-schema answers and evidence outside approved passages."""
    problems = []
    vocab = label_vocabulary()
    if not isinstance(attributes, dict) or set(attributes) != set(ATTRIBUTES):
        problems.append("choose exactly one value for each of the five attributes")
    else:
        for field in ATTRIBUTES:
            if not isinstance(attributes[field], str) or attributes[field] not in vocab[field]:
                problems.append(f"{field}: {attributes[field]!r} is not an allowed value")
    if not isinstance(note, str):
        problems.append("note must be text")
    if isinstance(attributes, dict) and any(isinstance(value, str) and
                                            value in {"unknown", "not_visible"}
                                            for value in attributes.values()) and not str(note).strip():
        problems.append("explain unknown/not_visible decisions in the note")
    if not isinstance(evidence_by_field, dict) or set(evidence_by_field) != set(ATTRIBUTES):
        problems.append("provide evidence separately for all five attributes")
        evidence_by_field = {}
    allowed = {(p["passage_id"], p["recording"]): (p["first_frame"], p["last_frame"])
               for p in key["passages"]}
    for field in ATTRIBUTES:
        evidence = evidence_by_field.get(field)
        if not isinstance(evidence, list) or not evidence:
            problems.append(f"{field}: add at least one visible evidence frame")
            continue
        if len(evidence) > 20:
            problems.append(f"{field}: at most 20 evidence frames may be saved")
        seen = set()
        for item in evidence:
            if not isinstance(item, dict):
                problems.append(f"{field}: each evidence frame must be an object")
                continue
            identity = (item.get("passage_id"), item.get("recording"))
            frame = item.get("frame")
            if (not all(isinstance(value, str) for value in identity) or
                    identity not in allowed or not isinstance(frame, int) or isinstance(frame, bool)):
                problems.append(f"{field}: evidence {identity!r}/{frame!r} is not an approved passage frame")
                continue
            low, high = allowed[identity]
            if not low <= frame <= high:
                problems.append(f"{field}: evidence {identity!r}/{frame} is outside visible frames {low}-{high}")
                continue
            if identity + (frame,) in seen:
                problems.append(f"{field}: evidence {identity!r}/{frame} is repeated")
            seen.add(identity + (frame,))
            path = Path(frames_root) / identity[1] / f"{frame:08d}.jpg"
            if not path.is_file():
                problems.append(f"{field}: evidence frame is missing: {path}")
    return problems


def load_draft(path, keys, annotator, guide_version, frames_root):
    """Resume only this annotator's draft; never display another person's answers."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load label draft {path}: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("status") != "draft" or doc.get("key_fields") != list(KEY_FIELDS):
        raise ValueError(f"{path} is not a compatible draft; a released label file is never edited here")
    if doc.get("annotators") != [annotator] or doc.get("guide_version") != guide_version:
        raise ValueError(f"{path} belongs to another annotator or guide version; use a separate --out")
    problems, _ = validate_labels(doc, path)
    if blocking(problems):
        raise ValueError(f"{path} contains invalid labels: {blocking(problems)[0]['message']}")
    by_key = {key_tuple(key): key for key in keys}
    loaded = {}
    for row in doc["keys"]:
        identity = key_tuple(row)
        if identity not in by_key:
            raise ValueError(f"{path} has a key no longer backed by accepted passages: {identity}")
        if identity in loaded or row.get("annotator") != annotator:
            raise ValueError(f"{path} has a duplicate key or another annotator: {identity}")
        problems = validate_answer(by_key[identity], row.get("attributes"), row.get("evidence_by_field"),
                                   row.get("note"), frames_root)
        if problems:
            raise ValueError(f"{path} has invalid evidence for {identity}: {problems[0]}")
        loaded[identity] = row
    return loaded


def save_draft(path, rows, *, annotator, guide_version, eligible_count):
    """Atomic, evaluator-compatible draft; never mark it official automatically."""
    path = Path(path)
    doc = {"labels_version": f"draft-{annotator}-v1", "guide_version": guide_version,
           "schema_version": SCHEMA_VERSION, "status": "draft", "key_fields": list(KEY_FIELDS),
           "annotators": [annotator], "eligible_keys": eligible_count,
           "keys": [rows[key] for key in sorted(rows)]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(doc, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def make_row(key, attributes, evidence_by_field, note, annotator, now=None):
    evidence = list({(item["passage_id"], item["recording"], item["frame"]): item
                     for frames in evidence_by_field.values() for item in frames}.values())
    return {**{field: key[field] for field in KEY_FIELDS}, "attributes": attributes,
            "evidence": evidence, "evidence_by_field": evidence_by_field,
            "note": note, "annotator": annotator,
            "annotated_at": now or datetime.datetime.now(datetime.timezone.utc).isoformat()}
