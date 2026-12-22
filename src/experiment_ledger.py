"""OPT-01 experiment ledger (IF-10): parent chain, metrics, keep/discard.

The ledger is the only place that records accepted vs discarded optimization trials.
B0 stays immutable under configs/b0_teacher.yaml; optimized configs live under
configs/optimized/ and must never weaken validate_b0().
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = REPO / "experiments" / "ledger.json"

REQUIRED_ENTRY_KEYS = {
    "entry_id",
    "kind",
    "status",
    "parent_entry_id",
    "config_path",
    "config_id",
    "measured_deficiency",
    "exact_change",
    "host_class",
    "replay_speed",
    "cold_or_warm",
    "evidence",
    "metrics_summary",
    "keep_discard_reason",
    "recorded_at",
}
ALLOWED_KINDS = {"baseline", "optimization", "quantization", "compression", "discarded_probe"}
ALLOWED_STATUS = {"accepted", "discarded", "blocked", "scaffold"}
ALLOWED_HOST = {"pi", "host", "mock", "mixed"}


class LedgerError(Exception):
    pass


def load_ledger(path=None):
    path = Path(path) if path else DEFAULT_LEDGER
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise LedgerError(f"{path}: not a mapping")
    return data


def validate_ledger(data, repo=None):
    """Return a list of structural problems (empty = OK)."""
    repo = Path(repo) if repo else REPO
    e = []
    if data.get("schema_version") != "1.0.0":
        e.append("schema_version must be '1.0.0'")
    if data.get("ledger_id") != "EDGELOG-EXPERIMENT-LEDGER":
        e.append("ledger_id must be 'EDGELOG-EXPERIMENT-LEDGER'")
    entries = data.get("entries")
    if not isinstance(entries, list) or not entries:
        e.append("entries must be a non-empty list")
        return e

    by_id = {}
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            e.append(f"entries[{i}] must be a mapping")
            continue
        missing = REQUIRED_ENTRY_KEYS - set(entry)
        if missing:
            e.append(f"entries[{i}] missing keys: {sorted(missing)}")
        eid = entry.get("entry_id")
        if not eid:
            continue
        if eid in by_id:
            e.append(f"duplicate entry_id {eid}")
        by_id[eid] = entry
        if entry.get("kind") not in ALLOWED_KINDS:
            e.append(f"{eid}: kind must be one of {sorted(ALLOWED_KINDS)}")
        if entry.get("status") not in ALLOWED_STATUS:
            e.append(f"{eid}: status must be one of {sorted(ALLOWED_STATUS)}")
        if entry.get("host_class") not in ALLOWED_HOST:
            e.append(f"{eid}: host_class must be one of {sorted(ALLOWED_HOST)}")
        cfg_path = entry.get("config_path")
        if cfg_path and not (repo / cfg_path).is_file():
            e.append(f"{eid}: config_path missing on disk: {cfg_path}")
        evidence = entry.get("evidence") or {}
        if not isinstance(evidence, dict):
            e.append(f"{eid}: evidence must be a mapping")
        else:
            for key, rel in evidence.items():
                if isinstance(rel, str) and rel.endswith((".md", ".json", ".jsonl", ".csv", ".txt", ".yaml")):
                    if not (repo / rel).is_file():
                        e.append(f"{eid}: evidence.{key} missing on disk: {rel}")

    tip = data.get("accepted_tip")
    if tip not in by_id:
        e.append(f"accepted_tip {tip!r} is not an entry_id")
    elif by_id[tip].get("status") != "accepted":
        e.append(f"accepted_tip {tip} must have status=accepted")

    # Parent chain: every non-root entry points at a known parent; no cycles.
    for eid, entry in by_id.items():
        parent = entry.get("parent_entry_id")
        if parent is None:
            if entry.get("kind") != "baseline":
                e.append(f"{eid}: only baseline may have parent_entry_id=null")
            continue
        if parent not in by_id:
            e.append(f"{eid}: parent_entry_id {parent} not in ledger")
            continue
        seen = {eid}
        cur = parent
        while cur is not None:
            if cur in seen:
                e.append(f"{eid}: parent cycle involving {cur}")
                break
            seen.add(cur)
            cur = by_id[cur].get("parent_entry_id")
    return e


def accepted_chain(data, tip=None):
    """Return accepted ancestors from tip back to baseline (tip first)."""
    by_id = {x["entry_id"]: x for x in data["entries"]}
    cur = tip or data["accepted_tip"]
    chain = []
    seen = set()
    while cur is not None:
        if cur in seen:
            raise LedgerError(f"cycle at {cur}")
        seen.add(cur)
        entry = by_id[cur]
        if entry["status"] == "accepted":
            chain.append(entry)
        cur = entry.get("parent_entry_id")
    return chain
