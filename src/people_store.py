"""SQLite people store — dual-write with people.json.

Keeps person cards, frame paths, and descriptions durable across restarts.
JSON remains the dashboard source of truth for list_people_cards; SQLite
mirrors the same writes for query / re-id gallery reload.

Default DB: <out_dir>/edgelog_people.sqlite3
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
  person_id   TEXT PRIMARY KEY,
  signature   TEXT NOT NULL DEFAULT '[]',
  description TEXT NOT NULL DEFAULT '',
  first_seen  TEXT,
  last_seen   TEXT,
  embedding   TEXT,
  n_frames    INTEGER NOT NULL DEFAULT 0,
  n_vlm_frames INTEGER NOT NULL DEFAULT 0,
  updated_at  REAL NOT NULL,
  last_vlm_json TEXT
);

CREATE TABLE IF NOT EXISTS observations (
  id            INTEGER PRIMARY KEY AUTOINCREMENT,
  person_id     TEXT NOT NULL,
  frame_rel     TEXT NOT NULL,
  description   TEXT NOT NULL DEFAULT '',
  passed_to_vlm INTEGER NOT NULL DEFAULT 0,
  created_at    TEXT,
  metrics_json  TEXT,
  FOREIGN KEY (person_id) REFERENCES people(person_id)
);

CREATE INDEX IF NOT EXISTS idx_obs_person ON observations(person_id);
CREATE INDEX IF NOT EXISTS idx_people_last ON people(last_seen);
"""


def db_path(out_dir: Path) -> Path:
    return Path(out_dir) / "edgelog_people.sqlite3"


def _migrate(conn: sqlite3.Connection) -> None:
    cols_people = {r[1] for r in conn.execute("PRAGMA table_info(people)").fetchall()}
    if "last_vlm_json" not in cols_people:
        conn.execute("ALTER TABLE people ADD COLUMN last_vlm_json TEXT")
    cols_obs = {r[1] for r in conn.execute("PRAGMA table_info(observations)").fetchall()}
    if "metrics_json" not in cols_obs:
        conn.execute("ALTER TABLE observations ADD COLUMN metrics_json TEXT")


def connect(out_dir: Path) -> sqlite3.Connection:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path(out)), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    _migrate(conn)
    conn.commit()
    return conn


def upsert_person(
    out_dir: Path,
    *,
    person_id: str,
    description: str,
    signature: list[str] | None = None,
    first_seen: str | None = None,
    last_seen: str | None = None,
    embedding: list[float] | None = None,
    frame_rels: list[str] | None = None,
    vlm_frame_rels: list[str] | None = None,
    passed_to_vlm: bool = True,
    vlm_metrics: dict[str, Any] | None = None,
) -> None:
    """Insert/update person row and append observation rows for new frames."""
    conn = connect(out_dir)
    try:
        now = time.time()
        sig_json = json.dumps(list(signature or []))
        emb_json = json.dumps(list(embedding)) if embedding is not None else None
        metrics_json = json.dumps(vlm_metrics) if vlm_metrics else None
        frames = list(frame_rels or [])
        vlm_frames = list(vlm_frame_rels or [])
        row = conn.execute(
            "SELECT person_id, first_seen, n_frames, n_vlm_frames FROM people WHERE person_id = ?",
            (person_id,),
        ).fetchone()
        if row is None:
            conn.execute(
                """
                INSERT INTO people (
                  person_id, signature, description, first_seen, last_seen,
                  embedding, n_frames, n_vlm_frames, updated_at, last_vlm_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    sig_json,
                    description or "",
                    first_seen,
                    last_seen or first_seen,
                    emb_json,
                    len(frames),
                    len(vlm_frames),
                    now,
                    metrics_json,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE people SET
                  signature = ?,
                  description = ?,
                  last_seen = COALESCE(?, last_seen),
                  first_seen = COALESCE(first_seen, ?),
                  embedding = COALESCE(?, embedding),
                  n_frames = ?,
                  n_vlm_frames = ?,
                  updated_at = ?,
                  last_vlm_json = COALESCE(?, last_vlm_json)
                WHERE person_id = ?
                """,
                (
                    sig_json,
                    description or "",
                    last_seen,
                    first_seen,
                    emb_json,
                    max(int(row["n_frames"] or 0), len(frames)),
                    max(int(row["n_vlm_frames"] or 0), len(vlm_frames)),
                    now,
                    metrics_json,
                    person_id,
                ),
            )
        # Append only frames not already logged for this person
        existing = {
            r["frame_rel"]
            for r in conn.execute(
                "SELECT frame_rel FROM observations WHERE person_id = ?", (person_id,)
            ).fetchall()
        }
        for rel in frames:
            if rel in existing:
                continue
            is_vlm = 1 if (passed_to_vlm and (not vlm_frames or rel in vlm_frames)) else 0
            conn.execute(
                """
                INSERT INTO observations (
                  person_id, frame_rel, description, passed_to_vlm, created_at, metrics_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    rel,
                    description or "",
                    is_vlm,
                    last_seen or first_seen,
                    metrics_json,
                ),
            )
        # Always record a metrics observation when we have VLM stats but no new frame path
        if metrics_json and not frames:
            conn.execute(
                """
                INSERT INTO observations (
                  person_id, frame_rel, description, passed_to_vlm, created_at, metrics_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    person_id,
                    f"vlm_call/{last_seen or first_seen or now}",
                    description or "",
                    1 if passed_to_vlm else 0,
                    last_seen or first_seen,
                    metrics_json,
                ),
            )
        conn.commit()
    finally:
        conn.close()


def sync_person_from_index_row(
    out_dir: Path,
    person_id: str,
    row: dict[str, Any],
    *,
    new_frame_rels: list[str] | None = None,
    passed_to_vlm: bool = True,
    embedding: list[float] | None = None,
) -> None:
    """Mirror one people.json person dict into SQLite (dual-write helper)."""
    frames = list(row.get("frames") or [])
    vlm_frames = list(row.get("vlm_frames") or [])
    # Prefer newly added frames for observation insert; full list for counts
    obs_frames = list(new_frame_rels) if new_frame_rels is not None else frames
    upsert_person(
        out_dir,
        person_id=person_id,
        description=str(row.get("description") or ""),
        signature=list(row.get("signature") or []),
        first_seen=row.get("first_seen"),
        last_seen=row.get("last_seen"),
        embedding=embedding,
        frame_rels=obs_frames if new_frame_rels is not None else frames,
        vlm_frame_rels=vlm_frames,
        passed_to_vlm=passed_to_vlm,
    )
    # Keep n_frames accurate from full JSON lists
    conn = connect(out_dir)
    try:
        conn.execute(
            "UPDATE people SET n_frames = ?, n_vlm_frames = ?, updated_at = ? WHERE person_id = ?",
            (len(frames), len(vlm_frames), time.time(), person_id),
        )
        conn.commit()
    finally:
        conn.close()


def import_people_json(out_dir: Path) -> int:
    """One-shot: copy existing people.json into SQLite if present. Returns people count."""
    path = Path(out_dir) / "people.json"
    if not path.is_file():
        return 0
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    people = data.get("people") or {}
    n = 0
    for pid, row in people.items():
        sync_person_from_index_row(
            out_dir,
            str(pid),
            row if isinstance(row, dict) else {},
            new_frame_rels=list((row or {}).get("frames") or []),
            passed_to_vlm=True,
        )
        n += 1
    return n


def list_people(out_dir: Path) -> list[dict[str, Any]]:
    conn = connect(out_dir)
    try:
        rows = conn.execute(
            "SELECT * FROM people ORDER BY last_seen DESC, person_id"
        ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "person_id": r["person_id"],
                    "description": r["description"],
                    "signature": json.loads(r["signature"] or "[]"),
                    "first_seen": r["first_seen"],
                    "last_seen": r["last_seen"],
                    "embedding": json.loads(r["embedding"]) if r["embedding"] else None,
                    "n_frames": r["n_frames"],
                    "n_vlm_frames": r["n_vlm_frames"],
                }
            )
        return out
    finally:
        conn.close()


def list_observations(out_dir: Path, person_id: str | None = None) -> list[dict[str, Any]]:
    conn = connect(out_dir)
    try:
        if person_id:
            rows = conn.execute(
                "SELECT * FROM observations WHERE person_id = ? ORDER BY id",
                (person_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM observations ORDER BY id").fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
