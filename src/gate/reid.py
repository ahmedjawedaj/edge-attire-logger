"""Re-identification store — re-identification rule R2 + strategy B + demo TTL window.

R2: A→B→A ⇒ at most one VLM call per distinct visit cycle identity;
returning A reuses the existing person card and must NOT call the VLM again
while the reuse window is open and clothing has not changed.

Demo policy (classmate-style Part A/B):
  - Same person within ``reuse_ttl_s`` (default 20 min, clamp 1–20 min) and
    same clothing signature → ``reuse_no_vlm`` ("already available").
  - Same person but clothing signature changed → ``reuse_needs_vlm`` (new description).
  - Same person after TTL expires → ``reuse_needs_vlm`` (re-describe).

Strategy B: primary key = track continuity; secondary = visual embedding match;
clothing signature is weak evidence for merge, strong evidence for *change*.

Gallery can be warm-started from SQLite (people_store) across process restarts.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# Demo window: 1–20 minutes (seconds).
REUSE_TTL_MIN_S = 60.0
REUSE_TTL_MAX_S = 20 * 60.0
DEFAULT_REUSE_TTL_S = REUSE_TTL_MAX_S


def clamp_reuse_ttl_s(seconds: float) -> float:
    return max(REUSE_TTL_MIN_S, min(REUSE_TTL_MAX_S, float(seconds)))


def crop_embedding(jpeg_or_rgb_hist: list[float] | bytes, *, bins_hsv: int = 24, bins_rgb: int = 16) -> list[float]:
    """Stronger appearance vector: HSV hist + RGB hist, L2-normalized. No torch."""
    if isinstance(jpeg_or_rgb_hist, list):
        return list(jpeg_or_rgb_hist)
    from io import BytesIO

    from PIL import Image

    img = Image.open(BytesIO(jpeg_or_rgb_hist)).convert("RGB")
    img = img.resize((64, 128))
    hist: list[float] = []

    def _hist(im, bins: int) -> None:
        for ch in range(3):
            channel = list(im.getdata(ch))
            counts = [0] * bins
            for v in channel:
                counts[min(bins - 1, int(v) * bins // 256)] += 1
            hist.extend(float(c) for c in counts)

    _hist(img.convert("HSV"), bins_hsv)
    _hist(img, bins_rgb)
    n = math.sqrt(sum(x * x for x in hist)) or 1.0
    return [x / n for x in hist]


def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


@dataclass
class PersonIdentity:
    person_id: str  # dashboard P#
    embedding: list[float] = field(default_factory=list)
    clothing_sig: tuple[str, ...] | None = None
    described: bool = False
    n_sightings: int = 0
    n_reuse_hits: int = 0
    last_track_id: int | None = None
    subject_gt: str | None = None  # optional ChokePoint subject id for eval
    described_at_wall: float | None = None  # time.time() of last VLM describe
    last_action: str | None = None  # last decide action for dashboard


@dataclass
class ReIdDecision:
    action: str  # "new" | "reuse_no_vlm" | "reuse_needs_vlm"
    person_id: str | None
    reason: str
    similarity: float | None = None
    age_s: float | None = None  # seconds since last describe (if known)


@dataclass
class IdentityStore:
    """Maps tracks → stable person cards under R2 + TTL/clothing-change."""

    # Slightly stricter than 0.82 to reduce false merges when gallery is large
    embed_threshold: float = 0.85
    clothing_boost: float = 0.04  # weak only (merge aid)
    reuse_ttl_s: float = DEFAULT_REUSE_TTL_S
    clothing_change_force_vlm: bool = True
    _next: int = 1
    people: dict[str, PersonIdentity] = field(default_factory=dict)
    track_to_person: dict[int, str] = field(default_factory=dict)
    # eval counters
    n_reuse_no_vlm: int = 0
    n_reuse_needs_vlm: int = 0
    n_new: int = 0
    n_embed_match: int = 0
    n_clothing_changed: int = 0
    n_ttl_expired: int = 0
    n_loaded_from_db: int = 0

    def __post_init__(self) -> None:
        self.reuse_ttl_s = clamp_reuse_ttl_s(self.reuse_ttl_s)

    def bind_track(self, track_id: int, person_id: str) -> None:
        self.track_to_person[int(track_id)] = person_id
        p = self.people.get(person_id)
        if p:
            p.last_track_id = int(track_id)

    def allocate_person_id(self) -> str:
        pid = f"P{self._next}"
        self._next += 1
        return pid

    def load_gallery_from_sqlite(self, out_dir: Path | str) -> int:
        """Warm-start described people + embeddings from edgelog_people.sqlite3."""
        try:
            from people_store import list_people
        except ImportError:
            return 0
        loaded = 0
        now = time.time()
        for row in list_people(Path(out_dir)):
            pid = str(row.get("person_id") or "")
            if not pid:
                continue
            emb = row.get("embedding")
            if not isinstance(emb, list) or not emb:
                continue
            sig = row.get("signature")
            clothing = tuple(str(x) for x in sig) if isinstance(sig, list) and sig else None
            # Prefer wall-clock last_seen for TTL across restarts when parseable.
            described_at = _parse_iso_to_wall(row.get("last_seen")) or now
            if pid in self.people:
                person = self.people[pid]
                if not person.embedding:
                    person.embedding = list(emb)
                person.described = True
                if clothing and not person.clothing_sig:
                    person.clothing_sig = clothing
                if person.described_at_wall is None:
                    person.described_at_wall = described_at
            else:
                self.people[pid] = PersonIdentity(
                    person_id=pid,
                    embedding=list(emb),
                    clothing_sig=clothing,
                    described=True,
                    n_sightings=1,
                    described_at_wall=described_at,
                )
            if pid.startswith("P") and pid[1:].isdigit():
                self._next = max(self._next, int(pid[1:]) + 1)
            loaded += 1
        self.n_loaded_from_db = loaded
        return loaded

    def _age_s(self, person: PersonIdentity, *, now_wall: float) -> float | None:
        if person.described_at_wall is None:
            return None
        return max(0.0, float(now_wall) - float(person.described_at_wall))

    def _clothing_changed(
        self,
        person: PersonIdentity,
        clothing_sig: tuple[str, ...] | None,
    ) -> bool:
        if not self.clothing_change_force_vlm:
            return False
        if clothing_sig is None or person.clothing_sig is None:
            return False
        return tuple(clothing_sig) != tuple(person.clothing_sig)

    def _decide_for_known(
        self,
        person: PersonIdentity,
        *,
        clothing_sig: tuple[str, ...] | None,
        now_wall: float,
        reason_prefix: str,
        similarity: float | None = None,
    ) -> ReIdDecision:
        """Apply TTL + clothing-change policy for an already-bound identity."""
        age = self._age_s(person, now_wall=now_wall)
        if person.described:
            if self._clothing_changed(person, clothing_sig):
                self.n_clothing_changed += 1
                self.n_reuse_needs_vlm += 1
                person.last_action = "reuse_needs_vlm"
                return ReIdDecision(
                    "reuse_needs_vlm",
                    person.person_id,
                    f"{reason_prefix}_clothing_changed",
                    similarity=similarity,
                    age_s=age,
                )
            if age is not None and age > self.reuse_ttl_s:
                self.n_ttl_expired += 1
                self.n_reuse_needs_vlm += 1
                person.last_action = "reuse_needs_vlm"
                return ReIdDecision(
                    "reuse_needs_vlm",
                    person.person_id,
                    f"{reason_prefix}_ttl_expired",
                    similarity=similarity,
                    age_s=age,
                )
            # Within window, same (or unknown) clothing → already available
            self.n_reuse_no_vlm += 1
            person.n_reuse_hits += 1
            person.last_action = "reuse_no_vlm"
            return ReIdDecision(
                "reuse_no_vlm",
                person.person_id,
                f"{reason_prefix}_already_available",
                similarity=similarity,
                age_s=age,
            )
        person.last_action = "reuse_needs_vlm"
        self.n_reuse_needs_vlm += 1
        return ReIdDecision(
            "reuse_needs_vlm",
            person.person_id,
            f"{reason_prefix}_pending_describe",
            similarity=similarity,
            age_s=age,
        )

    def decide(
        self,
        *,
        track_id: int,
        embedding: list[float] | None = None,
        clothing_sig: tuple[str, ...] | None = None,
        now_wall: float | None = None,
    ) -> ReIdDecision:
        tid = int(track_id)
        now = float(now_wall) if now_wall is not None else time.time()

        # 1) continuous track → same person
        if tid in self.track_to_person:
            pid = self.track_to_person[tid]
            person = self.people[pid]
            person.n_sightings += 1
            return self._decide_for_known(
                person,
                clothing_sig=clothing_sig,
                now_wall=now,
                reason_prefix="track",
            )

        # 2) embedding match against described gallery (returning person)
        best_pid, best_sim = None, 0.0
        if embedding:
            for pid, person in self.people.items():
                if not person.embedding:
                    continue
                # Skip length mismatch (old HSV-only vs new HSV+RGB gallery)
                if len(person.embedding) != len(embedding):
                    continue
                sim = cosine(embedding, person.embedding)
                if clothing_sig and person.clothing_sig and clothing_sig == person.clothing_sig:
                    sim = min(1.0, sim + self.clothing_boost)
                if sim > best_sim:
                    best_pid, best_sim = pid, sim
        if best_pid is not None and best_sim >= self.embed_threshold:
            self.bind_track(tid, best_pid)
            person = self.people[best_pid]
            person.n_sightings += 1
            self.n_embed_match += 1
            return self._decide_for_known(
                person,
                clothing_sig=clothing_sig,
                now_wall=now,
                reason_prefix="embed_match",
                similarity=best_sim,
            )

        # 3) brand new identity
        pid = self.allocate_person_id()
        self.people[pid] = PersonIdentity(
            person_id=pid,
            embedding=list(embedding or []),
            clothing_sig=clothing_sig,
            described=False,
            n_sightings=1,
            last_track_id=tid,
            last_action="new",
        )
        self.bind_track(tid, pid)
        self.n_new += 1
        return ReIdDecision("new", pid, "new_identity")

    def mark_described(
        self,
        person_id: str,
        *,
        embedding: list[float] | None = None,
        clothing_sig: tuple[str, ...] | None = None,
        now_wall: float | None = None,
    ) -> None:
        person = self.people[person_id]
        person.described = True
        person.described_at_wall = float(now_wall) if now_wall is not None else time.time()
        person.last_action = "described"
        if embedding:
            person.embedding = list(embedding)
        if clothing_sig is not None:
            person.clothing_sig = clothing_sig

    def snapshot(self) -> dict[str, Any]:
        return {
            "n_people": len(self.people),
            "n_described": sum(1 for p in self.people.values() if p.described),
            "n_new": self.n_new,
            "n_reuse_no_vlm": self.n_reuse_no_vlm,
            "n_reuse_needs_vlm": self.n_reuse_needs_vlm,
            "n_clothing_changed": self.n_clothing_changed,
            "n_ttl_expired": self.n_ttl_expired,
            "n_embed_match": self.n_embed_match,
            "n_loaded_from_db": self.n_loaded_from_db,
            "embed_threshold": self.embed_threshold,
            "reuse_ttl_s": self.reuse_ttl_s,
            "reuse_ttl_min": int(self.reuse_ttl_s // 60),
            "clothing_change_force_vlm": self.clothing_change_force_vlm,
            "rule": "R2",
            "strategy": "B_track_plus_embedding_ttl_clothing_sqlite_gallery",
        }


def _parse_iso_to_wall(value: Any) -> float | None:
    """Best-effort ISO timestamp → unix seconds for TTL across restarts."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        from datetime import datetime

        # Support "...+00:00" and "Z"
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text).timestamp()
    except (ValueError, TypeError, OSError):
        return None
