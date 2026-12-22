"""P1.3: validate live people[] against fixed five-attribute schema.

Malformed / missing / wrong-type / unknown-enum → logged violations.
Do not silently repair with '?' — callers must not post invalid cards.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SCHEMA_FIELDS = ("upper_colour", "lower_colour", "outerwear", "bag", "glasses")

COLOURS = frozenset(
    {
        "black",
        "white",
        "grey",
        "gray",  # accept US spelling; normalize to grey on valid path if desired
        "brown",
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "pink",
        "multicolour",
        "other",
        "unknown",
        "not_visible",
    }
)
OUTERWEAR = frozenset({"none", "jacket", "coat", "hoodie", "other", "unknown", "not_visible"})
BAG_GLASSES = frozenset({"present", "absent", "unknown", "not_visible"})

ALLOWED: dict[str, frozenset[str]] = {
    "upper_colour": COLOURS,
    "lower_colour": COLOURS,
    "outerwear": OUTERWEAR,
    "bag": BAG_GLASSES,
    "glasses": BAG_GLASSES,
}


@dataclass
class PersonValidation:
    ok: bool
    person: dict[str, Any] | None
    violations: list[str] = field(default_factory=list)


@dataclass
class PeopleValidation:
    ok_people: list[dict[str, Any]]
    violations: list[dict[str, Any]]
    raw_n: int

    @property
    def ok(self) -> bool:
        return len(self.ok_people) > 0 and len(self.violations) == 0

    @property
    def any_valid(self) -> bool:
        return len(self.ok_people) > 0


# Synonyms the VLM often emits instead of the closed enum.
_BAG_GLASSES_ALIASES = {
    "none": "absent",
    "no": "absent",
    "false": "absent",
    "0": "absent",
    "yes": "present",
    "true": "present",
    "1": "present",
}
_COLOUR_ALIASES = {
    "gray": "grey",
    "multicolor": "multicolour",
    "multi_colour": "multicolour",
    "multi-colour": "multicolour",
    "multi colour": "multicolour",
}
_PATTERN_HINTS = ("plaid", "checkered", "checked", "striped", "stripe", "tartan", "patterned")


def _norm_token(v: Any) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str):
        return None
    s = v.strip().lower().replace("-", "_").replace(" ", "_")
    if s == "gray":
        s = "grey"
    return s


def canonicalize_attr(field: str, value: Any) -> str:
    """Map common VLM slips onto the closed clothing enum (best-effort).

    Used by parse + scoring so bag ``none``≈``absent`` and similar do not
    look like attribute misses. Does not invent colours from free phrases
    beyond clear pattern→multicolour / known single-token aliases.
    """
    if value is None:
        return ""
    raw = str(value).strip().lower()
    if not raw:
        return ""
    compact = raw.replace("-", "_").replace(" ", "_")

    if field in ("bag", "glasses"):
        return _BAG_GLASSES_ALIASES.get(compact, _BAG_GLASSES_ALIASES.get(raw, compact))

    if field in ("upper_colour", "lower_colour"):
        if compact in _COLOUR_ALIASES:
            return _COLOUR_ALIASES[compact]
        if raw in _COLOUR_ALIASES:
            return _COLOUR_ALIASES[raw]
        if compact in COLOURS or raw in COLOURS:
            return "grey" if compact == "gray" else (compact if compact in COLOURS else raw)
        if any(h in raw for h in _PATTERN_HINTS):
            return "multicolour"
        # Free phrase containing one allowed colour token → that token.
        for tok in sorted(COLOURS, key=len, reverse=True):
            if tok in ("other", "unknown", "not_visible", "gray"):
                continue
            if re.search(rf"(?<![a-z]){re.escape(tok)}(?![a-z])", raw):
                return tok
        return raw

    if field == "outerwear":
        if compact in ("no", "false", "0", "absent"):
            return "none"
        return compact

    return compact


def canonicalize_person(person: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(person)
    for field_name in SCHEMA_FIELDS:
        if field_name in out:
            out[field_name] = canonicalize_attr(field_name, out.get(field_name))
    return out


def validate_person(obj: Any, *, index: int = 0) -> PersonValidation:
    violations: list[str] = []
    if not isinstance(obj, dict):
        return PersonValidation(False, None, [f"person[{index}]: not an object"])

    cleaned: dict[str, Any] = {}
    for field_name in SCHEMA_FIELDS:
        if field_name not in obj:
            violations.append(f"person[{index}]: missing field {field_name}")
            continue
        raw = obj[field_name]
        if not isinstance(raw, str):
            violations.append(
                f"person[{index}].{field_name}: wrong type {type(raw).__name__} (want str)"
            )
            continue
        tok = _norm_token(raw)
        if tok is None or tok == "" or tok == "?":
            violations.append(
                f"person[{index}].{field_name}: empty/placeholder '?' not allowed"
            )
            continue
        allowed = ALLOWED[field_name]
        if tok not in allowed:
            violations.append(
                f"person[{index}].{field_name}: unknown enum {tok!r}"
            )
            continue
        cleaned[field_name] = tok

    if violations:
        return PersonValidation(False, None, violations)
    return PersonValidation(True, cleaned, [])


def validate_people_list(people: list[Any]) -> PeopleValidation:
    ok_people: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    if not isinstance(people, list):
        return PeopleValidation(
            [],
            [{"index": -1, "violations": ["people: not a list"]}],
            0,
        )
    for i, obj in enumerate(people):
        res = validate_person(obj, index=i)
        if res.ok and res.person is not None:
            ok_people.append(res.person)
        else:
            violations.append({"index": i, "violations": list(res.violations), "raw": obj})
    return PeopleValidation(ok_people=ok_people, violations=violations, raw_n=len(people))
