"""Extract and check the people JSON in a raw model answer (spec section 5: parsing is not correction).

parse_people() only extracts the JSON payload after the thinking block; check_schema() reports every
value that breaks templates/description_schema.json. Nothing is ever repaired: "gray", "black, white"
or a missing field stay exactly as the model wrote them and are listed as violations.

Statuses: ok | ok_schema_violation | truncated | no_json | invalid_json
(request-level statuses request_error / watchdog_cancelled are set by the caller).
"""
import json
import re
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "templates" / "description_schema.json"


def load_schema(path=SCHEMA_PATH):
    """Return {field: set(allowed values)} from the description schema."""
    schema = json.loads(Path(path).read_text())
    defs = schema["$defs"]
    item = schema["properties"]["people"]["items"]
    allowed = {}
    for field, spec in item["properties"].items():
        if "$ref" in spec:
            spec = defs[spec["$ref"].rsplit("/", 1)[-1]]
        allowed[field] = set(spec["enum"])
    return allowed, list(item["required"])


ALLOWED, REQUIRED = load_schema()


def final_answer(content):
    """Text after the last </think>, or the whole content if there is no think block."""
    return content.split("</think>")[-1] if "</think>" in content else content


def parse_people(content, finish_reason):
    """Return (status, parsed). Status: ok | truncated | no_json | invalid_json. Never repairs."""
    final = final_answer(content)
    if finish_reason == "length":
        return "truncated", None
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", final, re.S)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        start, end = final.find("{"), final.rfind("}")
        if start == -1 or end <= start:
            return "no_json", None
        candidate = final[start:end + 1]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return "invalid_json", None
    if not isinstance(parsed, dict) or not isinstance(parsed.get("people"), list):
        return "invalid_json", parsed
    return "ok", parsed


def check_schema(parsed):
    """List schema violations in a parsed {"people": [...]} object (empty list = valid)."""
    violations = []
    if set(parsed) - {"people"}:
        violations.append({"where": "envelope", "problem": "extra_keys", "value": sorted(set(parsed) - {"people"})})
    for i, person in enumerate(parsed["people"]):
        if not isinstance(person, dict):
            violations.append({"where": f"people[{i}]", "problem": "not_an_object", "value": person})
            continue
        for field in REQUIRED:
            if field not in person:
                violations.append({"where": f"people[{i}].{field}", "problem": "missing", "value": None})
            elif not isinstance(person[field], str):
                # arrays, objects, null, numbers: recorded verbatim, never coerced
                violations.append({"where": f"people[{i}].{field}", "problem": "wrong_type",
                                   "value": person[field], "type": type(person[field]).__name__})
            elif person[field] not in ALLOWED[field]:
                violations.append({"where": f"people[{i}].{field}", "problem": "not_allowed", "value": person[field]})
        for field in set(person) - set(ALLOWED):
            violations.append({"where": f"people[{i}].{field}", "problem": "extra_field", "value": person[field]})
    return violations


def parse_and_check(content, finish_reason):
    """Return (status, parsed, violations); status ok_schema_violation if the JSON parses but breaks the schema."""
    status, parsed = parse_people(content, finish_reason)
    if status != "ok":
        return status, parsed, []
    violations = check_schema(parsed)
    return ("ok_schema_violation" if violations else "ok"), parsed, violations
