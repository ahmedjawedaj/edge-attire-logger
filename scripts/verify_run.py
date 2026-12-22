#!/usr/bin/env python3
"""Verify a smoke/baseline run folder: cache-off evidence and per-request latency.

    python scripts/verify_run.py results/<run_id>

Writes <run>/verification.json and prints a short report. Two different claims are reported, because
they are not the same proof (spec section 7):

* `cache_off_verified` - the **complete six-control proof**: launch flags, per-request cache_prompt=false,
  cache_n=0, cached_tokens=0, every prompt token reprocessed, **and** identical repeats reprocessing the
  same count. All six must be true and every saved request must have usable evidence; a repeat control
  that was not run (`--no-cache-check`) leaves this false, never "assumed".
* `cache_off_observed_requests_verified` - the first five controls over the requests that actually have
  usable evidence, with explicit coverage. A diagnostic run without the repeat control can claim this and
  must not be read as the full proof.

This runs after the worker has gone, on whatever the worker managed to save, so every file and field is
treated as untrusted: a response that is a list, null, truncated or carries `"prompt_ms": "bad"` is
reported as an unusable evidence problem. Nothing is repaired, no missing number becomes 0, and an invalid
response never counts towards a passing control. Raw request/response files are only read. Encoder time is
not reported separately by llama-server (it is inside prompt_ms), so it is marked unavailable rather than
estimated.
"""
import json
import math
import sys
from pathlib import Path

REQUIRED_FLAGS = [["--no-cache-prompt"], ["--cache-ram", "0"], ["--ctx-checkpoints", "0"], ["-np", "1"]]
CHECK_ORDER = ("launch_flags_cache_off", "every_request_cache_prompt_false", "cache_n_zero_all",
               "cached_tokens_zero_all", "all_prompt_tokens_reprocessed", "identical_repeats_same_prompt_n")
OBSERVED_REQUEST_CHECKS = CHECK_ORDER[:5]
REPEAT_CHECK = CHECK_ORDER[5]
NOT_REPORTED_SEPARATELY = "not reported separately (inside prefill)"


def has_flag(cmd, flag):
    n = len(flag)
    return any(cmd[i:i + n] == flag for i in range(len(cmd) - n + 1))


def read_json_object(path):
    """(payload, problem) for a saved evidence file; a missing or broken file is never guessed at."""
    path = Path(path)
    if not path.exists():
        return None, f"{path.name} is missing"
    try:
        return json.loads(path.read_text()), None
    except json.JSONDecodeError as exc:
        return None, f"{path.name} is not valid JSON (truncated or corrupt): {exc}"
    except OSError as exc:
        return None, f"{path.name} could not be read: {exc}"


def mapping(value):
    """The value when it is a JSON object, else None (a list, null or scalar is not an object)."""
    return value if isinstance(value, dict) else None


def number(value):
    """The value when it is a finite real number, else None. Booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) else None


def describe_type(value):
    return {dict: "object", list: "list", str: "string", bool: "boolean",
            int: "number", float: "number", type(None): "null"}.get(type(value), type(value).__name__)


class Evidence:
    """One request's saved exchange, ingested defensively; `problems` says what was unusable."""

    def __init__(self, tag, request_payload, response_payload, problems, request_read=True,
                 response_read=True):
        self.tag = tag
        self.problems = list(problems)
        self.request = mapping(request_payload)
        if request_read and self.request is None:
            self.note("request", f"the saved request is a {describe_type(request_payload)}, not an object")
        self.response = mapping(response_payload)
        if response_read and self.response is None:
            # Includes a saved `null`: a response that is not an object proves nothing about caching.
            self.note("response", f"the saved response is a {describe_type(response_payload)}, not an object")
        self.timings = self.section("timings")
        self.usage = self.section("usage")
        self.error = self.response.get("error") if self.response else None

    def note(self, field, reason):
        self.problems.append({"field": field, "reason": reason})

    def section(self, key):
        if not self.response:
            return {}
        raw = self.response.get(key)
        section = mapping(raw)
        if raw is not None and section is None:
            self.note(key, f"{key} is a {describe_type(raw)}, not an object")
            return {}
        return section or {}

    def metric(self, section, key):
        """A finite number from a response section; a present but invalid value becomes a problem."""
        raw = section.get(key)
        if raw is None:
            return None
        value = number(raw)
        if value is None:
            self.note(key, f"{key} is {describe_type(raw)} {raw!r}, not a finite number")
        return value

    def cached_tokens(self):
        details = self.usage.get("prompt_tokens_details")
        section = mapping(details)
        if details is not None and section is None:
            self.note("prompt_tokens_details",
                      f"prompt_tokens_details is a {describe_type(details)}, not an object")
            return None
        return self.metric(section or {}, "cached_tokens")

    def finish_reason(self):
        choices = self.response.get("choices") if self.response else None
        if choices is None:
            return None
        if not isinstance(choices, list):
            self.note("choices", f"choices is a {describe_type(choices)}, not a list")
            return None
        if not choices:
            return None
        first = mapping(choices[0])
        if first is None:
            self.note("choices[0]", f"choices[0] is a {describe_type(choices[0])}, not an object")
            return None
        return first.get("finish_reason")

    @property
    def usable(self):
        """True when this exchange can support a cache-off control: no error and nothing unusable."""
        return not self.error and not self.problems and self.response is not None


def seconds(milliseconds):
    return round(milliseconds / 1000, 2) if milliseconds is not None else None


def latency_row(evidence):
    """One `latency` row; absent fields are null and invalid fields are null plus a recorded problem."""
    e = evidence
    prompt_ms = e.metric(e.timings, "prompt_ms")
    predicted_ms = e.metric(e.timings, "predicted_ms")
    encode_ms = e.metric(e.timings, "t_img_encode_ms")
    img_decode_ms = e.metric(e.timings, "t_img_decode_ms")
    prefill_rate = e.metric(e.timings, "prompt_per_second")
    decode_rate = e.metric(e.timings, "predicted_per_second")
    # Patch 0001-mtmd-stage-timing fields; absent on unpatched builds (Gate A runs).
    staged = None not in (encode_ms, img_decode_ms, prompt_ms)
    request_cache_prompt = e.request.get("cache_prompt") if e.request else None
    return {
        "tag": e.tag,
        "error": e.error,
        "evidence_problems": e.problems,
        "finish_reason": e.finish_reason(),
        "request_cache_prompt": request_cache_prompt,
        "prompt_tokens": e.metric(e.usage, "prompt_tokens"),
        "prompt_n_processed": e.metric(e.timings, "prompt_n"),
        "cache_n_reused": e.metric(e.timings, "cache_n"),
        "cached_tokens": e.cached_tokens(),
        "prefill_incl_image_encode_s": seconds(prompt_ms),
        "n_img_tokens": e.metric(e.timings, "n_img_tokens"),
        "encoder_s": seconds(encode_ms) if staged else NOT_REPORTED_SEPARATELY,
        "image_token_prefill_s": seconds(img_decode_ms) if staged else None,
        "text_prefill_s": seconds(prompt_ms - encode_ms - img_decode_ms) if staged else None,
        "decode_s": seconds(predicted_ms),
        "generated_tokens": e.metric(e.timings, "predicted_n"),
        "prefill_tok_per_s": round(prefill_rate, 2) if prefill_rate is not None else None,
        "decode_tok_per_s": round(decode_rate, 2) if decode_rate is not None else None,
        # Never invented: a total needs both halves, so one missing number leaves it null.
        "server_total_s": seconds(prompt_ms + predicted_ms) if None not in (prompt_ms, predicted_ms) else None,
    }


def collect_evidence(run):
    """(evidence, folder problem) for every saved exchange in tag order; never raises."""
    requests_dir = run / "requests"
    if not requests_dir.is_dir():
        return [], {"tag": None, "field": "requests", "reason": "the run has no requests/ folder"}
    evidence = []
    for request_file in sorted(requests_dir.glob("*.json")):
        tag = request_file.stem
        request_payload, request_problem = read_json_object(request_file)
        response_payload, response_problem = read_json_object(run / "responses" / f"{tag}.json")
        found = [{"field": field, "reason": reason} for field, reason in
                 (("request", request_problem), ("response", response_problem)) if reason]
        evidence.append(Evidence(tag, request_payload, response_payload, found,
                                 request_read=request_problem is None,
                                 response_read=response_problem is None))
    return evidence, None


def cache_controls(cmd, evidence, rows):
    """The six cache-off controls, over the requests that actually have usable evidence."""
    usable = [row for row, item in zip(rows, evidence) if item.usable]
    checks = {
        "launch_flags_cache_off": bool(cmd) and all(has_flag(cmd, flag) for flag in REQUIRED_FLAGS),
        "every_request_cache_prompt_false": bool(rows) and all(
            row["request_cache_prompt"] is False for row in rows),
        "cache_n_zero_all": bool(usable) and all(row["cache_n_reused"] == 0 for row in usable),
        "cached_tokens_zero_all": bool(usable) and all(row["cached_tokens"] == 0 for row in usable),
        "all_prompt_tokens_reprocessed": bool(usable) and all(
            row["prompt_n_processed"] is not None and row["prompt_n_processed"] == row["prompt_tokens"]
            for row in usable),
    }
    repeats = [rows[0]] + [row for row in rows[1:] if "cache_check" in row["tag"]] if rows else []
    repeat_counts = [row["prompt_n_processed"] for row in repeats]
    if len(repeats) >= 3:
        checks[REPEAT_CHECK] = None not in repeat_counts and len(set(repeat_counts)) == 1
    else:
        checks[REPEAT_CHECK] = None  # repeat control not run (--no-cache-check)
    return checks, repeat_counts, usable


def proof_reasons(checks, coverage, evidence_problems):
    """Why the complete six-control proof is not claimed; empty when it is."""
    reasons = []
    if checks[REPEAT_CHECK] is None:
        reasons.append("the repeat control was not run (--no-cache-check), so the complete six-control "
                       "cache-off proof is unavailable; only the observed requests are verified")
    failed = [name for name in CHECK_ORDER if checks[name] is False]
    if failed:
        reasons.append("failed controls: " + ", ".join(failed))
    if not coverage["complete"]:
        reasons.append("requests without usable evidence: "
                       + ", ".join(coverage["requests_without_usable_evidence"] or ["none recorded"]))
    if evidence_problems and not reasons:
        reasons.append("saved evidence had problems; see evidence_problems")
    return reasons


def verify(run_dir):
    run = Path(run_dir)
    launch_file = run / "launch_command.txt"
    cmd, launch_problem = [], None
    try:
        cmd = launch_file.read_text().split()
    except OSError as exc:
        launch_problem = {"tag": None, "field": "launch_command.txt",
                          "reason": f"launch_command.txt could not be read: {exc}"}

    evidence, folder_problem = collect_evidence(run)
    rows = [latency_row(item) for item in evidence]
    # latency_row() records problems while ingesting, so the aggregate is built from the final state.
    evidence_problems = [problem for problem in (launch_problem, folder_problem) if problem] + \
        [{"tag": item.tag, **problem} for item in evidence for problem in item.problems]
    checks, repeat_counts, usable = cache_controls(cmd, evidence, rows)
    unusable = [item.tag for item in evidence if not item.usable and not item.error]
    coverage = {
        "requests_total": len(rows),
        "requests_with_usable_evidence": len(usable),
        "requests_without_usable_evidence": unusable,
        "requests_with_recorded_errors": [item.tag for item in evidence if item.error],
        "complete": bool(rows) and len(usable) == len(rows),
    }
    observed = all(checks[name] is True for name in OBSERVED_REQUEST_CHECKS) and coverage["complete"]
    report = {
        "run": run.name,
        "requests_total": len(rows),
        "requests_completed": len(usable),
        # The complete six-control proof: every control, including the repeat control, must be true, and
        # every saved request must have usable evidence - an unusable exchange leaves a gap in the proof.
        "cache_off_verified": all(checks[name] is True for name in CHECK_ORDER) and coverage["complete"],
        # The first five controls over requests with usable evidence; not the full proof.
        "cache_off_observed_requests_verified": observed,
        "cache_repeat_check_run": checks[REPEAT_CHECK] is not None,
        "cache_checks": checks,
        "cache_evidence_coverage": coverage,
        "cache_proof_reasons": proof_reasons(checks, coverage, evidence_problems),
        "evidence_problems": evidence_problems,
        "repeat_prompt_n": repeat_counts,
        "latency": rows,
    }
    (run / "verification.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    r = verify(sys.argv[1])
    print(f"{r['run']}: {r['requests_completed']}/{r['requests_total']} requests with usable evidence")
    print(f"cache OFF, complete six-control proof: {r['cache_off_verified']} "
          f"(repeat control run: {r['cache_repeat_check_run']})")
    print(f"cache OFF, observed requests only (first five controls): "
          f"{r['cache_off_observed_requests_verified']}")
    for name in CHECK_ORDER:
        ok = r["cache_checks"][name]
        print(f"  {'NOT RUN' if ok is None else 'PASS' if ok else 'FAIL'}  {name}")
    for reason in r["cache_proof_reasons"]:
        print(f"  why not full proof: {reason}")
    for problem in r["evidence_problems"]:
        print(f"  evidence problem [{problem['tag']}] {problem['field']}: {problem['reason']}")
    print(f"{'request':42s} {'prompt':>6s} {'reused':>6s} {'prefill_s':>9s} {'decode_s':>8s} {'gen':>5s} {'total_s':>8s}")
    for x in r["latency"]:
        print(f"{x['tag'][:42]:42s} {str(x['prompt_n_processed']):>6s} {str(x['cache_n_reused']):>6s} "
              f"{str(x['prefill_incl_image_encode_s']):>9s} {str(x['decode_s']):>8s} "
              f"{str(x['generated_tokens']):>5s} {str(x['server_total_s']):>8s}")
    staged = [x for x in r["latency"] if isinstance(x["encoder_s"], float)]
    if staged:
        print(f"{'request':42s} {'img_tok':>7s} {'encoder_s':>9s} {'img_prefill_s':>13s} {'text_prefill_s':>14s}")
        for x in staged:
            print(f"{x['tag'][:42]:42s} {str(x['n_img_tokens']):>7s} {x['encoder_s']:>9} "
                  f"{x['image_token_prefill_s']:>13} {x['text_prefill_s']:>14}")
    else:
        print("encoder time: not reported separately by llama-server (unpatched build; included in prefill)")


if __name__ == "__main__":
    main()
