#!/usr/bin/env python3
"""S0 image smoke-test client for llama-server (spec §5, Gate A).

Sends the --describe-images with a free-description prompt and the --people-images with the B0
people prompt (either list may be empty), then repeats request 1 twice with a short output cap to
show prompt caching is off (prompt_n must not drop).
Saves every request (image replaced by path + sha256), the full raw response, wall-clock
latency, server timings and a parse status. The parser only extracts JSON; it never repairs it.
Standard library only, so it runs on a fresh Pi.
"""
import argparse
import base64
import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from record_parser import parse_people  # noqa: F401  (re-exported for older callers)

DESCRIBE_PROMPT = "Describe what you see in this image in one or two sentences."
CACHE_CHECK_TOKENS = 16


def http_json(url, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def wait_ready(server, limit_s):
    start = time.monotonic()
    while time.monotonic() - start < limit_s:
        try:
            if http_json(f"{server}/health", timeout=5).get("status") == "ok":
                return time.monotonic() - start
        except (urllib.error.URLError, ConnectionError, TimeoutError, json.JSONDecodeError):
            pass
        time.sleep(1)
    raise TimeoutError(f"server not ready after {limit_s}s")


def run_smoke(server, out, describe_images, people_images, people_prompt, max_tokens,
              request_timeout=3600, ready_s=None, log=print, cache_check=True, should_stop=None):
    """Send the S0 request set to a ready server; write requests/, responses/, props.json, summary.json.

    people_prompt is the prompt text. Returns the summary dict.
    """
    out = Path(out)
    (out / "requests").mkdir(parents=True, exist_ok=True)
    (out / "responses").mkdir(parents=True, exist_ok=True)
    (out / "props.json").write_text(json.dumps(http_json(f"{server}/props"), indent=2))

    images = {}
    for path in list(describe_images) + list(people_images):
        path = Path(path)
        raw = path.read_bytes()
        images[path] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
                        "data_url": f"data:image/jpeg;base64,{base64.b64encode(raw).decode()}"}

    jobs = [("describe", Path(p), DESCRIBE_PROMPT, max_tokens) for p in describe_images]
    jobs += [("b0_people", Path(p), people_prompt, max_tokens) for p in people_images]
    if not jobs:
        raise ValueError("no images given")
    # Cache checks repeat request 1 exactly (same image and prompt) with a short output cap.
    _, first_path, first_prompt, _ = jobs[0]
    if cache_check:
        jobs.append(("cache_check_1", first_path, first_prompt, CACHE_CHECK_TOKENS))
        jobs.append(("cache_check_2", first_path, first_prompt, CACHE_CHECK_TOKENS))

    summary = {"server_ready_after_s": round(ready_s, 2) if ready_s is not None else None,
               "max_tokens": max_tokens, "requests": []}
    for i, (prompt_id, path, prompt, job_max_tokens) in enumerate(jobs, 1):
        if should_stop and should_stop():
            log(f"stop requested: {len(jobs) - i + 1} request(s) not sent")
            summary["not_sent"] = len(jobs) - i + 1
            break
        img = images[path]
        body = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": img["data_url"]}},
                {"type": "text", "text": prompt},
            ]}],
            "max_tokens": job_max_tokens,
            "cache_prompt": False,
            "stream": False,
        }
        logged = json.loads(json.dumps(body))
        logged["messages"][0]["content"][0]["image_url"] = {k: img[k] for k in ("path", "sha256", "bytes")}
        tag = f"{i:02d}_{prompt_id}_{path.stem}"
        (out / "requests" / f"{tag}.json").write_text(json.dumps(logged, indent=2))

        log(f"[{tag}] sending (max_tokens={job_max_tokens})")
        t0 = time.monotonic()
        try:
            resp = http_json(f"{server}/v1/chat/completions", body, timeout=request_timeout)
            error = None
        except Exception as exc:  # recorded, never hidden
            resp, error = None, f"{type(exc).__name__}: {exc}"
        latency = time.monotonic() - t0
        (out / "responses" / f"{tag}.json").write_text(json.dumps(resp if resp else {"error": error}, indent=2))

        entry = {"tag": tag, "prompt_id": prompt_id, "image": path.name, "latency_s": round(latency, 2), "error": error}
        if resp:
            choice = resp["choices"][0]
            content = choice["message"].get("content") or ""
            status, parsed = parse_people(content, choice.get("finish_reason"))
            entry.update({
                "finish_reason": choice.get("finish_reason"),
                "usage": resp.get("usage"),
                "timings": resp.get("timings"),
                "has_think_block": "<think>" in content or "</think>" in content,
                "parse_status": status if prompt_id == "b0_people" else "not_applicable",
                "parsed": parsed if prompt_id == "b0_people" else None,
                "final_text": content.split("</think>")[-1].strip()[:500],
            })
        summary["requests"].append(entry)
        log(f"[{tag}] {latency:.1f}s finish={entry.get('finish_reason')} "
            f"prompt_n={(entry.get('timings') or {}).get('prompt_n')}")

    # Request 1 (first ever, same image + prompt) cannot have been cached; with caching off,
    # both repeats must re-process exactly as many prompt tokens as it did.
    if not summary["requests"]:
        (out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
    first_and_checks = [summary["requests"][0]] + [r for r in summary["requests"] if r["prompt_id"].startswith("cache_check")]
    prompt_ns = [(r.get("timings") or {}).get("prompt_n") for r in first_and_checks]
    # Necessary but not sufficient for "cache off"; scripts/verify_run.py combines it with
    # cache_n, cached_tokens, full reprocessing and the launch flags.
    summary["repeat_prompt_n_equal"] = len(prompt_ns) == 3 and None not in prompt_ns and len(set(prompt_ns)) == 1
    summary["cache_check_prompt_n"] = prompt_ns
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"repeat_prompt_n_equal={summary['repeat_prompt_n_equal']} prompt_n={prompt_ns}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:8080")
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--describe-images", nargs="*", default=[], type=Path)
    parser.add_argument("--people-images", nargs="*", default=[], type=Path)
    parser.add_argument("--people-prompt", required=True, type=Path)
    parser.add_argument("--max-tokens", type=int, default=1536,
                        help="S0 diagnostic output cap; thinking stays on, truncation is recorded")
    parser.add_argument("--request-timeout", type=int, default=3600)
    parser.add_argument("--ready-timeout", type=int, default=600)
    args = parser.parse_args()

    ready_s = wait_ready(args.server, args.ready_timeout)
    run_smoke(args.server, args.out_dir, args.describe_images, args.people_images,
              args.people_prompt.read_text().strip(), args.max_tokens,
              request_timeout=args.request_timeout, ready_s=ready_s,
              log=lambda msg: print(msg, flush=True))


if __name__ == "__main__":
    main()
