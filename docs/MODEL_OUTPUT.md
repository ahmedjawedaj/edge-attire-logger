# What the model actually generates

A recurring question: *"the five-attribute JSON schema looks big - is the model
paying for it on every frame?"* In B0, no. Nothing here changes the baseline:
the B0 prompt and the five-attribute contract are frozen.

## What B0 sends

Per description job, `src/vlm_client.py` sends the JPEG frame plus the
**566-character** prompt `configs/prompts/b0_people_v1.txt` (hash recorded as
`prompt_sha256` in `configs/b0_teacher.yaml`), with `max_tokens`,
`cache_prompt: false`, `stream: false`. The server's fixed chat template adds
its own input tokens on top of the prompt text and the image tokens.

**B0 sends no schema**: no `response_format`, no grammar, no system message.
`templates/description_schema.json` (**1441 bytes**) is a local validation and
annotation reference loaded by `src/record_parser.py`; shortening it saves no Pi
tokens. A future `response_format` path would be a different, separately
declared candidate - not a property of B0.

## What the model writes

Only a `people` array whose elements have exactly `upper_colour`,
`lower_colour`, `outerwear`, `bag`, `glasses`. An illustrative answer (not a
measured frame):

```json
{"people": [{"upper_colour": "blue", "lower_colour": "black", "outerwear": "jacket", "bag": "present", "glasses": "absent"}]}
```

Nobody visible:

```json
{"people": []}
```

Allowed values are the lists in the prompt. `unknown` and `not_visible` are
real answers and are preserved as written, never turned into a guess. With
default thinking on, the answer is the text after the last `</think>`.

Python, not the model, adds the surrounding fields in `records.jsonl`
(`src/record_sink.py`): `record_id`, `run_id`, `config_id`, `model`, `job_id`,
`frame_id`, `source_id`, `source_ts`, `capture_wall`, `parse_status`,
`schema_valid`, `person_index`, with the model's five fields under
`attributes`. These cost no model tokens.

## Fixed handling rules

Raw responses are kept per job; the saved request keeps metadata with the image
payload elided. There is no output repair - `gray` or a missing field stays as
written and is reported (`ok_schema_violation`). Statuses: `ok |
ok_schema_violation | truncated | no_json | invalid_json`, plus caller-set
`request_error` / `watchdog_cancelled`.

## Proposing a cheaper output

Three distinct ideas, each a **separately declared candidate config** measured
against the last accepted version:

1. **Compact keys** (`up`, `lo`, ...) with a documented mapping. Changes the
   requested prompt *and* the generated output, so both input and decode tokens
   move.
2. **Thinking off.** Suppresses reasoning text, but empty think delimiters may
   remain - measure the actual reasoning body and token counts rather than
   assuming zero.
3. **Constrained generation** (grammar / `response_format`). Disabled in B0. It
   does not make malformed or incomplete output impossible: truncation, runtime
   errors, unsupported grammars and schema bugs still need handling, and valid
   JSON is not accuracy.

For each: paired inputs through both configs, and Pi numbers for image tokens,
input tokens, decode tokens, total tokens, prefill time, decode time,
end-to-end job time, parse-status distribution and attribute quality. "A
shorter schema is faster" is not evidence - B0 never sends the schema. The wire
format must stay visible and declared; no invisible protocol change. Accepting
a candidate means selecting a new config, never rewriting frozen B0.
