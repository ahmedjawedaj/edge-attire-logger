# Synthetic scoring fixtures (EVAL-01 worked examples / EVAL-03 regressions)

One JSON file per worked example in [docs/SCORING_POLICY.md](../../../docs/SCORING_POLICY.md). Each file is
a self-contained bundle:

| Key | Contents |
|---|---|
| `scenario`, `worked_example`, `description` | identity and the policy section it pins |
| `stream` | a stream manifest in the composer's shape (`events`, `segments`, `duration_s`, `stream_class`) without a frame list: the evaluator never reads image files |
| `labels` | a candidate attribute-label release (`null` when the example has no labels) |
| `run` | `manifest` (run_manifest.json), `jobs` (jobs.jsonl lines) and `records` (records.jsonl lines) |
| `expected` | the manually agreed answers; `tests/test_quality_evaluator.py` materialises the run and compares |

These are **synthetic**: no ChokePoint frame, no real model output, no official label. Timestamps follow one
convention so the arithmetic is checkable by hand: `capture_mono = 1000 + source_ts` at replay speed 1.0,
`enqueue = capture + 0.01`, `start = enqueue + queue_wait`, `post = end + 0.01`.

Invariant checked for every fixture: each posted record appears in exactly one of hit / duplicate / false /
unscored_unidentified_person / unscored_ambiguous_multi_person / unscored_ineligible_target /
unscored_unannotated_stream / orphan.

Every fixture also passes the strict input validation of `src/evaluation/validate.py`, so a fixture is an
example of *valid* evidence. The invalid cases (missing `jobs.jsonl`, non-object JSONL line, NaN timestamp,
duplicate IDs, reversed interval, broken label release, ...) are deterministic mutations of fixture 01 inside
`tests/test_quality_evaluator.py`: they must raise and produce a blocked report, so they cannot be stored as
loadable fixtures.
