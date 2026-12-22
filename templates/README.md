# Template usage

These are TEAM-proposed interfaces, not executable code or actual measurements.

- `b0_teacher.yaml`: prescribed baseline settings, with `null` values the developer must resolve and record. Teacher examples selected by the team are labelled. A null job-queue bound means unbounded, not a zero-capacity queue.
- `description_schema.json`: proposed five-attribute validation/annotation schema. Validation is separate from constrained decoding, which is disabled in B0. Freeze label definitions before evaluation.
- `model_manifest.template.json`: replace nulls with verified revisions, paths, tensor information and hashes.
- `run_manifest.template.json`: one manifest per real run. Preserve failures, source accounting, limits and unavailable metrics.
- `metrics_summary.header.csv`: suggested summary interface. Missing/unmeasured values must be empty or explicitly marked, never fabricated as zero. Keep raw distributions and denominators in the results bundle.

The full teacher metric set remains mandatory even when a summary column is inconvenient. Equivalent clear interfaces are acceptable if the definitions and source traceability are preserved.
