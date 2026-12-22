# Optimized configs (OPT-01)

B0 stays at `configs/b0_teacher.yaml`. Do not edit it to land an optimization.

## Rules

1. New experiment → copy `OPT_scaffold.yaml` → `OPT_<short_id>.yaml`.
2. `config_id` must start with `OPT_` (never `B0_`).
3. Fill `lineage` (`parent_config_id`, `experiment_id`, `ledger_entry_id`).
4. Change **one** measured knob per experiment when possible.
5. Append an entry to `experiments/ledger.json` **before** claiming keep/discard.
6. Run `python run.py validate-config configs/optimized/OPT_<id>.yaml` and `python run.py validate-ledger`.
7. Never weaken `src/config.py:validate_b0`.

## Acceptance tip

`experiments/ledger.json` → `accepted_tip` is the last **accepted** parent. Discarded trials remain in the ledger with `status: discarded` and full metrics.

## Prep scaffolds (2026-11-16) — not measured wins

| Config | Experiment | Status |
|--------|------------|--------|
| `OPT_02_bounded_queue.yaml` | OPT-02 | scaffold |
| `OPT_03_prompt_cache.yaml` | OPT-03 | scaffold |
| `OPT_GATE_mock_detector.yaml` | GATE-01/02 | scaffold |
| `OPT_INPUT01_person_crop.yaml` | INPUT-01 | scaffold |
| `OPT_quant01_decoder_q4km_smoke.yaml` | QUANT-01 | scaffold |
| `OPT_quant02_vision_q8.yaml` | QUANT-02 | Pi smoke proof (tip unchanged) |
