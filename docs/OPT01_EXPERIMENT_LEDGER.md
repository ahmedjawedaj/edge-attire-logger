# — Experiment ledger and optimized config schema

Execute package delivered 2026-11-09. **Board status remains `Todo`** until the maintainer accepts and publishes task status (Ahmed review 2026-11-11). Scaffold unlocks + coding; the ledger’s B0 parent is not Gate-B-accepted yet. Does **not** change B0 behaviour.

## What landed

| Piece | Path |
|-------|------|
| Ledger | `experiments/ledger.json` |
| Validator | `src/experiment_ledger.py` + `python run.py validate-ledger` |
| Optimized schema | `configs/optimized/OPT_scaffold.yaml` (+ `README.md`) |
| Lineage keys | optional `lineage` section in `src/config.py` `ALLOWED_KEYS` |
| Optimized rules | `config.validate_optimized()` for non-`B0*` ids |

## Parent chain (accepted tip)

```
B0_teacher ← accepted_tip
```

`OPT_scaffold` is recorded with `status: scaffold` so the schema exists without moving the tip.

## How to add the next experiment

1. Copy scaffold → `configs/optimized/OPT_<id>.yaml`; set lineage to current `accepted_tip`.
2. Change the single intended setting (e.g. queue bound for ).
3. Append a ledger entry with `parent_entry_id` = current tip, measured deficiency, exact change.
4. Measure on Pi (or labelled host/mock), fill `metrics_summary` + evidence paths.
5. Set `status` to `accepted` or `discarded` and update `accepted_tip` only on accept.
6. `python run.py validate-ledger` and `python run.py validate-config configs/optimized/OPT_<id>.yaml`.

## Boundaries preserved

- `validate_b0()` still rejects every optimization under a `B0*` id (Gate B item 5).
- Invalid fixtures under `configs/invalid/` remain B0 rejection evidence.
- Baseline artifact hashes in `manifests/models.json` are unchanged.

## Check

```bash
PYTHONPATH=src python3 -c "from experiment_ledger import load_ledger, validate_ledger; d=load_ledger(); assert validate_ledger(d)==[]"
python3 run.py validate-ledger
python3 run.py validate-config configs/optimized/OPT_scaffold.yaml
python3 -m unittest tests.test_experiment_ledger -v
```
