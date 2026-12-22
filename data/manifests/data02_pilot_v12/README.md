# DATA-02 fresh pilot — v1.2-candidate (12 passages)

**Purpose:** uncoached two-annotator development-only pilot for the maintainer’s 2026-11-11 review (Task 2).  
**Not** official test scoring. **Not** the old Oct pilot passage list.

| Item | Value |
|------|--------|
| Guide | `docs/annotation_guidance_v1.2_candidate.md` (v1.1 + rules 6–8) |
| Split | `split_v1` **dev** subjects only |
| Passages | 12 — see `passage_ids.txt` (3× P1E / P1L / P2E / P2L; sessions 1–3) |
| Prior pilot overlap | **0** shared `passage_id`s with the Oct pilots |

## Annotators (do separately — no discussing answers first)

| Role | Inspector id | Passage output (keep original) | Clothing output (after passages) |
|------|--------------|--------------------------------|----------------------------------|
| Annotator A | `pilot_v12_a` | `passages_pilot_v12_a.csv` | `attributes_pilot_v12_a.draft.json` |
| Annotator B | `pilot_v12_b` | `passages_pilot_v12_b.csv` | `attributes_pilot_v12_b.draft.json` |

Save **original files before** any reconciliation. the maintainer decides policy after both are filled.

### Optional Excel path

Blank shells (passage_id pre-filled, answers empty):

- `passages_annotator_a_BLANK.csv`
- `passages_annotator_b_BLANK.csv`

Prefer the UI below so validation runs on save. If you use Excel, still keep a separate file per person and do not copy cells between them.

## Commands (laptop with ChokePoint frames)

```bash
cd ~/edgelog   # or your clone
FRAMES="<data-root>/chokepoint/frames" # lawful local frames
PILOT=data/manifests/data02_pilot_v12

# --- Annotator A: passages ---
python3 scripts/inspect_passages.py \
  --frames "$FRAMES" \
  --cameras P1E:C1 P1L:C1 P2E:C1 P2L:C1 \
  --subjects dev \
  --candidates "$PILOT/passages_candidates_pilot_v12.csv" \
  --passage-ids "$PILOT/passage_ids.txt" \
  --inspector pilot_v12_a --blind \
  --out "$PILOT/passages_pilot_v12_a.csv" \
  --port 8095

# --- Annotator B: passages (other person / other machine / other port) ---
python3 scripts/inspect_passages.py \
  --frames "$FRAMES" \
  --cameras P1E:C1 P1L:C1 P2E:C1 P2L:C1 \
  --subjects dev \
  --candidates "$PILOT/passages_candidates_pilot_v12.csv" \
  --passage-ids "$PILOT/passage_ids.txt" \
  --inspector pilot_v12_b --blind \
  --out "$PILOT/passages_pilot_v12_b.csv" \
  --port 8097
```

For each of the 12: set **usable**, **first/last visible frame** (step to exact frame), **second person** yes/no, and if yes a note with **their** frames + `before` / `during` / `after` (rule 8).

### Clothing (only after that annotator’s own passage CSV is complete)

```bash
# Annotator A
python3 scripts/inspect_clothing.py \
  --frames "$FRAMES" \
  --inspection "$PILOT/passages_pilot_v12_a.csv" \
  --candidates "$PILOT/passages_candidates_pilot_v12.csv" \
  --out "$PILOT/attributes_pilot_v12_a.draft.json" \
  --annotator pilot_v12_a --guide-version v1.2-candidate \
  --port 8096

# Annotator B
python3 scripts/inspect_clothing.py \
  --frames "$FRAMES" \
  --inspection "$PILOT/passages_pilot_v12_b.csv" \
  --candidates "$PILOT/passages_candidates_pilot_v12.csv" \
  --out "$PILOT/attributes_pilot_v12_b.draft.json" \
  --annotator pilot_v12_b --guide-version v1.2-candidate \
  --port 8098
```

Label all five attributes with per-field evidence frames (not the first passage frame).

## What to give the maintainer / push afterward

1. Both original passage CSVs (unchanged).  
2. Both original clothing drafts (unchanged).  
3. Filled `maintainer_decision_checklist.csv` (maintainer only).  
4. Short note: who labelled when; confirm no coaching / no shared answers before compare.

Do **not** commit model outputs or full ChokePoint frames. Small filled CSVs/JSON in this folder are OK once the maintainer says to push.
