# DATA-11 blind passage review (reviewer B)

You are the **independent** second reviewer. Do **not** open or ask for
`data/manifests/passages_inspection_v1.csv` (those are DATA-04 answers).

## Your job

Label **exactly the 35 passages** listed in:

- `data11_passage_ids.txt`
- or `data11_sample_checklist_v1.csv`

For each passage, decide:

- `usable` (yes/no)
- `second_person` (yes/no)
- `first_visible_frame` / `last_visible_frame` (only if usable)
- short `note` if unusable / overlap / unclear

## Files in this folder

| File | Purpose |
|------|---------|
| `passages_reviewer_b.csv` | **Your** empty answer file (save here) |
| `data11_passage_ids.txt` | The 35 passage IDs |
| `data11_sample_checklist_v1.csv` | Same 35 with recording metadata only (no answers) |
| `passages_candidates_data11_sample_v1.csv` | Optional: candidate subset for those 35 only |

## How to run (laptop)

You need ChokePoint frames outside Git, e.g. `<data-root>/chokepoint/frames/...`.

```bash
cd edgelog

# Use a name that is NOT annotator1
python3 scripts/inspect_passages.py \
  --frames "<data-root>/chokepoint/frames" \
  --cameras P1E:C1 P1L:C1 P2E:C2 P2L:C1 \
  --subjects test \
  --inspector reviewer_b \
  --blind \
  --out data/manifests/data11_blind_review/passages_reviewer_b.csv \
  --port 8097
```

Open the printed `http://127.0.0.1:8097/` URL. Complete only the 35 IDs in the
checklist (skip others if the full candidate list appears).

Optional: to show only the 35 candidates in the UI, temporarily replace
`data/manifests/passages_candidates_v1.csv` with
`passages_candidates_data11_sample_v1.csv` (restore the original afterward).

## Hand back

Send back **only** your filled:

`data/manifests/data11_blind_review/passages_reviewer_b.csv`

Do not copy answers from anyone else. Keep this file unchanged until
disagreement review.
