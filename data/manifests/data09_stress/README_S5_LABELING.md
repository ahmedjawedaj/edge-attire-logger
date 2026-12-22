# DATA-09 S5 stress labeling (separate from ordinary)

Frames: `/home/srdev/Desktop/frames` (`P2L_S5_C1.1`, `P2E_S5_C1.1`).  
S5 has **no face GT** and is often a **crowd with no clear main person**.  
Keep results as **`crowded_stress` only** — never pool with ordinary DATA-08.

UI: **http://127.0.0.1:8101/**  
Saves to: `passages_inspection_s5_v1.csv`

## Crowded / vague window (your case)

When several people overlap and **no one is clearly the main target**:

1. Mark **usable = yes** if people are visible in the window (scene is valid crowded footage).  
2. Tick **second person visible**.  
3. Set **first / last visible** to the **whole crowded span** in this window (when people are in view as a group), not one invented “main” identity.  
4. Put the detail in **note**, e.g.:
   - `crowd multi-person 576-702, during; no clear primary`
   - `2nd person 600-660, during; 3rd person 630-690, during`
   - `2nd persons frames 234-567, during` (your style is fine)

Do **not** guess a single center person for clothing/identity.  
DATA-09 phase 1: `people_count_exact=false` — incomplete people lists are OK; missing labels ≠ empty scene.

## Quieter window (one clear person)

Use normal passage style:
- first/last = that person’s visible span  
- `second_person` only if someone else appears  
- note others as `2nd person A-B, before|during|after`

## Empty / unusable

- **unusable** + short note (e.g. `no person in window`, `too dark`)

## After labeling

Tell the agent to validate and update `manual_events_v1.csv` / compose diagnostic stress (the maintainer accepts official stress later).
