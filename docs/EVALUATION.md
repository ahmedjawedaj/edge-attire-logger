# Evaluation method

The full rules are in [SCORING_POLICY.md](SCORING_POLICY.md). This page is the short version of what the
reported accuracy means.

1. **Unit of scoring.** One visit is one person walking through the passage. Only the first record posted for a
   visit is scored.
2. **Labels.** Each visit maps to a person with a clothing label file. Fields are upper colour, lower colour,
   outerwear, bag and glasses. A colour counts as correct if it matches any accepted colour for that outfit.
3. **Unknown and not visible.** These are legitimate model answers. They are preserved and scored as misses
   when the label has a value. They are never repaired into a guess.
4. **Records outside a visit.** A record with no matching visit is a false record. A second record for the same
   visit is a duplicate. Both are reported next to accuracy. A second record is checked by eye. If it
   shows a real other person who is not in the labels, it is reported as an extra record and not as a duplicate.
5. **Separation.** Test people are never used for training, threshold selection or prompt tuning. Thresholds are
   fixed at 0.5 before any test run.
6. **Uncertainty.** Report the number of distinct outfits and a 95 percent interval. Do not rank models whose
   difference is inside it.

Run the scorer with `python -m evaluation score`. Fixture tests cover the edge cases.
