# Distance decode: `idea_e → (c,p) →` token

```bash
cd python && python3 experiment_decode_distance.py --scales S M --n-seeds 5
```

Verdict: **`DECODE_DISTANCE_PASS`**

## Pipeline tested
1. Map `<idea_e>` → `(c,p)` on the Idea lattice (`μ+σ`).
2. Match **distance profiles** of that address against the tokenizer embedding table (distance-to-distance).
3. User output = closest token by that match.

Control: **rotated** tokenizer table (same pairwise geometry, different axes) — direct coordinate NN should go random; profiles should not.

## Means

| Cell | idea→(c,p) | direct NN aligned | direct NN rotated | distance-profile rotated |
|------|------------|-------------------|-------------------|--------------------------|
| M/* | ~1.00 | ~1.00 | **~0.00** | **~1.00** |
| S/slot_dominates, S/additive_hi_sep | ~1.00 | ~1.00 | **~0.01** | **~1.00** |
| S/additive | ~0.94 | ~1.00 | **~0.00** | **~0.94** |

## Reading
- Yes: the approach makes sense and works on synth.
- **Direct `idea_e → tok_emb` NN is random** when spaces aren’t the same axes (your guess).
- **Distance-to-distance** recovers the token after `idea_e → (c,p)`, even under rotation, because it matches *relational* geometry, not shared coordinates.
- Still needs a **paired catalog** (Idea bank ↔ tok rows with the same index order) to compare profiles. It does not invent a spelling with no row in the table.
