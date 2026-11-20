# Harder experiments (stricter tests)

75 runs: 3 scales × 5 methods × 5 seeds. Addresses the audit gaps.

```bash
python python/experiment_hard.py --scales S M M_wide --n-seeds 5
```

Artifact: `public/data/experiment_hard_results.json`

## What changed

| Issue | Fix |
|-------|-----|
| LM mostly “repeat token” | Sequences: **80% slot+1**, 12% jump+slot+1, 8% noise |
| No trivial baseline | Report **repeat** (~0.001) and **rotate-slot** (~0.80–0.82) |
| Inflated cluster metric | **Hungarian** one-to-one matching |
| Gumbel at eval | Deterministic **argmax** |
| Structure labels in headline | Separate supervised / unsupervised / diag-prior |

## Verdict: `MIXED_HARD_TESTS`

| Claim | Result |
|-------|--------|
| Slotform LM beats repeat-token (95% CI) | **YES** (all Slotform variants, all scales) |
| Significant LM win vs flat codebook | **YES** (all Slotform variants) |
| Unsupervised/diag-prior recovers diagonal slots (diag>0.5 & slot_perm>0.5) | **NO** |
| Significant LM win vs continuous | **NO** (tied with supervised/unsupervised; diag-prior worse on S) |

### Reading

Going further **did** change the picture:

1. On hard sequences, embeddings are actually useful for LM (**Δ vs repeat ≈ +0.74 to +0.81**), not a saturated toy.
2. Supervised Slotform still learns perfect structure (diag/slot/cluster_H = 1.0) and matches continuous LM (~0.80–0.82).
3. Unsupervised Slotform **still does not discover diagonal slots** (diag≈0), but its LM can still match continuous on M/M_wide via other codes.
4. Diag-prior raises diagonal_rate somewhat (esp. on S ~0.72) but **hurts** token recovery / LM vs continuous — not a free lunch.
5. We still have **not** shown Slotform beats a continuous encoder on LM, nor autonomous discovery of the intended geometry without labels.

So: not “can’t work” — **mechanism works under supervision and on hard LMs** — but the ambitious claims (unsupervised geometry + beat continuous) still fail under stricter tests.

## LM accuracy (mean [95% CI])

Baselines: repeat≈0.001–0.002, rotate≈0.804–0.816.

| Scale/method | token | lm | Δ vs repeat | diag | slot_perm | clus_H |
|--------------|------:|---:|------------:|-----:|----------:|-------:|
| S/continuous | 0.957 | 0.816 | +0.814 | — | — | — |
| S/flat | 0.270 | 0.267 | +0.265 | — | — | — |
| S/slotform_supervised | 0.973 | 0.816 | +0.814 | 1.00 | 1.00 | 1.00 |
| S/slotform_unsupervised | 0.695 | 0.738 | +0.736 | 0.00 | 0.00 | 0.68 |
| S/slotform_diag_prior | 0.406 | 0.494 | +0.492 | 0.72 | 0.44 | 0.73 |
| M/continuous | 0.917 | 0.804 | +0.803 | — | — | — |
| M/flat | 0.253 | 0.342 | +0.341 | — | — | — |
| M/slotform_supervised | 0.920 | 0.804 | +0.803 | 1.00 | 1.00 | 1.00 |
| M/slotform_unsupervised | 0.755 | 0.804 | +0.803 | 0.00 | 0.00 | 0.57 |
| M/slotform_diag_prior | 0.584 | 0.760 | +0.760 | 0.36 | 0.23 | 0.58 |
| M_wide/continuous | 0.913 | 0.804 | +0.803 | — | — | — |
| M_wide/flat | 0.274 | 0.435 | +0.434 | — | — | — |
| M_wide/slotform_supervised | 0.914 | 0.804 | +0.803 | 1.00 | 1.00 | 1.00 |
| M_wide/slotform_unsupervised | 0.844 | 0.804 | +0.803 | 0.00 | 0.00 | 0.70 |
| M_wide/slotform_diag_prior | 0.771 | 0.798 | +0.798 | 0.33 | 0.31 | 0.74 |
