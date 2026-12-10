# Hard LM suite on shared-slot tokenizers

Post-fix rerun (causal masks + `significant_0_05` + rotate-ceiling gate).

```bash
python python/experiment_hard_shared.py --scales S M M_wide --n-seeds 5
```

Artifact: `public/data/experiment_hard_shared.json`  
Verdict: **`SHARED_SLOTS_MIXED_HARD_LM` (10 / 13)**

## What held
- residual / hybrid: beat repeat, beat flat, recover structure; hybrid ≈ continuous on all scales
- residual ≈ continuous on S only
- radial: beats repeat + recovers structure; **not** ≈ continuous; **not** > flat

## What failed
- **No tokenizer LM beats the rotate/Bayes ceiling** (`lm_minus_rotate` CI_low > 0)

## LM means (cloud regen, 5 seeds)

| Scale/method | lm | Δ vs rotate |
|--------------|---:|------------:|
| S/continuous | 0.816 | 0.000 |
| S/hybrid | 0.802 | −0.014 |
| S/residual_vq | 0.784 | −0.032 |
| S/flat | 0.330 | −0.486 |
| S/radial | 0.204 | −0.612 |
| M/continuous | 0.804 | 0.000 |
| M/hybrid | 0.791 | −0.014 |
| M/residual_vq | 0.772 | −0.032 |
| M/flat | 0.405 | −0.399 |
| M/radial | 0.181 | −0.623 |
| M_wide/continuous | 0.804 | 0.000 |
| M_wide/hybrid | 0.792 | −0.012 |
| M_wide/residual_vq | 0.771 | −0.033 |
| M_wide/flat | 0.453 | −0.351 |
| M_wide/radial | 0.191 | −0.613 |

See `METHOD.md` — hard LM is Step 4 territory; main line is now Step 1→2.
