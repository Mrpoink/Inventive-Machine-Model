# Hard LM suite on shared-slot tokenizers

> **Audit update:** verdict `PASS` was **invalid** (wrong significance key;
> missing causal masks in eval; weak flat Gumbel baseline; task ≈ rotate
> ceiling). Treat as MIXED. See `AUDIT.md`. Eval fixes landed in code; regenerate
> JSON before citing new numbers.

Same previous hard test (`experiment_hard.py`: 80% slot-rotate sequences, repeat≈0.001, rotate≈0.80) run on:

- **radial** — distance-from-centroid slots  
- **residual_vq** — shared residual codebook  
- **hybrid** — radial + residual direction  
- baselines: **continuous**, **flat_codebook**

```bash
python python/experiment_hard_shared.py --scales S M M_wide --n-seeds 5
```

Artifact: `public/data/experiment_hard_shared.json`  
Verdict: `SHARED_SLOTS_PASS_HARD_LM`

## LM means (5 seeds)

| Scale/method | token | lm | Δ vs repeat | clus_H | slot_perm |
|--------------|------:|---:|------------:|-------:|----------:|
| S/continuous | 0.957 | **0.816** | +0.814 | — | — |
| S/hybrid | 0.899 | **0.786** | +0.784 | 0.935 | 0.965 |
| S/residual_vq | 0.898 | 0.773 | +0.771 | 0.935 | 0.965 |
| S/flat | 0.270 | 0.267 | +0.265 | — | — |
| S/radial | 0.234 | 0.197 | +0.195 | 0.935 | 0.900 |
| M/continuous | 0.917 | **0.804** | +0.803 | — | — |
| M/hybrid | 0.887 | **0.792** | +0.791 | 0.947 | 0.997 |
| M/residual_vq | 0.887 | 0.772 | +0.771 | 0.947 | 0.998 |
| M/flat | 0.253 | 0.342 | +0.341 | — | — |
| M/radial | 0.203 | 0.177 | +0.176 | 0.947 | 0.972 |
| M_wide/continuous | 0.913 | **0.804** | +0.803 | — | — |
| M_wide/hybrid | 0.887 | **0.794** | +0.793 | 0.947 | 0.997 |
| M_wide/residual_vq | 0.886 | 0.771 | +0.771 | 0.947 | 0.998 |
| M_wide/flat | 0.274 | 0.435 | +0.434 | — | — |
| M_wide/radial | 0.208 | 0.186 | +0.185 | 0.947 | 0.972 |

Hybrid vs continuous LM: not significantly different (p≈0.22–0.29). Radial fails the hard LM.
