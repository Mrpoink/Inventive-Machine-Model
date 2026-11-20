# Never-seen answer experiments

> **Audit update:** numbers below are historical. Independent review judged the
> “never-seen invention” claim **INVALID** under this protocol (Δ-from-slot-only
> + jump/Δ trained on holdout ≈ trivial rotate rule). See `AUDIT.md`.

Protocol: hold out ~25% of `(c,s)` answer tokens from ID-style losses; train structural jump + Δslot (including on holdout positions); decode by compose `μ_c+σ_s` + NN. Closed-exclude cannot emit holdouts; closed-include is leaky upper bound.

```bash
python python/experiment_never_seen.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_never_seen.json`  
Verdict: `NEVER_SEEN_ANSWERS_SUPPORTED`

## Means (5 seeds)

| Scale/method | holdout | seen | chance |
|--------------|--------:|-----:|-------:|
| S/open_true | 0.812 | 0.817 | 0.025 |
| S/open_residual | 0.733 | 0.708 | 0.025 |
| S/open_hybrid | 0.648 | 0.704 | 0.025 |
| S/open_radial | 0.313 | 0.202 | 0.025 |
| S/open_flat | 0.006 | 0.018 | 0.025 |
| S/closed_exclude | 0.000 | 0.822 | 0.025 |
| S/closed_include | 0.812 | 0.817 | 0.025 |
| M/open_true | 0.805 | 0.804 | 0.008 |
| M/open_residual | 0.538 | 0.572 | 0.008 |
| M/open_hybrid | 0.611 | 0.726 | 0.008 |
| M/open_radial | 0.097 | 0.166 | 0.008 |
| M/open_flat | 0.002 | 0.011 | 0.008 |
| M/closed_exclude | 0.000 | 0.806 | 0.008 |
| M/closed_include | 0.805 | 0.804 | 0.008 |

True lattice matches the leaky ceiling; residual/hybrid beat chance and flat; closed-exclude stays at 0.
