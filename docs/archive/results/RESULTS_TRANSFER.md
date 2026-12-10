# Cross-Idea transfer — measurement only (fixed S)

Unknown drawer count: **deferred** (S fixed at scale.n_slots).  
No new method yet — diagnose whether transfer already works.

```bash
cd python && python3 experiment_transfer.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_transfer.json`

## Protocol
**Leave-one-Idea-out:** for each cabinet \(c^*\), fit shared drawers \(σ\) using only *other* cabinets’ residuals; on \(c^*\) compose \(μ_{c^*}+σ_s\) and score cosine to true points.  
Compare to **in-sample** \(σ\) (fit with all cabinets) and to **cabinet-only** \(μ_{c^*}\).

Sigma modes:
- `true_slot_means` — donor mean residual per true slot id  
- `kmeans_residuals` — k-means donor residuals into fixed S (no slot labels)

## Results (oracle Ideas × true_slot_means)

| World | LOO cosine | vs cabinet-only (Δ) | gap LOO vs in-sample | prefer |
|-------|-----------:|--------------------:|---------------------:|-------:|
| additive | ~0.89–0.92 | ~0.04 | ~0.001 | ~1.00 |
| additive_hi_sep | ~0.98 | ~0.007 | ~0.000 | ~1.00 |
| close_cabinets | ~0.89–0.92 | ~0.04 | ~0.001 | ~1.00 |
| slot_dominates | ~0.92–0.94 | **~0.43–0.45** | ~0.001 | 1.00 |

`kmeans_residuals` matches `true_slot_means` almost exactly on these worlds.

## Reading (for review — no fix proposed yet)

1. **Transfer works.** LOO ≈ in-sample (gap ~0): drawers learned from other cabinets apply to a held-out cabinet.
2. **Prefer-true-slot ~1.0** under LOO: the transferred drawer codebook still ranks the right position first.
3. **When drawers “matter”:** large Δ vs cabinet-only only on `slot_dominates` (cabinets alone are weak). On `additive_hi_sep`, cabinets already explain the points, so drawers add little Δ — that is *not* a transfer failure.
4. **What’s not blocking us:** leave-one-Idea-out geometry with fixed S under oracle Ideas.  
5. **What could still be weak (later):** transfer after noisy peel Idea ids; transfer on real embeddings; merge/split cabinets while keeping σ.

## Verdict note
Automated claim labels used “Δ vs cabinet > 0.05”, which fails on easy worlds where cabinets dominate — misleading. The substantive finding is: **cross-Idea transfer is already strong on these synthetic worlds (tiny LOO gap).**
