# Experimental results

100 runs: 5 scales × 4 methods × 5 seeds. Paired two-sided t-tests across matched seeds; 95% Student-t CIs. α = 0.05.

```bash
python python/experiment.py --scales S M L M_wide M_axes3 --n-seeds 5
```

Artifact: `public/data/experiment_results.json`

## Headline

**Slotform invents usable embeddings and crushes a flat discrete codebook** (significant on every scale, huge effect sizes).  
**Against a continuous MLP embedding, Slotform is statistically tied** on LM accuracy at M/L/wide/axes variants — not a significant win once you leave the smallest scale.

Structure recovery (with commitment loss): **cluster ≈ 100%, slot/diagonal ≈ 100%** at every scale.

Without cluster/slot labels (`slotform_unsupervised`): still beats flat codebook, but **loses to continuous** on token recovery and often on LM; diagonal slots do **not** emerge (slot≈0).

Best Slotform LM scale in this sweep: **M** (24 clusters × 5 slots).

## Size variants

| Scale | Tokens | Notes |
|-------|--------|-------|
| S | 40 | 8×5, small net |
| M | 120 | 24×5, default |
| L | 240 | 48×5, larger net / more noise |
| M_wide | 120 | wider hidden/embed |
| M_axes3 | 120 | 3×5 funnel instead of 5×5 |

## LM next-token accuracy (mean [95% CI])

| Scale | continuous | flat_codebook | slotform | slotform_unsup |
|-------|------------|---------------|----------|----------------|
| S | 0.554 [0.539,0.569] | 0.231 [0.172,0.289] | **0.566** [0.558,0.574] | 0.361 [0.304,0.419] |
| M | 0.569 [0.559,0.580] | 0.230 [0.169,0.292] | 0.567 [0.555,0.579] | 0.540 [0.512,0.569] |
| L | 0.564 [0.558,0.570] | 0.240 [0.187,0.293] | 0.566 [0.557,0.574] | 0.553 [0.542,0.563] |
| M_wide | 0.561 [0.558,0.565] | 0.241 [0.164,0.318] | 0.560 [0.547,0.573] | 0.547 [0.535,0.560] |
| M_axes3 | 0.569 [0.559,0.580] | 0.230 [0.169,0.292] | 0.562 [0.550,0.574] | 0.492 [0.445,0.540] |

## Token recovery (mean)

| Scale | continuous | flat | slotform | slotform_unsup |
|-------|------------|------|----------|----------------|
| S | 0.969 | 0.260 | **0.989** | 0.626 |
| M | 0.958 | 0.235 | 0.961 | 0.755 |
| L | 0.882 | 0.136 | 0.884 | 0.481 |
| M_wide | 0.959 | 0.238 | 0.962 | 0.877 |
| M_axes3 | 0.958 | 0.235 | 0.957 | 0.640 |

## Significance (LM, slotform vs controls)

- **vs flat_codebook:** significant win on **all 5 scales** (Δ ≈ +0.32 to +0.34, p ≪ 0.001, Cohen’s d ≈ 6–8).
- **vs continuous:** **no significant LM win** at M/L/M_wide/M_axes3; S is +0.012 (p≈0.07, not significant at α=0.05). Token recovery *is* significantly better on S only.

## Interpretation

1. The **architecture can create its own embeddings** — discrete cluster+slot codes recover identity and feed a tiny LM.
2. The **shared discrete factorization matters vs a naive flat codebook**.
3. A **continuous encoder is a strong baseline**; with structure supervision Slotform matches it, but does not clearly beat it on LM in this synthetic setup.
4. **Size:** M is enough; L does not help LM; M_wide helps unsupervised token recovery; M_axes3 (3 axes) is slightly worse unsupervised.
5. **Diagonal geometry needs a training signal** — it does not appear from token loss alone.

## Novelty

Partly novel as a *design* (shared diagonal slots across clusters), not a new paradigm. Family: VQ-VAE / product quantization / hierarchical discrete latents / Gumbel bottlenecks.
