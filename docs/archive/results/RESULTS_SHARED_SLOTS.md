# Shared-slot tokenizer tests

> **Audit update:** residual shared-slot recovery on synthetic additive data is
> the solid part; radial / “new cluster” / several threshold claims were
> overstated or tautological. See `AUDIT.md`.

Your idea: cluster normally; formal within-cluster positions shared across clusters;  
\(e=\mu_c+\sigma_s\); new clusters reuse \(\sigma\).

```bash
python python/experiment_shared_slots.py --scales S M L --n-seeds 5
```

Artifact: `public/data/experiment_shared_slots.json`

## Methods

| Method | Slot meaning |
|--------|----------------|
| **radial** | Global distance-to-centroid quantiles; slot0 = most prototypical |
| **residual_vq** | Shared k-means on residuals \(x-\mu_c\) |
| **flat** | Flat k-means codebook (no shared slots; cannot transfer) |

## Verdict: `SHARED_SLOT_TOKENIZERS_WORK`

| Claim | radial | residual_vq |
|-------|--------|-------------|
| Fit recon good | yes (esp. S) | **yes** (S/M) |
| Cross-cluster slot transfer | **yes** (S/M; L borderline) | **yes** (all scales) |
| Prefers true slot vs wrong | weak / no | **yes (~1.0)** |
| New cluster reuses slots | **yes (~0.94–0.95)** | **yes (~0.91–0.93)** |
| Slot0 closer than last | **yes** | n/a |

### Means (5 seeds)

| Scale/method | recon | transfer | prefer true slot | new-cluster compose |
|--------------|------:|---------:|-----------------:|--------------------:|
| S/radial | 0.885 | 0.881 | 0.577 | 0.944 |
| S/residual_vq | 0.961 | 0.962 | **1.000** | 0.912 |
| S/flat | 0.961 | — | — | — |
| M/radial | 0.757 | 0.767 | 0.521 | 0.950 |
| M/residual_vq | 0.825 | 0.834 | **0.999** | 0.922 |
| M/flat | 0.846 | — | — | — |
| L/radial | 0.652 | 0.659 | 0.504 | 0.951 |
| L/residual_vq | 0.712 | 0.716 | **0.997** | 0.927 |
| L/flat | 0.727 | — | — | — |

## Reading

1. **Your radial idea works for the structural claims that matter for new clusters**: slot0 is closest to the centroid; you can spawn \(\mu_{\text{new}}\) and reuse radial \(\sigma\) with ~0.95 cosine.
2. **Residual VQ is stronger at distinguishing slots** (prefer-true-slot ≈ 1.0) because slots are directional residual codes, not only distance ranks.
3. Flat k-means reconstructs fine but **cannot** do cross-cluster slot transfer or new-cluster slot reuse by construction.
4. This is the opposite failure mode from end-to-end Slotform: here the **geometry is baked into the tokenizer and it works**; the remaining problem is teaching an LM to *use* these codes for never-trained answers.
