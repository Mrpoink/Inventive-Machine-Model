# Step 1 — unsupervised Idea discovery

See `METHOD.md` for the full ladder. This rung: partition embeddings → Ideas (cabinets) **without labels**. Shared positions are deferred to Step 2.

```bash
cd python && python3 experiment_ideas.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_ideas.json`  
Verdict: **`IDEA_DISCOVERY_PASS`**

## Means (proto Hungarian; 5 seeds)

| Scale/world/method | proto_H | ARI |
|--------------------|--------:|----:|
| */blobs/{kmeans,spherical,seq_mean,oracle} | **1.00** | 1.00 |
| S/additive/kmeans | ~0.93 (some seeds 0.825) | ~0.92 |
| M/additive/kmeans | ~0.95 | ~0.94 |
| */additive_hi_sep/kmeans | **1.00** | 1.00 |
| */random | ~0.3 | ~0 |

## Reading

1. **Sanity works:** when Ideas are separated blobs, k-means finds them perfectly.
2. **Additive \(μ+σ\)** with moderate separation: k-means still recovers Idea ids well on prototypes (cabinets are still the dominant axis). Occasional seed merges on S.
3. That does **not** finish Step 1 for the product. Still open: unknown \(C\), overlapping Ideas, tokenizer/LM embeddings (not synthetic), sequence-only discovery without a clean prototype table.
4. Next build rung: **Step 2 — shared position hand** given discovered (or oracle) Ideas — or harden Step 1 on messier worlds first if you prefer.
