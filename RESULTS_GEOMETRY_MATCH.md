# Results — geometry match technique battery

**Artifact:** `public/data/experiment_geometry_match_ablation.json`  
**Verdict:** `GEOM_MATCH_WEAK`

| Technique | recover_seen | s0_seen |
|-----------|--------------|---------|
| identity | 0.397 | 0.011 |
| center | 0.396 | 0.011 |
| procrustes | 0.390 | 0.011 |
| linear_lstsq | 0.305 | 0.013 |
| cca | 0.009 | 0.001 |
| mlp | 0.299 | 0.013 |
| infonce | 0.114 | 0.006 |
| sinkhorn | 0.290 | 0.015 |

No technique made Wiki next-token local (S0 still ~0.01–0.015). Aligning X↔Y does not unlock invent geometry.
