# Step 1 — unsupervised Idea discovery (messy worlds)

See `METHOD.md`. Rung goal: partition embeddings → Ideas without labels.

```bash
cd python && python3 experiment_ideas.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_ideas.json`  
Verdict: **`IDEA_DISCOVERY_MESSY_PROGRESS`**

## What “messy” means (the roadblock)

Cabinets (Ideas) are **not cleanly separable by raw distance** when:

| World | Failure mode |
|-------|----------------|
| `slot_dominates` | Shared drawers `σ` are larger than cabinet spacing — nearest-neighbor looks like **drawer**, not Idea |
| `close_cabinets` | Some Idea pairs nearly coincide |
| `heavy_noise` | Isotropic noise (milder stress here) |

## Means — proto Hungarian (5 seeds)

| World | kmeans | alt_minimize | alt_slot_first | oracle_μ |
|-------|-------:|-------------:|---------------:|---------:|
| blobs | 1.00 | 1.00 | 1.00 | 1.00 |
| additive | ~0.93–0.95 | ~0.98–1.00 | mixed | 1.00 |
| slot_dominates | **0.20** | **0.20** | **1.00** | ~0.72–0.75 |
| close_cabinets | ~0.77–0.80 | **1.00** | weak on S | 1.00 |
| heavy_noise | ~0.93–0.95 | ~0.98–1.00 | mixed | 1.00 |

## Reading

1. **Yes — the gap is separability.** Easy worlds: plain k-means finds Ideas. When drawers dominate, k-means collapses (~chance grouping).
2. **Even oracle centroids** only get ~0.72 on `slot_dominates` if you assign by nearest `μ` without removing `σ` — the geometry itself confuses cabinet identity.
3. **Fix direction:** peel the dominant factor first.
   - Drawers dominate → **`alt_slot_first`** (cluster slots → subtract → Ideas) → 1.00.
   - Cabinets close but drawers moderate → **`alt_minimize`** (Idea-first alternate) → 1.00.
4. Wrong init order hurts the other regime (slot-first on `close_cabinets` S is bad). Step 1 still needs a **selector** (which factor dominates) or a joint objective.

## Still open before calling Step 1 done
- Unknown \(C\) / \(S\)
- Real tokenizer embeddings (not synthetic additive)
- Automatic choose idea-first vs slot-first
