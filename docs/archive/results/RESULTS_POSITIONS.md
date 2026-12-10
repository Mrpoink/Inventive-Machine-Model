# Step 2 — shared position hand (given Ideas)

```bash
cd python && python3 experiment_positions.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_positions.json`

## What this step is
Step 1 found **cabinets** (Ideas).  
Step 2 fits the **shared drawers** (`σ_s`) so every Idea reuses the same position codes: \(e = \mu_c + \sigma_s\).

## Hands
- `labeled_residual` — μ from Idea labels; shared σ = k-means on residuals (aligned to true slot ids for scoring)
- `residual_vq` — same family, unsupervised fit then μ snapped to Ideas
- `radial` — distance-to-centroid ranks (weak control)

Idea sources: `oracle`, `auto_peel`, `alt_slot_first`, `alt_minimize`.

## Headline (prefer_true_slot)
| Setup | prefer |
|-------|-------:|
| oracle Ideas + labeled_residual | **~0.99–1.00** |
| auto_peel + labeled_residual on slot_dominates | **~1.00** (even if Idea H ~0.72–0.75 on samples) |
| oracle + radial | much weaker (~0.2) |

**Step 2 works when Ideas are known:** shared residual drawers prefer the true position. Radial remains a weak hand. Peel→hand pipeline is usable on drawer-dominated data.
