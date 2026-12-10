# Peel test — Idea clustering + differentiation

```bash
cd python && python3 experiment_ideas_peel.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_ideas_peel.json`  
Verdict: **`PEEL_CLUSTERING_PASS`**

## Methods
| Method | Behavior |
|--------|----------|
| `kmeans` | Cluster Ideas on raw embeddings |
| `alt_minimize` | Idea-first peel |
| `alt_slot_first` | Drawer-first peel |
| `auto_peel` | Try both; keep lower additive recon error |

## Metrics
- **H (Hungarian)** — recovered Idea ids vs truth  
- **sep_ratio** — inter-cabinet / intra-cabinet distance in the method’s view (after peel: debiased space)

## Headline results
| World | kmeans H | auto_peel H | Notes |
|-------|---------:|------------:|-------|
| blobs | 1.00 | 1.00 | sanity |
| slot_dominates | **0.20** | **1.00** | drawers loud → must peel drawers first |
| close_cabinets | ~0.77–0.80 | **1.00** | auto picks idea-first |
| additive | ~0.93–0.95 | ~0.98–1.00 | |

`auto_peel` selects the right order; Idea clumps become sharply differentiated after the correct peel (`sep_ratio` jumps vs raw k-means on messy worlds).
