# Map ablation — DONE

Protocol: [`PHASE_MAP_ABLATION.md`](PHASE_MAP_ABLATION.md)

```bash
python3 experiment_map_ablation.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 40 \
  --fixed-cs 256,8 --pca-dim 16
```

## Verdict: `MAP_HELPS_DET_NN` (narrow)

`pca_kmeans` lifts **lattice** hold on `det_nn` vs peel (~0.71 vs ~0.65).  
`pca_grid` **hurts** lattice (hold ~0.12; self-recover ~0.007).  
`raw_dist` unchanged (~0.92) — it does not use the map.  
**WikiText invent still dead** for every map.

## Map quality

| Map | recon | coverage | self-recover |
|-----|-------|----------|--------------|
| peel_kmeans | ~0.0027 | ~0.71 | ~0.41 |
| pca_grid | ~0.0090 | ~0.82 | **~0.007** |
| pca_kmeans | ~0.0046 | ~0.80 | ~0.32 |

## det_nn invent (hold / seen) — lattice & raw

| Map | lattice hold | lattice seen | raw hold |
|-----|--------------|--------------|----------|
| peel_kmeans | 0.648 | ~0.57 | **0.921** |
| pca_grid | 0.121 | ~0.13 | 0.921 |
| **pca_kmeans** | **0.714** | ~0.69 | 0.921 |

## WikiText

All maps: hold ≈ 0 (invent dead). Matches S0 — map choice does not create emb-NN language.

## Takeaway

- PCA→peel (`pca_kmeans`) is a **small win for the Idea lattice codec** on geometric walks.  
- Bare PCA×grid is a weak Idea map (high coverage, almost no recover).  
- Still **below raw_dist** on the probe; still **no Wiki invent**.  
- Next invent push should not expect map tweaks alone to cross S0.
