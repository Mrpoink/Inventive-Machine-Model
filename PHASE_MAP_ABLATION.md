# Map ablation — peel k-means vs PCA+grid vs PCA+k-means

**Question:** Does a better/different emb→Idea map move Phase-1 invent on `det_nn`, or only change recon?

## Maps

| Name | Fit | Encode |
|------|-----|--------|
| `peel_kmeans` | auto_peel μ+σ (current) | joint argmin |
| `pca_grid` | PCA; quantile bins on PC1×PC2 → C×S | bin assign; inverse-PCA centers |
| `pca_kmeans` | PCA→d; peel k-means on z | joint on z; inverse-PCA compose |
| `time_*` | same as above on `concat(e, β t)` | per-position t∈[0,1]; β≈0.2·median‖e‖ |

## Protocol

1. **Map quality** on GloVe vocab: coverage, recon, self-recover  
2. **Invent (approved):** `det_nn` walk + type holdout; arms `flat_untied tied_ce raw_dist lattice_A`  
3. **WikiText check:** same maps + short heads (expect invent still ~0; S0 still broken)

Pass interesting if `pca_*` lattice/raw hold on det_nn beats `peel_kmeans` by ≥0.02 without collapsing seen.

## Run

```bash
cd python
python3 experiment_map_ablation.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 40 \
  --fixed-cs 256,8 --pca-dim 16
```

Artifact: `public/data/experiment_map_ablation.json`
