# Map ablation — DONE (incl. time-aug)

Protocol: [`PHASE_MAP_ABLATION.md`](PHASE_MAP_ABLATION.md)

```bash
python3 experiment_map_ablation.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 40 \
  --fixed-cs 256,8 --pca-dim 16
```

## Verdict

1. **`MAP_HELPS_DET_NN` (narrow):** `pca_kmeans` > `peel_kmeans` on lattice hold.  
2. **`TIME_NO_GAIN`:** best `time_*` lattice hold does **not** beat best non-time by ≥0.02.  
3. **Wiki invent still dead** for every map (S0 wall intact).

## det_nn lattice hold (2-seed mean)

| Map | Lattice hold | vs peel |
|-----|--------------|---------|
| peel_kmeans | 0.648 | — |
| pca_grid | 0.121 | worse |
| **pca_kmeans** | **0.714** | **best** |
| time_peel_kmeans | 0.535 | worse |
| time_pca_grid | 0.185 | still weak |
| time_pca_kmeans | 0.686 | slightly under pca_kmeans |

`raw_dist` hold ≈ 0.92 for all (map unused).

## Time-aug notes

- `aug = concat(e, β t)`, `β ≈ 0.2 · median‖e‖`, `t∈[0,1]` by position.  
- Address shift t=0→1: peel time ~0.6 (unstable ids); pca_kmeans time ~0.01 (mostly stable).  
- Time did **not** break Wiki invent; did **not** beat static `pca_kmeans` on det_nn.

## Takeaway

Extra time dim ≠ wall-breaker. At best a codec tweak; here it mostly tied or hurt vs the best static map (`pca_kmeans`).
