# Results — dynamics \(g\) ablation (GPU)

**Machine:** BigDaddysUbuntuMachine (CUDA)  
**Config:** vocab=1000, seeds=2, epochs=30, n_det=2000, max_windows=3000, fixed_cs=256,8  
**Script:** `python/experiment_dynamics_ablation.py`  
**Artifact (local):** `public/data/experiment_dynamics_ablation.json`

## Verdict

**`DYN_NO_WIKI_INVENT`**

| Check | Result |
|-------|--------|
| det_nn emb nn1 high | pass (1.0) |
| wiki emb S0 low | pass (≈0.0097) |
| some det hold invent | pass (best det hold = 1.0 via nn1) |
| wiki hold ≥ 0.05 | **fail** (best ≈ 0.007) |

## Wiki / emb (mean over seeds)

| \(g\) | s0 | seen | hold | fp |
|-------|-----|------|------|-----|
| nn1 | 0.010 | 0.010 | 0.007 | 0.026 |
| velocity | 0.010 | 0.007 | 0.001 | 0.001 |
| residual_mlp | 0.010 | 0.084 | 0.002 | 0.001 |
| convex_blend | 0.010 | 0.007 | 0.001 | 0.000 |
| newton_secant | 0.010 | 0.007 | 0.001 | 0.001 |
| linear_ss | 0.010 | 0.073 | 0.000 | 0.000 |
| soft_idea | 0.010 | 0.105 | 0.000 | 0.000 |

Learned \(g\) improves **seen** a bit (soft_idea ~0.10 vs nn1 ~0.01) but **not invent**.

## Controls (emb)

- `det_nn` + nn1: perfect geometric invent (hold=1).
- `det_nn` + residual_mlp / linear_ss: learn the NN jump (seen≈0.97, hold≈0.8–0.98).
- velocity / newton_secant / convex: fail on det_nn (wrong physics for discrete NN walks).

## Idea space

- det_nn S0 drops to ~0.28–0.36 (quantized map loses pure NN structure).
- Wiki idea S0 stays ~0.005–0.007 — **codec did not make Wiki locally geometric**.

## Interpretation

Same wall as Phase 0/map ablations: Wiki next-token is not a low-order geometric step in GloVe (or pca_kmeans Idea compose). Explicit Newton/velocity formulas are the wrong motion; learned small \(g\) fits det_nn but does not transfer invent to Wiki.
