# Lattice stability fixes vs baseline rails (IMM-39)

**Overall: `VERIFIED`.** Not a drop-rails test. `public_beat_claim=false`.

Both arms keep law+rebuild + text traj ICL (mode bits banned). Treatment adds stronger lattice-target middle, longer demos, structure-in-train, residual damping, optional emit mix.

## Headline

| Meter | baseline_rails | stability_fixes | Δ |
|-------|---------------:|----------------:|--:|
| k_acc | 0.858 | 0.963 | +0.104 |
| t1_addr | 0.897 | 0.979 | +0.081 |
| t4_addr | 0.912 | 0.983 | +0.071 |
| residual_frac ↓ | 2.366 | 0.279 | +2.087 |
| nested_middle_cos | 0.291 | 0.756 | +0.465 |
| emit_yhat_addr | 0.727 | 0.913 | +0.187 |
| coding_nest | 0.966 | 0.904 | -0.062 |

Stability wins: **['t4_addr', 'residual_frac', 'nested_middle_cos', 'emit_yhat_addr']** (n=4). `stability_improves=True`.

## Stack (both arms)

- law+rebuild lattice targets
- frozen μ/σ
- text traj ICL for k (mode bits off)

## Treatment-only levers

- stronger middle: epochs 20 → 40
- longer demos: M=4 → M=12
- structure-in-train: 50/50 nested+flat EmbMiddle pretrain
- residual damping: ŷ = x + α·MLP, α=0.5
- optional emit mix: gold y + ŷ → CatalogEmit

## Reading

Stability fixes beat baseline on ≥2 lattice-stability meters while keeping rails load-bearing; traps still die; no public beat.

## Artifacts

- `public/data/experiment_lattice_stability_fixes.json`
- `python/experiment_lattice_stability_fixes.py`
- `python/verify_lattice_stability_fixes.py`
