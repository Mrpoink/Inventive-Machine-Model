# Phi S0-lift — make Wiki look more like `det_nn` (frozen GloVe)

**Hope:** low.  
**Question:** Can a small contextual \(\Phi\) over frozen GloVe raise open-decode next-token hit rate on Wiki far above raw emb S0 (~0.01), with holdout masked from train loss?

## Setup
- Frozen \(E\) (GloVe). Decode = L2 NN into \(E\).
- Type holdout masked from **train** MSE only.
- Train/eval **window split** (default 70/30).
- Context length `--ctx` (default 4).

## \(\Phi\) families
| Name | What |
|------|------|
| `raw` | \(x = E_{w_t}\) (baseline S0; exclude self) |
| `bigram_mean` | \((E_{w_{t-1}}+E_{w_t})/2\) |
| `ctx_mlp` | MLP(\([E_{w_{t-k+1}},\ldots,E_{w_t}]\)) → predict \(E_{w_{t+1}}\) |
| `residual_ctx` | \(E_{w_t} +\) MLP(context) → predict \(E_{w_{t+1}}\) |

## Bars
| Verdict | Rule |
|---------|------|
| `PHI_NO_LIFT` | best Wiki `acc_seen` \< max(0.05, 5× raw open) |
| `PHI_S0_SIGNAL` | seen clears that bar; hold \< 0.05 |
| `PHI_INVENT` | hold ≥ 0.05 and signal |

Also require: `det_nn`/`raw` open ≥ 0.9 (sanity).

## Run (GPU)

```bash
cd python
python3 experiment_phi_s0_lift.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 30 \
  --n-det-seq 2000 --max-windows 3000 --ctx 4
```

Smoke:
```bash
python3 experiment_phi_s0_lift.py \
  --max-vocab 400 --n-seeds 1 --max-epochs 5 \
  --n-det-seq 400 --max-windows 600 --ctx 4
```
