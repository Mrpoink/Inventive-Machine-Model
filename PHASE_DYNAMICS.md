# Dynamics ablation — all \(g\) families

See [`PROBLEM_DYNAMICS.md`](PROBLEM_DYNAMICS.md).

## Spaces \(\mathcal{X}\)
- `emb` — \(x_t = E_{w_t}\)
- `idea` — \(x_t = \Phi(E_{w_t})\) composed \(\mu+\sigma\) (`pca_kmeans` map; decode still vs frozen \(E\))

## Dynamics \(g\)
| Name | Formula |
|------|---------|
| `nn1` | baseline: decode NN of \(x_t\) excluding self (S0) |
| `velocity` | \(x_t + \alpha(x_t - x_{t-1})\) |
| `residual_mlp` | \(x_t + f_\theta(x_t, x_{t-1})\) MSE-fit on non-holdout |
| `convex_blend` | \((1-\alpha)x_t + \alpha\mu_{c^*(x_t)}\) (Idea \(\mu\); emb uses k-means centers) |
| `newton_secant` | velocity proposal then pull to emb manifold: \(E[\mathrm{NN}(x_t+v)]\) |
| `linear_ss` | \(A x_t + B x_{t-1}\) MSE-fit on non-holdout |
| `soft_idea` | \(\sum_c \alpha_c\mu_c + v_\theta(x_t)\), \(\alpha=\mathrm{softmax}(q_\theta x_t)\) |

Decode: nearest row of frozen \(E\) (L2). Holdout types masked from **train** loss only.  
Learned \(g\): fit on a **train window split** (`--train-frac`, default 0.7); all metrics on the held-out windows.

## Metrics
- `acc_seen` / `acc_hold` — open NN decode on eval windows
- `s0` — \(\mathbb{P}(w_{t+1}=\mathrm{NN}_{\neq w_t}(x_t))\) on eval
- `fp_hold` — rate predictions ∈ holdout on clean Wiki windows (no holdout gold)
- `state_mse` — \(\|\hat{x}-x_{\mathrm{next}}\|^2\) on eval

## Sanity (must hold before trusting GPU numbers)
| Check | Expect |
|-------|--------|
| `det_nn` / `emb` / `nn1` `acc_seen` | ≥ 0.9 |
| `wiki` / `emb` `s0` | ≪ 0.05 |
| `det_nn` hold invent for some \(g\) | can be >0 (geometry) |
| `wiki` `acc_hold` | not a win unless ≥ 0.05 **and** FP low |

## Latest GPU result

**`DYN_NO_WIKI_INVENT`** — see [`RESULTS_PHASE_DYNAMICS.md`](RESULTS_PHASE_DYNAMICS.md).  
Sanity checks green; best Wiki hold ≈ 0.007 (bar 0.05). Learned \(g\) lifts Wiki seen (~0.07–0.10) but not invent.

## Run (GPU)

```bash
cd python
python3 experiment_dynamics_ablation.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 30 \
  --n-det-seq 2000 --max-windows 3000 --fixed-cs 256,8
```

Smoke:
```bash
python3 experiment_dynamics_ablation.py \
  --max-vocab 400 --n-seeds 1 --max-epochs 4 \
  --n-det-seq 400 --max-windows 600 --fixed-cs 32,4 \
  --spaces emb --dyn nn1 velocity residual_mlp
```
