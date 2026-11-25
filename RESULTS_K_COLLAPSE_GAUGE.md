# RESULTS — K-collapse context gauge (IMM-31)

**Overall: PASS.** Verify: **VERIFIED**. Mode bits banned at test.

## Claim
Sweep ICL/demo window size \(K\) for the mean-pool open chooser until chooser/path collapses; report equation vs empirical.

## Equation
- Mean-pool: \(h=(1/K)\sum f([x_i;y_i])\); \(\hat k=g([h;q])\); \(N_\mathrm{vec}=2K+1\); no architectural \(K_\mathrm{max}\).
- Lower: \(K=0\Rightarrow\mathbb{E}[k_\mathrm{acc}]=1/|L|=0.2\).
- Soft-attn contrast: \(\mathbb{E}[\alpha_i]\sim1/K\) (no upper collapse on clean demos).

## Empirical (mean-pool, 1500×20, 2 seeds)
| K | n_vec | k_acc | t1 | t4 | status |
|--:|------:|------:|---:|---:|:------:|
| 0 | 1 | 0.218 | 0.272 | 0.365 | COLLAPSED_CHANCE |
| 1 | 3 | 0.410 | 0.475 | 0.547 | DEGRADED |
| 2 | 5 | 0.533 | 0.592 | 0.662 | DEGRADED |
| 4 | 9 | 0.706 | 0.752 | 0.771 | DEGRADED |
| 8 | 17 | 0.850 | 0.879 | 0.887 | HEALTHY |
| 16 | 33 | 0.909 | 0.938 | 0.939 | HEALTHY |
| 32 | 65 | 0.979 | 0.982 | 0.982 | HEALTHY |
| 64 | 129 | 0.993 | 0.995 | 0.995 | HEALTHY |
| 128 | 257 | 1.000 | 1.000 | 1.000 | HEALTHY |

- Collapse low \(K\): **0**
- First HEALTHY: **8** (main sweep); **4** under IMM-24 budget 2000×25 (\(k=0.848\))
- Upper drop ≤128: **none**

## Verify
Fresh seed 7: K0 chance / K8 healthy / K128 healthy. Attack seed 11 @ K=8: zero/noise ≤0.21; wrong-law 0.059. **VERIFIED**.

## Artifacts
- `python/experiment_k_collapse_gauge.py`
- `python/verify_k_collapse_gauge.py`
- `public/data/experiment_k_collapse_gauge.json`
- `public/data/verify_k_collapse_gauge.json`
