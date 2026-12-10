# Raw-emb harder push (no Idea)

Follow-up to `PHASE_PHI_S0.md`. Idea space dropped.

## Levers
1. **CE into frozen \(E\)** — \(\mathrm{softmax}(-\| \hat x - E_i\|^2 / T)\); holdout ids never train targets.
2. **Richer context** — longer `--ctx`, wider MLP.

## Variants
| Name | Φ | loss | ctx | hidden |
|------|---|------|-----|--------|
| `raw_c4` | raw | — | 4 | — |
| `mlp_mse_c4_h256` | ctx_mlp | mse | 4 | 256 |
| `mlp_ce_c4_h256` | ctx_mlp | ce_l2 | 4 | 256 |
| `mlp_ce_c8_h256` | ctx_mlp | ce_l2 | 8 | 256 |
| `mlp_ce_c16_h512` | ctx_mlp | ce_l2 | 16 | 512 |
| `res_ce_c8_h512` | residual_ctx | ce_l2 | 8 | 512 |

## Bars
- Invent: Wiki hold ≥ 0.05
- CE helps: `mlp_ce_c4` seen ≥ MSE + 0.02
- Richer helps: `mlp_ce_c16_h512` seen ≥ `mlp_ce_c4` + 0.02

## Run
```bash
cd python
python3 experiment_phi_emb_harder.py \
  --max-vocab 1000 --n-seeds 2 --max-epochs 30 \
  --n-det-seq 2000 --max-windows 3000
```
