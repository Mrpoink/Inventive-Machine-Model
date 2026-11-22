# Results — raw-emb harder (CE + richer ctx)

**Config:** vocab=1000, seeds=2, epochs=30, windows=3000, seq=32  
**Device:** CPU  
**Artifact:** `public/data/experiment_phi_emb_harder.json`

## Verdict

**`EMB_HARDER_SIGNAL`**

| Check | Result |
|-------|--------|
| CE beats MSE by ≥0.02 seen | **yes** (0.118 vs 0.089) |
| Richer ctx (c16/h512) helps | **no** (0.047 &lt; CE c4) |
| Wiki hold ≥ 0.05 | **no** (~0) |

## Wiki (mean)

| Variant | seen | hold | rank |
|---------|------|------|------|
| raw_c4 | 0.010 | 0.004 | 215 |
| mlp_mse_c4_h256 | 0.089 | 0.000 | 198 |
| **mlp_ce_c4_h256** | **0.118** | 0.000 | **178** |
| mlp_ce_c8_h256 | 0.085 | 0.001 | 196 |
| mlp_ce_c16_h512 | 0.047 | 0.002 | 220 |
| res_ce_c8_h512 | 0.066 | 0.001 | 215 |

## Read

1. **CE-into-E helps seen** vs MSE (~3 pts absolute, better rank).  
2. **Longer/wider context hurts** at this budget (overfit / harder optimization).  
3. **Invent still dead** on Wiki. Raw-emb geometric invent on English is done for these levers.
