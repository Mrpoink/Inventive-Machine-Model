# Foundational-form bakeoff vs IMM rails (IMM-43)

**Arm A: FAIL** · **Arm B: PASS** · Verify: **VERIFIED**  
`public_beat_claim=false` · `is_general_model=false` · mode bits banned as open-k

## Arm A — Energy Score emit (does NOT replace law+rebuild)

| Mech | t1_addr | t4_addr | path_cos t1/t4 | residual t1/t4 |
|------|--------:|--------:|---------------:|---------------:|
| hard_law_rebuild | **1.000** | **1.000** | 1.00 / 1.00 | 0 / 0 |
| soft_mix_snap | 0.004 | 0.004 | 0.73 / 0.72 | 0.73 / 0.75 |
| point_regress_snap | 0.063 | 0.051 | 0.74 / 0.73 | 0.67 / 0.69 |
| energy_score_emit | 0.025 | 0.021 | 0.73 / 0.72 | 0.72 / 0.73 |
| energy_score_flow | 0.100 | 0.047 | 0.75 / 0.73 | 0.67 / 0.71 |

Cold query-only k: MSE=0.195, ES=0.190 (chance=0.20). **ES alone does not close query-only k.**

## Arm B — Block-orth cyclic L_k + Hebbian bind

| σ mech | gorilla(+1) | σ cos |
|--------|------------:|------:|
| shared_frozen | 1.000 | 1.000 |
| shared_cab_prior | 1.000 | 1.000 |
| **block_orth_cyclic** | **1.000** | **1.000** |
| naked_thaw | 0.125 | 0.459 |
| block_orth_on_thawed | 0.000 | 0.459 |

| Bind mech | held w/ | held w/o | coords-only |
|-----------|--------:|---------:|------------:|
| hebbian_outer | 1.000 | 0.000 | 0.063 |
| softmax_dynamic_kv | 1.000 | 0.000 | 0.063 |

## Holes

- Free/soft emit: **info-theoretic multimodal** (still closed)
- Cold query-only k: **info-theoretic multimodal** (still closed)
- Open naming w/o bind: **info-theoretic** (still closed)
- Frozen σ codepath: **solvable as algebraic sharing** (block-orth); ring geometry still load-bearing

## Artifacts

- `public/data/experiment_foundational_form_bakeoff.json`
- `public/data/verify_foundational_form_bakeoff.json`
- `python/experiment_foundational_form_bakeoff.py`
- `python/verify_foundational_form_bakeoff.py`
