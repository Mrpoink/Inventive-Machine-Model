# Hopfield emit descent gate (IMM-45)

**Overall: `FAIL`.** Adversarial verify: **`VERIFIED`**.  
`public_beat_claim=false`. **`is_general_model=false`**. Mode bits banned as open-\(k\).

Hypothesis: iterative modern-Hopfield / GD energy descent on \(E(y;x,h)\) for \(K\) steps, free rollout with **zero** law+rebuild snap between steps (NN-decode only at readout), replaces hard law+rebuild / beats 1-step Energy Score.

Kept ON: `text_traj_icl` / `e2e_middle_Lk` honesty (cold query-only \(k\) ~chance) + `shared_cab_prior`.

## Scorecard (2-seed mean)

| Mech | t1_addr | t4_addr | path_cos t1/t4 | ρ | Verdict |
|------|--------:|--------:|---------------:|--:|:-------:|
| **hard_law_rebuild** | **1.000** | **1.000** | 1.00 / 1.00 | — | **PASS** |
| soft_mix_snap | 0.004 | 0.004 | 0.73 / 0.72 | — | FAIL |
| energy_score_1step | 0.039 | 0.023 | 0.74 / 0.73 | — | FAIL |
| **hopfield_descent** | **0.127** | **0.092** | 0.77 / 0.74 | **0.096** | **FAIL** |
| hopfield_gd_descent | 0.123 | 0.123 | 0.77 / 0.76 | 0.750 | FAIL |

Gates for replace: t1≥0.90, t4≥0.75, path_cos ≥0.85/0.70, zero≤0.08, shuffle≤0.20. Only hard law+rebuild clears.

## Ancillary gates (mirror IMM-44)

| Gate | Value | Need | Pass |
|------|------:|------|:----:|
| Hopfield ρ (1-step map) | **0.096** | recorded; `<1` | ✓ contractive |
| cold query-only \(k\) (Hopfield) | 0.183 | ≤0.35 (~chance 0.20) | ✓ |
| fair compose proxy (not tank) | mid 0.826 / hop 0.864 / Δ+0.037 | mid/hop ≥0.75; Δ≥−0.15 | ✓ |
| shared_cab_prior gorilla / σcos | 1.000 / 1.000 | ≥0.95 / ≥0.99 | ✓ |

**`hopfield_replaces_law_rebuild=false`.** Contraction alone does not grant emit lock.

## Reading

- Free Hopfield attractor dynamics sharpen toward catalog memories but **do not identify which law mode is correct** without gold-\(k\) / typed rebuild — same info-theoretic multimodal hole as IMM-43 1-step ES.
- ρ≪1 (modern Hopfield map strongly contractive) yet t1≈0.13 — **contraction ≠ emit lock**.
- Cross-ref IMM-44 contractive ES: that PASS uses ortho \([\mu;\sigma]\) lattice + basin noise + **law-id-conditioned** free BPTT (gold-\(k\) privilege). This gate tests **unconditioned** free Hopfield on the standard lattice; candidacy fails.

## Adversarial VERIFIED

Fresh seed **7**: hard_t1=1.0; hop_t1=0.152; hop_t4=0.039; es_t1=0.055; soft_t1=0.027; ρ=0.096; cold_k_hop=0.20; fair_compose=0.864; prior_gorilla=1.0. `hard_fails=[]`.

## Artifacts

- `public/data/experiment_hopfield_emit_descent.json`
- `public/data/verify_hopfield_emit_descent.json`
- `python/experiment_hopfield_emit_descent.py`
- `python/verify_hopfield_emit_descent.py`
