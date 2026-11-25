# Contractive Energy-Score free emit (IMM-44)

**Overall: `PASS`.** Adversarial verify: **`VERIFIED`**.  
`public_beat_claim=false`. **`is_general_model=false`**. Mode bits banned as open-\(k\).

Hypothesis: orthogonal norm-matched \(x=[\mu;\sigma]\) + basin noise \(\xi\sim\mathcal N(0,\tau^2 I)\) (\(\tau\approx0.25\,d_{\min}\)) + Energy Score \(\beta=1\) (\(M=8\)) + unrolled free BPTT \(T=4\) (zero snap between steps; NN-decode only at readout) can replace hard law+rebuild as the emit lock.

Kept ON: `text_traj_icl` / `e2e_middle_Lk` + `shared_cab_prior`.  
Turned OFF for candidate: `hard_law_rebuild` (reported as baseline only). Free dynamics are **law-id conditioned** (same gold-\(k\) privilege as hard rebuild at emit-lock eval; chooser rails supply \(k\) elsewhere).

## Scorecard (2-seed mean)

| Mech | t1_addr | t4_addr | Verdict | Role |
|------|--------:|--------:|:-------:|------|
| **free_yhat_nn_snap** (candidate) | **1.000** | **0.871** | **PASS** | zero rebuild between steps |
| hard_law_rebuild | 1.000 | 1.000 | PASS | baseline |
| soft_snap | 0.624 | (fail t4) | FAIL | baseline |
| point_snap_between | FAIL | FAIL | FAIL | prior free form |

| Gate | Value | Need | Pass |
|------|------:|------|:----:|
| Contraction \(\rho\) | **0.360** | \(<0.70\) | ✓ |
| cold query-only \(k\) | 0.155 | \(\le0.35\) (~chance \(0.20\)) | ✓ |
| e2e unlabeled \(k\) | 0.883 | \(\ge0.50\) | ✓ |
| fair compose (raw path cos) | 0.995 | \(\ge0.40\) | ✓ |
| shared_cab_prior gorilla | 1.000 | \(\ge0.95\) | ✓ |
| thaw gorilla | dies | \(\le0.50\) | ✓ |

**`replaces_hard_law_rebuild=true`** on this gate. Not a public beat.

## Adversarial VERIFIED

Fresh seed **7**: hard_t1=1.0; soft_t1=0.721; free_t1=1.0; free_t4=0.862; \(\rho=0.370\); cold_k=0.23; e2e_k=0.865; gorilla=1.0; thaw=0.234. `hard_fails=[]`.

## Caveats

- Free emit is **law-conditioned continuous** dynamics — not open emit without \(k\). Chooser rails remain load-bearing for open-\(k\).
- Cold query-only \(k\) stays chance; unlabeled window still needed (honesty holds).
- Prior foundational-form ES FAIL lacked contraction/basin noise/free BPTT and snapped between steps.
- No public suite beat.

## Artifacts

- `public/data/experiment_contractive_es_emit.json`
- `public/data/verify_contractive_es_emit.json`
- `python/experiment_contractive_es_emit.py`
- `python/verify_contractive_es_emit.py`
