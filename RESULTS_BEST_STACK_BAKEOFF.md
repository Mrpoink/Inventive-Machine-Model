# Best-stack bakeoff (IMM-41)

**Overall: `PASS` vs prior best rails.** Adversarial: **`VERIFIED`**.  
`public_beat_claim=false`. Mode bits banned at test. `is_general_model=false`.

Folded verified anneal wins (e2e unlabeled middle→Lk, shared cab prior) + lattice stability (M=12, structure-in-train, residual α=0.5) into the rails spine; baked off vs prior best rails + ComposeTF fair baseline.

## Proxies (2-seed mean)

| Proxy | prior_best_rails | composed_anneal_wins | ComposeTF |
|-------|-----------------:|---------------------:|----------:|
| geom fair all-sup @0.8 (emb_cos) | 0.4661 (0.780) | (same geom world) | 0.2862 (0.747) |
| walks half-sup @0.8 (emb_cos) | 0.0000 (0.057) | (same) | 0.0000 (0.073) |
| unlabeled traj k_acc | 0.5352 | **0.6888** | n/a |
| invent+bind held w/ / w/o | — | **1.000 / 0.000** | n/a |
| T-step path cos (text ICL) | 0.9423 | **0.9884** | n/a |
| t4_addr | 0.8802 | **0.9714** | n/a |
| gorilla (freeze/prior) | 1.0000 freeze | **1.0000 prior** (thaw 0.148) | n/a |
| residual_frac ↓ | 2.585 | **0.254** | n/a |
| nested_middle_cos | 0.259 | **0.772** | n/a |

Wins: unlabeled_k, t4_hold_or_up, path_cos_hold_or_up, residual_frac, nested_middle_cos, rails_held. `composed_pass_vs_prior=true`.

## Honesty

- Mode bits banned; μ/σ frozen on geometry tokenizer path
- Invent+bind honesty: with-bind PASS, without-bind FAIL (not open naming)
- ComposeTF fair is bakeoff-budget (not published scale-ladder fair); no public beat claim
- Fresh seed 7 replicates PASS

## Artifacts

- `public/data/experiment_best_stack_bakeoff.json`
- `public/data/verify_best_stack_bakeoff.json`
- `python/experiment_best_stack_bakeoff.py`
- `python/verify_best_stack_bakeoff.py`
