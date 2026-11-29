# Harder step losses

Overall: `PARTIAL`. Winner: **law_scorer**. New win over s: **false**. Beats plain CE: **false**. Query-only open-k: **FAIL**. Verify: **VERIFIED**. Not a general model.

Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. The query has no mode bit. The same picks as the rebuild scorer are not a new mechanism.

Gate hash `c4bebfd7f24a51c2c518947e1c617e4c5740cdb9e7ce054313b205c93c6fafa5`. MI gap on seeds 0–3: 0.000 bits. Plain CE pooled count 2432/4096 against the published 2432/4096.

| Arm | Role | Verdict | Reason | Pooled k | Margin | Nontie k | Within iso | Same as s | Beats s | Beats CE |
|---|---|---|---|---:|---:|---:|---:|---|---|---|
| hinge_mlp | attempt | FALSIFIED | flat_margin | 0.592 | 0.389 | 0.604 | 0.725 | no | no | no |
| focal_mlp | attempt | FALSIFIED | flat_margin | 0.650 | 0.454 | 0.661 | 0.830 | no | no | no |
| infonce_mlp | attempt | FALSIFIED | open_gates | 0.225 | 0.106 | 0.224 | 0.190 | no | no | no |
| rebuild_residual | attempt | FALSIFIED | flat_margin | 0.977 | 0.471 | 1.000 | 1.000 | yes | no | no |
| distill_mlp | attempt | SURVIVE | pass | 0.551 | 0.642 | 0.557 | 0.669 | no | no | no |
| plain_ce | baseline | SURVIVE | pass | 0.594 | 0.596 | 0.602 | 0.711 | no | no | no |
| no_step_ce | ablation | FALSIFIED | flat_margin | 0.196 | 0.063 | 0.202 | 0.239 | no | no | no |
| law_scorer | baseline | SURVIVE | pass | 0.977 | 0.955 | 1.000 | 1.000 | yes | no | no |
| constant_prior | chance_control | CONTROL | not_eligible | 0.211 | 0.000 | 0.221 | 0.351 | no | no | no |
| mode_bits | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no | no |
| oracle_rebuild | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no | no |
| one_demo | demo_control | CONTROL | not_eligible | 0.977 | 0.947 | 0.976 | 1.000 | no | no | no |

Figures: `public/data/harder_step_losses_media/harder-step-losses-score-matrix.png`, `public/data/harder_step_losses_media/harder-step-losses-one-frame.png`, `public/data/harder_step_losses_media/harder-step-losses-residual-vs-slot.png`.

Mode bits stay banned at test. This does not close query-only open-k.
