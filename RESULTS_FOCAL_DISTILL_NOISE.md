# Focal+distill and train noise

Overall: `PARTIAL`. Winner: **law_scorer**. New win over s: **false**. Beats plain CE: **false**. Beats focal: **false**. Beats distill: **false**. Query-only open-k: **FAIL**. Not a general model.

Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. The query has no mode bit. The same picks as the rebuild scorer are not a new mechanism.

Gate hash `cf74169a36fe168ee5c29dc201511b23b30923ff9758c10dc9ab2cae170e6ccc`. MI gap on seeds 0–3: 0.000 bits. Plain CE pooled count 2432/4096 against the published 2432/4096.

| Arm | Role | Verdict | Reason | Pooled k | Margin | Nontie k | Within iso | Same as s | Beats s | Beats CE | Beats focal | Beats distill |
|---|---|---|---|---:|---:|---:|---:|---|---|---|---|---|
| noise_ce | attempt | FALSIFIED | flat_margin | 0.498 | 0.351 | 0.515 | 0.539 | no | no | no | no | no |
| focal_distill | attempt | SURVIVE | pass | 0.557 | 0.621 | 0.562 | 0.642 | no | no | no | no | no |
| noise_focal_distill | attempt | FALSIFIED | flat_margin | 0.449 | 0.395 | 0.464 | 0.452 | no | no | no | no | no |
| focal_mlp | baseline | FALSIFIED | flat_margin | 0.650 | 0.454 | 0.661 | 0.830 | no | no | no | no | no |
| distill_mlp | baseline | SURVIVE | pass | 0.551 | 0.642 | 0.557 | 0.669 | no | no | no | no | no |
| plain_ce | baseline | SURVIVE | pass | 0.594 | 0.596 | 0.602 | 0.711 | no | no | no | no | no |
| no_step_ce | ablation | FALSIFIED | flat_margin | 0.196 | 0.063 | 0.202 | 0.239 | no | no | no | no | no |
| law_scorer | baseline | SURVIVE | pass | 0.977 | 0.955 | 1.000 | 1.000 | yes | no | no | no | no |
| constant_prior | chance_control | CONTROL | not_eligible | 0.211 | 0.000 | 0.221 | 0.351 | no | no | no | no | no |
| mode_bits | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no | no | no | no |
| oracle_rebuild | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no | no | no | no |
| one_demo | demo_control | CONTROL | not_eligible | 0.977 | 0.947 | 0.976 | 1.000 | no | no | no | no | no |

Figures: `public/data/focal_distill_noise_media/focal-distill-noise-score-matrix.png`, `public/data/focal_distill_noise_media/focal-distill-noise-one-frame.png`.

Mode bits stay banned at test. This does not close query-only open-k.
