# Hardness without dirtying the step

Overall: `PARTIAL`. Winner: **law_scorer**. New win over s: **false**. Beats plain CE: **true**. Beats focal: **false**. Query-only open-k: **FAIL**. Not a general model.

Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. The query has no mode bit. Training adds no input noise. The same picks as the rebuild scorer are not a new mechanism.

Gate hash `b0eee4b76667ce3c4b2c16a6002cc8731bab2b0db20e86e068091aee0eed0b21`. MI gap on seeds 0–3: 0.000 bits. Plain CE pooled count 2432/4096 against the published 2432/4096.

| Arm | Role | Verdict | Reason | Pooled k | Margin | Nontie k | Within iso | Same as s | Beats s | Beats CE | Beats focal |
|---|---|---|---|---:|---:|---:|---:|---|---|---|---|
| hard_mine | attempt | SURVIVE | pass | 0.613 | 0.680 | 0.621 | 0.771 | no | no | no | no |
| curriculum | attempt | SURVIVE | pass | 0.629 | 0.553 | 0.638 | 0.806 | no | no | yes | no |
| smooth_soft_s | attempt | SURVIVE | pass | 0.669 | 0.593 | 0.681 | 0.860 | no | no | yes | no |
| tie_penalty | attempt | FALSIFIED | flat_margin | 0.664 | 0.241 | 0.679 | 0.867 | no | no | no | no |
| focal_mlp | baseline | FALSIFIED | flat_margin | 0.650 | 0.454 | 0.661 | 0.830 | no | no | no | no |
| plain_ce | baseline | SURVIVE | pass | 0.594 | 0.596 | 0.602 | 0.711 | no | no | no | no |
| no_step_ce | ablation | FALSIFIED | flat_margin | 0.196 | 0.063 | 0.202 | 0.239 | no | no | no | no |
| law_scorer | baseline | SURVIVE | pass | 0.977 | 0.955 | 1.000 | 1.000 | yes | no | no | no |
| constant_prior | chance_control | CONTROL | not_eligible | 0.211 | 0.000 | 0.221 | 0.351 | no | no | no | no |
| mode_bits | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no | no | no |
| oracle_rebuild | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no | no | no |
| one_demo | demo_control | CONTROL | not_eligible | 0.977 | 0.947 | 0.976 | 1.000 | no | no | no | no |

Figures: `public/data/hard_clean_media/hard-clean-score-matrix.png`, `public/data/hard_clean_media/hard-clean-one-frame.png`.

Mode bits stay banned at test. Train-time input noise is not an arm. This does not close query-only open-k.

Label smoothing plus soft-s is 2739/4096 and the gamma/temperature curriculum is 2575/4096. Both survive and beat plain CE on pooled, blind, and fresh k. The gain is plus1 recall. Hypernym falls to 2/861 and 7/861. Neither beats focal on all three splits, and neither beats rebuild-fit s at 4003/4096. Hard mining survives at 2512/4096 with margin 0.680 and misses plain CE on the blind split, 1127/2048 against 1131/2048. The tie penalty is 2718/4096 with margin 0.241 and is falsified. One frame is 802/4096.
