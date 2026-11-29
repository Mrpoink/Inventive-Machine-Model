# Attention over motion

Overall: `PARTIAL`. Winner: **law_scorer**. New win over s: **false**. Query-only open-k: **FAIL**. Not a general model.

No attention arm is a new win over rebuild-fit s.

Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. Eligible arms see unlabeled frames only. Mode bits and oracle k cannot win. The same picks as the rebuild scorer are not a new mechanism.

Gate hash `1d43b27462c5365ac2dd086de3818d1ee24f5ed77eb71ad80a41824d4cc15c6d`. MI gap on seeds 0–3: 0.000 bits.

Attention logits are the mean negative squared distance from the observed frame difference to each law's rebuilt step. Temperature is 1. A single frame scores 0.

| Arm | Role | Verdict | Reason | Pooled k | Margin | Within iso | Same picks as s |
|---|---|---|---|---:|---:|---:|---|
| attention_step_argmax | attempt | FALSIFIED | flat_margin | 0.977 | 0.471 | 1.000 | yes |
| attention_step_softmax | attempt | FALSIFIED | flat_margin | 0.337 | 0.471 | 0.268 | no |
| attention_orbit_argmax | attempt | FALSIFIED | flat_margin | 0.977 | 0.482 | 1.000 | yes |
| attention_orbit_softmax | attempt | FALSIFIED | flat_margin | 0.359 | 0.482 | 0.266 | no |
| attention_point_argmax | ablation | FALSIFIED | flat_margin | 0.211 | 0.000 | 0.351 | no |
| attention_point_softmax | ablation | FALSIFIED | flat_margin | 0.207 | 0.000 | 0.204 | no |
| law_scorer | baseline | SURVIVE | pass | 0.977 | 0.955 | 1.000 | yes |
| constant_prior | chance_control | CONTROL | not_eligible | 0.211 | 0.000 | 0.351 | no |
| mode_bits | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | no |
| oracle_rebuild | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | no |
| one_demo | demo_control | CONTROL | not_eligible | 0.977 | 0.947 | 1.000 | no |

Figures: `public/data/attention_motion_media/attention-motion-score-matrix.png`, `public/data/attention_motion_media/attention-motion-one-frame.png`, `public/data/attention_motion_media/attention-motion-score-vs-slot.png`.

This does not close query-only open-k. Mode bits stay banned.
