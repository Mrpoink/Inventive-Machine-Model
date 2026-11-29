# CE step sidecar

Overall: `PARTIAL`. Winner: **law_scorer**. New win over s: **false**. Query-only open-k: **FAIL**. Not a general model.

Neither the CE sidecar nor known-step memory beat rebuild-fit s.

Gates were hashed before seeds 0–3 and fresh seed 7. Chance is 0.20. The query has no mode bit. Training may use k. Test rows do not. The same picks as the rebuild scorer are not a new mechanism.

Gate hash `db250a21ca7a2969af7c3bb2876f7baad9614f1b39fcbb0d21967f0fd996275a`. MI gap on seeds 0–3: 0.000 bits.

| Arm | Role | Verdict | Reason | Pooled k | Margin | Nontie k | Within iso | Same picks as s | Beats s |
|---|---|---|---|---:|---:|---:|---:|---|---|
| ce_linear_delta | attempt | FALSIFIED | flat_margin | 0.237 | 0.016 | 0.244 | 0.364 | no | no |
| ce_mlp_concat | attempt | SURVIVE | pass | 0.594 | 0.596 | 0.602 | 0.711 | no | no |
| ce_linear_point | ablation | FALSIFIED | flat_margin | 0.193 | 0.008 | 0.195 | 0.146 | no | no |
| ce_mlp_point | ablation | FALSIFIED | flat_margin | 0.196 | 0.063 | 0.202 | 0.239 | no | no |
| memory_attention_argmax | attempt | FALSIFIED | flat_margin | 0.224 | 0.006 | 0.223 | 0.213 | no | no |
| memory_attention_softmax | attempt | FALSIFIED | flat_margin | 0.203 | 0.006 | 0.203 | 0.206 | no | no |
| memory_point_argmax | ablation | FALSIFIED | flat_margin | 0.208 | 0.007 | 0.218 | 0.089 | no | no |
| memory_point_softmax | ablation | FALSIFIED | flat_margin | 0.207 | 0.007 | 0.206 | 0.205 | no | no |
| law_scorer | baseline | SURVIVE | pass | 0.977 | 0.955 | 1.000 | 1.000 | yes | no |
| constant_prior | chance_control | CONTROL | not_eligible | 0.211 | 0.000 | 0.221 | 0.351 | no | no |
| mode_bits | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no |
| oracle_rebuild | banned_control | CONTROL | not_eligible | 1.000 | 1.000 | 1.000 | 1.000 | no | no |
| one_demo | demo_control | CONTROL | not_eligible | 0.977 | 0.947 | 0.976 | 1.000 | no | no |

Figures: `public/data/ce_step_sidecar_media/ce-step-sidecar-score-matrix.png`, `public/data/ce_step_sidecar_media/ce-step-sidecar-one-frame.png`, `public/data/ce_step_sidecar_media/ce-step-sidecar-memory-vs-slot.png`.

This does not close query-only open-k. Mode bits stay banned at test.
