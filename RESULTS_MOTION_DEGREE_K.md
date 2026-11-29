# Motion degree (continuous)

Overall: `FAIL`. Winner: **NONE**. Query-only open-k: **FAIL**. Soft surface flat: **True**. Not a general model. Continuous MAE is not a pass.

Gate hash `a2de7dcd8414d05f051fa959fc933685973524afe4d5a7deff2a40f129ab7d90`. MI gap on seeds 0–3: 0.000 bits. Discrete baseline pooled k: 0.977.

| Arm | Verdict | Reason | k | margin | degree MAE | zero | shuffle | noise |
|---|---|---|---:|---:|---:|---:|---:|---:|
| scalar_degree_argmax | FALSIFIED | flat_margin | 0.927 | 0.210 | 0.039 | 0.188 | 0.204 | 0.213 |
| scalar_degree_softmax | FALSIFIED | flat_margin | 0.289 | 0.210 | 0.039 | 0.215 | 0.203 | 0.212 |
| signed_degree_argmax | FALSIFIED | flat_margin | 0.824 | 0.237 | 0.044 | 0.188 | 0.206 | 0.214 |
| signed_degree_softmax | FALSIFIED | flat_margin | 0.281 | 0.237 | 0.044 | 0.194 | 0.211 | 0.202 |
| discrete_rebuild | CONTROL | baseline | 0.977 | 0.955 | 0.039 | 0.201 | 0.190 | 0.212 |
| query_only | CONTROL | chance_control | 0.188 | 0.019 | 0.488 | 0.188 | 0.188 | 0.188 |
| oracle_rebuild | CONTROL | banned_control | 1.000 | 0.000 | 0.000 | 0.211 | 0.211 | 0.211 |

Eligible arms are the four degree picks. Discrete rebuild is the baseline and cannot win. Query-only is one frame. Mode bits are not an arm.
