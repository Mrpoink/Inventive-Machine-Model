# Residual and energy bakeoff

Overall: PARTIAL. Winner: law_scorer. Architecture claim: CLOSED.
New win over rebuild-fit s: no. Beats plain CE: yes. Query-only open-k: FAIL.
Verify: VERIFIED. Not a general model.

The attempts are five scalars on a fixed unroll of the rebuild residual. They are scored against frozen rebuild-fit s and the published width-64 CE sidecar on the same clean step splits.

| Arm | Verdict | Pooled | Margin | Blind | Fresh | Same picks as s |
|---|---|---:|---:|---:|---:|---|
| law_scorer | SURVIVE | 4003/4096 | 0.955 | 2002/2048 | 994/1024 | yes |
| unrolled_residual | SURVIVE | 4003/4096 | 0.954 | 2002/2048 | 994/1024 | yes |
| unrolled_distill | SURVIVE | 4004/4096 | 0.954 | 2003/2048 | 994/1024 | no |
| energy_hopfield | SURVIVE | 4002/4096 | 0.954 | 2002/2048 | 994/1024 | no |
| plain_ce | SURVIVE | 2432/4096 | 0.596 | 1131/2048 | 592/1024 | no |
| no_step_ce | FALSIFIED | 802/4096 | 0.063 | 404/2048 | 203/1024 | no |

Nontie accuracy is 1.000 for s and for every attempt. The one-row gaps sit in the mirror/stay tie. Plus1, plus3, and hypernym are exact on the three heads. One frame stays at 802/4096.

The frozen two-frame residual is a diagnostic. It matches s and its distance margin is 0.471. It is not eligible.
