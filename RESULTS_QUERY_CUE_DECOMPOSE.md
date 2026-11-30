# Query-cue decompose — results

Overall: **FAIL**. Winner: **NONE**. Hole closed: **false**.
Gate hash `e3454fae89e5cfbba3458179e577cc6f2b7e200f3237531673c55c3e6cd4645c`. Seeds [0, 1, 2, 3] pooled, fresh seed 7. Eval on held-out cabinets, x only: no after-state, no mode bits, no demos.

## Canonical world (k independent of address) — primary gate

Bayes ceiling k: pooled 0.200, fresh 0.200. Constant prior k: pooled 0.197. MI gap -0.019 bits.

| Arm | Verdict | k pooled | k fresh | Wilson low | t1 | t4 | train k | shuffle | zero | label shuf | wrong vocab |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| law_axis_projection | FAIL | 0.200 | 0.190 | 0.188 | 0.206 | 0.283 | 0.289 | 0.209 | 0.198 | 0.204 | — |
| neighbor_jump | FAIL | 0.199 | 0.188 | 0.187 | 0.212 | 0.302 | 0.209 | 0.198 | 0.193 | 0.197 | 0.199 |
| decompose_both | FAIL | 0.207 | 0.217 | 0.194 | 0.217 | 0.281 | 0.293 | 0.210 | 0.210 | 0.202 | 0.207 |
| raw_x | FAIL | 0.199 | 0.211 | 0.187 | 0.210 | 0.284 | 0.291 | 0.212 | 0.195 | 0.198 | — |
| constant_prior | control | 0.197 | 0.187 | — | 0.202 | 0.250 | — | — | — | — | — |
| bayes_ceiling | control | 0.205 | 0.204 | — | 0.205 | 0.205 | — | — | — | — | — |
| oracle_rebuild | control | 1.000 | 1.000 | — | 1.000 | 1.000 | — | — | — | — | — |

## Cued world (only laws whose jump lands are asked) — positive control

Bayes ceiling k: pooled 0.665, fresh 0.591. Constant prior k: pooled 0.247. MI gap 1.201 bits.

| Arm | Verdict | k pooled | k fresh | Wilson low | t1 | t4 | train k | shuffle | zero | label shuf | wrong vocab |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| law_axis_projection | FALSIFIED | 0.235 | 0.233 | 0.217 | 0.235 | 0.252 | 0.482 | 0.209 | 0.238 | 0.216 | — |
| neighbor_jump | SURVIVE | 0.662 | 0.591 | 0.641 | 0.662 | 0.662 | 0.716 | 0.224 | 0.225 | 0.191 | 0.231 |
| decompose_both | SURVIVE | 0.662 | 0.612 | 0.641 | 0.662 | 0.662 | 0.754 | 0.224 | 0.191 | 0.205 | 0.221 |
| raw_x | FALSIFIED | 0.226 | 0.244 | 0.208 | 0.230 | 0.247 | 0.563 | 0.217 | 0.244 | 0.194 | — |
| constant_prior | control | 0.247 | 0.265 | — | 0.247 | 0.247 | — | — | — | — | — |
| bayes_ceiling | control | 0.660 | 0.575 | — | 0.660 | 0.660 | — | — | — | — | — |
| oracle_rebuild | control | 1.000 | 1.000 | — | 1.000 | 1.000 | — | — | — | — | — |

## Code

- `python/imm_query_cue_decompose/` (new package; no imports from earlier experiment code)
- `public/data/experiment_query_cue_decompose.json`
