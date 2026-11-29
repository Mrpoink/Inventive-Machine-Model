# Alternate orthogonal law geometries

Overall: `PARTIAL`. Winner: **arith_step**. Query-only open-k: **FAIL**. Not a general model.

Gates were hashed before seeds 0–3 and fresh seed 7. Eligible arms see one unlabeled step. There is no mode bit and no oracle k.

Gate hash `5bb85474fbd2a7e0ccd5f2c86222d66e34ff14464c832326d3c865cf74f022c9`.

| Arm | Verdict | Pooled k | Margin | Within iso | Min per-law |
|---|---|---:|---:|---:|---:|
| geo_vector_step | SURVIVE | 0.938 | 0.880 | 0.905 | 0.621 |
| geo_address_step | FALSIFIED | 0.749 | 0.515 | 0.872 | 0.000 |
| arith_step | SURVIVE | 0.950 | 0.903 | 0.952 | 0.623 |
| geo_single_frame | CONTROL | 0.166 | 0.000 | 0.253 | 0.000 |
| arith_single_frame | CONTROL | 0.104 | 0.000 | 0.133 | 0.000 |
| geo_query_ridge | CONTROL | 0.166 | 0.010 | 0.180 | 0.066 |
| arith_query_ridge | CONTROL | 0.101 | 0.007 | 0.094 | 0.000 |
| original_step | CONTROL | 0.972 | 0.942 | 1.000 | 0.860 |
| constant_prior | CONTROL | 0.166 | 0.000 | 0.253 | 0.000 |

Vector compare keeps the slot radius. Address compare decodes it away. Pooled radius_half recall is 0.000 under the address score and 1.000 under the vector score. The address arm's k above 0.50 is not a separation: every radius_half row is called radius2.

Plus1 through plus7 do not collide with each other. plus1 1.000, plus2 1.000, plus3 1.000, plus4 1.000, plus5 1.000, plus6 1.000, plus7 1.000. Mirror still ties stay on slots 0 and 8, and mirror ties plus2, plus4, and plus6 on two slots each.

Step 4 on the geometry bank lands back on the start for every rotation and for axis_swap, so t4 saturates. Per-law recall is the separation.

One frame and a ridge on x alone stay at chance. That is the prior query-only failure on these banks.
