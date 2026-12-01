# Basin training on an unsnapped dual-stream thought

Overall **FAIL**. `hard_fails=[]`. `public_beat_claim=false`. `is_general_model=false`.

The lattice point is one address. The emission is a residual map trained with basin noise and a commitment. It reads an unsnapped (h, S) and no law bit. At test it does not rebuild between steps. The next input is the true lattice point. The emission is scored and not fed back.

Seeds 51–55. Held cabinets 24–31. The primary is the mean soft probability of the true next point on steps 1–3 (9600 scores).

| Arm | Steps 1–3 | Step 2 | Role |
|---|---:|---:|---|
| Basin emission + unsnapped (h, S) | 0.246 | 0.252 | eligible |
| Basin emission, x only | 0.212 | 0.212 | control |
| Closed-form unsnapped reader | 0.798 | 0.933 | reference |
| Memoryless mixture | 0.210 | 0.210 | floor |
| Hard rebuild | 1.000 address | 1.000 | ceiling, not eligible |

The pooled gap against basin-alone is 0.034. The bar was 0.15, and 0.10 on at least four seeds. The five gaps are 0.023, 0.091, 0.040, 0.007, 0.008. The gap against the mixture is 0.036. The bar was 0.25.

On train cabinets the same emission reaches 0.623, and 0.688 at steps 2 and 3. Held hypernym is about 10⁻⁴. Held plus1 and plus3 stay near 0.2. Mirror is 0.488 against the law-blind emission's 0.397. The closed-form reader is at 0.856, 0.970, and 0.950 on those three laws, and its rebuild is 3200/3200 at steps 2 and 3.

Single-frame law accuracy is 2560/12800 = 0.200. Step 0 is 0.212. An i.i.d. law each step returns 0.201. ρ at step 2 is 73.2. The hard address of the emission is 927/9600.

Blind seed 8 repeats the gap (0.037). Seed 51 matched a second run. Seed 202 was plumbing and is excluded.

Numbers: `public/data/experiment_basin_dual_stream.json`. Blind: `public/data/verify_basin_dual_stream.json`.
