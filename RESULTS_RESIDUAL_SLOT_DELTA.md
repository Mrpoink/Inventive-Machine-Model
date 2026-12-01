# Slot-delta skip on a cabinet-stripped residual

Overall **SURVIVE**. `hard_fails=[]`. `public_beat_claim=false`. `is_general_model=false`.

The emission adds a slot-plane delta to the current lattice point. It reads the plane coordinate of x − μ_ĉ and an unsnapped (h, S). It does not receive a law bit. At test the sum is not replaced by a code, and nothing rebuilds between steps. The next input is the true lattice point. The emission is scored and not fed back.

Seeds 61–65. Held cabinets 24–31. The primary is the mean soft probability of the true next point on plus1, plus3, mirror, and stay, steps 1–3 (7680 scores). Hypernym is a negative control.

| Arm | Steps 1–3 | Step 2 | Role |
|---|---:|---:|---|
| Slot-delta skip + unsnapped (h, S) | 0.653 | 0.780 | eligible |
| Same skip, no thought | 0.264 | 0.264 | basin alone |
| Width-64 re-emit | 0.295 | 0.301 | control, the prior fail |
| Closed-form unsnapped reader | 0.749 | 0.916 | reference |
| Memoryless mixture | 0.2125 | 0.2125 | floor |

The pooled gap against basin-alone is 0.389. The bar was 0.15, and 0.10 on at least four seeds. The five gaps are 0.380, 0.411, 0.395, 0.372, 0.385. The gap against the mixture is 0.440. The bar was 0.25. The gap against the re-emit is 0.358. The bar was 0.15.

The re-emit's all-law held primary is 0.236, against 0.611 on the train cabinets. The slot-delta arm scores 0.653 on the train slot laws and 0.653 on the held slot laws. Hypernym stays near 10⁻⁴. Stay at step 2 is 0.556 against the reader's 0.887. Plus1 at step 2 is 0.852, and the thought-free skip already sits at 0.677 on that one law.

The hard address on the gated rows is 4512/7680 = 0.5875, and 3584/5120 = 0.700 at steps 2 and 3. The reader's rebuild at those steps is 6400/6400. Single-frame law accuracy is 2560/12800 = 0.200.

Blind seed 9 repeats the gap (0.393). Seed 61 matched a second run. Seed 203 was plumbing and is excluded.

Numbers: `public/data/experiment_residual_slot_delta.json`. Blind: `public/data/verify_residual_slot_delta.json`.
