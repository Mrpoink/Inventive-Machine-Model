# Encode-time peel order (noisy sample Idea assignment)

```bash
cd python && python3 experiment_encode_order.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_encode_order.json`  
Verdict: **`ENCODE_ORDER_FIXES_SAMPLES`**

Fit: `alt_slot_first` on prototypes → \(μ, σ\).  
Assign noisy samples:

| Assigner | sample_H on `slot_dominates` |
|----------|-----------------------------:|
| `cabinet_raw` (nearest μ on raw x) | **~0.72–0.75** |
| `drawer_then_cabinet` | **~1.00** |
| `joint_compose` \(\arg\min_{c,s}\|x-μ_c-σ_s\|\) | **~1.00** |

On easy additive/blobs, all methods already strong.  
On `close_cabinets` / `heavy_noise`, encode order does **not** magically fix overlap/noise — different failure modes.
