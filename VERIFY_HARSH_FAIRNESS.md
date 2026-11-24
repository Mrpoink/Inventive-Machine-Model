# Harsh fairness — kill the speed mystery

`python/verify_harsh_fairness.py` → **`HARSH_FAIRNESS_OK`** / **`KILLED_SPEED_MYSTERY`**

AG News, 2 seeds.

| Check | Result |
|-------|--------|
| **A. Pool vs pool** (same mean-pooled \(x\)) | Acc gap ~1pp; time ratio ~0.8× (≈ same) |
| **B. Equal wall-time** (8s each) | Geom ~50% / TF ~43% (both ≫ 25% chance; TF fewer steps) |
| **C. Seq vs seq** | Token-MLP still faster than attention (~6×); not 15–20× magic |

**Conclusion:** The earlier ~15–20× train speedup was **mean-pool MLP vs sequence Transformer**, not “same model, free speed.” When both see only a pooled vector, the mystery disappears.

Artifact: `public/data/verify_harsh_fairness.json`
