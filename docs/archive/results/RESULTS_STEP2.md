# Step 2 — official verification **PASS**

```bash
cd python && python3 experiment_step2.py --scales S M --n-seeds 5
```

Artifact: `public/data/experiment_step2.json`  
Codebook: `python/ideas/codebook.py` (`IdeaPositionCodebook`)  
Verdict: **`STEP2_PASS` (5/5)**  
Fixed S; unknown drawer count deferred.

## Claims
| Claim | Result |
|-------|--------|
| Joint encode sample Idea H CI_low>0.9 on additive / slot_dominates | **yes** (esp. slot_dominates ~1.0) |
| prefer_true_slot CI_low>0.9 (oracle hand) | **yes** (~0.99–1.0 all worlds) |
| LOO transfer gap < 0.02 | **yes** (~0.000–0.001) |
| Joint beats cabinet_raw by >0.15 on slot_dominates | **yes** (~0.72→1.0) |

## Note
`close_cabinets` sample Idea H can still be weak (overlap) — that is Step 1 hardness, not drawer-hand failure. Prefer/transfer remain strong with oracle Ideas.
