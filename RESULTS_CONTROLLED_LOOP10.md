# Loop 10 — Incomplete demos + inference adapt

Overall: **`INCOMPLETE_DEMOS_PARTIAL`**

## Q1 — Structure invent (context holdout) → PASS
Train mode-0 + mode-1 on **half** of contexts; eval mode-1 on the other half.

| | cos |
|--|-----|
| mode-1 seen contexts | **0.999** |
| mode-1 held contexts | **0.999** |
| scramble-z vs gold | ~0.05 |

Once \(W_1\) is taught anywhere, the linear map **transfers** to unseen contexts. That is real structure, not walk memorization.

## Q2 — Sparse demos in training
Mix \(K\) natural mode-1 pairs into mode-0 train (full epochs):

| K | mode-1 cos |
|---|------------|
| 0 | ~0.02 |
| 8 | ~0.30 |
| **32** | **~0.92** unlock |
| 128+ | ~0.996 |

Few dozen recomputed demos beat thousands of soft noise nudges.

## Q3 — Inference-time SGD adapt → does **not** unlock
Duck-only pretrain, then ≤60 SGD steps on \(K\) support pairs; eval held-out mode-1:

| K | query cos | shuffle |
|---|-----------|---------|
| 8 | ~0.22 | ~0 |
| 32 | ~0.36 | ~0 |
| 128 | ~0.44 | ~0 |

Lift is real but far below train-time sparse demos. Wrong-recompute adapt stays ~plain. Short TTT ≠ full unlock here.

## English sentence at inference
**Not applicable** in this Middle (no text channel). A line like “a gorilla has five fingers…” cannot write \(W_1\) unless you also have demos→adapt, in-context demo pairs, or a language→map compiler / LLM prior. See chat writeup.

## Loop 10b — Adversarial verify sparse K=32 → `SPARSE_DEMOS_VERIFIED`
All gates pass:

| check | result |
|-------|--------|
| plain stuck | ~0.03 |
| sparse unlock | **~0.92**, mode_match 1.0 |
| scramble-\(z\) | gold ~0.05; follows \(f_0\) ~1.0 |
| shuffle | ~0 |
| wrong-recompute | ~0.04 (fails) |
| half-context demos → held contexts | **~0.89** |
| \(n\) mode-1 | ~5700 |

**Locked:** thin recomputed demos teach \(W_1\) and transfer. **Still open:** invent \(W_1\) with zero demos.
