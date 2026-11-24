# Reframe rerun (no AG topic probe)

Overall: **`REFRAME_PARTIAL`** → verify **`REFRAME_RERUN_VERIFIED`**

Semantics meter: related-pair compose cosine vs random pairs (not AG News).

## Hole 1
| Assigner | related cos | random cos | gap | same cabinet |
|----------|-------------|------------|-----|--------------|
| structured | 0.04 | 0.00 | 0.03 | 0.02 |
| **pair_buckets** | **0.73** | 0.00 | **0.73** | 1.00 |
| plague_random | 0.02 | 0.02 | -0.01 | 0.00 |

**Winner: pair_buckets** (pair-supervised — uses related list as prior, not unsupervised).

## Hole 2
Constrained \(x\to\)word **PASS** (acc ~0.47; zero/shuffle \(x\) → 0).

## Combine
ICL held still OK; `general_lm_unlocked = false`.

See `DECODER_PROBLEM_REFRAME.md` for required I/O and known will/won't.
