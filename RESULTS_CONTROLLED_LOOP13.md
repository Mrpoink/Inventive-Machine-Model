# Loop 13 — ICL on GeometryTokenizer states

Overall: **`ICL_TOKENIZER_REUSE_PASS_META_FAIL`**

## What works (fixed-map meta-train)
ICL attention middle on compose \(x\) from GeometryTokenizer, meta-trained on a **fixed** set of maps:

| Check | Result |
|-------|--------|
| Clean K=8 | **~0.83** |
| English embed surface | **~0.84** |
| Noise support | ~0.33 (dead) |
| Wrong-map support | ~0.18 (hurts) |
| Beats cold init | yes (~0.02) |
| K helps (1→8) | ~0.63 → ~0.83 |

Tokenizer-backed ICL **reuses** walks it was meta-trained to expect.

## What fails (true in-context new maps)
| Arm | Clean cos | Hold-out map |
|-----|-----------|--------------|
| Fresh random \(W\) each train episode | ~0.27 | ~0.25 |
| Fixed maps → eval on **held-out** map | — | **~0.16** |

Current `ICLMiddle` does **not** induce a general “read \(W\) from K demos” algorithm. Same plague flavor: demos help only for mechanics already in the meta-train distribution.

## Shuffle note
Same-map y-shuffle only soft-kills (~0.68 vs 0.83) — labels stay on-manifold. Noise / wrong-map are the honest label gates.

## Next ICL lever
Closed-form / structured map estimator from support (fit \(W\) then apply), or a stronger inner-loop — not more epochs on the same attention MLP alone.
