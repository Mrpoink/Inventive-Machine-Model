# Loop 14 — Closed-form map-from-support ICL

Overall: **`CLOSED_FORM_ICL_PASS`**

Lesson from retracted Loop 3, applied honestly: bake in walk **form** (near-orthogonal linear maps); let context only fit the **parameters**.

## Closed-form (Procrustes) vs attention MLP

| Condition (K=32) | Closed-form | Attention (L13-style) |
|------------------|-------------|------------------------|
| Train maps | **0.87** | 0.79 |
| **Held-out map** (only in support) | **0.88** | 0.18 |
| **Fresh random map** | **0.88** | 0.20 |
| Noise support | ~0 | — |
| Wrong-map support | ~0.04 | — |
| Shuffle support | ~0.06 | — |
| English embed + hold map | **0.87** | — |

Transfer parity: hold ≈ fresh ≈ clean. Attention still **reuses** only.

## K-shot (closed-form)
| K | cos |
|---|-----|
| 1 | 0.08 |
| 8 | 0.46 |
| 16 | 0.70 |
| **32** | **0.87** |

Needs enough demos to pin down \(W\) in \(d=64\); then new maps work.

## Duck/gorilla reading
If “how walks work” is known (linear/ortho map), in-context gorilla demos can teach **that** gorilla’s walk — even if never meta-trained on gorilla. Soft attention without that bias could not.

## Re-verify
Fresh adversarial suite → **`CLOSED_FORM_ICL_VERIFIED`** (see `VERIFY_LOOP14_CLOSEDFORM_ICL.md`).
