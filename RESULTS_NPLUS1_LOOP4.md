# N+1 Loop 4 — Many-to-one + invent stress

**Verdict: `INVENT_NOT_TEACHABLE_AT_THIS_GRAIN`**

Your call on the invent metric was right. The oracle says there is almost nothing to learn.

## Setup
- Lattice fit on **seen-only** embeddings; holdouts encoded after
- Capacities: 256×16 / 64×8 / 32×8
- Middles: raw TF / bigram-residual / bigram-residual+entropy
- Invent = holdout **address hit** + compose cos + open-NN token (not masked CE invent)

## Drawer geometry (worked)
| Lattice | mean drawer | singleton frac |
|---------|-------------|----------------|
| 256×16 | 1.22 | 0.85 |
| 64×8 | **2.56** | 0.38 |
| 32×8 | **4.36** | 0.18 |

## Seen next-address
Bigram residual **cuts collapse** (mode ~0.87→~0.37–0.65) but **does not beat** count bigram (Δ ≈ −0.00 to −0.04).

## Invent stress (problem child)
On focus lattice 64×8 + best middle:

| Metric | Value |
|--------|-------|
| Invent addr hit | **0.013** |
| Open-NN token hit | **0.0008** |
| Compose cos to gold holdout | 0.74 (not discriminative; open-NN still fails) |
| **Oracle bigram** on holdout steps | **0.007** |
| Teachable gap (oracle − chance) | **0.005** |

So invent fails because **holdout next-address is not a predictable function of previous address** in Wiki under type holdout — not just because the middle is weak. Chance on 512 addresses is ~0.002; oracle only reaches ~0.007.

## Implication
You cannot “teach invent” as next-address CE on type-holdout Wiki transitions. Need a different invent objective (e.g. generative unused-address proposal scored by reconstruction / downstream use, or hold out **transitions/contexts**, not token types).
