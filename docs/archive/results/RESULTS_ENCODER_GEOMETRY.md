# Results — encoder geometry hunt

**Verdict: `ENCODER_GEOM_PASS`**

Corrected bars (many-to-one Idea design):

| Bar | Result |
|-----|--------|
| E1a address roundtrip ≥ 0.95 | **1.0** on essentially all rungs |
| E3 recon cos ≥ 0.85 | **Pass** once capacity is enough |

## Mythbusters (how far for recon)

| Rung | E3 cos | E1a |
|------|--------|-----|
| peel 64×8 (standard-ish) | ~0.85+ | 1.0 |
| peel 128×16 | ~0.90 | 1.0 |
| peel **512×16** (best) | **~0.97** | 1.0 |
| learned additive 512×16 | ~0.96 | 1.0 |
| pca_kmeans (same sizes) | slightly worse cos than peel | 1.0 |

**Farthest / best:** `peel_kmeans_c512_s16` — cos≈0.968, E1a=1.0.

## Important correction

Earlier “encoder weak E1≈0.13” used **token** NN-recover from compose. That **conflicts** with many-tokens-per-idea (one compose point → many tokens). Under **address** roundtrip + recon, encoder geometry **works** and improves by scaling cabinets/slots.

## What this does *not* solve

Next-idea dynamics / Wiki invent. Encoder translation ≠ sequence geometry.
