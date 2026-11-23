# Results — three loops: emb ↔ idea ↔ emb + invent embeddings

**Goal:** Geometry so new embeddings invent and translate seamlessly encoder↔decoder.

## Loop 1 — Holdout translate vs spawn
**`LOOP1_SPAWN_SEAMLESS`**
| | cos |
|--|-----|
| Seen assign (fit on seen only) | ~0.93 |
| Holdout assign to existing lattice | ~0.87 |
| Holdout **spawn** new μ = x−σ_s | **1.0** |
| Re-encode after spawn | **1.0** |

## Loop 2 — Invent without gold token
**`LOOP2_INVENT_TRANSLATE_OK`**
- Unused \((c,s)\) compose as new emb → recon **1.0**, NN hit **1.0** (among invented + extended table)
- Real vocab recon preserved ~0.93

## Loop 3 — Compose as canonical shared space
**`LOOP3_SEAMLESS_BRIDGE`**
| Metric | Value |
|--------|-------|
| Real **address** NN hit | **1.0** (token id hit ~0.78 = many-to-one, expected) |
| Invented unused-address NN hit | **1.0** |
| Decoder on compose (seen) | ~0.87 |
| Decoder unseen tokens | 0 (still needs token targets) |

## Theory (carry forward)

1. **Shared space** = lattice compose \(\mu_c+\sigma_s\).  
2. **Encode** = joint assign; **decode condition** = compose (Friday).  
3. **Invent an embedding** = allocate unused \((c,s)\) or spawn \(\mu_{\mathrm{new}}\). Round-trip is identity by construction.  
4. **Invent a word sense / token class** is separate — decoder still needs targets or a spawn+few-shot rule.

Projection-\(g\) invent track stays **stopped**; this bridge is the live theory.
