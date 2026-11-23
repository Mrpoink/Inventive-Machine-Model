# Results — N+1 autonomous loops (idea-space next step)

**Applied priors:** compose lattice canonical; Friday compose→decoder; no MSE projection that kills geometry; emb invent ≠ token invent.

## Loop 1 — Discrete next-address + compose token decode
**`N1_ADDR_WEAK`**
| | Wiki |
|--|------|
| Next-address seen | **0.13** |
| Token \| **teacher** compose | **0.88** |
| Token \| **predicted** address | **0.13** |
| Unseen token | 0 |

`det_nn` address also weak (~0.17) with discrete CE (addresses not same as emb-NN walks).

## Loop 2 — Continuous next-compose residual + catalog NN
**`N2_NO_GAIN` on Wiki** (but **works on det_nn**)
| | Wiki | det_nn |
|--|------|--------|
| Addr via predicted compose | **0.01** | **0.90** |
| Pipe token | 0.02 | 0.62 |

Same wall as old dynamics: geometric Δ-compose fits synthetic geometry, not Wiki.

## Loop 3 — Drawer-restricted decode + unused-address probe
**`N3_DRAWER_OK`**
| | Wiki |
|--|------|
| Teacher + drawer mask | **0.89** (~parity with L1 teacher) |
| Pipe | **0.13** (still addr-limited) |
| Forced unused-addr maxprob | ~0.15 (runnable, not invent) |

## Conclusion
| Piece | Status |
|-------|--------|
| n+1 **token \| gold idea/compose** | **Strong** (~0.88–0.89) |
| n+1 **idea/address/compose** on Wiki | **Bottleneck** (~0.13 discrete; continuous worse) |
| Full pipeline invent | Blocked on middle, not decoder/geometry bridge |

**Do next (not done here):** scale the **middle** (longer context, bigger Transformer AR over addresses/compose). Don’t reopen projection-\(g\) invent.
