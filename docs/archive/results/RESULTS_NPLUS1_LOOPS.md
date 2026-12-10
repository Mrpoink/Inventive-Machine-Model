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

`det_nn` address looked weak (~0.17) at 8–12 epochs — **undertraining**, not geometry mismatch (Opus: ~0.67–0.80 at 32 epochs).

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

## Middle scale-up (follow-on)
**`MIDDLE_SCALE_NO_GAIN`** — seq 48, 2k windows, 10 epochs, 2 seeds.

| Variant | Wiki addr | Teacher | Pipe |
|---------|-----------|---------|------|
| gru128 baseline | 0.133 | 0.876 | 0.128 |
| gru256 | 0.134 | 0.879 | 0.128 |
| tf d128×4 | **0.138** | 0.880 | 0.134 |

Bigger/longer middle does **not** move next-address off ~0.13. Bottleneck is not just model size at this scale.

## Reverify (Opus + parent)
See `VERIFY_NPLUS1.md`. Headlines reproduce; interpretations partly overstated:
middle ≈ constant address predictor; teacher ≈ lattice drawer ID; invent=0 by holdout construction.

## Loop 4 — Many-to-one + invent stress
**`INVENT_NOT_TEACHABLE_AT_THIS_GRAIN`** — see `RESULTS_NPLUS1_LOOP4.md`.
Many-to-one drawers work; bigram residual reduces collapse but doesn’t beat counts.
Holdout invent addr ≈ 0.01; **oracle bigram on holdout steps ≈ 0.007** (no teachable pattern).

## Loop 5 — Invent reform
**`TRANSITION_PARTIAL_GENERALIZATION + UNUSED_PROPOSAL_NULL`** — see `RESULTS_NPLUS1_LOOP5.md`.
Withheld transition edges have **room 0.17**; middle recovers **0.03** (~18%). Unused proposals null.

## Loop 6 — Leak-hardened + scale
**`TRANSITION_INVENT_NO_GAIN`** — see `RESULTS_NPLUS1_LOOP6.md`.
Shuffle/ceiling integrity OK. Honest room ≈ **0.06** (≈ unigram); L5’s 0.17 was rare-edge inflation. Nothing beats unigram; scale hurts.
