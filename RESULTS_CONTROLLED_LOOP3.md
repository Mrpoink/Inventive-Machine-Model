# Controlled Loop 3 — Teach the transition pattern

**Verdict: `PATTERN_TEACH_INVENT_PASS`** (via `ring_only`)

Invent = withheld medium-freq address edges; never in CE. Integrity: shuffle dead; ceiling ~0.87.

## Results (2 seeds, mean held-edge acc)

| Middle | Held invent | vs unigram | Recovery of full bigram |
|--------|-------------|------------|-------------------------|
| memorize GRU | **0.01** | −0.11 | 0.02 |
| **ring_only** (shared offsets) | **0.90** | **+0.79** | **0.99** |
| ring_head (ring + ctx) | 0.006 | −0.11 | 0.01 |
| factor_trans | 0.00 | −0.12 | 0.00 |
| ring_plus_gru | 0.018 | −0.10 | 0.02 |
| ceiling (train with held) | 0.87 | +0.76 | 0.95 |

~97.5% of held edges are ring-offsets {0,+1,+2}. Learned `ring_only` weights ≈ `[+1.1, +1.0, +0.65, −0.8, −0.8]` on offsets `(0,1,2,3,−1)` — matches the designed \(P\).

## Meaning
- **Invent works when we teach the pattern** (shared offset rule), not the edge list.
- Free context heads (**ring_head / GRU residual**) **destroy invent**: they re-memorize seen edges and ignore the prior on held ones.
- Geometry was never the blocker; **inductive bias for motion** was.
