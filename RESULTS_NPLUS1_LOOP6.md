# N+1 Loop 6 — Leak-hardened transition invent + scale

**Verdict: `TRANSITION_INVENT_NO_GAIN`**

Integrity first (required before any invent claim):

| Check | Result |
|-------|--------|
| Shuffle control vs unigram | **dead** (0.037 ≤ uni 0.062) |
| Train-with-held ceiling ≈ full bigram | **yes** (0.057 ≈ 0.058) |
| Held edges skipped in masked train | yes (skip counts ≫ 0) |
| Teacher/token path | **excluded** (middle-only CE) |

## Honest baselines on the SAME held eval steps

Medium-frequency held edges only (count ≥ 3, drop ultra-head):

| Baseline | Acc |
|----------|-----|
| Chance | ~0.002 |
| Restricted bigram (no held edges) | **0.000** |
| **Unigram (held-eval gold mode)** | **0.062** |
| Full bigram | **0.058** |
| **Room (full − restricted)** | **0.058** — not the 0.17 from L5 |

L5’s ~0.17 full-bigram room was **inflated by rare edges**. On medium-freq edges, full bigram ≈ unigram: almost no transition structure beyond “guess the common next.”

## Models (masked held)

| Condition | Held acc | vs uni | vs rest | vs full |
|-----------|----------|--------|---------|---------|
| Baseline TF | **0.038** | −0.024 | +0.038 | below |
| Scale TF L6×24ep | **0.016** | −0.046 | +0.016 | worse |
| Bigram-resid (restricted feats) | **0.000** | −0.06 | 0 | stuck |
| Ceiling (train with held) | 0.057 | ≈0 | — | matches full |

Scaling **hurts**. Nothing beats **unigram**. Beating restricted-bigram alone is **not invent** — that baseline is vacuous (0 by construction).

## Correction to Loop 5
L5 `TRANSITION_PARTIAL_GENERALIZATION` overstated recovery: it scored against restricted=0 without requiring beat-unigram. Under leak-hardened rules, that signal disappears.
