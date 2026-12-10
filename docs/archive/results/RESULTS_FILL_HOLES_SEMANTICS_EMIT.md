# Fill holes: semantics + constrained emit

Overall: **`HOLES_PARTIAL_FILL`** → verify **`FILL_HOLES_VERIFIED`**

## Answer: is the decoder still the problem child?
**Yes for fluent English.**  
We can do **constrained lexicon emit** (Hole2 PASS). We still cannot claim a fluent generative decoder.

**Semantics was the twin hole** — and it only moves if we **supervise cabinets with task labels** (not free discovery).

## Hole 1 — Semantic lattice
| Assigner | AG News acc | RT |
|----------|-------------|-----|
| structured | 0.48 | 1.0 |
| topic_keywords | 0.49 | 1.0 |
| **label_majority** | **0.61** | 1.0 |
| plague_broken_semantics | 0.45 | 1.0 |
| plague_random | 0.48 | 1.0 |

**Winner: label_majority** (beats random + broken by ≥5pp).  
**Caveat:** uses AG train labels to place words → task-supervised lattice, not unsupervised meaning discovery.

## Hole 2 — Constrained emit
| Metric | Value |
|--------|-------|
| x→word acc | **0.47** (chance ~0.00025) |
| zero-\(x\) / shuffle-\(x\) | **0.0 / 0.0** (ablations kill it) |
| new word known-addr | OK via addr path |

**PASS** as anti-plague lexicon translator — **not** fluent LM.

## Combine
AG **0.61**, ICL held **0.65**, RT **1.0**.  
`general_lm_unlocked = false` (honest).

## Meaning
- Decoder problem child for **fluency**: still open.  
- Semantics problem child for **unsupervised** meaning: still open.  
- Partial fill: **task-aware cabinets + constrained x→word** improve the probe without abandoning compose.
