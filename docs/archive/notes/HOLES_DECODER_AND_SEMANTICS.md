# Holes to fill (post decoder-layer suite)

## Short answer
**Decoder is a problem child for fluent English — not the only hole.**  
Semantics is the twin. Status after fill attempt: **`HOLES_PARTIAL_FILL`** / **`FILL_HOLES_VERIFIED`**.

| Hole | Status |
|------|--------|
| Semantics (unsupervised) | Still open |
| Semantics (task-supervised cabinets) | **Partial** — label_majority AG ~0.61 vs plague ~0.45–0.48 |
| Fluent decoder | Still open |
| Constrained x→word emit | **Partial** — acc ~0.47, ablations kill it |

Two coupled holes block “general model”:

| Hole | Symptom | If ignored |
|------|---------|------------|
| **1. Semantic lattice** | AG News ~random across assigners | Fluent decoder has nothing meaningful to say |
| **2. Fluent decoder** | Only addr/lexicon emit works; free LM = plague | Even with good \((c,s)\), no English mouth |

Addr-emit + ICL hybrid **fills the controlled stack**. It does **not** fill these holes.

## Pivot plan (fill, don’t abandon geometry)

### Hole 1 — Semantics (do first)
**Goal:** cabinets carry topic/sense so AG News / SST probe beat `plague_random` by a real margin (≥5–10pp), with RT still high.

Candidates to test (anti-plague):
- Label-derived cabinets (e.g. weak supervision from AG topic keywords)
- Cluster on a **frozen external** signal used only for assignment, then discard it (compose stays law)
- Contrastive pull of same-class words toward shared cabinets

**Plague meter:** shuffle class↔cabinet links → probe collapses.

### Hole 2 — Fluent emit (constrained)
**Goal:** \(x_t\) or short \(x_{1:T}\) → wordpiece/word with readable local fluency, **forced** to use \(x\).

Shape:
- Freeze lattice (+ optional middle)
- Train emit head: \(x \to\) token (and optionally small attn over \(x_{1:T}\) only — no free tok emb driving dynamics)
- Ablations must kill quality: zero \(x\), shuffle \(x\), drop conditioning

**Not:** token-first LM that ignores compose.

### Then combine
Semantic assigner + constrained emit + existing Procrustes/hybrid → re-score vs AG/SST + walk/ICL gates + ablations.

## What we keep
- Compose law, addr emit ceiling, B registration, Procrustes ICL, hybrid fork verdicts
