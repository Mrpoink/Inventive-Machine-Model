# Architecture — Inventive Machine Model

## Core law

Ideas live on a **factorized lattice**, not a free \(V \times d\) table:

\[
x = \mu_c + \sigma_s + \varepsilon \in \mathbb{R}^d
\]

| Symbol | Meaning | Typical size |
|--------|---------|--------------|
| \(c\) | cabinet | \(C = 256\) |
| \(s\) | slot | \(S = 16\) |
| \(a = c\cdot S + s\) | address | \(A = 4096\) |
| \(\mu_c\) | unit cabinet vector | \(\mathbb{R}^{d}\), \(d=64\) |
| \(\sigma_s\) | small slot offset | std ≈ 0.08 |
| \(\varepsilon\) | noise | small isotropic |
| word | optional lexicon label on \(a\) | string |

**Encode (factorized):** nearest \(\mu\), then nearest \(\sigma\) on residual — \(O(C+S)\), not \(O(CS)\) catalog search at scale.

**This is not GloVe/BPE co-occurrence geometry.** English *wears* the synthetic law.

## Stacking (what “stack” means)

Layers that must not rewrite each other:

1. **Clothing (semantics)** — word → \((c,s)\) via structured heuristic, PMI 2nd-order, WordNet, GloVe-*clusters-as-labels*, or pair buckets.
2. **Compose** — build \(x\) from \(\mu,\sigma\).
3. **Motion (middle)** — learn \(x \mapsto y = Wx\) (walk / idea dynamics).
4. **Emit** — map \(y\) / \(\hat y\) → address or surface word. **Mix-train** on gold \(y\) and middle \(\hat y\).

Conventional embeddings help at (1) only. Using them as \(x\) reintroduces trajectory mush and “plague” (free LM ignoring the lattice).

## Motion

- Supervised walks: orthogonal (or known) maps \(W_k\).
- Middle: small MLP `EmbMiddle` (structure-trained like forced flips / recompute).
- Held walks: frozen middle fails; **closed-form Procrustes ICL** on demos recovers motion.
- Registration (`add_word`) alone does **not** unlock a held walk; registration + ICL does (toy).

## Emit

| Bad | Good |
|-----|------|
| Emit from current \(x\) as if next token | Emit from **next idea** \(y\) / \(\hat y\) |
| Train only on clean gold \(y\) | **Mix** gold \(y\) + middle \(\hat y\) |
| Unconstrained free LM over vocab | Constrained addr/word head; ablations must die |

Whiteboard sample: see [`../MOTION_EMIT_HARD_EXAMPLE.md`](../MOTION_EMIT_HARD_EXAMPLE.md).

## Plague controls (always)

- Zero \(x\) / \(\hat y\) → chance.
- Shuffle vectors → chance.
- Noise ICL demos → chance.
- Random / broken cabinet assignment → related-pair gap collapses vs semantic clothing.

## What “general” still needs

See [`CURRENT_STATUS.md`](CURRENT_STATUS.md) holes: stronger multi-step emit, longer horizon motion, less lexicon-dependent semantics, real-domain transfer.
