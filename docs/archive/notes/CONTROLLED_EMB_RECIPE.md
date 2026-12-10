# Exactly how we create controlled token embeddings

We are **not** learning embeddings from English text. We **synthesize** them so geometry and motion are known.

## 1. Lattice (idea coordinates)

- Pick \(C\) cabinets and \(S\) slots (default 32×8 → 256 addresses).
- Sample cabinet vectors \(\mu_c \in \mathbb{R}^d\) from a Gaussian, then **L2-normalize** each.
- Sample slot vectors \(\sigma_s \in \mathbb{R}^d\) from a smaller Gaussian (std 0.35), **not** normalized.
- Every idea address is an integer \(a = c\cdot S + s\).

## 2. Token embedding for an address

\[
x = \mu_c + \sigma_s + \varepsilon, \quad \varepsilon \sim \mathcal{N}(0, \sigma_{\text{noise}}^2 I)
\]

Default \(\sigma_{\text{noise}}=0.05\).  
So the embedding **is** the composed lattice point, plus a little jitter.

**Many-to-one (drawers):** several surface token IDs can share the same \((c,s)\); they get independent \(\varepsilon\) draws around the same compose. (First experiment used one vector per timestep = one address; drawers added in follow-on tests.)

## 3. Sequence / motion law

- Build a Markov matrix \(P(a'|a)\) over addresses: random logits, then boost self / \(a{+}1\) / \(a{+}2\) so rows are peaked (not uniform mush).
- Sample chains \(a_1, a_2, \ldots, a_T \sim P\).
- Emit \(x_t\) from \(a_t\) via the formula above.

Movement in embedding space is therefore **whatever \(P\) does on the lattice**, not co-occurrence statistics.

## 4. Encode (read ideas back)

Catalog all compose points \(\{\mu_c+\sigma_s\}\).  
Encode \(x\) = nearest catalog row (L2). That recovers \(a\) (and thus \((c,s)\)).

## 5. What this is / isn’t

| Is | Isn’t |
|----|--------|
| Synthetic world with known idea dynamics | Trained on Wiki/GloVe |
| Emb ↔ idea invertible by construction | A claim about English geometry |
| A sandbox to test middle/invent cleanly | Production tokenizer |

English: **not GloVe**. English must wear the synthetic compose law — see `ENGLISH_EMB_UNDER_SYNTHETIC.md`.

## Invent lesson (Loop 3 → verify)
`ring_only` ~0.90 looked like invent but was **inflated**: holdout was 97% on-ring and matched a **hardcoded self-loop oracle** (gap 0). Off-ring holdout invent = 0.  
Teaching a pattern helps **in-pattern** generalization only; it is not free invent off the designed rule.

## Mode unlock lesson (Loops 5–9)
Two-mode world: train mode-0 only → plain ≈ always-\(f_0\) on held mode-1. Soft z-noise does **not** unlock.  
**Forced mode-flip + correct recompute** unlocks (L6 PASS, L7 VERIFIED uses-\(z\)). ModeMoE reaches ~1.0 cos at flip_p≈0.15 (L8); curriculum shape secondary (L9 PASS).  
See `RESULTS_CONTROLLED_LOOPS6_9.md`.

## Incomplete demos / inference (Loop 10 / 10b)
- Teach \(W_1\) on half of contexts → transfers to held contexts (**structure invent PASS**).
- ~32 sparse mode-1 demos in train unlock; 8 do not.
- **L10b `SPARSE_DEMOS_VERIFIED`:** scramble / shuffle / wrong-recompute / context-invent all pass.
- Short inference SGD on support lifts but does **not** unlock (~0.44 @ K=128).
- English sentences are not a channel into Middle without demos/adapt/compiler.
See `RESULTS_CONTROLLED_LOOP10.md`.

## Uncertainty (Loop 11)
Duck-only + conf head with known=0 on gorilla inputs → abstain on gorillas (`UNCERTAINTY_ABSTAIN_PASS`). Sparse demos restore walk + confidence. See `RESULTS_CONTROLLED_LOOP11.md`.

## English + ICL (Loop 12)
Toy lexicon round-trip **PASS**; graded conf withholds gorillas without fake soft credit; ICL with support demos **PASS** (label-sensitive). See `RESULTS_CONTROLLED_LOOP12.md`.
