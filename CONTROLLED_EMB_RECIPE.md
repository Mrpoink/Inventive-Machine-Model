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

English comes later: decode controlled idea streams → words, or align to GloVe after dynamics work.

## Invent lesson (Loop 3)
Withheld-edge invent **passes** with a shared ring/offset head (`ring_only` ~0.90).  
Memorizing GRUs and ring+context hybrids **fail** (~0.01). Teach the motion rule; don’t give a free path to memorize edges.
