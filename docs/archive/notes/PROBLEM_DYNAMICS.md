# Problem definition — geometric dynamics for invent

**Status:** open (S0 wall).  
**Not this problem:** closed CE invent; recall-only acquire (retracted).  
**Related:** memory inject is a *different* product hypothesis.

---

## 1. Objects

| Symbol | Meaning |
|--------|---------|
| \(V\) | vocabulary (finite token ids) |
| \(E \in \mathbb{R}^{V \times D}\) | frozen emb table (e.g. GloVe); row \(E_w\) for token \(w\) |
| \(w_{1:T}\) | token sequence (WikiText or controlled walk) |
| \(x_t \in \mathcal{X}\) | **state** at time \(t\) (to choose: raw \(E_{w_t}\), Idea address, composed \(\mu+\sigma\), hidden, …) |
| \(\Phi: \text{token/context} \to \mathcal{X}\) | **codec** (emb→Idea map, etc.) |
| \(g: \mathcal{X}^{k} \to \mathcal{X}\) | **dynamics** — predict next state from last \(k\) states |
| \(\mathrm{Dec}: \mathcal{X} \to \Delta^{V-1}\) or \(\arg\mathrm{sort}\) over \(V\) | **open decode** onto existing rows / addresses |

Codec \(\Phi\) and dynamics \(g\) are **separate levers**. Improving only \(\Phi\) does not solve dynamics.

---

## 2. The wall (empirical fact to respect)

On WikiText∩GloVe, with \(x_t = E_{w_t}\):

\[
\mathbb{P}(w_{t+1} = \mathrm{NN}_1(E_{w_t})) \approx 0.008
\quad\text{(median rank of gold} \approx 194\text{)}
\]

On `det_nn` walks in the **same** \(E\): that probability is \(\approx 1\).

So geometric invent worked when **dynamics were baked into the data**. Real text does not use that dynamics in raw emb space.

---

## 3. Problem (one sentence)

**Find a state space \(\mathcal{X}\) and dynamics \(g\) such that open decode of \(g(x_{t-k+1:t})\) recovers \(w_{t+1}\) often enough to support type-holdout invent — without training a closed CE head on holdout ids — and without collapsing normal next-token behavior.**

---

## 4. Formal targets

### 4.1 Dynamics fit (in-domain)

Let \(\hat{x}_{t+1} = g(x_{t-k+1:t})\).

- **State error:** \(\|\hat{x}_{t+1} - x_{t+1}\|\) small on average (define norm on \(\mathcal{X}\)).
- **Token hit:** \(\mathrm{Dec}(\hat{x}_{t+1})\) equals \(w_{t+1}\) with accuracy \(\gg\) chance.

### 4.2 Geometric invent (pre-registered)

Hold out a type set \(H \subset V\) from **training loss as targets** (rows may still exist in \(E\) / catalog for decode).

| Metric | Pass bar (honest) |
|--------|-------------------|
| holdout token acc | \(\ge 0.05\) on Wiki **or** match a stated Bayes/ceiling on a controlled world |
| seen token acc | not collapsed (e.g. \(\ge 0.7\times\) strong closed baseline on same budget) |
| false-positive rate | predicting a fixed \(h\in H\) on clean text that never needs \(h\): \(\le 0.05\) |
| multi-holdout | if multiple \(h\) writable/decodable, simultaneous install doesn’t nuke accuracy |

**Forbidden as sole evidence:** recall-only on gold\(=h\); one-word-at-a-time hijack.

### 4.3 Controls

| World | Role |
|-------|------|
| `det_nn` on same \(E\) | sanity: if \(g=\mathrm{NN}_1\) / raw_dist-style, invent should still work |
| WikiText | real dynamics test |
| shuffle / random next | \(g\) must beat chance |
| Euclidean 1-NN baseline | current S0; new method must beat this on Wiki for “dynamics solved” |

---

## 5. Solution shapes (allowed families)

Any of these counts as a candidate \(g\) if it passes §4:

1. **Explicit formula** — e.g. velocity / secant / Newton with a defined \(f\).  
2. **Learned map in \(\mathcal{X}\)** — small net \(g_\theta\), train on **state** loss and/or open decode CE on **non-holdout** only.  
3. **Change of \(\mathcal{X}\)** — Idea / PCA / contextual state / residual stream slice — such that simple \(g\) (even 1-NN) starts working on Wiki.  
4. **Hybrid** — \(\Phi\) codec + \(g\) dynamics; ablate each.

**Out of scope for this problem statement:** attention memory slots as the main answer (valid product track; different claim).

---

## 6. What would falsify a “solution”

- Beats det_nn invent but Wiki holdout \(\approx 0\) and Wiki \(\mathrm{NN}\) of predicted state still misses gold (S0 relocated, not solved).  
- High holdout recall with high FP / swap / multi collapse.  
- Only works because holdout ids received token CE.  
- \(\mathcal{X}\) is just the LM hidden state + closed softmax (then you’ve rebuilt a normal LM; invent claim void).

---

## 7. Minimal research question (sticky note)

> **Can we build \(\mathcal{X}\) where WikiText next-token is locally geometric (or low-order dynamical), then open-decode — or is geometric invent only possible in synthetic worlds we design that way?**

Until Wiki **S0-in-\(\mathcal{X}\)** (next ≈ neighbor or \(g\)-step) rises far above raw-emb S0, map-only work is codec R&D, not dynamics.

---

## 8. Immediate next experiments (when we implement)

| ID | Experiment | Pass signal |
|----|------------|-------------|
| D0 | Velocity / secant baseline: \(\hat{e}=E_{w_t}+(E_{w_t}-E_{w_{t-1}})\) → NN decode | Wiki hit ≫ emb 1-NN S0 |
| D1 | Same in Idea composed space \(\mu+\sigma\) | beats D0 or emb S0 |
| D2 | Learn tiny \(g_\theta\) in chosen \(\mathcal{X}\); holdout masked from CE | §4.2 bars |
| D3 | Report S0-\(\mathcal{X}\): \(\mathbb{P}(w_{t+1}=\mathrm{NN}(x_t))\) in that space | must rise if “geometry fixed” |

---

## 9. One-line success

**Dynamics solved** iff: on WikiText, open geometric decode under type-holdout clears §4.2, and S0 measured **in \(\mathcal{X}\)** is clearly better than raw GloVe S0 — with FP/multi controls green.
