# Encoder contract — translation only (not next-token)

## Split (authoritative)

| Piece | Job | Must **not** do |
|-------|-----|------------------|
| **Encoder \(\Phi\)** | Translate token / local context → Idea (or state): clusters, slots, vectors | Next-token prediction; closed LM head |
| **Dynamics \(g\)** | Move state in time: \(x_t \mapsto \hat{x}_{t+1}\) | Own the whole “understand language” claim alone |
| **Decoder** | Write language from state: open decode into emb / catalog | Train holdout ids as CE classes (for invent claims) |

**Correction vs recent runs:** `ctx_mlp` / CE-into-\(E\) were **\(g\)-style next-point predictors**, **not** encoder tests. They are logged under dynamics/NTP. Do not cite them as “encoder quality.”

---

## What “encoder doing its job” means

Encoder success = **faithful translation** into Idea/state, measurable **without** next-token accuracy.

### Encoder unit tests (gate before invent)

| ID | Test | Pass (starting bars) | Fails if |
|----|------|----------------------|----------|
| E1 | **Token roundtrip** — encode \(w\) → compose/decode → NN recovers \(w\) | ≥ 0.9 on seen vocab (or stated Bayes) | Addresses collide / recon useless |
| E2 | **Catalog coverage** — every vocab row gets a valid Idea address | coverage ≥ 0.9 | Holes / dead cabinets |
| E3 | **Recon / fidelity** — \(\|E_w - \mathrm{compose}(\Phi(E_w))\|\) or cos | recon error ↓ vs random; cos ≥ threshold in PHASE | Collapse to one point |
| E4 | **Stability** — same \(w\) → same \((c,s)\) / same vector | deterministic encode | Stochastic junk |
| E5 | **Holdout encode** — holdout types still get addresses **without** NTP train on them | can encode \(h\in H\); roundtrip on \(h\) reported separately | “Invent” confused with “can embed \(h\)” |

Optional structure (Idea-specific):

| ID | Test | Intent |
|----|------|--------|
| E6 | Cabinet/slot factor check | Shared \(\sigma_s\) behaves across cabinets |
| E7 | New cabinet spawn | Can allocate unused \(\mu\) for a new idea (product path) |

### Explicitly **not** an encoder test

- Wiki `acc_seen` / `acc_hold` under open next-decode  
- CE / MSE to \(E_{w_{t+1}}\)  
- S0 (that is **geometry of transitions** in the encoded space, joint encoder+world — report as **S0-in-\(\mathcal{X}\)** after E1–E4 pass)

---

## How invent uses the encoder

1. Encoder passes E1–E5 (translation OK).  
2. Measure **S0-in-\(\mathcal{X}\)**: \(P(w_{t+1}=\mathrm{NN}(x_t))\) with \(x=\Phi(\cdot)\).  
3. Only then run \(g\) / invent.  
If E-gates fail, fix encoder — do not escalate CE width and call it encoding.

---

## Mythbusters note for encoder

- **Standard:** peel / pca_kmeans of frozen GloVe (current).  
- **Escalate:** learn \(\mu,\sigma\); deeper codebook; more cabinets; soft assign → hard.  
- **Report:** how far until E1–E5 pass; invent is a **separate** escalation on \(g\) / S0-in-\(\mathcal{X}\).
