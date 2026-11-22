# Encoder contract — translation only (not next-token)

## Split (authoritative)

| Piece | Job | Must **not** do |
|-------|-----|------------------|
| **Encoder \(\Phi\)** | Translate token → Idea: each token → **one** idea address; each idea may own **many** tokens | Next-token prediction |
| **Dynamics \(g\)** | Next-**idea** (or state) in time | Replace encoder |
| **Decoder** | \(P(\mathrm{token}\mid\mathrm{idea}, \mathrm{context})\) | Be the invent geometry |

**Many-to-one:** Exact **token** NN-recover from a single compose vector is **not** required (many tokens share one address → one compose point). Old E1≥0.9 token recover **conflicts** with the Idea design. Replaced below.

---

## Geometry match (encoder goal)

Token GloVe cloud and Idea lattice should fit so that:

1. Each token sits near its composed address \(\mu_c+\sigma_s\) (**recon**).  
2. Encode→compose→catalog-NN recovers the **same address** (**address roundtrip**).  
3. Different addresses are separated; drawers aren’t one giant blob (**separation**).  
4. Holdout tokens still encode stably (**E5**).

---

## Encoder unit tests

| ID | Test | Pass (starting) |
|----|------|-----------------|
| **E1a** | **Address roundtrip** — encode \(w\to(c,s)\); compose; NN in Idea catalog → \((c,s)\) | ≥ 0.95 |
| **E1b** | **Token-in-drawer** — among tokens with same \((c,s)\), gold ranks well vs random (optional) | report; no hard kill |
| **E2** | **Coverage** — fraction of vocab with valid address / unique addresses used | report; aim high unique if capacity allows |
| **E3** | **Recon** — cos(\(E_w\), compose) mean; MSE | cos ≥ 0.85 (escalate until hit or ceiling) |
| **E4** | **Stability** — deterministic encode | must be true |
| **E5** | **Holdout encode** — E1a/E3 on holdout rows (fit may use all emb or seen-only; **report both**) | E1a_hold ≥ 0.9 if fit includes them as unsupervised points |

**Not encoder tests:** Wiki next-token acc, CE-to-next-emb, invent hold.

---

## Mythbusters (encoder / geometry)

1. **Standard** peel / pca_kmeans at default \(C,S\).  
2. **Escalate** \(C,S\), pca dim, **learned** \(\mu,\sigma\) (recon loss), soft→hard.  
3. **Ceiling run:** capacity \(C\cdot S \ge V\) (unique address possible) — how far for E1a/E3.  
4. Log: farthest point + UNREACHABLE if bars miss under ceiling.

Script: `python/experiment_encoder_geometry_hunt.py` · `PHASE_ENCODER_GEOMETRY.md`
