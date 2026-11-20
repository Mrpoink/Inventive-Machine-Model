# Slotform method — architecture note & build ladder

This is the **target design** (your filing-cabinet / Idea language).  
We build **one rung at a time**. Do not claim later rungs until earlier ones pass honest tests.

Source of truth for *what already failed/worked under old protocols*: `AUDIT.md`.

---

## Target architecture (full stack)

```
tokens / features
        │
        ▼
┌───────────────────────┐
│ 1. Idea discovery     │  unsupervised: partition embeddings → Ideas (cabinets)
│    (THIS RUNG)        │  deterministic once fitted: x ↦ c
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│ 2. Position / hand    │  shared slots inside each Idea (hybrid / residual)
│                       │  deterministic: (x,c) ↦ s ; compose e = μ_c + σ_s
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│ 3. Vertical encode    │  sequence → [(c,s) or e] under that codebook
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│ 4. Horizontal LM      │  process Idea-language sequence; predict next (c,s)/e
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│ 5. Decode / NN        │  map LM output back to nearest lattice address → token
└───────────────────────┘
```

### Filing-cabinet language
| Concept | Symbol | Meaning |
|---------|--------|---------|
| Idea (cabinet) | `μ_c` / cluster id `c` | Topic / sense region |
| Shared position (drawer) | `σ_s` / slot `s` | Role shared across Ideas |
| Address | `(c,s)` → `e = μ_c + σ_s` | Token in the Idea language |

### Design goals (as stated)
- Token ↔ Idea(+position) mapping should be **algorithmic / determinate** once the codebook is fixed.
- Horizontal LM should reason in that easier language, not raw tokenizer space.
- Later: spawn Ideas, compose never-seen `(c,s)` — **only after** discovery + hand are solid.

---

## Build ladder (do in order)

| Step | Deliverable | Pass bar (honest) |
|------|-------------|-------------------|
| **1** | Unsupervised **Idea** discovery from embeddings | **Messy progress** (`RESULTS_IDEAS.md`): roadblock = non-separable cabinets (esp. slot-dominates). `alt_slot_first` recovers that case; selector / unknown-C / real embeds still open. |
| **2** | Shared **position** hand given Ideas | Positions OK (`RESULTS_POSITIONS.md`). **Cross-Idea transfer measured** (`RESULTS_TRANSFER.md`): LOO≈in-sample on synth; fixed S for now (unknown-S deferred). |
| **3** | Encode sequences into `(c,s)` / `e` | Stable round-trip encode→compose |
| **4** | Horizontal LM in Idea language | Beat trivial baselines on a task that is **not** pure rotate (or beat rotate CI_low>0) |
| **5** | Decode + never-seen / spawn | Holdout invent only with no label leak; beat rotate/Bayes |

**Current focus: Step 2** (Step 1 peel test passed — see `RESULTS_IDEAS_PEEL.md`).

---

## Step 1 — problem statement

**Roadblock:** Decompose a set (or sequence) of embeddings into distinct **Idea** clusters without labels.

What we already know from prior work:
- Imposed / residual structure can recover cabinets **when the geometry is baked in**.
- **Radial (distance-to-centroid alone)** is a weak Idea+hand joint method.
- End-to-end “unsupervised Slotform discovers the intended geometry” was **not** established as a product claim.

Step 1 isolates **cabinet discovery only** (ignore shared drawers until Step 2).

### Experiment entrypoint
```bash
cd python && python3 experiment_ideas.py --scales S M --n-seeds 5
```
Artifact: `public/data/experiment_ideas.json`  
Notes: `RESULTS_IDEAS.md`

### Methods under test (Step 1)
- `kmeans` — L2 k-means on embeddings  
- `spherical_kmeans` — k-means on L2-normalized embeddings  
- `kmeans_seq_mean` — mean-pool each token’s contexts in sequences, then k-means (sequence-aware)  
- Controls: `random`, `oracle_mu` (cheat: nearest true Idea centroid)

### Worlds
1. **blobs** — separated Gaussian Ideas (sanity: must pass)  
2. **additive** — \(x = μ_c + σ_s + noise\) (Ideas blurred by shared positions — expected hard for plain k-means)  
3. **additive_hi_sep** — larger Idea separation (bridge between 1 and 2)

---

## Explicitly deferred
- Hybrid slot layout, LM, encoder/decoder towers, never-seen invention, spawn-driven generation.
- Do not re-run full hard/never-seen suites as the main line until Steps 1–2 pass.
