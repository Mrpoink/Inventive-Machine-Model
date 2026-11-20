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
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│ 2. Position / hand    │  shared slots σ_s ; compose e = μ_c + σ_s
│    (PASSED)           │  encode: joint argmin_{c,s} ||x - μ_c - σ_s||
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│ 3. Vertical encode    │  sequence → [(c,s) or e] under that codebook  ← CURRENT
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
- Later: spawn/merge Ideas, compose never-seen `(c,s)` — after discovery + hand + encode are solid.

---

## Build ladder (do in order)

| Step | Deliverable | Status |
|------|-------------|--------|
| **1** | Unsupervised **Idea** discovery | **PASS (messy)** — peel / `alt_slot_first` + `auto_peel` (`RESULTS_IDEAS_PEEL.md`) |
| **2** | Shared **position** hand + joint encode | **PASS** — `experiment_step2.py` / `RESULTS_STEP2.md` (fixed S; unknown-S deferred) |
| **3** | Encode **sequences** into `(c,s)` / `e` | **NEXT** — stable sequence round-trip |
| **4** | Horizontal LM in Idea language | Pending |
| **5** | Decode + never-seen / spawn | Pending |

**Current focus: Step 3.**

---

## Step 2 — locked in

**Code:** `python/ideas/codebook.py` (`IdeaPositionCodebook`)  
**Test:** `python/experiment_step2.py` → `public/data/experiment_step2.json`

What passed:
1. Fit drawers with slot-first peel on catalog; **joint** encode on noisy samples (not cabinet-raw).
2. `prefer_true_slot` ≈ 1 with oracle Ideas + labeled residual hand.
3. Leave-one-Idea-out transfer ≈ in-sample (gap ~0).
4. On `slot_dominates`, joint encode lifts sample Idea H from ~0.72–0.75 → ~1.0.

Deferred: unknown drawer count S; real embeddings; cabinet merge API.

```bash
cd python && python3 experiment_step2.py --scales S M --n-seeds 5
```

---

## Step 3 — problem statement (next)

**Goal:** Take a *sequence* of raw embeddings `[x₀, x₁, …, xₜ]` and emit a *sequence* of Idea-language addresses `[(c₀,s₀), …]` or composed `[e₀, …]` using the Step 2 codebook — deterministically, with round-trip fidelity.

**What is new vs Step 2:**  
Step 2 encodes **independent points**. Step 3 must handle **ordered context**: same codebook, but decisions may use neighbors (smoothing, consistency), and we must prove:

1. **Round-trip:** encode then compose ≈ original (or nearest lattice point stays stable).  
2. **Temporal consistency:** slot/Idea paths don’t flicker spuriously frame-to-frame on smooth walks.  
3. **Sequence metrics:** token-id recovery when each `(c,s)` maps to a vocab entry; hold up on rotate-style synthetic sequences.

**Not Step 3:** training the horizontal LM (that’s Step 4).

---

## Step 1 notes (earlier)

Entry: `experiment_ideas.py`, `experiment_ideas_peel.py`  
Roadblock was non-separable cabinets when drawers dominate; peel order fixed fit; joint encode fixed noisy assign.

---

## Explicitly deferred
- Unknown S, real tokenizer embeddings, hybrid hand details, LM, never-seen invention, spawn/merge UX.
- Do not re-litigate hard/never-seen LM suites until Steps 3–4 exist under the new codebook.
