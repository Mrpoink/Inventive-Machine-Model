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
| **3** | Encode **sequences** into `(c,s)` / `e=μ+σ` | **PASS encode** (`RESULTS_STEP3.md`) |
| **4** | Horizontal LM in Idea language only | **PASS** — discrete `(c,p)` LM ~0.85; no raw bypass (`RESULTS_STEP4.md`) |
| **5** | Decode `(c,p)` → `e=μ+σ` → tok_emb / token | **PASS** (`RESULTS_STEP5.md`) |
| **5b** | Never-seen answers + spawn on full stack | **MIXED** (`RESULTS_STACK_NEVERSEEN.md`): spawn OK; holdout invent fails rotate bar |
| **5c** | Remedies: lattice / factorized / combo | **PASS (lattice)** (`RESULTS_NEVERSEEN_REMEDIES.md`); baseline/factorized/combo still FAIL invent |
| **5d** | Distance decode `idea_e→(c,p)→tok` | **PASS** (`RESULTS_DECODE_DISTANCE.md`): profiles work when direct NN is random under rotation |
| **5e** | Idea-gated token softmax | **PASS (idea_soft)** (`RESULTS_IDEA_GATED_SOFTMAX.md`); flat_ce/cabinet/attend FAIL invent |
| **P1** | Real emb slice 1.1–1.3 | **TASK_OK_NO_IDEA_WIN** (`RESULTS_PHASE1.md`): `raw_dist` wins; Idea codebook hurts vs raw E |

**Decode note:** prefer distance-to-distance (or Idea-native space) over raw `idea_e→tok_emb` NN unless spaces are known-aligned.

**Audit fixes verified locally:** lattice holdout≈seen≈world-rotate (~0.86); discrete paths still fail invent. Prior S≫M story was under-training + bad rotate index space.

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

## Step 3 — status

**Locked design:** `(c,p) → e = μ_c + σ_p` as the LM-facing machine language; joint codebook encode; no free `<tok_emb>→<emb>` as the definition of the language.

**Test:** `python/experiment_step3.py` → `RESULTS_STEP3.md`

| Check | Result |
|-------|--------|
| Sequence encode → codebook token recovery | **~1.0** |
| Round-trip cosine | **≳0.94** |
| LM(`idea_e`) ≈ LM(`oracle_e`) | **yes** |
| LM(`idea_e`) > LM(`raw`) | **not yet** (raw often better on rotate walks) |

**Open:** make the horizontal model prefer/use this language (discrete `(c,p)` channels, harder tasks, etc.).

---

## Step 1 notes (earlier)

Entry: `experiment_ideas.py`, `experiment_ideas_peel.py`  
Roadblock was non-separable cabinets when drawers dominate; peel order fixed fit; joint encode fixed noisy assign.

---

## Explicitly deferred
- Unknown S, real tokenizer embeddings, hybrid hand details, LM, never-seen invention, spawn/merge UX.
- Do not re-litigate hard/never-seen LM suites until Steps 3–4 exist under the new codebook.
