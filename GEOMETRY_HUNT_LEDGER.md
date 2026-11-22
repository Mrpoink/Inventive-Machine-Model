# Geometric invent — knowledge ledger & hunt rules

**Purpose:** Stop losing signal across experiments. Every geometry / \(\Phi\) / \(g\) try must update this file.  
**Goal (unchanged):** Wiki type-holdout invent via open decode, holdout **not** in train targets, FP controlled.  
**Status:** Hunt open. GloVe-local invent on Wiki = **not found**. Mechanism works on `det_nn`.

---

## 1. Non-negotiables (so we can compare)

| Rule | Detail |
|------|--------|
| Worlds | Always report **`det_nn`** (sanity) + **`wiki`** |
| Holdout | Type holdout masked from **train targets only**; rows stay in decode table |
| Decode | Open L2 NN into frozen or named table \(E\) (state if decode table changes) |
| Split | Train/eval **window split**; no scoring on train pairs |
| Metrics | `s0` or `open_acc`, `acc_seen`, `acc_hold`, `fp_hold`, `mean_rank` |
| Kill | After agreed budget: if Wiki `acc_hold` < 0.05 → variant **FAIL invent** (may still SIGNAL seen) |

**Forbidden as invent evidence:** closed CE on holdout ids; recall-only on gold\(=h\); Idea coverage alone.

---

## 2. What we know works

| Fact | Evidence |
|------|----------|
| Open NN decode invents when next **is** neighbor | `det_nn` + raw/nn1 → hold ≈ **1.0** |
| Learned \(g\) / \(\Phi\) can fit that world | residual_mlp, linear_ss, ctx CE on `det_nn` → high seen/hold |
| Decoder is not the bug | Same decode fails invent on Wiki when state is wrong |

---

## 3. What we know fails (Wiki invent)

| Lever | Seen / S0 effect | Hold invent | ID / artifact |
|-------|------------------|-------------|----------------|
| Raw GloVe S0 (nn1) | S0 ≈ 0.01 | ~0 | dynamics / phi baselines |
| Velocity / Newton / convex | ~0 / no lift | ~0 | `RESULTS_PHASE_DYNAMICS` |
| Idea maps (peel, pca_grid, pca_kmeans) | S0 still tiny / worse | ~0 | map ablation |
| Time-aug emb→Idea | null | ~0 | `TIME_NO_GAIN` |
| Learned \(g\) in emb/Idea (MSE) | seen ~0.07–0.10 | ~0 | `DYN_NO_WIKI_INVENT` |
| Contextual MSE \(\Phi\) → \(E\) | seen ~0.09 (~9× raw) | ~0 | `PHI_S0_SIGNAL` |
| CE-into-\(E\) (rank loss) | seen ~0.12; rank better | ~0 | `EMB_HARDER_SIGNAL` |
| Longer ctx / wider MLP | **hurts** vs CE c4 | ~0 | emb harder |
| Soft Idea / cabinet blend | weak seen | ~0 | dynamics |

**Pattern:** Anything that improves Wiki **seen** under open decode has **not** moved **hold**. Rank improves only mildly when seen lifts.

---

## 4. What helped a little (compose later)

Keep these as **positive fragments** (not invent wins):

1. **CE / rank into frozen \(E\)** > MSE for Wiki seen (~0.12 vs ~0.09).  
2. **Short context (ctx≈4)** beat longer ctx at fixed epoch budget.  
3. **Shared contextual \(\Phi\)** beats raw S0 and closed-form velocity/Newton.  
4. **`det_nn` remains the unit test** for “decode + holdout masking aren’t broken.”

If a new geometry works, **re-attach** CE + short ctx + holdout masking + det_nn gate before claiming invent.

---

## 5. Encoder / decoder split (agreed)

| Piece | Role | Status |
|-------|------|--------|
| Encoder / \(\Phi\) / geometry | Build \(x_t\) (and optional Idea) | **Bottleneck** |
| Dynamics \(g\) | Optional step in \(\mathcal{X}\) | Secondary once S0-in-\(\mathcal{X}\) rises |
| Decoder | Open NN (or ranked) into table | **OK** when point is right |

Hunt target = **geometry / encoder**, not a smarter Newton.

---

## 6. Untried / backlog (do not silently skip)

Mark status: `open` | `running` | `done` | `skipped(reason)`.

| ID | Idea | Why | Status |
|----|------|-----|--------|
| U1 | RoPE / rotate **context** emb by position → CE-into-\(E\) | Order packaging; inference = same \(R_t\) | open |
| U2 | Learn **positions** of rows (finetune \(E\) or offset) under CE, holdout masked | True “move the points” | open |
| U3 | Learn Idea \(\mu,\sigma\) (not freeze peel of GloVe) for next-open-decode | Usable Idea space search | open |
| U4 | Metric learning (Mahalanobis) on frozen \(E\) | Same points, new distances | open |
| U5 | Tiny RoPE-attention encoder → predict point → NN | Stronger sequencing | open |
| U6 | Probabilistic / mixture-of-secants \(g\) | Finance-style drift mix | open |
| U7 | Subset Wiki to high-S0 transitions only | Toy “English-ish”; weak invent claim | open (low priority) |
| U8 | Own tokenizer + learned emb from scratch for S0 objective | Leave GloVe | open (larger) |

**Composition rule:** New try must state which ledger rows it **reuses** (e.g. U1 + §4 CE + short ctx).

---

## 7. Hunt protocol (every run)

1. **Hypothesis** one sentence + ledger IDs reused.  
2. **Implement** script under `python/experiment_*.py`; protocol stub `PHASE_*.md`.  
3. **Smoke** then full (vocab≥1000, seeds≥2 unless GPU short).  
4. **Record** `RESULTS_*.md` + JSON under `public/data/`.  
5. **Update this ledger:** move ID to `done`, fill §3 or §4, note compose tips.  
6. **Decision:** `FAIL invent` | `SIGNAL seen` | `PASS invent` — no soft language.

---

## 8. Success / stop

- **PASS invent:** Wiki `acc_hold` ≥ 0.05, FP ≤ 0.05, seen not collapsed, det_nn sanity green.  
- **Stop emb-GloVe invent track:** After U1–U4 (or agreed subset) all FAIL invent with no hold movement — pivot (memory product / new emb from scratch / retire geometric invent claim).

---

## 9. Log (append-only)

| Date | Run | Verdict | Note |
|------|-----|---------|------|
| 2026-11-22 | Dynamics GPU | `DYN_NO_WIKI_INVENT` | all \(g\); Idea no help |
| 2026-11-22 | Phi S0-lift | `PHI_S0_SIGNAL` | ctx MSE ~9× seen |
| 2026-11-22 | Emb harder | `EMB_HARDER_SIGNAL` | CE helps; rich ctx hurts |
| — | Ledger created | — | Hunt gated on updates here |
