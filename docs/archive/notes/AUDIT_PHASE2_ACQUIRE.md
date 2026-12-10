# Independent audit — Phase 2.2–2.4 acquisition

**Date:** 2026-11-20 (America/New_York)  
**Auditors:** two external models (Claude Opus, GPT-5.6), adversarial brief, separate runs.  
**Author verdict after audit:** **METHODOLOGY_BROKEN** — retract lattice “cracked acquisition” claims.

## External consensus

| Auditor | Verdict |
|---------|---------|
| Claude Opus (high) | `METHODOLOGY_BROKEN` |
| GPT-5.6 (high) | `METHODOLOGY_BROKEN` |

Both reproduced ~0.9 lattice recall, then showed that number does **not** mean lexical acquisition.

## Fatal issues (agreed)

### 1. Metric is recall-only on gold==word
`predict_acc` only scores positions where the answer is already the novel word. Precision / false positives / seen-LM accuracy after the write are never reported. A vector that wins **everywhere** still looks like 0.92 “acquisition.”

Opus control (CPU, full-ish config): after lattice definition prototype write, **~90% of positions on clean pretrain windows** top-predict the new word; seen acc collapses (~0.014 → ~0.001).

### 2. Phase 2.4 support carries no word identity
Templates put `{w}` only as the **final** token. Prototype uses `xb = emb[yb[:, :-1]]`, so the novel word is **never an input**. Every word’s definition prototype is the same vector (pairwise cosine **1.000**). Swap control: wrong word’s prototype ≈ own-word recall. That cannot be “taught the definition of encyclopedia.”

### 3. One word at a time hides collapse
Each word gets a fresh emb table copy; only one novel row is live. Writing **all 30** prototypes at once: lattice recall falls to ~0.02 (define) / ~0.15 (WikiText support).

### 4. Lattice “win” is mostly a broken decode mode
Lattice is pretrained on μ+σ / catalog `L`, then acquire+eval switch to **raw E in / raw E out**. In that mode Opus measured seen acc ≈ 0.014 (vs raw_dist ≈ 0.13). Outputs collapse into a tight cone; placing any row at the cone center wins argmax. That is geometry of failure, not superior invent.

### 5. Phase 2.2 support/query leakage
Support and query sampled independently from the same pool with no exclusion (~27–30% query windows also in support). Inflates SGD adapt numbers.

## What *is* supported

- Phase **2.1**: cold type-holdout invent fails for all arms on WikiText (still stands).
- Blind/random row → ~0 recall (by construction).
- Writing one attractor row can raise **target-conditioned recall** for that id.

## What is **not** supported

- Semantic / definitional lexical acquisition  
- Definition → natural usage transfer  
- Simultaneous multi-word acquire  
- Discrimination among novel words  
- Lattice superiority as a learning system (vs “collapsed cone + recall-only metric”)  
- “No weight updates teaches meaning” as a product claim  

## Required controls before any re-claim

1. Report precision, FP rate, and seen accuracy / PPL after write.  
2. Word-dependent support (word appears as **input** in definitions).  
3. Swap-word and nonsense-template controls.  
4. Multi-word simultaneous install (N = 1, 10, 30, …).  
5. Evaluate lattice only in its trained encode/decode mode (or give raw the same cone diagnostics).  
6. Disjoint support/query with no shared occurrences.

## Bottom line

The ~0.92 numbers are **real measurements of a broken metric**, not evidence that Ideas cracked lexical invent. Retract `P22_IDEAS_COMPETE` / `P23_IDEAS_ONESHOT` / `P24_IDEAS_DEFINE` as scientific claims until controls pass.
