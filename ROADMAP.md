# Roadmap: Idea lattice → LLM-comparable *testing*

Goal: fair **evaluation parity** with a plain Transformer LM baseline — same data, same (or matched) compute/memory budget, same metrics — not “beat GPT-4 out of the gate.”

Hardware note: “memory” here means **RAM/VRAM**. Synth toys fit in nothing; real embedding tables + training will dominate footprint. Plan budgets explicitly at each phase.

---

## Where we are (Phase 0 — done on synth)

- Filing-cabinet stack: peel Ideas, shared drawers, `e=μ+σ`, Idea LM, decode.
- Never-seen: flat CE fails; **`idea_soft` / lattice `ê` → distance-softmax over existing toks** can match Bayes on additive worlds.
- **Not done:** real embeddings, real language, scale, hardware-realistic training, public LM benches.

---

## Phase 1 — Real embedding slice (first honest external test)

**Question:** Does `auto_peel` + joint encode + lattice / geometric heads beat flat CE on *real* vectors, even tiny?

| Step | Test | Pass bar (honest, not heroic) |
|------|------|--------------------------------|
| 1.1 | Fit codebook on a fixed emb table (e.g. GloVe) | Coverage stable; Ideas not total mush vs random C |
| 1.2 | Encode real word sequences → Idea language | Round-trip / NN recovery ≫ chance |
| 1.3 | Tiny next-token: flat CE vs tied / raw_dist / lattice | On held-out types: open heads invent; seen not collapsed |
| 1.4 | Hardware | Log peak RSS/VRAM; emb table + lattice fit in chosen box |
| **1.5** | **Baseline head-to-head** (`PHASE1_NEXT.md`) | `flat_untied` vs `tied_ce` vs `raw_dist` vs `lattice_A` @ `--fixed-cs 512,8` |

**Done through 1.4 (synth→GloVe `det_nn`):** address invent works; high cov needed for tokens; `raw_dist` wins the probe; Ideas beat untied CE when catalog is large enough.

**Next:** run **1.5**, then Phase 2 (real text — stop treating `det_nn` as the main story).

**Deliverable:** `RESULTS_PHASE1.md` + `PHASE1_NEXT.md` + matched flat-CE baseline.

---

## Phase 2 — Language task, still small

**Question:** Is there *any* language signal beyond synth rotate?

| Step | Test | Pass bar |
|------|------|----------|
| 2.1 | Small corpus (WikiText-2 / TinyStories / curated) with frozen or jointly updated emb | Valid perplexity / acc defined for both heads |
| 2.2 | Matched Transformer: **Baseline** = standard token CE; **Treatment** = Idea encode + `ê` + distance-softmax over vocab | Treatment within ε of baseline on *seen* tokens; better or equal on rare/held-out types if protocol allows |
| 2.3 | Ablations | No-codebook; wrong peel; CE-only Idea ids (should re-show invent fail) |
| 2.4 | Hardware | Single-GPU overnight budget; batch size limited by emb+activations |

**Deliverable:** side-by-side curves (loss, PPL, holdout-type acc) + VRAM/step time.

---

## Phase 3 — Fair “comparable to LLMs” protocol (definition of comparable)

Comparable means **same rules as a baseline LM**, not frontier SOTA.

| Dimension | Rule |
|-----------|------|
| Data | Identical train/val/test |
| Params | Matched ±20% (or iso-FLOP) |
| Steps / wall clock | Matched |
| Context length | Matched (no free long-context tricks) |
| Vocab | Same tokenizer / same closed spelling list |
| Metrics | PPL, acc, bits/byte; plus Idea-specific: holdout-address / rare-word / composition probes |
| Hardware | Same GPU class; report peak mem & tokens/sec |

**Model A:** Transformer + token CE (reference LLM-style head).  
**Model B:** Same trunk (or Idea trunk of equal cost) + lattice / `idea_soft` head.

**Pass for “interesting”:** B ≈ A on standard PPL **and** B > A on at least one pre-registered composition / rare-type probe.  
**Pass for “competitive small LM”:** B ≤ A PPL on val within noise at matched budget.

---

## Phase 4 — Scale ladder (still testing, not product)

| Scale | Rough size | What we learn |
|-------|------------|---------------|
| S | ~10M–50M params, 1 GPU | Debugging, mem profile |
| M | ~100M–300M, 1–2 GPU | Whether Idea head survives noise |
| L | ~1B iso-FLOP vs a public 1B LM recipe | Whether story is scale-sensitive |

At each rung: rerun Phase 3 protocol; abort or redesign if B collapses vs A on PPL *and* probes.

**Hardware gates:** emb/lattice residency, activation checkpointing, whether codebook fit is offline (CPU RAM) vs online (VRAM).

---

## Phase 5 — Stronger tests (after Phase 3 is green-ish)

Only if small matched LMs are in the ballpark:

1. **Non-rotate probes** — tasks where Bayes ≠ simple drawer successor.
2. **Strict never-seen** — holdout absent from inputs, not only targets.
3. **Spawn under language** — new Idea mass → still spell via existing toks / controlled lexicalization.
4. **Cross-domain emb** — different tables; Idea layer shouldn’t be married to one tokenizer *as mind* (I/O adapter OK).
5. **Public comparable reporting** — vs a documented small LM (e.g. matched GPT-2-width recipe), same data card.

---

## Explicit non-goals (for now)

- Beating frontier models on MMLU/chat.
- Replacing RoPE / MoE / fancy positional stacks (hold constant or match baseline).
- Unlimited open vocab / inventing new BPE ids.
- Claiming “memory system” beyond normal context + codebook (unless separately scoped).

---

## Suggested order of work

```
Phase 1 real emb slice  →  Phase 2 tiny language  →  Phase 3 matched protocol
        ↓ fail: fix codebook/head on real vectors before any scale
Phase 4 scale ladder    →  Phase 5 harder probes / public compare
```

**Phase 1 result:** `PHASE1_TASK_OK_NO_IDEA_WIN` — see `RESULTS_PHASE1.md`.  
`raw_dist` ≫ Idea arms on GloVe det-NN walks; untied CE holdout=0.  

**Next:** Phase 2 (real text) and/or diagnose when a codebook helps (less crowding, context-fit, different compose). Do not scale Idea stack on the claim that it beats raw geometry yet.
