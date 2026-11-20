# Phase 2.2 — Lexical acquisition (novel in → use out)

**Question:** After the model **sees** a new word in context, can it **produce** that word when the context demands it — and does the Idea lattice help vs raw/tied/flat?

This is **not** Phase 2.1 type-holdout (ignore mid-band ids forever). It matches the community few-shot / nonce setup, with our heads as the variable.

## Protocol

1. **Vocab** = WikiText ∩ GloVe (same as 2.1).
2. **Acquire set** `H` = mid-frequency types (~5%).
3. **Blind emb:** for each `h∈H`, replace GloVe row with a **random** unit vector (word is novel; oracle GloVe kept aside).
4. **Pretrain** on WikiText windows that **never contain** any `h∈H` (strict).
5. **Per word `h∈H` (sampled):**
   - **Support:** `K` real windows containing `h`
   - **Adapt:** few SGD steps; train **only** the emb row for `h` (and flat’s output row); trunk frozen
   - **Query:** `Q` windows where **gold next = `h`**; measure acc / MRR
6. Controls per word: **no_adapt** (query blind emb), **oracle** (true GloVe, no adapt)

**Note:** `lattice_A` is **pretrained** on μ+σ / address loss. **Acquire + query** fit/spell the new word via distance over `E` (differentiable; fair vs `raw_dist`). That asks: does a lattice-pretrained trunk still pick up a new row from support?

## Arms

`flat_untied` · `tied_ce` · `raw_dist` · `lattice_A`

## Run

```bash
cd python
python3 phase2_download_wikitext.py   # if needed
python3 phase1_download_glove.py

python3 experiment_phase2_acquire.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8

# smoke
python3 experiment_phase2_acquire.py \
  --max-vocab 800 --n-seeds 1 --pretrain-epochs 8 \
  --n-acquire 10 --support-k 4 --query-q 8 --adapt-steps 40 \
  --max-windows 1500 --fixed-cs 128,8
```

## Claims

| # | Claim | Pass |
|---|--------|------|
| A1 | Blind / no_adapt ≈ useless | mean query acc ≤ 2× chance |
| A2 | Adapt helps open/flat | best adapted arm ≥ no_adapt + 0.05 |
| A3 | Ideas adapt works | `lattice_A` adapted ≥ no_adapt + 0.05 |
| A4 | Ideas ≥ tied adapted | `lattice_A` ≥ `tied_ce` − 0.02 |
| A5 | Below oracle | adapted &lt; oracle + 0.02 (sanity) |

**Labels:** `P22_ACQUIRE_OK` if A1–A3; `P22_IDEAS_COMPETE` if also A4; `P22_NO_ACQUIRE` if A2 fails.

Artifact: `public/data/experiment_phase2_acquire.json`
