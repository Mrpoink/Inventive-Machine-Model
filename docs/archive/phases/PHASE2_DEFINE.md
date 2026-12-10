# Phase 2.4 — Definition teach → usage query

**Question:** If support is *definition / naming* frames for a novel word (not real Wiki usage), can prototype/SGD place a vector that still fires on **natural** WikiText queries?

This matches the chat story: you teach “an encyclopedia is …”, then later the model must say the word in ordinary context.

## Protocol

Same pretrain as 2.2/2.3 (blind acquire rows; filter those types).

Per word `h` with surface form `w`:

1. **Support (synthetic):** `K` definition/naming templates using only in-vocab glue words + `w`, arranged so **gold next = `h`** at least once per window.
2. **Query (natural):** `Q` real WikiText windows where gold next = `h` (disjoint from any wiki support).
3. Modes: **none** / **prototype** (`E[h]=mean(ê)`) / **sgd** (Adam on row).
4. Flat prototype uses **norm-matched** `out.weight[h]` (median ‖row‖ of other classes) so it cannot win by ‖h‖² inflation.

## Claims

| # | Claim | Pass |
|---|--------|------|
| D1 | none ≈ useless | ≤ 2× chance |
| D2 | define→usage helps some head | best proto or sgd ≥ none + 0.05 |
| D3 | lattice define→usage works | lattice best mode ≥ none + 0.05 |
| D4 | lattice ≥ raw (best mode) | lattice ≥ raw − 0.02 |

**Labels:** `P24_DEFINE_OK` if D1–D3; `P24_IDEAS_DEFINE` if also D4; `P24_NO_DEFINE` if D2 fails.

## Run

```bash
cd python
python3 experiment_phase2_define.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8
```

Artifact: `public/data/experiment_phase2_define.json`
