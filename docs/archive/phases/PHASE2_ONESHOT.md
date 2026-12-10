# Phase 2.3 — One-shot / no-SGD acquisition

**Question:** After *seeing* contexts that demand a novel word, can the model use that word **without** Adam on the emb row — just a closed-form fill of the vector?

Phase 2.2 showed lattice wins with **SGD adapt** (~0.94 vs ~0.26–0.41). This asks whether “see → use” still works when we only **place** a point where the trunk is already pointing.

## Protocol

Same pretrain as 2.2 (blind acquire rows; filter those types from pretrain windows).

Per word `h`:

1. Collect windows where **gold next = `h`**; split **disjoint** `support` (K) / `query` (Q).
2. Modes (same frozen trunk):
   - **none** — keep blind random row
   - **prototype** — no SGD: set decode vector from mean model prediction on support
     - `raw_dist` / `lattice_A` / `tied_ce`: `E[h] = normalize(mean(ê))`
     - `flat_untied`: `out.weight[h] = mean(trunk(h))` (output row only)
   - **sgd** — same as 2.2 Adam on the row (control)
3. Score query acc/MRR where gold next = `h`.

## Claims

| # | Claim | Pass |
|---|--------|------|
| O1 | none ≈ useless | mean ≤ 2× chance |
| O2 | prototype helps some open head | best prototype ≥ none + 0.05 |
| O3 | lattice prototype works | lattice prototype ≥ none + 0.05 |
| O4 | lattice ≥ raw prototype | lattice ≥ raw − 0.02 |
| O5 | prototype ≪ sgd (optional) | report gap; not a hard fail |

**Labels:** `P23_ONESHOT_OK` if O1–O3; `P23_IDEAS_ONESHOT` if also O4; `P23_NO_ONESHOT` if O2 fails.

## Run

```bash
cd python
python3 experiment_phase2_oneshot.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8

# smoke
python3 experiment_phase2_oneshot.py \
  --max-vocab 800 --n-seeds 1 --pretrain-epochs 6 \
  --n-acquire 8 --support-k 4 --query-q 6 --adapt-steps 20 \
  --max-windows 1200 --fixed-cs 128,8
```

Artifact: `public/data/experiment_phase2_oneshot.json`
