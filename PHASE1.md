# Phase 1.1–1.3 — real embedding slice

**Audit:** `GO_WITH_GUARDS`.  
**Patch:** default walk is **`det_nn`** (deterministic nearest-neighbor hops). Old stochastic walk was Bayes-capped at ~1/k exact accuracy — that made all arms look broken.

## Pull + run
```bash
git pull origin main
cd python
python3 phase1_download_glove.py   # once

# recommended compare-all-arms
python3 experiment_phase1_real_emb.py \
  --max-vocab 1000 --n-seeds 3 --max-epochs 40 --walk det_nn

# faster smoke
python3 experiment_phase1_real_emb.py \
  --max-vocab 500 --n-seeds 1 --max-epochs 40 --walk det_nn
```

Legacy (low exact-acc ceiling — use MRR only):
```bash
python3 experiment_phase1_real_emb.py --walk stoch_knn --max-vocab 500 --max-epochs 60
```

## What to look for
| Signal | Healthy |
|--------|---------|
| `nn_baseline` printed at seed start | On `det_nn`, often high (2-cycles / chains) |
| `seen` acc | Approaches `nn_baseline` (not stuck at ~4%) |
| `seen_mrr` / `holdout_mrr` | Ranking quality |
| Ideas-help | `idea_soft` or `lattice` beat **max(tied_ce, raw_dist)** on holdout **acc or MRR** by >0.02 |

Verdict labels:
- `PHASE1_PASS` — task learned **and** Ideas beat controls  
- `PHASE1_TASK_OK_NO_IDEA_WIN` — baselines work; Ideas don’t win  
- `PHASE1_TASK_NOT_LEARNED` — still broken probe / undertrain  

Artifact: `public/data/experiment_phase1_real_emb.json`
