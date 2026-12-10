# Phase 2.5 — Fixed acquisition (post-audit)

Addresses [`AUDIT_PHASE2_ACQUIRE.md`](AUDIT_PHASE2_ACQUIRE.md).

## Fixes vs 2.2–2.4

| Issue | Fix |
|-------|-----|
| Recall-only metric | Also report **FP rate**, **seen acc** before/after, **swap recall**, **multi-word** recall |
| Definition word never in input | Templates put `{w}` as **input**; SGD shapes the row from definition continuations |
| One word at a time | Also install **all N** acquired rows at once |
| Support/query overlap | **Disjoint** window split (no shared row indices) |
| Lattice raw-decode cheat | `lattice_A` acquire+eval in **trained mode**: codebook inputs, decode via `L` → token expand |
| Codebook on oracle holdout | Fit codebook on **blinded** emb (holdout rows already random) |

## Pass rule (strict)

For an arm to claim acquisition:

1. `recall ≥ 0.2` on usage query  
2. `fp_rate ≤ 0.05` on clean pretrain windows  
3. `swap_recall ≤ recall − 0.1`  
4. `multi_recall ≥ 0.5 × single_recall` (all words written together)  
5. `seen_after ≥ seen_before − 0.05`

**Labels:** `P25_ACQUIRE_OK` if any arm passes; `P25_IDEAS_OK` if lattice passes and ≥ raw; `P25_NO_ACQUIRE` otherwise.

## Run

```bash
cd python
python3 experiment_phase2_fixed.py \
  --max-vocab 2000 --n-seeds 2 --pretrain-epochs 30 \
  --n-acquire 30 --support-k 8 --query-q 16 --adapt-steps 80 \
  --fixed-cs 512,8
```
