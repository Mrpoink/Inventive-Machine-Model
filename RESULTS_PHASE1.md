# Phase 1.1–1.3 — real GloVe slice

## Space-align retest (train/decode same space)

Previous Ideas arms quantized input to `μ+σ` but scored against raw GloVe `E` (space mismatch). New arms:

| Arm | What it does |
|-----|----------------|
| `raw_dist` | Control: raw E → ê → score vs E |
| `lattice_A` | **Option A:** μ+σ → ê → score vs lattice catalog L |
| `lattice_A_cabfirst` | Option A + cabinet-then-slot encode (position-in-cluster) |
| `idea_aux` | **Option B:** concat(raw, μ+σ) → ê in E → score vs E |

Also prints a **slot/position diagnostic**: joint vs cab-first disagreement, within-cabinet residual explained by shared σ, NN same-cabinet rate.

```bash
cd python
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 60 --walk det_nn
# default arms = raw_dist lattice_A lattice_A_cabfirst idea_aux

# optional: force larger cabinets
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 60 \
  --grid "64,8;128,8;256,8;128,16" --arms raw_dist lattice_A lattice_A_cabfirst idea_aux
```

**What to look for**
- `lattice_A` **addr_hold** / **addr_seen** — honest closed lattice metric (before token collision).
- `lattice_A` vs `lattice_A_cabfirst` — if cab-first wins, joint (c,s) search was the slot bug.
- `idea_aux` vs `raw_dist` — if aux ≈ raw_dist, Ideas add nothing on this walk; if worse, concat noise.
- Slot diag: high `joint_vs_cabfirst_disagree` or low `within_cab_resid_explained_by_sigma` → shared drawers ≠ position-in-cluster.

---

## Prior result (legacy hybrid; mismatch)

```bash
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 40 --walk det_nn \
  --arms flat_untied tied_ce raw_dist idea_soft lattice
```

Verdict: **`PHASE1_TASK_OK_NO_IDEA_WIN`**

- Task learnable (`nn_baseline=1.0`, best seen ~0.91)
- Ideas do **not** beat controls (`tied_ce`, `raw_dist`)

### Means (3 seeds)

| Arm | Seen acc | Hold acc | Seen MRR | Hold MRR |
|-----|----------|----------|----------|----------|
| **raw_dist** | **0.906** | **0.908** | **0.943** | **0.942** |
| tied_ce | 0.663 | 0.551 | 0.783 | 0.735 |
| flat_untied | 0.805 | **0.000** | 0.846 | 0.002 |
| idea_soft | 0.474 | 0.090 | 0.629 | 0.407 |
| lattice | 0.125 | 0.042 | 0.267 | 0.177 |

Codebook: C=64,S=8, coverage ~0.38–0.40 (crowded; many words/address).
