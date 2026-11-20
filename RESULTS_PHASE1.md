# Phase 1.1–1.3 — real GloVe slice

## Drawer disambiguation + time/space (current)

Address invent works (~0.92); token spelling fails on collisions. New arms use idea-context `h` to pick inside the predicted drawer:

| Arm | Decode |
|-----|--------|
| `raw_dist` | control |
| `lattice_A` | address→token via tied address logits (collision baseline) |
| `lattice_drawer` | addr on L, then **Transformer** `h·E` inside drawer |
| `lattice_drawer_lstm` | same with **LSTM** idea-state |

Each arm logs: `train_seconds`, `eval_seconds`, `peak_alloc_mb` (CUDA) / `rss_peak_mb`, `n_params`, `param_mb`, `table_buffer_mb`, `mean_drawer_size`.

```bash
cd python
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 60 --walk det_nn
# default: raw_dist lattice_A lattice_drawer lattice_drawer_lstm
```

**What to look for**
- Token **hold** of drawer arms vs `lattice_A` (~0.57) and `raw_dist` (~0.91).
- **addr_hold** still high (address path intact).
- Time/mem: LSTM vs Transformer; drawer vs `raw_dist` peak MB.

## Prior space-align result

`lattice_A` addr_hold≈0.92 / token hold≈0.57; `idea_aux`≈`raw_dist`; cab-first≈joint. Slot residual explained by σ≈0.07.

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
