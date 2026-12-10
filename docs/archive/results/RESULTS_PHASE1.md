# Phase 1.1–1.3 — real GloVe slice

## Phase 1.5 result (locked)

```bash
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 60 \
  --walk det_nn --fixed-cs 512,8 --arms flat_untied tied_ce raw_dist lattice_A
```

| Arm | Seen | Hold | Peak |
|-----|------|------|------|
| **raw_dist** | **0.913** | **0.895** | 78MB |
| **lattice_A** | 0.752 | **0.729** | 179MB |
| tied_ce | 0.698 | 0.592 | 72MB |
| flat_untied | 0.828 | **0.000** | 72MB |

addr_hold (`lattice_A`) ≈ **0.866**

**Label:** `P15_IDEAS_BEAT_TIED` + `P15_RAW_WINS_PROBE`  
- C1–C6 pass (plague; invent; Ideas ≫ untied; Ideas > tied; raw strongest on probe)  
- C7 fail (Ideas do not beat `raw_dist`)

Reproduced twice (with/without drawer arm). Phase 1 GloVe/`det_nn` ladder is **done** → Phase 2 = real text.

## Geometric drawer (prior)

Id-CE drawer raised **seen** but hurt **hold** (scorer never trained on holdout ids). New arms:

| Arm | Token supervision |
|-----|-------------------|
| `lattice_drawer` | id-CE inside gold drawer (baseline bias) |
| `lattice_drawer_geom` | **MSE(ê_raw, E[next]) only**; eval `−‖ê−E‖` inside pred drawer |
| `lattice_drawer_geom_neg` | MSE + dist-CE over **full E** (holdout rows = negatives only) |

```bash
cd python
# Prefer unique addresses (default pick=coverage); allow C×S > V
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 60 --walk det_nn \
  --arms raw_dist lattice_A lattice_drawer_geom \
  --codebook-pick coverage

# Or force a large catalog:
python3 experiment_phase1_real_emb.py --max-vocab 1000 --n-seeds 3 --max-epochs 60 --walk det_nn \
  --arms raw_dist lattice_A lattice_drawer_geom --fixed-cs 512,8
```

**Note:** old `pick=recon` does **not** prefer larger cabinets (and used to drop `C×S>V`). Coverage/capacity pick + larger grid fixes that.

**What to look for**
- `cov` / `drawer≈` should improve vs ~0.42 / ~2.4.
- `geom` token hold vs `lattice_A` and `raw_dist`.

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
