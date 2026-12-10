# Phase 1 — real embedding slice

**Audit:** `GO_WITH_GUARDS`  
**Phase 1.5:** [`PHASE1_NEXT.md`](PHASE1_NEXT.md) — **DONE** (`P15_IDEAS_BEAT_TIED` + `P15_RAW_WINS_PROBE`)  
**Next:** [`PHASE2.md`](PHASE2.md) — WikiText-2 real text

## Done so far (short)

| Finding | Evidence |
|---------|----------|
| `det_nn` walk is learnable | nn_baseline≈1; seen≫0 |
| Untied CE cannot invent | hold≈0 |
| `raw_dist` invents strongly | hold≈0.91 (task-matched geometry) |
| Closed lattice invents **addresses** | addr_hold≈0.87 |
| Low coverage kills token spelling | cov≈0.4 → token hold≪addr hold |
| High coverage mostly fixes spelling | `--fixed-cs 512,8` cov≈0.85; lattice_A hold often ~0.7–0.85 |
| Drawer geom / id-CE | does not beat `lattice_A` on hold |
| Bigger than 512,8 | more VRAM, noisier; not better |

## Quick runs

```bash
cd python
python3 phase1_download_glove.py   # once

# NEXT — Phase 1.5 (see PHASE1_NEXT.md)
python3 experiment_phase1_real_emb.py \
  --max-vocab 1000 --n-seeds 3 --max-epochs 60 --walk det_nn \
  --fixed-cs 512,8 \
  --arms flat_untied tied_ce raw_dist lattice_A
```

Artifact: `public/data/experiment_phase1_real_emb.json`  
History notes: `RESULTS_PHASE1.md`
