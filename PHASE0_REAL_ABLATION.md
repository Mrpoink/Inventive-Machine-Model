# Phase 0→1 real-data ablation (failure ladder)

**Question:** Which approved Phase-0/1 assumptions survive on **GloVe + WikiText**, and where does the stack break?

Not invent/acquire (2.2–2.5). Those metrics stay retracted. This walk uses only geometry / encode / next-token diagnostics that Phase 0–1 already treated as valid.

## Stages (walk forward; first FAIL is the break)

| # | Stage | What we measure | Pass (honest) |
|---|--------|-----------------|---------------|
| **S0** | Transition geometry | On WikiText: is gold next ≈ emb 1-NN of prev? | nn@1 ≫ chance; ideally near det_nn’s ~1.0 |
| **S1** | Codebook on real E | coverage, recon, slot diag vs random C/S | coverage ≥ 0.5; recon ≪ random |
| **S2** | Encode round-trip | token → (c,s) → nearest token recovery | recover ≫ chance |
| **S3** | Idea-language signal | address bigram vs token bigram on wiki | addr bigram ≥ token bigram − 0.02 **or** clearly useful |
| **S4** | Holdout placement | holdout rows’ addresses / collisions | report only |
| **S5** | Heads on **WikiText** | flat / tied / raw / lattice seen+hold+addr | invent not required; note if seen ≫ chance |
| **S6** | Heads on **det_nn** (same E) | same heads | should reproduce Phase-1-like invent for open heads |

**Expected break:** S0 fails on WikiText (language ≠ emb 1-NN), while S1–S2 may still look OK and S6 still “works.” That isolates: **theory fits geometric walks, not natural next-token.**

## Run

```bash
cd python
python3 experiment_phase0_real_ablation.py \
  --max-vocab 2000 --n-seeds 2 --max-epochs 25 \
  --max-windows 4000 --fixed-cs 512,8
```

Artifact: `public/data/experiment_phase0_real_ablation.json`  
Writeup: `RESULTS_PHASE0_REAL_ABLATION.md`
