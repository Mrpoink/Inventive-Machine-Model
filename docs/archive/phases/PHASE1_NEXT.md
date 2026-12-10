# Phase 1.5 — Baseline transformer head-to-head

**Status:** **DONE** (reproduced) — label `P15_IDEAS_BEAT_TIED` + `P15_RAW_WINS_PROBE`  
**Depends on:** GloVe download; space-align + high-coverage catalog findings from Phase 1.1–1.4  
**Results:** `RESULTS_PHASE1.md` § Phase 1.5

## Why this test

We know:

- Untied CE (`flat_untied`) gets **hold ≈ 0** (plague).
- `tied_ce` invents via `h @ Eᵀ`.
- `raw_dist` invents via `ê` + distance over `E` (strong on `det_nn`).
- `lattice_A` invents **addresses** (~0.87 hold) and, with cov≳0.85, often approaches but does not beat `raw_dist` on tokens.

Missing: one clean table with the **standard transformer head** next to tied / geometric / Ideas under the **same** catalog and walk.

## Question

On the GloVe `det_nn` probe with a fixed high-coverage codebook, how do these four heads rank on **seen** and **holdout** token accuracy (and cost)?

| Arm | Role |
|-----|------|
| `flat_untied` | Baseline transformer (untied CE over V) |
| `tied_ce` | Weight-tied LM head |
| `raw_dist` | Geometric invent control (no Ideas) |
| `lattice_A` | Closed lattice: μ+σ → address on L → token |

Optional 5th (ablation only): `lattice_drawer_geom` — expect ≤ `lattice_A` on hold.

## Protocol

```bash
git pull origin main
cd python
# once if needed:
# python3 phase1_download_glove.py

python3 experiment_phase1_real_emb.py \
  --max-vocab 1000 \
  --n-seeds 3 \
  --max-epochs 60 \
  --walk det_nn \
  --fixed-cs 512,8 \
  --arms flat_untied tied_ce raw_dist lattice_A
```

**Fixed knobs (do not change mid-compare):**

| Knob | Value | Reason |
|------|-------|--------|
| walk | `det_nn` | learnable probe; nn_baseline≈1 |
| vocab | 1000 | same slice as prior runs |
| catalog | `--fixed-cs 512,8` | cov≈0.85, ~180MB Ideas peak (not 8192) |
| seeds / epochs | 3 / 60 | match prior means |
| holdout | default 5% mid-band types | same invent protocol |

Artifact: `public/data/experiment_phase1_real_emb.json` (also copy/rename if you want a frozen snapshot).

## Pre-registered claims

| # | Claim | Support if |
|---|--------|------------|
| C1 | Plague baseline | `flat_untied` holdout_acc mean ≤ 0.02 |
| C2 | Tied invents | `tied_ce` holdout_acc mean ≥ 0.40 |
| C3 | Geometric strongest on this walk | `raw_dist` hold ≥ `tied_ce` hold + 0.05 |
| C4 | Ideas invent tokens under high cov | `lattice_A` hold ≥ 0.60 **and** addr_hold ≥ 0.75 |
| C5 | Ideas beat baseline transformer | `lattice_A` hold ≥ `flat_untied` hold + 0.50 (trivial if C1) |
| C6 | Ideas beat tied head | `lattice_A` hold ≥ `tied_ce` hold + 0.02 |
| C7 | Ideas beat raw_dist | `lattice_A` hold ≥ `raw_dist` hold + 0.02 (**likely FAIL** on this probe) |
| C8 | Cost | report mean `train_seconds`, `peak_alloc_mb` per arm |

**Overall labels:**

- `P15_BASELINE_TABLE_OK` — C1–C5 hold (Ideas clearly beat untied CE; invent story intact).
- `P15_IDEAS_BEAT_TIED` — also C6.
- `P15_IDEAS_BEAT_RAW` — also C7 (would be surprising here).
- `P15_RAW_WINS_PROBE` — C3 and not C7 (expected).

## What to paste back

Means block + verdict JSON, or the per-seed lines. Especially:

```
flat_untied    seen=… hold=…
tied_ce        …
raw_dist       …
lattice_A      … addr_s=… addr_h=… | t=… peak=…
```

## After this test (do not conflate)

| If … | Then next |
|------|-----------|
| C1–C5 OK, C7 fail | **Phase 2.1:** real text (WikiText-2 / TinyStories); same four heads; stop using `det_nn` as the main story |
| C6 fail, C4 OK | Ideas help invent vs untied only; tied is enough on emb walks → Phase 2 still required |
| addr_hold high, token hold noisy | occupied-only / hierarchical `L` (cut ~180MB) as engineering follow-up |
| C7 somehow passes | re-audit leakage before celebrating |

Phase 2 is the first test where “beats a transformer” can mean **language**, not emb 1-NN.
