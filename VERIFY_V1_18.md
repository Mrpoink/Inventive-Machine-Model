POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap_core = 0.0
repeat_gap_cuda_deterministic = 0.0

# VERIFY v1.18.2 — Worker V Independent Post-Pool Audit

`max_recompute_err = 0.0`: all `6315` leaves of `docs/v1.18-core-numbers.json` (including `ddof=1` sample SD `*_std`, `promotion_gate`, `horizon_summary`, and `cuda_summary`) reproduce directly from the raw `seed_*.json` files with `max_abs_err = 0.0` and `max_sd_err_vs_ddof1 = 0.0`.

## Check-by-check

| # | Check | Status | Detail |
|---|---|---|---|
| 0 | Seed labels, phase tags, GPU bindings, schema drift (0/26), finiteness, per-seed distinctness | **PASS** | label_issues=none; schema_drift=none; non_finite=none; duplicate_payload_pairs=none; core GPU=['NVIDIA GeForce RTX 5070']; cuda GPU=['NVIDIA GeForce RTX 3060'] |
| 1a | Field-by-field recompute of docs/v1.18-core-numbers.json (all leaves; ddof=1 SD + promotion + horizon + cuda_summary) | **PASS** | 6315 leaves compared; max_abs_err=0.0 at ''; structural/non-numeric issues=none; composite-from-slices max err=0.000e+00 |
| 1b | SD convention: builder *_std == sample SD (ddof=1) on composites & all 10 test slices | **PASS** | builder *_std == np.std(ddof=1) exactly (max_abs_err=0.0e+00); min_slice_diff_4slice=-0.012499999999999997 matches -0.012499999999999997 |
| 1c | Exact two-sided Wilcoxon p: stats_utils vs independent enumeration (I* vs I0/I1 & I3 vs I0/I1) | **PASS** | I* vs I0: p=0.193359375 (own=0.193359375); I* vs I1: p=1.0; I3 vs I0: p=0.275390625; I3 vs I1: p=1.0 |
| 1d | min_slice_diff slice sets (10-slice and 4-slice rule) match | **PASS** | 10-slice=-0.012500 (S4_query); 4-slice rule=-0.012500 (S4_query) |
| 2a | Core repeat gap seed_51 vs seed_51_repeat == 0.0 (strict, union of keys, excl. timing/VRAM/path/repeat) | **PASS** | max_abs=0.0 at ''; issues=none; excluded=['ckpt_path', 'ms_per_step', 'peak_vram_mib', 'repeat', 'v112_ckpt_path', 'v114_ckpt_path', 'v117_ckpt_path', 'v118_ckpt_path', 'wall_clock_s'] |
| 2b | CUDA repeat gap seed_51_cuda vs seed_51_cuda_repeat == 0.0 (strict, union of keys, excl. timing/VRAM/path/repeat) | **PASS** | max_abs_deterministic=0.0 at ''; builder_cuda_repeat_gap=0.0; issues=none; strict_zero_acc_drop_51=True, strict_zero_acc_drop_51_repeat=True |
| 2c | Blind seed_8 separation (not in 51..60, not a copy, excluded from 10-seed means) | **PASS** | 8 in pool seeds=False; min max-abs-diff core seed_8 vs 51..60=10814547.5388; cuda=0.133660; repeat vs 52..60 min diff core=16719925.4036, cuda=0.199311; 10-seed means reproduce builder at 0.0 with seed_8 excluded |
| 3a | Promotion verdict KEEP_H0_CONTROL correct under rule (4-slice) | **PASS** | I*=I1; vs I0 mean diff=+0.017070 (beats I0: True); p=0.193359375 (<=0.05: False); min4=-0.012500 (>=-0.005: False); p & min4 fail -> KEEP_H0_CONTROL |
| 3b | I* chosen from Val only (data + AST across pool_jobs.py & runner_1_18.py) | **PASS** | val-argmax=I1 (val 0.342988); test-argmax=I3 (test 0.338792); AST={'pool_jobs.py:aggregate_and_judge': "max(ARMS_1_18, key=lambda a: arm_summary[a]['val_composite_mean'])", 'runner_1_18.py:run_seed_1_18_core': "max(ARMS_1_18, key=lambda a: float(stage_1_18_1[a]['val_composite']))"}; AST issues=none; per-seed winner issues=none |
| 4a | gate_hash == sha256(gates.json) on 24/24 pool + 2/2 smoke + builder numbers; gates.json non-empty finite | **PASS** | sha256(gates.json)=9080d449503a0234371637028b30ce29d12a8712bea3b671631a9160e92c4966; matching=27/27; mismatched=none; non_finite_gates=none |
| 4b | public_beat_claim == false and is_general_model == false everywhere | **PASS** | checked 24 pool + 2 smoke JSONs + builder numbers + gates.json; violations=none |
| 4c | Baseline SHA-256 manifest unchanged (104/104 files v1.11-v1.17) | **PASS** | 104/104 unchanged; problems=none |
| 4d | Exact invariants (future_peek/scramble/g0_n7/i1_h5/O(1)=26201/nan_inf/cuda_repeat_gap) + min_eig_lam_eff >= 0.25 on I1..I4 | **PASS** | value_violations=none; missing=none; o1_byte_bad=none; counts={'future_peek_max': {'core': 12, 'cuda': 12}, 'byte_diff': {'core': 120, 'cuda': 24}, 'nan_inf_count': {'core': 1020, 'cuda': 168}, 'y_test_scramble_gap': {'core': 12, 'cuda': 0}, 'g0_n7_parity_diff': {'core': 12, 'cuda': 0}, 'i1_h5_parity_diff': {'core': 12, 'cuda': 0}, 'repeat_gap': {'core': 0, 'cuda': 12}}; I1..I4 min_eig_lam_eff min=0.298351 (>=0.25); I0 legacy CI counterfactual min=-0.920432 (<0) |
| 5 | 1.18:3 CUDA kernel 10-seed RTX 3060 parity, O(1) VRAM & T=4096 crossover audit | **PASS** | violations=none; 10-seed max_mean_logit_diff=8.537e-05 (<=1e-4); worst per-seed min_acc_diff=+0.000e+00 (>=-5e-4); tie_breaks=11; 2A_T4096 min_ms: I1_cuda=574.16±10.19 ms (1977.1 MiB), I4_cuda=748.56±16.18 ms (1897.2 MiB), CTF=629.68±11.31 ms (6217.5 MiB), GDN=3904.48±1580.63 ms (1202.0 MiB) |
| 6 | verify_v1_18_1_prepool.py fresh re-run across both GPUs: 11/11 laws PASS, 0 violations | **PASS** | re-ran fresh, exit=0; device=cuda:0 (NVIDIA GeForce RTX 5070); verdict=PASS; violations=0; laws passed=11/11 |
| 7 | All 26 raw seed JSONs SHA-256 unchanged during audit | **PASS** | sha256 before == after for 26/26 files |

## Promotion verdict & `I0..I4` summary (recomputed from raw seed JSONs)

| Arm | Val mean ± SD | Test mean ± SD | Test SD builder | S1_post_flip | S2_swap | S3_ctx | S4_query | MinEigEff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| I0 | 0.302901 ± 0.032607 | 0.320715 ± 0.031688 | 0.031688 | 0.3291 | 0.2993 | 0.4188 | 0.1365 | -0.920432 |
| I1 (I*) | 0.342988 ± 0.024869 | 0.337785 ± 0.015476 | 0.015476 | 0.3464 | 0.3046 | 0.4536 | 0.1240 | 0.298351 |
| I2 | 0.297287 ± 0.032778 | 0.298937 ± 0.020100 | 0.020100 | 0.3119 | 0.2919 | 0.3964 | 0.1292 | 0.299813 |
| I3 | 0.341998 ± 0.036537 | 0.338792 ± 0.026839 | 0.026839 | 0.3459 | 0.3331 | 0.4323 | 0.1302 | 0.299641 |
| I4 | 0.308003 ± 0.018045 | 0.294066 ± 0.026164 | 0.026164 | 0.3190 | 0.2858 | 0.3607 | 0.1271 | 0.299650 |

- Val-selected I* = **I1** (test argmax = I3; AST-verified Val-only selection in `pool_jobs.py` and `runner_1_18.py`).
- Held-test I* (I1) − I0: mean **+0.017070**, SD(ddof=1) 0.034973, +7/−3, exact two-sided Wilcoxon **p = 0.193359375** (independent impl: 0.193359375), min4 = **-0.012500** (S4_query), min10 = **-0.012500** (S4_query).
- Held-test I3 − I0: mean **+0.018077**, SD(ddof=1) 0.053723, +8/−2, exact Wilcoxon p = 0.275390625, min4 = -0.006250 (S4_query).
- Held-test I3 − I1: mean **+0.001006**, SD(ddof=1) 0.030461, +4/−6, exact Wilcoxon p = 1.0, min4 = -0.021354 (S3_ctx).
- Blind seed 8 (I* − I0): +0.017296; I3 − I0: +0.041361; I3 − I1: +0.024065 (not in pool; not used for selection or verdict).
- Rule: beats I0 = True; p ≤ 0.05 = False; min4 ≥ −0.005 = False → **KEEP_H0_CONTROL** (builder: KEEP_H0_CONTROL).

| Slice | I* − I0 | I3 − I0 | I3 − I1 |
|---|---:|---:|---:|
| S1_all (rule) | +0.017511 | +0.016479 | -0.001032 |
| S1_post_flip | +0.017280 | +0.016740 | -0.000540 |
| S1_it_probe | +0.016918 | +0.016379 | -0.000539 |
| S2_all (rule) | +0.028373 | +0.048536 | +0.020162 |
| S2_abelian | +0.085360 | +0.091878 | +0.006519 |
| S2_swap_shift | +0.005252 | +0.033798 | +0.028546 |
| S2_irrev | -0.002899 | +0.022204 | +0.025102 |
| S3_ctx (rule) | +0.034896 | +0.013542 | -0.021354 |
| S3_hop8 | +0.046875 | +0.101823 | +0.054948 |
| S4_query (rule) | -0.012500 | -0.006250 | +0.006250 |

## Stage 1.18:3 CUDA Kernel 10-Seed RTX 3060 Parity, VRAM & Crossover Audit

### 10-Seed Aggregate Parity (`I1` and `I4`)

| Arm | Split | acc_cuda (mean) | acc_ref (mean) | acc_cuda − acc_ref (mean) | worst seed acc_diff | max mean_logit_diff | argmax_mismatch (eval / all) |
|---|---|---:|---:|---:|---:|---:|---:|
| I1 | S1 | 0.332892 | 0.332892 | +0.000e+00 | +0.000e+00 | 9.394e-06 | 0 / 0 |
| I1 | S2 | 0.440645 | 0.440645 | +0.000e+00 | +0.000e+00 | 8.825e-06 | 0 / 0 |
| I1 | S3 | 0.578021 | 0.578021 | +0.000e+00 | +0.000e+00 | 4.321e-06 | 0 / 0 |
| I1 | S4 | 0.123958 | 0.123958 | +0.000e+00 | +0.000e+00 | 6.128e-06 | 0 / 0 |
| I1 | 2A_T512 | 0.486540 | 0.486540 | +0.000e+00 | +0.000e+00 | 6.764e-06 | 0 / 0 |
| I1 | 2A_T2048 | 0.502144 | 0.502140 | +4.069e-06 | +0.000e+00 | 9.102e-06 | 3 / 3 |
| I1 | 2A_T4096 | 0.498681 | 0.498681 | +0.000e+00 | +0.000e+00 | 1.472e-05 | 2 / 2 |
| I4 | S1 | 0.297007 | 0.297007 | +0.000e+00 | +0.000e+00 | 1.379e-06 | 0 / 0 |
| I4 | S2 | 0.391497 | 0.391497 | +0.000e+00 | +0.000e+00 | 2.431e-06 | 0 / 0 |
| I4 | S3 | 0.477656 | 0.477656 | +0.000e+00 | +0.000e+00 | 3.885e-06 | 0 / 0 |
| I4 | S4 | 0.127083 | 0.127083 | +0.000e+00 | +0.000e+00 | 3.179e-06 | 0 / 0 |
| I4 | 2A_T512 | 0.437256 | 0.437256 | +0.000e+00 | +0.000e+00 | 2.001e-06 | 0 / 0 |
| I4 | 2A_T2048 | 0.469924 | 0.469924 | +0.000e+00 | +0.000e+00 | 8.537e-05 | 2 / 2 |
| I4 | 2A_T4096 | 0.476875 | 0.476875 | +0.000e+00 | +0.000e+00 | 4.386e-06 | 1 / 1 |

### Per-Seed CUDA Parity Summary (`seeds 51..60`, `51_repeat`, `blind_8`, `209_smoke`)

| Seed | argmax_mismatch_eval_total | argmax_mismatch_all_total | max_mean_logit_diff | max_logit_diff | min_acc_diff | nan_inf_count_total |
|---|---:|---:|---:|---:|---:|---:|
| seed_51 | 1 | 1 | 8.537e-05 | 0.472529 | +0.000000e+00 | 0 |
| seed_52 | 1 | 1 | 9.102e-06 | 0.070103 | +0.000000e+00 | 0 |
| seed_53 | 2 | 2 | 4.829e-06 | 0.013694 | +0.000000e+00 | 0 |
| seed_54 | 1 | 1 | 4.893e-06 | 0.016928 | +0.000000e+00 | 0 |
| seed_55 | 0 | 0 | 4.735e-06 | 0.007811 | +0.000000e+00 | 0 |
| seed_56 | 0 | 0 | 1.472e-05 | 0.649130 | +0.000000e+00 | 0 |
| seed_57 | 1 | 1 | 4.386e-06 | 0.017792 | +0.000000e+00 | 0 |
| seed_58 | 1 | 1 | 5.196e-06 | 0.023221 | +0.000000e+00 | 0 |
| seed_59 | 1 | 1 | 6.909e-06 | 0.138763 | +0.000000e+00 | 0 |
| seed_60 | 0 | 0 | 9.394e-06 | 0.028281 | +0.000000e+00 | 0 |
| seed_51_repeat | 1 | 1 | 8.537e-05 | 0.472529 | +0.000000e+00 | 0 |
| blind_8 | 2 | 2 | 3.633e-06 | 0.035934 | +0.000000e+00 | 0 |
| smoke_209 | 0 | 0 | 7.061e-06 | 0.013100 | +0.000000e+00 | 0 |

### Every Non-Zero Tie-Break / Argmax Mismatch (`11` rows across 12 pool + 1 smoke)

| Seed | Arm | Split | eval mismatch | all mismatch | acc_cuda | acc_ref | acc_diff | mean_logit_diff | max_logit_diff |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| seed_51 | I4 | 2A_T2048 | 1 | 1 | 0.428731 | 0.428731 | +0.000000e+00 | 8.537e-05 | 0.472529 |
| seed_52 | I4 | 2A_T2048 | 1 | 1 | 0.490031 | 0.490031 | +0.000000e+00 | 1.012e-06 | 0.000079 |
| seed_53 | I1 | 2A_T2048 | 1 | 1 | 0.483317 | 0.483297 | +2.034505e-05 | 3.899e-06 | 0.006805 |
| seed_53 | I1 | 2A_T4096 | 1 | 1 | 0.479289 | 0.479289 | +0.000000e+00 | 3.651e-06 | 0.013694 |
| seed_54 | I1 | 2A_T2048 | 1 | 1 | 0.485392 | 0.485372 | +2.034505e-05 | 3.680e-06 | 0.016928 |
| seed_57 | I4 | 2A_T4096 | 1 | 1 | 0.509471 | 0.509471 | +0.000000e+00 | 4.386e-06 | 0.017792 |
| seed_58 | I1 | 2A_T4096 | 1 | 1 | 0.518270 | 0.518270 | +0.000000e+00 | 2.325e-06 | 0.018049 |
| seed_59 | I1 | 2A_T2048 | 1 | 1 | 0.511312 | 0.511312 | +0.000000e+00 | 3.498e-06 | 0.012024 |
| seed_51_repeat | I4 | 2A_T2048 | 1 | 1 | 0.428731 | 0.428731 | +0.000000e+00 | 8.537e-05 | 0.472529 |
| blind_8 | I1 | 2A_T2048 | 1 | 1 | 0.487732 | 0.487732 | +0.000000e+00 | 3.320e-06 | 0.032434 |
| blind_8 | I4 | 2A_T2048 | 1 | 1 | 0.458598 | 0.458598 | +0.000000e+00 | 1.042e-06 | 0.000315 |

### 10-Seed Warmed RTX 3060 Latencies & Peak VRAM (mean ± ddof=1 SD)

| Benchmark | Model | min_ms / total_ms | ms_per_step | peak_vram_mib | speedup_vs_eager | speedup_vs_gdn | ratio_vs_ctf | vram_ratio_vs_ctf |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| S1..S4 sum | I1_cuda | 56.31 ± 1.95 | — | 201.40 ± 0.00 | — | — | — | — |
| S1..S4 sum | I4_cuda | 68.57 ± 1.81 | — | 197.65 ± 0.00 | — | — | — | — |
| S1..S4 sum | I1_eager | 7827.73 ± 1709.42 | — | 145.72 ± 0.00 | — | — | — | — |
| S1..S4 sum | I4_eager | 9548.35 ± 2231.75 | — | 149.88 ± 0.00 | — | — | — | — |
| S1..S4 sum | CausalTF-RoPE-Fair | 20.76 ± 1.65 | — | 227.46 ± 0.00 | — | — | — | — |
| S1..S4 sum | GatedDeltaNet-Fair | 72.60 ± 36.19 | — | 227.46 ± 0.00 | — | — | — | — |
| 2A_T512 | I1_cuda | 75.07 ± 2.07 | 0.1466 ± 0.0040 | 373.95 ± 0.00 | 274.04±64.13x | 7.29±3.87x | 3.19±0.12x | 2.324±0.000x |
| 2A_T512 | I4_cuda | 96.10 ± 2.70 | 0.1877 ± 0.0053 | 359.95 ± 0.00 | 288.46±77.16x | 5.64±2.83x | 4.09±0.13x | 2.237±0.000x |
| 2A_T512 | I1_eager | 20528.49 ± 4628.38 | 40.0947 ± 9.0398 | 60.62 ± 0.00 | — | — | — | — |
| 2A_T512 | I4_eager | 27672.97 ± 7198.08 | 54.0488 ± 14.0588 | 61.45 ± 0.00 | — | — | — | — |
| 2A_T512 | CausalTF-RoPE-Fair | 23.51 ± 0.56 | 0.0459 ± 0.0011 | 160.94 ± 0.00 | — | — | — | — |
| 2A_T512 | GatedDeltaNet-Fair | 543.60 ± 278.65 | 1.0617 ± 0.5442 | 160.94 ± 0.00 | — | — | — | — |
| 2A_T2048 | I1_cuda | 289.95 ± 6.94 | 0.1416 ± 0.0034 | 1479.68 ± 0.00 | 265.60±41.33x | 6.37±1.31x | 1.54±0.04x | 0.942±0.000x |
| 2A_T2048 | I4_cuda | 377.93 ± 8.40 | 0.1845 ± 0.0041 | 1419.68 ± 0.00 | 256.69±18.06x | 4.90±1.06x | 2.01±0.09x | 0.903±0.000x |
| 2A_T2048 | I1_eager | 76949.68 ± 11617.00 | 37.5731 ± 5.6724 | 65.16 ± 0.00 | — | — | — | — |
| 2A_T2048 | I4_eager | 96970.43 ± 6523.61 | 47.3488 ± 3.1854 | 65.99 ± 0.00 | — | — | — | — |
| 2A_T2048 | CausalTF-RoPE-Fair | 188.34 ± 5.08 | 0.0920 ± 0.0025 | 1571.42 ± 0.00 | — | — | — | — |
| 2A_T2048 | GatedDeltaNet-Fair | 1851.35 ± 407.62 | 0.9040 ± 0.1990 | 603.67 ± 0.00 | — | — | — | — |
| 2A_T4096 | I1_cuda | 574.16 ± 10.19 | 0.1402 ± 0.0025 | 1977.14 ± 0.00 | 270.83±17.00x | 6.82±2.82x | 0.91±0.02x | 0.318±0.000x |
| 2A_T4096 | I4_cuda | 748.56 ± 16.18 | 0.1828 ± 0.0040 | 1897.16 ± 0.00 | 283.91±36.34x | 5.24±2.25x | 1.19±0.03x | 0.305±0.000x |
| 2A_T4096 | I1_eager | 155443.38 ± 9046.53 | 37.9500 ± 2.2086 | 71.20 ± 0.00 | — | — | — | — |
| 2A_T4096 | I4_eager | 212219.61 ± 24519.40 | 51.8114 ± 5.9862 | 72.03 ± 0.00 | — | — | — | — |
| 2A_T4096 | CausalTF-RoPE-Fair | 629.68 ± 11.31 | 0.1537 ± 0.0028 | 6217.46 ± 0.00 | — | — | — | — |
| 2A_T4096 | GatedDeltaNet-Fair | 3904.48 ± 1580.63 | 0.9532 ± 0.3859 | 1201.96 ± 0.00 | — | — | — | — |

## Honesty flags & schema notes

- `public_beat_claim = false`, `is_general_model = false` in all 24 pool JSONs, both smoke JSONs, `docs/v1.18-core-numbers.json`, and `gates.json`.
- No arm is promoted. `I0` control stays (`KEEP_H0_CONTROL`).
- Every number in this file and in `atlas_inputs` was recomputed by Worker V directly from the raw `seed_*.json` files. No builder file or raw JSON was edited.
- Schema note: All 12/12 core pool JSONs and 12/12 CUDA pool JSONs (plus both seed_209 smoke JSONs) share zero schema drift.
- Schema note: Builder docs/v1.18-core-numbers.json cuda_summary.cuda_repeat_gap=0.0 matches independent repeat_gap_cuda_deterministic=0.0.
- Schema note: Both CausalTF-RoPE-Fair and GatedDeltaNet-Fair are benchmarked on S1..S4 and 2A (T=512, 2048, 4096) with peak_vram_mib recorded per split and per T.

Machine-readable report with `atlas_inputs`: `/home/mrpoink/Projects/CPA/.worktrees/v1.18-bilinear-and-silent-rollout/public/data/verify_v1_18_2_postpool.json`
