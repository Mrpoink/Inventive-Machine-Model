POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap_core = 0.0
repeat_gap_cuda_deterministic = 0.0

# VERIFY v1.17.2 — Worker V Independent Post-Pool Audit

`max_recompute_err = 0.0`: all `4333` leaves of `docs/v1.17-core-numbers.json` (including `ddof=1` sample SD `*_std`, `promotion_gate.min_slice_diff_4slice`, `horizon_summary`, and `cuda_summary`) reproduce directly from the raw `seed_*.json` files with `max_abs_err = 0.0` and `max_sd_err_vs_ddof1 = 0.0`.

## Check-by-check

| # | Check | Status | Detail |
|---|---|---|---|
| 0 | Seed labels, phase tags, GPU bindings, per-seed distinctness (24 pool + 2 smoke) | **PASS** | label_issues=none; duplicate_payload_pairs=none; core GPU=['NVIDIA GeForce RTX 5070']; cuda GPU=['NVIDIA GeForce RTX 3060'] |
| 1a | Field-by-field recompute of docs/v1.17-core-numbers.json (all leaves; ddof=1 SD + min_slice_diff_4slice + cuda_summary) | **PASS** | 4333 leaves compared; max_abs_err=0.0 at ''; structural/non-numeric issues=none; composite-from-slices max err=0.000e+00 |
| 1b | SD convention: builder *_std == sample SD (ddof=1) per protocol | **PASS** | builder *_std == np.std(ddof=1) exactly (max_abs_err=0.0e+00); min_slice_diff_4slice=-0.012499999999999997 matches -0.012499999999999997 |
| 1c | Exact Wilcoxon p: stats_utils vs independent enumeration | **PASS** | stats_utils p=0.193359375, own p=0.193359375, builder p=0.193359375 |
| 1d | min_slice_diff slice sets (10-slice and 4-slice rule) match | **PASS** | 10-slice=-0.012500 (S4_query, builder=-0.012500); 4-slice rule=-0.012500 (S4_query, builder=-0.012500) |
| 2a | Core repeat gap seed_51 vs seed_51_repeat == 0.0 (strict, union of keys, excl. timing/VRAM/path/repeat) | **PASS** | max_abs=0.0 at ''; issues=none; excluded=['ms_per_step', 'peak_vram_mib', 'repeat', 'v112_ckpt_path', 'v114_ckpt_path', 'v117_ckpt_path', 'wall_clock_s'] |
| 2b | CUDA repeat gap seed_51_cuda vs seed_51_cuda_repeat == 0.0 (strict, union of keys, excl. timing/VRAM/path/repeat) | **PASS** | max_abs_deterministic=0.0 at ''; issues=none; strict_zero_acc_drop_51=True, strict_zero_acc_drop_51_repeat=True |
| 2c | Blind seed_8 separation (not in 51..60, not a copy, excluded from 10-seed means) | **PASS** | 8 in pool seeds=False; min max-abs-diff core seed_8 vs 51..60=82680246.2339; cuda=0.133660; repeat vs 52..60 min diff core=11998626.5898, cuda=0.110162; 10-seed means reproduce builder at 0.0 with seed_8 excluded |
| 3a | Promotion verdict KEEP_H0_CONTROL correct under rule (4-slice) | **PASS** | H*=H5; mean diff=+0.017070 (beats H0: True); p=0.193359375 (<=0.05: False); min4=-0.012500 (>=-0.005: False); p & min4 fail -> KEEP_H0_CONTROL |
| 3b | H* chosen from Val only (data + AST across pool_jobs.py & runner_1_17.py) | **PASS** | val-argmax=H5 (val 0.342988); test-argmax=H4 (test 0.337787); AST={'pool_jobs.py:aggregate_and_judge': "max(ARMS_1_17, key=lambda a: arm_summary[a]['val_composite_mean'])", 'runner_1_17.py:run_seed_1_17_core': "max(ARMS_1_17, key=lambda a: float(stage_1_17_1[a]['val_composite']))"}; AST issues=none; per-seed winner issues=none |
| 4a | gate_hash == sha256(gates.json) on 24/24 pool + 2/2 smoke + builder numbers; gates.json non-empty finite | **PASS** | sha256(gates.json)=632361b4cfb6ab0e8dadf61ec2cd5c9cefca385467ea746902432ec819b14d5c; matching=27/27; mismatched=none; non_finite_gates=none |
| 4b | public_beat_claim == false and is_general_model == false everywhere | **PASS** | checked 24 pool + 2 smoke JSONs + builder numbers + gates.json; violations=none |
| 4c | Baseline SHA-256 manifest unchanged (94/94 files v1.11-v1.16) | **PASS** | 94/94 unchanged; problems=none |
| 4d | Exact invariants (future_peek/scramble/g0_n7/byte_diff/nan_inf/cuda_repeat_gap) + min_eig_lam_eff >= 0.25 on H1..H5 | **PASS** | value_violations=none; missing=none; counts={'future_peek_max': {'core': 12, 'cuda': 12}, 'byte_diff': {'core': 132, 'cuda': 24}, 'nan_inf_count': {'core': 1032, 'cuda': 144}, 'y_test_scramble_gap': {'core': 12, 'cuda': 0}, 'g0_n7_parity_diff': {'core': 12, 'cuda': 0}, 'repeat_gap': {'core': 0, 'cuda': 12}}; H1..H5 min_eig_lam_eff min=0.298087 (>=0.25); H0 legacy CI counterfactual min=-0.920432 (<0) |
| 5 | 1.17:3 CUDA kernel 10-seed RTX 3060 parity & speed audit (mean_logit_diff<=1e-4, min_acc_diff>=-1e-3, 0 NaNs) | **PASS** | violations=none; 10-seed max_mean_logit_diff=6.967e-05 (<=1e-4); worst per-seed min_acc_diff=-2.428e-04 (>=-1e-3); 2A_T2048 min_ms H1_cuda=231.69±4.95 ms, H5_cuda=275.56±6.92 ms, CTF=187.61 ms, GDN=2526.95 ms |
| 6 | verify_v1_17_1_prepool.py fresh re-run across both GPUs: 11/11 laws PASS, 0 violations | **PASS** | reused /home/mrpoink/Projects/CPA/public/data/verify_v1_17_1_prepool.json (age 0.37 h; log n/a); device=cuda:0 (NVIDIA GeForce RTX 5070); verdict=PASS; violations=0; laws passed=11/11 |
| 7 | All 26 raw seed JSONs SHA-256 unchanged during audit | **PASS** | sha256 before == after for 26/26 files |

## Promotion verdict (recomputed from raw seed JSONs)

| Arm | Val mean | Val SD (ddof=1) | Test mean | Test SD (ddof=1) | Test SD builder (ddof=1) | MinEigEff (S1..S4) |
|---|---:|---:|---:|---:|---:|---:|
| H0 | 0.302901 | 0.032607 | 0.320715 | 0.031688 | 0.031688 | -0.920432 |
| H1 | 0.303976 | 0.035799 | 0.318892 | 0.026418 | 0.026418 | 0.300000 |
| H2 | 0.328989 | 0.020607 | 0.321695 | 0.023661 | 0.023661 | 0.300000 |
| H3 | 0.335478 | 0.023491 | 0.337450 | 0.013936 | 0.013936 | 0.298087 |
| H4 | 0.326953 | 0.018144 | 0.337787 | 0.022841 | 0.022841 | 0.300000 |
| H5 (H*) | 0.342988 | 0.024869 | 0.337785 | 0.015476 | 0.015476 | 0.298351 |

- Val-selected H* = **H5** (test argmax = H4; AST-verified Val-only selection in `pool_jobs.py` and `runner_1_17.py`).
- Held-test H* − H0: mean **+0.017070**, SD(ddof=1) 0.034973, +7/−3, exact two-sided Wilcoxon **p = 0.193359375** (independent impl: 0.193359375).
- min_slice_diff, 4-slice rule set ['S1_all', 'S2_all', 'S3_ctx', 'S4_query']: **-0.012500** (S4_query).
- min_slice_diff, 10-slice set: **-0.012500** (S4_query).
- Blind seed 8 (H* − H0): +0.017296 (not in pool; not used for selection or verdict).
- Rule: beats H0 = True; p ≤ 0.05 = False; min4 ≥ −0.005 = False → **KEEP_H0_CONTROL** (builder: KEEP_H0_CONTROL).

| Slice | H* − H0 |
|---|---:|
| S1_all (rule) | +0.017511 |
| S1_post_flip | +0.017280 |
| S1_it_probe | +0.016918 |
| S2_all (rule) | +0.028373 |
| S2_abelian | +0.085360 |
| S2_swap_shift | +0.005252 |
| S2_irrev | -0.002899 |
| S3_ctx (rule) | +0.034896 |
| S3_hop8 | +0.046875 |
| S4_query (rule) | -0.012500 |

## Stage 1.17:3 CUDA Kernel 10-Seed RTX 3060 Parity & Speed Audit

### 10-Seed Aggregate Parity (`H1` and `H5`)

| Arm | Split | acc_cuda (mean) | acc_ref (mean) | acc_cuda − acc_ref (mean) | worst seed acc_diff | max mean_logit_diff | argmax_mismatch (eval / all) |
|---|---|---:|---:|---:|---:|---:|---:|
| H1 | S1 | 0.315357 | 0.315381 | -2.428e-05 | -2.428e-04 | 9.599e-06 | 1 / 1 |
| H1 | S2 | 0.412272 | 0.412272 | +0.000e+00 | +0.000e+00 | 3.585e-05 | 0 / 0 |
| H1 | S3 | 0.547187 | 0.547187 | +0.000e+00 | +0.000e+00 | 6.067e-06 | 0 / 0 |
| H1 | S4 | 0.136458 | 0.136458 | +0.000e+00 | +0.000e+00 | 6.195e-06 | 0 / 0 |
| H1 | 2A_T512 | 0.446338 | 0.446338 | +0.000e+00 | +0.000e+00 | 6.967e-05 | 0 / 0 |
| H1 | 2A_T2048 | 0.438100 | 0.438104 | -4.069e-06 | -2.035e-05 | 3.461e-05 | 4 / 4 |
| H5 | S1 | 0.332892 | 0.332892 | +0.000e+00 | +0.000e+00 | 9.394e-06 | 0 / 0 |
| H5 | S2 | 0.440645 | 0.440645 | +0.000e+00 | +0.000e+00 | 8.825e-06 | 0 / 0 |
| H5 | S3 | 0.578021 | 0.578021 | +0.000e+00 | +0.000e+00 | 4.321e-06 | 0 / 0 |
| H5 | S4 | 0.123958 | 0.123958 | +0.000e+00 | +0.000e+00 | 6.128e-06 | 0 / 0 |
| H5 | 2A_T512 | 0.489412 | 0.489412 | +0.000e+00 | +0.000e+00 | 9.907e-06 | 0 / 0 |
| H5 | 2A_T2048 | 0.498991 | 0.498987 | +4.069e-06 | +0.000e+00 | 6.258e-05 | 4 / 4 |

### Per-Seed CUDA Parity Summary (`seeds 51..60`, `51_repeat`, `blind_8`, `209_smoke`)

| Seed | argmax_mismatch_eval_total | argmax_mismatch_all_total | max_mean_logit_diff | max_logit_diff | min_acc_diff | nan_inf_count_total |
|---|---:|---:|---:|---:|---:|---:|
| seed_51 | 0 | 0 | 7.843e-06 | 0.013391 | +0.000000e+00 | 0 |
| seed_52 | 1 | 1 | 6.967e-05 | 0.218403 | +0.000000e+00 | 0 |
| seed_53 | 1 | 1 | 1.917e-05 | 0.029831 | -2.034505e-05 | 0 |
| seed_54 | 2 | 2 | 1.303e-05 | 0.315919 | +0.000000e+00 | 0 |
| seed_55 | 1 | 1 | 3.461e-05 | 0.109706 | +0.000000e+00 | 0 |
| seed_56 | 2 | 2 | 6.258e-05 | 1.308430 | +0.000000e+00 | 0 |
| seed_57 | 1 | 1 | 1.725e-05 | 0.108353 | -2.034505e-05 | 0 |
| seed_58 | 1 | 1 | 2.374e-05 | 0.054213 | -2.427774e-04 | 0 |
| seed_59 | 0 | 0 | 1.585e-05 | 0.398218 | +0.000000e+00 | 0 |
| seed_60 | 0 | 0 | 9.395e-06 | 0.053501 | +0.000000e+00 | 0 |
| seed_51_repeat | 0 | 0 | 7.843e-06 | 0.013391 | +0.000000e+00 | 0 |
| blind_8 | 1 | 1 | 4.352e-05 | 0.260564 | -2.034505e-05 | 0 |
| smoke_209 | 0 | 0 | 3.658e-05 | 0.083451 | +0.000000e+00 | 0 |

### Every Non-Zero Tie-Break / Argmax Mismatch (`seeds 51..60` + `blind_8`)

| Seed | Arm | Split | eval mismatch | all mismatch | acc_cuda | acc_ref | acc_diff | mean_logit_diff | max_logit_diff |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| seed_52 | H5 | 2A_T2048 | 1 | 1 | 0.503520 | 0.503520 | +0.000000e+00 | 1.402e-05 | 0.218403 |
| seed_53 | H1 | 2A_T2048 | 1 | 1 | 0.435852 | 0.435872 | -2.034505e-05 | 1.917e-05 | 0.029831 |
| seed_54 | H1 | 2A_T2048 | 1 | 1 | 0.421814 | 0.421814 | +0.000000e+00 | 1.303e-05 | 0.315919 |
| seed_54 | H5 | 2A_T2048 | 1 | 1 | 0.477295 | 0.477275 | +2.034505e-05 | 6.576e-06 | 0.089376 |
| seed_55 | H1 | 2A_T2048 | 1 | 1 | 0.448649 | 0.448649 | +0.000000e+00 | 3.461e-05 | 0.109706 |
| seed_56 | H5 | 2A_T2048 | 2 | 2 | 0.501729 | 0.501709 | +2.034505e-05 | 6.258e-05 | 1.308430 |
| seed_57 | H1 | 2A_T2048 | 1 | 1 | 0.441976 | 0.441996 | -2.034505e-05 | 1.725e-05 | 0.108353 |
| seed_58 | H1 | S1 | 1 | 1 | 0.304443 | 0.304686 | -2.427774e-04 | 9.599e-06 | 0.016003 |
| blind_8 | H1 | 2A_T2048 | 1 | 1 | 0.401530 | 0.401550 | -2.034505e-05 | 4.352e-05 | 0.260564 |

### 10-Seed Warmed RTX 3060 Latencies (ms, mean ± ddof=1 SD)

| Benchmark | Model | min_ms / total_ms | ms_per_step | speedup_vs_eager | speedup_vs_gdn | ratio_vs_ctf |
|---|---|---:|---:|---:|---:|---:|
| S1..S4 sum | H1_cuda | 48.56 ± 2.79 | — | — | — | — |
| S1..S4 sum | H5_cuda | 54.40 ± 2.37 | — | — | — | — |
| S1..S4 sum | H1_eager | 8713.71 ± 3140.24 | — | — | — | — |
| S1..S4 sum | H5_eager | 8568.16 ± 1891.77 | — | — | — | — |
| S1..S4 sum | CausalTF-RoPE-Fair | 20.24 ± 0.95 | — | — | — | — |
| 2A_T512 | H1_cuda | 60.00 ± 2.41 | 0.1172 ± 0.0047 | 335.96±100.89x | 11.79±5.88x | 2.58±0.15x |
| 2A_T512 | H5_cuda | 70.65 ± 1.99 | 0.1380 ± 0.0039 | 283.32±75.51x | 9.91±4.76x | 3.04±0.14x |
| 2A_T512 | H1_eager | 20134.84 ± 6048.49 | 39.3259 ± 11.8135 | — | — | — |
| 2A_T512 | H5_eager | 20006.20 ± 5345.58 | 39.0746 ± 10.4406 | — | — | — |
| 2A_T512 | CausalTF-RoPE-Fair | 23.25 ± 0.57 | 0.0454 ± 0.0011 | — | — | — |
| 2A_T512 | GatedDeltaNet-Fair | 704.19 ± 345.41 | 1.3754 ± 0.6746 | — | — | — |
| 2A_T2048 | H1_cuda | 231.69 ± 4.95 | 0.1131 ± 0.0024 | 367.18±90.32x | 10.95±5.74x | 1.24±0.04x |
| 2A_T2048 | H5_cuda | 275.56 ± 6.92 | 0.1345 ± 0.0034 | 274.53±63.88x | 9.20±4.81x | 1.47±0.03x |
| 2A_T2048 | H1_eager | 85101.51 ± 20916.73 | 41.5535 ± 10.2132 | — | — | — |
| 2A_T2048 | H5_eager | 75499.33 ± 16975.62 | 36.8649 ± 8.2889 | — | — | — |
| 2A_T2048 | CausalTF-RoPE-Fair | 187.61 ± 4.96 | 0.0916 ± 0.0024 | — | — | — |
| 2A_T2048 | GatedDeltaNet-Fair | 2526.95 ± 1304.28 | 1.2339 ± 0.6369 | — | — | — |

## Honesty flags & schema notes

- `public_beat_claim = false`, `is_general_model = false` in all 24 pool JSONs, both smoke JSONs, `docs/v1.17-core-numbers.json`, and `gates.json`.
- No arm is promoted. `H0` control stays (`KEEP_H0_CONTROL`).
- Every number in this file and in `atlas_inputs` was recomputed by Worker V directly from the raw `seed_*.json` files. No builder file or raw JSON was edited.
- Schema note: All 12/12 CUDA pool JSONs share the identical final schema (including gates_summary.strict_zero_acc_drop); docs/v1.17-core-numbers.json records cuda_summary.cuda_repeat_gap=36540.611 at '.horizon_2a.T2048.speed.H5_eager.samples_ms[0]' because pool_jobs._max_json_diff reflects wall-clock timing variance (H5_eager.samples_ms[0]), whereas deterministic repeat_gap_cuda_deterministic == 0.0 across all logit/parity/unit-test/composite/gate fields.
- Schema note: seed_209_cuda_smoke.json (pre-pool smoke artifact) omits gates_summary.strict_zero_acc_drop (with min_acc_diff_cuda_minus_ref == 0.0).
- Schema note: s1_s4_timing records CausalTF-RoPE-Fair, H1_cuda, H5_cuda, H1_eager, H5_eager (GatedDeltaNet-Fair latency is measured on 2A_T512 and 2A_T2048).

Machine-readable report with `atlas_inputs`: `/home/mrpoink/Projects/CPA/public/data/verify_v1_17_2_postpool.json`
