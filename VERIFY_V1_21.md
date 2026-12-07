POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap_core = 0.0
repeat_gap_train = 0.0
repeat_gap_eval = 0.0

# VERIFY v1.21.2 — Worker V Independent External Post-Pool Audit

- **Verdict:** `VERIFIED_CLEAN` (`failures=0`)
- **Full Numerical Recompute:** `4444` leaves of `public/data/v1_21_snap/v1_21_summary.json` recomputed independently from raw `core_seed_{51..60}.json`, `ext_train_seed_{51..56}.json`, `ext_eval_seed_{51..56}.json`, blind-8 & bench JSONs (`max_recompute_err=0.0`, Wilcoxon exact agreement `35/35`)
- **Pre-Pool 1.21.1 Audit:** `PASS` (`10/10` laws PASS, `violations_count=0`)
- **Baseline Freeze & Script Freeze:** `336/336` baseline SHA-256 bit-identical; `gate_sha256=694476d05f1d3994fb730598cce614667defa50c5e86f5151f4bc4f88062bf91` matched (`0` mid-pool edits); `0` files in `imm_v1_21_snap/` or `imm_kernels/` modified after prepool (`13` checked)
- **Bitwise Repeat Determinism (`seed=51` vs `seed=51_repeat`):** `repeat_gap_core=0.0` (`strict=0.0`), `repeat_gap_train=0.0` (`strict=0.0`), `repeat_gap_eval=0.0` (`strict=0.0`)
- **Runtime, Parity & Zero-Leak Audits:** `ext_max_mean_logit_diff=5.369e-05` (`<= 1e-4`), `ext_rel_mean_logit_diff=1.723e-06` (`<= 1e-5`), `ext_min_acc_diff=0.0`, `core_J0_J2_J3_mld_max=1.578e-06` (`J1` max `1.577e-04` at `core_56.J1` <= `5e-4`), `future_peek_max=0.0e+00`, `y_test_scramble_gap=0.0e+00`, `repeat_gap_cuda=0.0e+00`, `o1_state_bytes=[12705]` (`byte_diff=0`), `min_eig(lam_eff)=0.299087 >= 0.25`, `nan_inf_count=0`, `oom_hits=0`
- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`

## Check-by-Check Summary

| # | Check | Status | Detail |
| --- | --- | --- | --- |
| 0a | Expected artifact completeness (12 core + 8 ext_train + 8 ext_eval + 20 .pt + bench + summary + prepool PASS) | **PASS** | core=12, ext_train=8, ext_eval=8, ckpts=20, smoke=3/3, ckpt_sha_issues=none, summary_pub_vs_scratch_match=True, prepool=PASS (10/10, violations=0) |
| 0b | Labels, zero NaN/Inf, honesty flags (public_beat_claim=False, is_general_model=False), schema, distinctness, param invariance, dataset SHA | **PASS** | lab_issues=none; honesty_issues=none; non_finite=none; schema_drift=none; dup_pairs=none; param_drift=none; dataset_449_tok_pg19_consistent=True |
| 1 | Script freeze (mtime <= prepool), 336/336 baseline SHA-256 manifest intact, gate_sha256 match, clean git tracked tree | **PASS** | baseline=336/336 (mismatches=none); gate_sha256_issues=none; post_prepool_script_edits=none (13 files checked); git_modified_tracked=none |
| 2 | Bitwise repeat determinism (seed_51 vs seed_51_repeat == 0.0 for core, ext_train, ext_eval; builder & strict keys) | **PASS** | repeat_gap_core=0.0 (builder=0.0, ignored_changed=29); repeat_gap_train=0.0 (builder=0.0, ignored_changed=16); repeat_gap_eval=0.0 (builder=0.0, ignored_changed=58) |
| 3a | Independent leaf-for-leaf recompute of v1_21_summary.json (ddof=1 SD, Val-only J*, L_silent, 2A, StateBench, BABILong) | **PASS** | 4444 leaves compared; max_recompute_err=0.0 at ''; val_selected_j_star=J2; issues=none |
| 3b | Independent exact two-sided Wilcoxon (2^n) bit-exact agreement across all 35 core + ext comparisons | **PASS** | all_wilcoxon_impl_agree=True across 35 tests |
| 4 | Zero-leak (future_peek=0, y_test_scramble=0), O(1) 12,705B (byte_diff=0), SPD min_eig>=0.25, CUDA parity, zero NaN/Inf, zero OOM | **PASS** | ext_max_mean_logit_diff=5.369e-05 (<=1e-4); ext_rel_mean_logit_diff=1.723e-06 (<=1e-5); ext_min_acc_diff=0.0; core_J0_J2_J3_mld_max=1.578e-06 (<=1e-4); core_all_mld_max=1.577e-04 (core_56.J1 <=5e-4); future_peek_max=0.0e+00; y_test_scramble_gap=0.0e+00; repeat_gap_cuda=0.0e+00; o1_bytes=[12705] (diff=0); min_eig_core=0.299087; min_eig_ext=0.299488; nan_inf=0; oom_hits=none; train_eval_cross_mismatches=none; violations=none |
| 5 | Blind-8 separation (excluded from core N=10 & ext N=6 pools; finite & complete) | **PASS** | blind_seed=8 excluded; core_J*_pool=0.350190 vs with_blind=0.351718; ext_Snap_SB16x_pool=0.159583 vs with_blind=0.161429 |

## Stage 1.21:1 Core Stress Suite (`N=10`, Seeds `51..60`, Val-Selected `J* = J2`)

| Arm | Val Composite (Mean ± SD) | Test Composite (Mean ± SD) | `S1` All | `S2` All | `S3` Ctx | `S4` Query | `min_eig` | `mean_s_t4` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `J0` | 0.3498 ± 0.0272 | 0.3394 ± 0.0314 | 0.2771 | 0.5294 | 0.4198 | 0.1313 | 0.3000 | 1.0000 |
| `J1` | 0.3376 ± 0.0239 | 0.3238 ± 0.0288 | 0.2547 | 0.4675 | 0.4344 | 0.1385 | 0.2991 | 1.0000 |
| `J2` | 0.3657 ± 0.0242 | 0.3502 ± 0.0296 | 0.2789 | 0.5362 | 0.4565 | 0.1292 | 0.3000 | 1.0000 |
| `J3` | 0.3527 ± 0.0362 | 0.3368 ± 0.0344 | 0.2843 | 0.5434 | 0.3883 | 0.1313 | 0.3000 | 0.7950 |

- **`J* = J2` Paired Comparisons (Test Composite):** `vs J0`: `+0.0108` (`p=0.845703`), `vs J1`: `+0.0264` (`p=0.130859`), `min_slice_diff_4slice_vs_j0 = -0.0021`
- **`J3` `kappa_ek` & `b_beta` (`N=10`):** `train mean_kappa_ek=0.1570 ± 0.0168`, `xray mean_kappa_ek=0.1575 ± 0.0122`, `b_beta=-0.9434 ± 0.0244`
- **Blind `seed=8` Core (`J*=J2`):** `diff_vs_J0=-0.0035`, `diff_vs_J1=+0.0686`

## Stage 1.21:2 StateBench Extrapolation (`N=6`, Seeds `51..56`, Mean ± ddof=1 SD)

| Arm | `test_1x` | `test_4x` | `test_16x` | `16x` NLL | `16x` cal_NLL | `16x` ECE15 | `16x` ms/q | `16x` VRAM | O(1) B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.2475 ± 0.0000 | 0.2150 ± 0.0000 | 0.2050 ± 0.0000 | 1.6069 | 1.6072 | 0.0318 | 0.00 | 0.0 | - |
| `0p-LastMention` | 0.2725 ± 0.0000 | 0.1800 ± 0.0000 | 0.2125 ± 0.0000 | 1.6052 | 1.6011 | 0.0105 | 1.31 | 0.0 | - |
| `CausalTF-RoPE-Fair` | 0.2038 ± 0.0187 | 0.1896 ± 0.0285 | 0.1758 ± 0.0101 | 1.8458 | 1.6431 | 0.0713 | 14.45 | 71.9 | - |
| `GatedDeltaNet-Fair` | 0.1996 ± 0.0214 | 0.2038 ± 0.0193 | 0.1783 ± 0.0315 | 2.2961 | 1.7278 | 0.1187 | 1.40 | 666.1 | - |
| `IMM-Analog-v120` | 0.2050 ± 0.0214 | 0.1908 ± 0.0223 | 0.1662 ± 0.0193 | 9.3097 | 3.7282 | 0.3576 | 19.73 | 386.3 | 12705 |
| `IMM-Snap-v121` | 0.2104 ± 0.0221 | 0.1883 ± 0.0122 | 0.1596 ± 0.0181 | 10.1721 | 4.0524 | 0.3393 | 16.64 | 387.2 | 12705 |

## Stage 1.21:2 BABILong Extrapolation (`N=6`, Seeds `51..56`, Mean ± ddof=1 SD)

| Arm | `0k` | `1k` | `4k` | `16k` | `32k` | `32k` NLL | `32k` cal_NLL | `32k` cal_ECE15 | `32k` ms/q | `32k` VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.1767 ± 0.0000 | 0.1733 ± 0.0000 | 0.1800 ± 0.0000 | 0.1800 ± 0.0000 | 0.1800 ± 0.0000 | 1.7950 | 1.8000 | 0.0074 | 0.00 | 0.0 |
| `0p-LastMention` | 0.3467 ± 0.0000 | 0.3500 ± 0.0000 | 0.3067 ± 0.0000 | 0.2667 ± 0.0000 | 0.2533 ± 0.0000 | 1.9889 | 1.5997 | 0.0684 | 70.41 | 0.0 |
| `CausalTF-RoPE-Fair` | 0.3761 ± 0.0282 | 0.3139 ± 0.0418 | 0.2450 ± 0.0217 | 0.1956 ± 0.0307 | 0.1983 ± 0.0316 | 2.3194 | 2.0890 | 0.2383 | 60.41 | 192.8 |
| `GatedDeltaNet-Fair` | 0.3650 ± 0.0572 | 0.3311 ± 0.0934 | 0.2883 ± 0.0938 | 0.2333 ± 0.0618 | 0.1956 ± 0.0464 | 2.0045 | 1.8894 | 0.1322 | 11.26 | 2619.1 |
| `IMM-Analog-v120` | 0.3378 ± 0.0483 | 0.2889 ± 0.0847 | 0.2239 ± 0.0439 | 0.1956 ± 0.0221 | 0.2056 ± 0.0075 | 2.0227 | 1.9353 | 0.1206 | 328.75 | 1082.3 |
| `IMM-Snap-v121` | 0.3911 ± 0.0498 | 0.3350 ± 0.0829 | 0.2761 ± 0.0721 | 0.2161 ± 0.0497 | 0.1972 ± 0.0583 | 1.9193 | 1.8786 | 0.1438 | 267.71 | 1081.7 |

## Exact Two-Sided Wilcoxon `p`-values (`IMM-Snap-v121` vs Rivals, `N=6`)

| Split | vs `IMM-Analog-v120` | vs `GatedDeltaNet-Fair` | vs `CausalTF-RoPE-Fair` | vs `0p-LastMention` |
| --- | ---: | ---: | ---: | ---: |
| StateBench `test_1x` | 0.625000 | 0.468750 | 0.843750 | 0.031250 |
| StateBench `test_4x` | 0.406250 | 0.093750 | 0.875000 | 0.218750 |
| StateBench `test_16x` | 0.562500 | 0.406250 | 0.062500 | 0.031250 |
| BABILong `0k` | 0.031250 | 0.375000 | 0.343750 | 0.093750 |
| BABILong `1k` | 0.156250 | 0.843750 | 0.562500 | 1.000000 |
| BABILong `4k` | 0.093750 | 1.000000 | 0.437500 | 0.437500 |
| BABILong `16k` | 0.531250 | 0.562500 | 0.687500 | 0.093750 |
| BABILong `32k` | 0.562500 | 1.000000 | 1.000000 | 0.093750 |

## `beta_distractor` & `kappa_ek` Diagnostic (`IMM-Snap-v121`, `val_short_haystack`, Transparent All-Seed Report)

- **Summary (`N=6`, seeds `51..56`):** `mean_beta_distractor = 0.2898 ± 0.2600` (`min = 0.0003` [seed `52`], `max = 0.6467` [seed `54`]), `mean_beta_fact = 0.4641 ± 0.3152`, `diff (fact - dist) = +0.1743 ± 0.0953`, `mean_kappa_ek = 0.1193 ± 0.0191`
- **Diagnostic Targets:** `target_mean_le_0_10 = False`, `target_max_le_0_25 = False`

| Seed | `mean_beta_distractor` | `mean_beta_fact` | `diff (fact - dist)` | `beta_min` | `beta_max` | `mean_kappa_ek` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `51` | 0.1792 | 0.4230 | +0.2438 | 0.0054 | 0.6943 | 0.0931 |
| `52` | 0.0003 | 0.0255 | +0.0252 | 0.0000 | 0.9527 | 0.1094 |
| `53` | 0.4926 | 0.7873 | +0.2947 | 0.3991 | 0.8772 | 0.1352 |
| `54` | 0.6467 | 0.8331 | +0.1864 | 0.5720 | 0.9258 | 0.1303 |
| `55` | 0.0357 | 0.2175 | +0.1818 | 0.0132 | 0.9128 | 0.1061 |
| `56` | 0.3840 | 0.4981 | +0.1141 | 0.0142 | 0.7534 | 0.1415 |
| `51_repeat` | 0.1792 | 0.4230 | +0.2438 | 0.0054 | 0.6943 | 0.0931 |
| `8_blind` | 0.2468 | 0.5189 | +0.2721 | 0.0049 | 0.9407 | 0.0959 |

## Held-Out Blind Seed (`seed=8`, Excluded from Pools)

| Arm | SB `1x` | SB `4x` | SB `16x` | BB `0k` | BB `4k` | BB `32k` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.2475 | 0.2150 | 0.2050 | 0.1767 | 0.1800 | 0.1800 |
| `0p-LastMention` | 0.2725 | 0.1800 | 0.2125 | 0.3467 | 0.3067 | 0.2533 |
| `CausalTF-RoPE-Fair` | 0.1925 | 0.2275 | 0.1400 | 0.3667 | 0.1700 | 0.1467 |
| `GatedDeltaNet-Fair` | 0.1800 | 0.2050 | 0.1900 | 0.3700 | 0.3433 | 0.2433 |
| `IMM-Analog-v120` | 0.2125 | 0.1800 | 0.1525 | 0.2900 | 0.1600 | 0.1567 |
| `IMM-Snap-v121` | 0.1900 | 0.1900 | 0.1725 | 0.3133 | 0.1500 | 0.1700 |

Machine-readable audit JSON: `/home/mrpoink/Projects/CPA/.worktrees/v1.21-discrete-snap-and-algebra/public/data/verify_v1_21_2_postpool.json`
