POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap_train = 0.0
repeat_gap_eval_deterministic = 0.0

# VERIFY v1.20.2 — Worker V Independent External Post-Pool Audit

- **Verdict:** `VERIFIED_CLEAN` (`failures=0`)
- **Recomputation:** `3532` leaves of `docs/v1.20-bwd-numbers.json` verified directly from raw `seed_*.json` files (`max_recompute_err=0.0`, `max_sd_err_vs_ddof1=0.0`)
- **Pre-Pool 1.20.1 Re-Run:** `PASS` (`12/12` laws PASS, `violations_count=0`)
- **Baseline Freeze:** `148/148` SHA-256 bit-identical (`v1.11`–`v1.19` + `imm_kernels/`)
- **Dataset & Distractor Firewall:** `449/449` raw dataset files SHA-256 verified (`manifest_sha256=9ffa0e0d05a2cd6f449313365b33cffac13fbce5c7bc461a0d3ca1fbf6908b09`); PG19 distractors `2465/435` sentences (`0` stride-1 32-char / 64-char / SHA-256 overlaps across `20832` StateBench + `16500` BABILong items)
- **Repeat Determinism (`seed=51` vs `seed=51_repeat`):** `repeat_gap_train=0.0`, `repeat_gap_eval_deterministic=0.0`
- **CUDA Parity Extremes (8 Eval JSONs):** `max_mean_logit_diff=4.396e-05` (`<= 1e-4`), `rel_mean_logit_diff=1.824e-06` (`<= 1e-5`), `max_logit_diff=1.678e-04`, `min_acc_diff=+0.000000e+00` (`>= 0.0`), `future_peek_max=0.0e+00`, `repeat_gap_cuda=0.0e+00`, `o1_state_bytes=[12705]` (`byte_diff=0`), `min_eig_lam_eff_zs=0.299939` (`>= 0.25`), `nan_inf_count=0`
- **`beta_t` Diagnostic (`val_short_haystack`, N=6):** `mean_beta_fact=0.8626 ± 0.1205`, `mean_beta_distractor=0.6331 ± 0.2929`, `diff=+0.2296 ± 0.2013`
- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`

## Check-by-Check Summary

| # | Check | Status | Detail |
|---|---|---|---|
| 0 | Pool completeness (18/18 seed JSONs + 2 bench JSONs), schema drift (0/18), honesty flags, gate_sha256, finiteness, distinctness | **PASS** | label_issues=none; honesty_issues=none; non_finite=none; schema_drift=none; dup_pairs=none; gate_sha_match=True (issues=none); seeds_clean=True; train_gpu=['NVIDIA GeForce RTX 5070']; eval_gpu=['NVIDIA GeForce RTX 3060'] |
| 1a | Independent leaf-for-leaf recompute of docs/v1.20-bwd-numbers.json (all leaves, ddof=1 SD) | **PASS** | 3532 leaves compared; max_recompute_err=0.0 at ''; max_sd_err_vs_ddof1=0.0; issues=none |
| 1b | Independent exact two-sided Wilcoxon (2^n) agreement across all train & eval splits | **PASS** | all_wilcoxon_impl_agree=True across 40 comparisons |
| 2 | Bit-exact repeat determinism (seed_51 vs seed_51_repeat for train & eval; strict minimal timing-only exclusion) | **PASS** | repeat_gap_train=0.0 (builder=0.0, ignored_changed=17 keys); repeat_gap_eval_deterministic=0.0 (builder=0.0, ignored_changed=58 keys) |
| 3 | CUDA parity, Zero-Degradation Hard Line, O(1) 12,705B invariance (64..32768), causality, SPD CI across all 8 eval + smoke | **PASS** | max_mean_logit_diff=4.396e-05 (<=1e-4); rel_mean_logit_diff=1.824e-06 (<=1e-5); max_logit_diff=1.678e-04; min_acc_diff=+0.000000e+00 (>=0.0); future_peek_max=0.0e+00; repeat_gap_cuda=0.0e+00; o1_bytes=[12705] (diff=0); min_eig_lam_eff_zs=0.299939 (>=0.25); nan_inf=0; violations=none |
| 4 | Baseline (148/148 SHA-256), Dataset (449/449 SHA-256), Distractor Firewall (2,465/435, 0 overlaps), Pre-Pool (12/12 PASS), Blind-8 separation | **PASS** | baseline=148/148; dataset=449/449 (manifest_sha_match=True); distractor_firewall=True (pg_sha_match=True, errs=none); prepool_status=PASS (violations=0, laws_passed=12/12); blind8_separated=True |

## StateBench Extrapolation (`1x` -> `4x` -> `16x`, Mean ± ddof=1 SD, N=6)

| Arm | `test_1x` | `test_4x` | `test_16x` | `16x` ms/q | `16x` VRAM (MiB) | O(1) Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.2475 ± 0.0000 | 0.2150 ± 0.0000 | 0.2050 ± 0.0000 | 0.00 | 0.0 | - |
| `0p-LastMention` | 0.2725 ± 0.0000 | 0.1800 ± 0.0000 | 0.2125 ± 0.0000 | 1.56 | 0.0 | - |
| `CausalTF-RoPE-Fair` | 0.2042 ± 0.0214 | 0.1829 ± 0.0187 | 0.1775 ± 0.0157 | 11.88 | 69.8 | - |
| `GatedDeltaNet-Fair` | 0.2054 ± 0.0270 | 0.1862 ± 0.0208 | 0.1758 ± 0.0196 | 48.55 | 663.9 | - |
| `IMM-Control` | 0.2025 ± 0.0410 | 0.1792 ± 0.0096 | 0.1742 ± 0.0097 | 11.71 | 464.5 | 12705 |
| `IMM-BilinearZeroScaffold` | 0.1963 ± 0.0155 | 0.2008 ± 0.0153 | 0.1921 ± 0.0255 | 15.00 | 384.1 | 12705 |

## BABILong Extrapolation (`0k` -> `32k`, Mean ± ddof=1 SD, N=6)

| Arm | `0k` | `1k` | `4k` | `16k` | `32k` | `32k` ms/q | `32k` VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.1767 ± 0.0000 | 0.1733 ± 0.0000 | 0.1800 ± 0.0000 | 0.1800 ± 0.0000 | 0.1800 ± 0.0000 | 0.00 | 0.0 |
| `0p-LastMention` | 0.3467 ± 0.0000 | 0.3500 ± 0.0000 | 0.3067 ± 0.0000 | 0.2667 ± 0.0000 | 0.2533 ± 0.0000 | 68.91 | 0.0 |
| `CausalTF-RoPE-Fair` | 0.3617 ± 0.0174 | 0.3244 ± 0.0355 | 0.2672 ± 0.0158 | 0.1967 ± 0.0210 | 0.1939 ± 0.0197 | 60.09 | 190.7 |
| `GatedDeltaNet-Fair` | 0.3756 ± 0.0369 | 0.3944 ± 0.0322 | 0.3389 ± 0.0571 | 0.2672 ± 0.0612 | 0.2294 ± 0.0598 | 629.42 | 2617.0 |
| `IMM-Control` | 0.3550 ± 0.0505 | 0.3006 ± 0.0898 | 0.2333 ± 0.0603 | 0.1983 ± 0.0321 | 0.1950 ± 0.0231 | 200.70 | 1347.1 |
| `IMM-BilinearZeroScaffold` | 0.3922 ± 0.0554 | 0.3439 ± 0.0733 | 0.2911 ± 0.0782 | 0.2083 ± 0.0255 | 0.2056 ± 0.0183 | 291.69 | 1049.3 |

## Exact Two-Sided Wilcoxon `p`-values (`IMM-BilinearZeroScaffold` vs Rivals)

| Split | vs `IMM-Control` | vs `GatedDeltaNet-Fair` | vs `CausalTF-RoPE-Fair` | vs `0p-LastMention` |
| --- | ---: | ---: | ---: | ---: |
| StateBench `test_1x` | 0.625000 | 0.375000 | 0.562500 | 0.031250 |
| StateBench `test_4x` | 0.062500 | 0.343750 | 0.125000 | 0.062500 |
| StateBench `test_16x` | 0.312500 | 0.250000 | 0.468750 | 0.093750 |
| BABILong `0k` | 0.437500 | 0.687500 | 0.437500 | 0.156250 |
| BABILong `1k` | 0.687500 | 0.312500 | 0.687500 | 0.781250 |
| BABILong `4k` | 0.156250 | 0.312500 | 0.437500 | 0.687500 |
| BABILong `16k` | 0.843750 | 0.062500 | 0.406250 | 0.031250 |
| BABILong `32k` | 0.437500 | 0.562500 | 0.312500 | 0.031250 |

## Held-Out Blind Seed (`seed=8`, Excluded from N=6 Pool)

| Arm | SB `1x` | SB `4x` | SB `16x` | BB `0k` | BB `4k` | BB `32k` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.2475 | 0.2150 | 0.2050 | 0.1767 | 0.1800 | 0.1800 |
| `0p-LastMention` | 0.2725 | 0.1800 | 0.2125 | 0.3467 | 0.3067 | 0.2533 |
| `CausalTF-RoPE-Fair` | 0.2050 | 0.1675 | 0.1450 | 0.3467 | 0.2500 | 0.1700 |
| `GatedDeltaNet-Fair` | 0.1700 | 0.1925 | 0.1925 | 0.3633 | 0.3000 | 0.2033 |
| `IMM-Control` | 0.1775 | 0.1650 | 0.1475 | 0.3767 | 0.2567 | 0.1367 |
| `IMM-BilinearZeroScaffold` | 0.1900 | 0.1700 | 0.1975 | 0.4467 | 0.1633 | 0.1433 |

Machine-readable audit & `atlas_inputs`: `/home/mrpoink/Projects/CPA/.worktrees/v1.20-backward-cuda-and-grok/public/data/verify_v1_20_2_postpool.json`
