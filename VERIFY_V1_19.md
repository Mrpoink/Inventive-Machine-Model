POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap_train = 0.0
repeat_gap_eval_deterministic = 0.0

# VERIFY v1.19.2 — Worker V Independent External Post-Pool Audit

- **Verdict:** `VERIFIED_CLEAN` (`failures=0`)
- **Recomputation:** `3413` leaves of `docs/v1.19-ext-numbers.json` verified directly from raw `seed_*.json` files (`max_recompute_err=0.0`, `max_sd_err_vs_ddof1=0.0`)
- **Pre-Pool 1.19.1 Re-Run:** `PASS` (`10/10` laws PASS, `violations_count=0`)
- **Baseline Freeze:** `129/129` SHA-256 bit-identical (`v1.11`–`v1.18` + `imm_kernels/`)
- **Dataset Manifest:** `449/449` raw dataset files SHA-256 verified (`manifest_sha256=9ffa0e0d05a2cd6f449313365b33cffac13fbce5c7bc461a0d3ca1fbf6908b09`)
- **Repeat Determinism (`seed=51` vs `seed=51_repeat`):** `repeat_gap_train=0.0`, `repeat_gap_eval_deterministic=0.0`
- **CUDA Parity Extremes (8 Eval JSONs):** `max_mean_logit_diff=2.072e-05` (`<= 1e-4`), `max_logit_diff=2.575e-04`, `min_acc_diff=+0.000000e+00` (`>= 0.0`), `future_peek_max=0.0e+00`, `repeat_gap_cuda=0.0e+00`, `o1_state_bytes=[25896]` (`byte_diff=0`), `min_eig_lam_eff_zs=0.299826` (`>= 0.25`), `nan_inf_count=0`
- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`, `v118_status=KEEP_H0_CONTROL (I*=I1)`

## Check-by-Check Summary

| # | Check | Status | Detail |
|---|---|---|---|
| 0 | Pool completeness (18/18 JSONs), schema drift (0/18), honesty flags, gate_sha256, finiteness, distinctness | **PASS** | label_issues=none; honesty_issues=none; non_finite=none; schema_drift=none; dup_pairs=none; gate_sha_match=True; seeds_clean=True; train_gpu=['NVIDIA GeForce RTX 5070']; eval_gpu=['NVIDIA GeForce RTX 3060'] |
| 1a | Independent leaf-for-leaf recompute of docs/v1.19-ext-numbers.json (all leaves, ddof=1 SD) | **PASS** | 3413 leaves compared; max_recompute_err=0.0 at ''; max_sd_err_vs_ddof1=0.0; issues=none |
| 1b | Independent exact two-sided Wilcoxon (2^n) agreement across all train & eval splits | **PASS** | all_wilcoxon_impl_agree=True across 40 comparisons |
| 2 | Bit-exact repeat determinism (seed_51 vs seed_51_repeat for train & eval; strict minimal timing-only exclusion) | **PASS** | repeat_gap_train=0.0 (builder=0.0, ignored_changed=9 keys); repeat_gap_eval_deterministic=0.0 (builder=0.0, ignored_changed=52 keys) |
| 3 | CUDA parity, Zero-Degradation Hard Line, O(1) 25,896B invariance (64..32768), causality, SPD CI across all 8 eval + smoke | **PASS** | max_mean_logit_diff=2.072e-05 (<=1e-4); max_logit_diff=2.575e-04; min_acc_diff=+0.000000e+00 (>=0.0); future_peek_max=0.0e+00; repeat_gap_cuda=0.0e+00; o1_bytes=[25896] (diff=0); min_eig_lam_eff_zs=0.299826 (>=0.25); nan_inf=0; violations=none |
| 4 | Baseline (129/129 SHA-256), Dataset (449/449 SHA-256), Pre-Pool (10/10 PASS), Blind-8 separation | **PASS** | baseline=129/129; dataset=449/449 (manifest_sha_match=True); prepool_status=PASS (violations=0, laws_passed=10/10); blind8_separated=True |

## StateBench Extrapolation (`1x` -> `4x` -> `16x`, Mean ± ddof=1 SD, N=6)

| Arm | `test_1x` | `test_4x` | `test_16x` | `16x` ms/q | `16x` VRAM (MiB) | O(1) Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.2475 ± 0.0000 | 0.2150 ± 0.0000 | 0.2050 ± 0.0000 | 0.00 | 0.0 | - |
| `0p-LastMention` | 0.2725 ± 0.0000 | 0.1800 ± 0.0000 | 0.2125 ± 0.0000 | 1.49 | 0.0 | - |
| `CausalTF-RoPE-Fair` | 0.2287 ± 0.0331 | 0.1792 ± 0.0163 | 0.1687 ± 0.0196 | 9.30 | 63.9 | - |
| `GatedDeltaNet-Fair` | 0.1988 ± 0.0175 | 0.1967 ± 0.0227 | 0.1754 ± 0.0192 | 57.73 | 655.8 | - |
| `IMM-Control` | 0.2129 ± 0.0188 | 0.1954 ± 0.0201 | 0.1842 ± 0.0297 | 17.90 | 3298.0 | 25896 |
| `IMM-ZeroScaffold` | 0.1888 ± 0.0237 | 0.1933 ± 0.0135 | 0.1771 ± 0.0118 | 19.97 | 3776.6 | 25896 |

## BABILong Extrapolation (`0k` -> `32k`, Mean ± ddof=1 SD, N=6)

| Arm | `0k` | `1k` | `4k` | `16k` | `32k` | `32k` ms/q | `32k` VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.1767 ± 0.0000 | 0.1733 ± 0.0000 | 0.1800 ± 0.0000 | 0.1800 ± 0.0000 | 0.1800 ± 0.0000 | 0.00 | 0.0 |
| `0p-LastMention` | 0.3467 ± 0.0000 | 0.3500 ± 0.0000 | 0.3067 ± 0.0000 | 0.2667 ± 0.0000 | 0.2533 ± 0.0000 | 67.37 | 0.0 |
| `CausalTF-RoPE-Fair` | 0.3450 ± 0.0228 | 0.1956 ± 0.0238 | 0.1856 ± 0.0210 | 0.1667 ± 0.0201 | 0.1706 ± 0.0178 | 59.36 | 183.8 |
| `GatedDeltaNet-Fair` | 0.3506 ± 0.0454 | 0.1994 ± 0.0261 | 0.1700 ± 0.0212 | 0.1722 ± 0.0305 | 0.1500 ± 0.0254 | 560.76 | 2605.7 |
| `IMM-Control` | 0.3017 ± 0.0714 | 0.1961 ± 0.0257 | 0.1544 ± 0.0296 | 0.1733 ± 0.0358 | 0.1717 ± 0.0318 | 51.07 | 3175.9 |
| `IMM-ZeroScaffold` | 0.3167 ± 0.0868 | 0.2056 ± 0.0405 | 0.2039 ± 0.0129 | 0.1794 ± 0.0116 | 0.1678 ± 0.0324 | 63.08 | 3667.9 |

## Exact Two-Sided Wilcoxon `p`-values (`IMM-ZeroScaffold` vs Rivals)

| Split | vs `IMM-Control` | vs `GatedDeltaNet-Fair` | vs `CausalTF-RoPE-Fair` | vs `0p-LastMention` |
| --- | ---: | ---: | ---: | ---: |
| StateBench `test_1x` | 0.250000 | 0.468750 | 0.031250 | 0.031250 |
| StateBench `test_4x` | 0.843750 | 0.437500 | 0.218750 | 0.093750 |
| StateBench `test_16x` | 0.937500 | 0.593750 | 0.562500 | 0.031250 |
| BABILong `0k` | 0.687500 | 0.218750 | 0.687500 | 0.937500 |
| BABILong `1k` | 0.562500 | 0.656250 | 0.562500 | 0.031250 |
| BABILong `4k` | 0.031250 | 0.062500 | 0.312500 | 0.031250 |
| BABILong `16k` | 0.562500 | 0.687500 | 0.312500 | 0.031250 |
| BABILong `32k` | 0.906250 | 0.343750 | 1.000000 | 0.031250 |

## Held-Out Blind Seed (`seed=8`, Excluded from N=6 Pool)

| Arm | SB `1x` | SB `4x` | SB `16x` | BB `0k` | BB `4k` | BB `32k` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0p-Majority` | 0.2475 | 0.2150 | 0.2050 | 0.1767 | 0.1800 | 0.1800 |
| `0p-LastMention` | 0.2725 | 0.1800 | 0.2125 | 0.3467 | 0.3067 | 0.2533 |
| `CausalTF-RoPE-Fair` | 0.2150 | 0.1850 | 0.2000 | 0.3367 | 0.1533 | 0.1233 |
| `GatedDeltaNet-Fair` | 0.1725 | 0.1675 | 0.1775 | 0.3800 | 0.1567 | 0.1600 |
| `IMM-Control` | 0.1950 | 0.1725 | 0.1950 | 0.2933 | 0.1933 | 0.1700 |
| `IMM-ZeroScaffold` | 0.2350 | 0.2025 | 0.2050 | 0.3167 | 0.1900 | 0.1400 |

Machine-readable audit & `atlas_inputs`: `/home/mrpoink/Projects/CPA/.worktrees/v1.19-external-statebench-babilong/public/data/verify_v1_19_2_postpool.json`
