POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
max_repeat_gap_train = 0.0
max_repeat_gap_eval = 0.0
scaling_law_verified = False

# VERIFY v1.22.2 — Worker V Independent External Post-Pool Audit

- **Audit Verdict:** `VERIFIED_CLEAN` (`failures=0`)
- **Scaling Proof Verdict (`v1_22_summary.json`):** `scaling_law_verified = False` (honestly `False` — `IMM-Snap` failed scaling laws `S3`, `S4`, `S5`, and strict `S6` latency)
- **Full Numerical Recompute:** `9989` leaves of `public/data/v1_22_scale/v1_22_summary.json` recomputed independently from all 48 pooled raw JSONs (`24` train + `24` eval, `S_250k..XL_10M` × seeds `51..56`): `max_recompute_err = 0.0`, Wilcoxon `2^6` exact agreement `144/144`
- **Pre-Pool 1.22.1 Audit:** `PASS` (`8/8` laws PASS, `violations_count=0`)
- **Baseline & Script Freeze:** `370/370` baseline SHA-256 bit-identical; `gate_sha256=1b182da0a1d4665cb3cbf74c46ab945c1ecc6780797e3e44f648a891265c4077` & all 72 `tier_cfg` blocks matched (`0` mid-pool edits); `0` files in `imm_v1_22_scale/` or `imm_kernels/` modified after prepool (`14` checked); `git` tracked tree clean
- **Bitwise Repeat Determinism (`seed=51` vs `51_repeat` across all 4 tiers):** `max_repeat_gap_train=0.0`, `max_repeat_gap_eval=0.0`
- **Runtime, Parity & Zero-Leak Audits (72 JSONs + 36 `.pt` ckpts):** `eval_max_mean_logit_diff=2.097e-05`, `eval_rel_mean_logit_diff=2.097e-05`, `eval_min_acc_diff=0.0`, `future_peek_max=0.0e+00`, `y_test_scramble_gap=0.0e+00`, `repeat_gap_cuda=0.0e+00`, `pg19_overlaps=0`, `min_eig(lam_eff)=0.295992 >= 0.25`, `nan_inf=0`, `oom_hits=0`, `ast_violations=0`
- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`

## Audit Check Summary

| # | Check | Status | Detail |
| --- | --- | --- | --- |
| 0a | Expected artifact completeness (36 train + 36 eval JSONs + 36 .pt ckpts + summaries + prepool PASS) | **PASS** | train=36, eval=36, ckpts=36, ckpt_sha_issues=none, summary_pub_vs_scratch_match=True, smoke_summary_match=True, prepool=PASS (8/8, violations=0) |
| 0b | Labels, zero NaN/Inf, honesty flags, schema invariance, seed distinctness, param invariance, dataset/tok/PG19 SHA | **PASS** | lab_issues=none; honesty_issues=none; non_finite=none; schema_drift=none; dup_pairs=none; param_drift=none; dataset_449_tok_pg19_consistent=True |
| 1 | Script freeze (mtime <= prepool), 370/370 baseline SHA-256 manifest, gate_sha256 & 72x tier_cfg match, clean git tracked tree | **PASS** | baseline=370/370 (mismatches=none); gate_sha256_issues=none; tier_cfg_issues=none; post_prepool_script_edits=none (14 files checked); git_modified_tracked=none |
| 2 | Bitwise repeat determinism (seed_51 vs seed_51_repeat == 0.0 for train & eval across ALL 4 tiers) | **PASS** | S_250k:(tr=0.0, ev=0.0), M_1M:(tr=0.0, ev=0.0), L_4M:(tr=0.0, ev=0.0), XL_10M:(tr=0.0, ev=0.0) |
| 3a | Independent leaf-for-leaf recompute of v1_22_summary.json from all 48 pooled raw JSONs (ddof=1, power laws, 32k slope, S1..S7) | **PASS** | 9989 leaves compared; max_recompute_err=0.0 at ''; issues=none |
| 3b | Independent exact two-sided Wilcoxon (2^6) bit-exact agreement across all 144 comparisons | **PASS** | all_wilcoxon_impl_agree=True across 144 tests |
| 4 | Zero-leak (future_peek=0, y_test_scramble=0, pg19=0), O(1) bytes (diff=0), SPD min_eig>=0.25, CUDA parity, zero NaN/Inf, zero OOM | **PASS** | max_mean_logit_diff=2.097e-05 (<=5e-4); rel_mean_logit_diff=2.097e-05 (<=1e-4); min_acc_diff=0.0; future_peek_max=0.0e+00; y_test_scramble_gap=0.0e+00; repeat_gap_cuda=0.0e+00; pg19_overlaps=(32c:0, 64c:0); o1_bytes={'S_250k': [12705], 'M_1M': [25410], 'L_4M': [50820], 'XL_10M': [101640]} (diff=0); min_eig_all=0.295992; min_eig_snap=0.299950; nan_inf=0; oom_hits=none; train_eval_cross_mismatches=none; violations=none |
| 5 | Blind-8 & Smoke-209 separation across all 4 tiers (excluded from N=6 pools; finite & complete) | **PASS** | S_250k:(pool=0.1744, b8=0.1900), M_1M:(pool=0.1756, b8=0.1767), L_4M:(pool=0.1744, b8=0.1733), XL_10M:(pool=0.1606, b8=0.1900) |
| 6 | Independent Gate S1..S7 certification & honesty match (scaling_law_verified == all(S1..S7) == False, 0 AST violations) | **PASS** | strict_S1..S7={'S1_param_parity_and_arch': True, 'S2_zero_leak_and_512_cap': True, 'S3_power_law_cal_nll_and_ece': False, 'S4_beats_0p_lastmention': False, 'S5_beats_rivals_and_32k_slope': False, 'S6_o1_bytes_32k_vram_and_speed': False, 'S7_determinism_audits_and_honesty': True}; summary.scaling_law_verified=False; all_strict=False; ast_files=10; ast_violations=0 |

## Strict Hard Scaling Proof Gates (`S1..S7`, Without Relaxation)

| Gate | Strict Post-Pool Verdict | `v1_22_summary.json` Flag | Key Evidence |
| --- | --- | --- | --- |
| **S1** Param parity (`±3%`, `E_tok`, `pos_emb=0`, `d_ff>=d_model`) | **PASS** | `S1=True` | All 4 tiers × 4 neural arms in `±3%` band, `pos_emb=0`, identical `E_tok=2048*d_model`, `0` OOM |
| **S2** Zero-leak datasets & `<=512` BPE train cap | **PASS** | `S2=True` | Pre-pool Law 4 PASS + `0` PG-19 32/64-char overlaps + `future_peek=0.0` + `y_test_scramble=0.0` |
| **S3** Monotonic Cal-NLL (`alpha>0, R^2>=0.90`) & `Cal-ECE-15` | **FAIL** | `S4=False` | `IMM-Snap` `composite_cal_nll`: `1.6907 -> 1.7046 -> 1.6804 -> 1.6916` (non-monotonic; `alpha=0.001114`, `R^2=0.0942 < 0.90`) |
| **S4** `IMM-Snap` beats `0p-LastMention` (`4M` or `10M`, `p<=0.05`) | **FAIL** | *(n/a in agg)* | At `4M` and `10M`, `IMM-Snap` has **negative** `mean_diff` vs `0p-LastMention` on all 5 required splits (`SB 1x/16x`, `BB 1k/16k/32k`) |
| **S5** `IMM-Snap (10M)` beats `CausalTF` & `GDN` (`32k`, `16x`) + `32k` slope | **FAIL** | `S5=False`, `S6=True`* | `IMM-Snap` `32k` slope = `-0.00867/dec` (< `CausalTF` `+0.04265`, < `IMM-Analog` `+0.00832`); loses to `CausalTF` & `GDN` on `BB 32k` & `SB 16x` (`*agg S6 lacked sign check`) |
| **S6** `O(1)` bytes (`0` diff) + `10M` `32k` VRAM `< CausalTF` & `ms/q < GDN` | **FAIL** | `S3=True` | `o1_byte_diff=0` (`12,705B..101,640B`); `B=1` VRAM `1111.0 < 1299.2 MiB` (PASS), but `IMM-Snap` is slower than `GDN-Fair` (`B=1`: `669.37` vs `109.03 ms/q`; `bs=4`: `244.30` vs `94.33 ms/q`) |
| **S7** Determinism, FP32, AST, `min_eig>=0.25`, Honesty | **PASS** | `S7=True` | `allow_tf32=False`, `repeat_gap=0.0`, `future_peek=0.0`, `min_eig>=0.25`, `0` AST violations, `scaling_law_verified == all(S1..S7) == False` |

## Parameter Parity Across Tiers & Arms (`active non_emb` / `E_tok` / `pos_emb=0`)

| Tier | Target (±3% Band) | `E_tok` | `CausalTF-RoPE-Fair` (`SB`/`BB`) | `GatedDeltaNet-Fair` (`SB`/`BB`) | `IMM-Analog-Base` (`SB`/`BB`) | `IMM-Snap` (`SB`/`BB`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `S_250k` | 250,000 `[242,500, 257,500]` | 131,072 | 249,538 / 249,863 | 249,570 / 249,895 | 249,386 / 249,591 | 249,390 / 249,595 |
| `M_1M` | 1,000,000 `[970,000, 1,030,000]` | 262,144 | 999,298 / 999,943 | 999,378 / 1,000,023 | 1,017,171 / 1,017,576 | 1,017,179 / 1,017,584 |
| `L_4M` | 4,000,000 `[3,880,000, 4,120,000]` | 524,288 | 3,994,370 / 3,995,655 | 3,994,562 / 3,995,847 | 4,037,797 / 4,038,602 | 4,037,813 / 4,038,618 |
| `XL_10M` | 10,000,000 `[9,700,000, 10,300,000]` | 786,432 | 9,992,834 / 9,994,759 | 9,993,170 / 9,995,095 | 10,070,345 / 10,071,950 | 10,070,377 / 10,071,982 |

## Gate S3: Composite `Cal-NLL`, Power-Law Fit, `Cal-ECE-15`, and `32k` Scaling Slope (`N=6` Pooled)

| Arm | `250k` NLL | `1M` NLL | `4M` NLL | `10M` NLL | Mono? | `alpha` | `R^2` | `250k->10M` ECE15 | `32k` Acc `250k->10M` | `32k` Slope/dec |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `CausalTF-RoPE-Fair` | 1.8112 | 1.6883 | 1.6772 | 1.6314 | YES | +0.02588 | 0.8821 | 0.1381 -> 0.0847 | 0.1739 -> 0.2422 | +0.04265 |
| `GatedDeltaNet-Fair` | 1.6606 | 1.6730 | 1.5858 | 1.5750 | NO | +0.01702 | 0.7848 | 0.0914 -> 0.0841 | 0.2206 -> 0.2483 | +0.01734 |
| `IMM-Analog-Base` | 1.6712 | 1.6832 | 1.7020 | 1.6964 | NO | -0.00466 | 0.8507 | 0.0472 -> 0.1055 | 0.1856 -> 0.1989 | +0.00832 |
| `IMM-Snap` | 1.6907 | 1.7046 | 1.6804 | 1.6916 | NO | +0.00111 | 0.0942 | 0.0638 -> 0.0626 | 0.1744 -> 0.1606 | -0.00867 |

### `IMM-Snap` Per-Split `Cal-NLL` Power Law & `Cal-ECE-15` Across Tiers

| Split | `250k` NLL | `1M` NLL | `4M` NLL | `10M` NLL | Mono? | `alpha` | `R^2` | `250k->10M` ECE15 |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `statebench.test_1x` | 1.6191 | 1.6106 | 1.6300 | 1.6207 | NO | -0.00129 | 0.1811 | 0.0440 -> 0.0293 |
| `statebench.test_4x` | 1.6170 | 1.6109 | 1.6161 | 1.6155 | NO | -0.00001 | 0.0001 | 0.0490 -> 0.0507 |
| `statebench.test_16x` | 1.6233 | 1.6191 | 1.6340 | 1.6279 | NO | -0.00150 | 0.3785 | 0.0530 -> 0.0603 |
| `babilong.0k` | 1.6036 | 1.5993 | 1.6375 | 1.6392 | NO | -0.00719 | 0.7746 | 0.0656 -> 0.0648 |
| `babilong.1k` | 1.7755 | 1.7835 | 1.7505 | 1.7701 | NO | +0.00247 | 0.2519 | 0.0760 -> 0.0566 |
| `babilong.4k` | 1.8095 | 1.8434 | 1.7559 | 1.7921 | NO | +0.00658 | 0.2759 | 0.0905 -> 0.0820 |
| `babilong.16k` | 1.8126 | 1.8729 | 1.7646 | 1.8062 | NO | +0.00592 | 0.1527 | 0.0829 -> 0.0966 |
| `babilong.32k` | 1.8072 | 1.8794 | 1.7618 | 1.8016 | NO | +0.00614 | 0.1366 | 0.0791 -> 0.0927 |

## Gate S4: `IMM-Snap` vs `0p-LastMention` (`4M` & `10M`, `N=6`, Exact Two-Sided Wilcoxon)

| Tier | Split | `IMM-Snap` Acc | `0p-LastMention` Acc | Mean Diff | Wilcoxon `p` | Beats (`diff>0 & p<=0.05`) |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| `L_4M` | `statebench.test_1x` | 0.1917 | 0.2725 | -0.0808 | 0.031250 | FAIL |
| `L_4M` | `statebench.test_16x` | 0.1796 | 0.2125 | -0.0329 | 0.031250 | FAIL |
| `L_4M` | `babilong.1k` | 0.1983 | 0.3500 | -0.1517 | 0.031250 | FAIL |
| `L_4M` | `babilong.16k` | 0.1733 | 0.2667 | -0.0933 | 0.031250 | FAIL |
| `L_4M` | `babilong.32k` | 0.1744 | 0.2533 | -0.0789 | 0.031250 | FAIL |
| `XL_10M` | `statebench.test_1x` | 0.2029 | 0.2725 | -0.0696 | 0.031250 | FAIL |
| `XL_10M` | `statebench.test_16x` | 0.1675 | 0.2125 | -0.0450 | 0.031250 | FAIL |
| `XL_10M` | `babilong.1k` | 0.2050 | 0.3500 | -0.1450 | 0.031250 | FAIL |
| `XL_10M` | `babilong.16k` | 0.1544 | 0.2667 | -0.1122 | 0.031250 | FAIL |
| `XL_10M` | `babilong.32k` | 0.1606 | 0.2533 | -0.0928 | 0.031250 | FAIL |

## Gate S5: `IMM-Snap (10M)` vs `CausalTF-RoPE-Fair (10M)` & `GatedDeltaNet-Fair (10M)` (`N=6`)

| Comparison (`XL_10M`) | `IMM-Snap` Acc | Rival Acc | Mean Diff | Wilcoxon `p` | Beats (`diff>0 & p<=0.05`) |
| --- | ---: | ---: | ---: | ---: | :---: |
| `babilong.32k_vs_CausalTF-RoPE-Fair` | 0.1606 | 0.2422 | -0.0817 | 0.031250 | FAIL |
| `statebench.test_16x_vs_CausalTF-RoPE-Fair` | 0.1675 | 0.1713 | -0.0037 | 0.625000 | FAIL |
| `babilong.32k_vs_GatedDeltaNet-Fair` | 0.1606 | 0.2483 | -0.0878 | 0.031250 | FAIL |
| `statebench.test_16x_vs_GatedDeltaNet-Fair` | 0.1675 | 0.1833 | -0.0158 | 0.687500 | FAIL |

## Gate S6: `XL_10M` `32k` Hardware Benchmark on `NVIDIA GeForce RTX 3060` (`B=1` & Eval `bs`)

| Arm (`XL_10M`) | `B=1` ms/query | `B=1` Peak VRAM (MiB) | Eval `bs` | Eval `bs` ms/query | Eval `bs` Peak VRAM (MiB) | O(1) State Bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `CausalTF-RoPE-Fair` | 568.78 ± 7.97 | 1299.2 | 1 | 569.16 ± 7.21 | 1350.3 | - |
| `GatedDeltaNet-Fair` | 109.03 ± 0.95 | 1299.2 | 4 | 94.33 ± 1.72 | 4332.1 | - |
| `IMM-Analog-Base` | 962.14 ± 10.24 | 1102.3 | 4 | 310.77 ± 3.29 | 3618.9 | 101,640 |
| `IMM-Snap` | 669.37 ± 8.38 | 1111.0 | 4 | 244.30 ± 2.82 | 3609.4 | 101,640 |

## Held-Out Blind Seed (`seed=8`, Excluded from `N=6` Pools, `BABILong 32k` Acc)

| Tier | `IMM-Snap` | `IMM-Analog-Base` | `GatedDeltaNet-Fair` | `CausalTF-RoPE-Fair` |
| --- | ---: | ---: | ---: | ---: |
| `S_250k` | 0.1900 | 0.1633 | 0.2133 | 0.2033 |
| `M_1M` | 0.1767 | 0.2000 | 0.2467 | 0.1767 |
| `L_4M` | 0.1733 | 0.2233 | 0.2167 | 0.2400 |
| `XL_10M` | 0.1900 | 0.2300 | 0.2967 | 0.2467 |

Machine-readable audit JSON: `/home/mrpoink/Projects/CPA/.worktrees/v1.22-multiscale-10m-scaling/public/data/verify_v1_22_2_postpool.json`
