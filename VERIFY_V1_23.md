POST_POOL_AUDIT = VERIFIED_CLEAN
failures = 0
max_recompute_err = 0.0
repeat_gap = 0.0
Gate 1A = FAIL
Gate 1B = PASS
Gate 1C = FAIL
funnel_decision = KILL_SWITCH_1_HARD_STOP

# VERIFY v1.23.1 — Worker V Independent Micro-Pool & Kill-Switch 1 Audit

- **Verdict:** `VERIFIED_CLEAN` (`failures=0`, `funnel_decision=KILL_SWITCH_1_HARD_STOP`)
- **Baseline Manifest:** `370/370` files SHA-256 bit-identical (`0` mismatches); `gate_sha256=0e492fc0f546af8beca44df501a6d2b72f532da9f0c84ac294ddcd5a2057348d` matched across all 44 seed JSONs; `0` tracked git modifications
- **AST Zero-Scaffold Scan (`python/imm_v1_23_funnel/*.py`):** `6` files scanned (`0` violations, `15` detach locations audited, `1` diagnostic mask location audited)
- **Independent Full Recompute (`40` main seeds `51..60`):** `892` summary leaves across `1A`, `1A_d256`, `1B`, `1C` matched (`max_recompute_err=0.0`, exact `2^10` Wilcoxon agreement `27/27`)
- **Repeat Determinism (`seed_51` vs `seed_51_repeat`):** `repeat_gap_strict_max=0.0` (`repeat_gap_builder_max=0.0`) across all 4 pools
- **Integrity & Zero-Leak Audits (`49` JSONs):** `nan_inf_count=0`, `oom_hits=0`, `future_peek_max=0.0`, `y_test_scramble_gap=0.0`, `o1_state_bytes={'1A': [12705], '1A_d256': [50820], '1B': [12705], '1C': [12705]}`
- **Honesty Flags:** `public_beat_claim=False`, `is_general_model=False`

## Check-by-Check Summary

| # | Check | Status | Detail |
| --- | --- | --- | --- |
| C1 | Baseline SHA-256 manifest (370/370), git tracked cleanliness, gates honesty | **PASS** | verified=370/370 (expected=370), mismatches=0, git_dirty_tracked=0, gate_sha256=0e492fc0f546 |
| C2 | AST Zero-Scaffold & stat/JSON contract scan (imm_v1_23_funnel/*.py) | **PASS** | scanned=6 files, violations=0, detach_audited=15, mask_audited=1 |
| C3 | Zero NaN/Inf (49 JSONs), Zero OOMs, Zero-Leak (future_peek==0, scramble_gap==0), Honesty Flags | **PASS** | nan_inf=0, ooms=0, future_peek_max=0.0, y_test_scramble_gap=0.0, o1_bytes={'1A': [12705], '1A_d256': [50820], '1B': [12705], '1C': [12705]}, issues=0 |
| C4 | Bitwise repeat determinism (seed_51 vs seed_51_repeat across 1A, 1A_d256, 1B, 1C) | **PASS** | repeat_gap_strict_max=0.0, repeat_gap_builder_max=0.0, issues=0 |
| C5 | Independent full recompute of all 4 summary JSONs from 40 raw seeds (51..60) | **PASS** | leaves_compared=892, max_recompute_err=0.0, wilcoxon_impl_agree=27/27, issues=0 |
| C6 | Napkin probes + Gate 1A/1B/1C + Kill-Switch 1 hard stop certification | **PASS** | napkin_ok=True, Gate1A=FAIL, Gate1B=PASS, Gate1C=FAIL, funnel_decision=KILL_SWITCH_1_HARD_STOP |

## Gate 1A (`1A`: `S_250k`, BABILong `0k..32k`, `N=10` Seeds `51..60`) — **FAIL**

| Arm | Composite Acc (Mean ± ddof=1 SD) | `0k` | `1k` | `4k` | `16k` | `32k` | Paired Diff vs `IMM-v123` (`p`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IMM-v123` | 0.2397 ± 0.0065 | 0.3880 | 0.2593 | 0.2017 | 0.1693 | 0.1803 | primary |
| `IMM-v122-Snap` | 0.1965 ± 0.0205 | 0.2963 | 0.1980 | 0.1647 | 0.1623 | 0.1613 | +0.0432 (`p=0.001953`) |
| `GatedDeltaNet-Fair` | 0.3297 ± 0.0225 | 0.4270 | 0.4197 | 0.3447 | 0.2427 | 0.2143 | -0.0899 (`p=0.001953`) |
| `CausalTF-RoPE-Fair` | 0.2889 ± 0.0193 | 0.3957 | 0.3533 | 0.2803 | 0.2143 | 0.2007 | -0.0491 (`p=0.001953`) |
| `0p-Majority` | 0.1780 ± 0.0000 | 0.1767 | 0.1733 | 0.1800 | 0.1800 | 0.1800 | +0.0617 (`p=0.001953`) |
| `0p-LastMention` | 0.3047 ± 0.0000 | 0.3467 | 0.3500 | 0.3067 | 0.2667 | 0.2533 | -0.0649 (`p=0.001953`) |

## Gate 1A (`1A_d256`: `L_4M`, `d_model=256`, `H_cab=4`, `N=10` Seeds `51..60`) — **FAIL**

- **`hard_gate_1a_pass`:** `False` (`v123_beta_diff_ge_015_count=1/10`, `mean beta_diff=+0.0719 ± 0.0877`)

| Split | `IMM-v123` Acc | `IMM-v122-Snap` Acc | `0p-LastMention` Acc | Acc Diff (`p_2sided`) | Cal-NLL Diff (`p_2sided`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `val_short_haystack` | 0.3612 ± 0.0121 | 0.3095 ± 0.0563 | 0.3733 | +0.0517 (`p=0.013672`) | -0.0780 (`p=0.083984`) |
| `0k` | 0.3927 ± 0.0103 | 0.3250 ± 0.0545 | 0.3467 | +0.0677 (`p=0.009766`) | -0.1900 (`p=0.003906`) |
| `1k` | 0.2607 ± 0.0114 | 0.2233 ± 0.0543 | 0.3500 | +0.0373 (`p=0.111328`) | -0.0497 (`p=0.048828`) |
| `4k` | 0.2037 ± 0.0205 | 0.2000 ± 0.0418 | 0.3067 | +0.0037 (`p=0.431641`) | -0.0656 (`p=0.003906`) |
| `16k` | 0.1933 ± 0.0135 | 0.1867 ± 0.0209 | 0.2667 | +0.0067 (`p=0.343750`) | -0.0832 (`p=0.003906`) |
| `32k` | 0.1883 ± 0.0207 | 0.1800 ± 0.0253 | 0.2533 | +0.0083 (`p=0.509766`) | -0.0760 (`p=0.005859`) |

## Gate 1B (`1B`: Block-Size `bs=32` vs `bs=8`, `N=10`) — **PASS**

- **Probe 2 `32k` Speedup:** `B=1: 3.233x`, `B=4: 2.928x` (`>= 2.2x` target)
- **`IMM-v123-bs32` vs `IMM-v123-bs8` Composite Acc:** `0.2423 ± 0.0132` vs `0.2086 ± 0.0161` (`diff=+0.0337`, `p=0.001953`)

## Gate 1C (`1C`: StateBench `LM` Aux vs `NoLM`, `N=10`) — **FAIL**

- **`IMM-v123-LM` vs `IMM-v123-NoLM` Composite Acc:** `0.1864 ± 0.0119` vs `0.1892 ± 0.0131` (`diff=-0.0028`, `p=0.539062`)
- **Rivals Composite Acc:** `GatedDeltaNet-LM=0.1916`, `CausalTF-LM=0.1894`, `0p-Majority=0.2292`, `0p-LastMention=0.2217`

Machine-readable audit JSON: `/home/mrpoink/Projects/CPA/.worktrees/v1.23-stat-funnel-and-mup-scale/public/data/verify_v1_23_1_micropool.json`
